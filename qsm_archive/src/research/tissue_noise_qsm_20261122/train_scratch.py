"""Train a randomly initialized QSM model and select its EMA on independent development cases."""
import argparse
import copy
import hashlib
import json
import math
import os
import time
import traceback
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn import functional as F

from scratch_model import DEFAULT_WIDTHS, DIMS, VERSION, TissueNoiseInversion


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def atomic(out, value):
    temp=out.with_name(out.name+'.part')
    if out.suffix=='.pt':
        torch.save(value,temp)
    else:
        temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(out)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def avg(value, mask):
    return (value*mask).sum(DIMS)/mask.sum(DIMS).clamp_min(1)


def center(value, mask):
    return value-avg(value,mask)[...,None,None,None]


def signed_edges(pred, truth, mask, spacing):
    items=[]
    for axis,sp in zip(DIMS,spacing):
        n=pred.shape[axis]-1
        support=mask.narrow(axis,0,n)*mask.narrow(axis,1,n)
        diff=torch.diff(pred-truth,dim=axis)
        items.append(avg(diff.abs(),support).mean()/float(sp))
    return sum(items)*(min(map(float,spacing))/3)


def objective(model,sample):
    s=sample
    m=s['mask'].float()
    field=s['fields']
    out=model(field,s['mag'],m,s['spacing'],s['b0'],auxiliary=True)
    chi=out['chi']
    ref=s['reference'].float()
    core=s['core'].float()
    delta=s['delta']
    corrected=center(chi,ref)
    response=corrected[[1,3]]-corrected[[0,2]]
    amp=max(float(delta.abs().max()),.016)
    e=response-delta
    response_loss=(avg(e.abs(),core).mean()+.15*avg(e.abs(),m).mean())/amp
    drift=(corrected[[0,1]]-corrected[[2,3]]).abs()
    repeat_loss=(.7*avg(drift,m).mean()+.3*avg(drift,core).mean())/.03
    estimate=out['sigma']
    zero=chi.new_zeros(())
    absolute=zero; edge=zero; scale_loss=zero
    target=s['truth']
    if target is not None:
        rms=avg(target.square(),m).mean().sqrt().clamp(.05,.30)
        err=chi-target
        absolute=(.75*avg(err.abs(),m).mean()+.25*(avg(err.square(),m)+1e-10).sqrt().mean())/rms
        edge=signed_edges(chi,target,m,s['spacing'])/rms
        target_scale=s['scale'].float()
        scale_loss=avg((torch.log1p(estimate/.003)-torch.log1p(target_scale/.003)).abs(),m).mean()
    tissue=s['tissue'].float()
    valid=s['tissue_valid'].float()
    logits=out['tissue_logits']
    pos=tissue*valid
    neg=(1-tissue)*valid
    nclass=(pos.sum()>0).float()+(neg.sum()>0).float()
    tissue_loss=(avg(F.softplus(-logits),pos).mean()+avg(F.softplus(logits),neg).mean())/nclass.clamp_min(1)
    # The weighted residual addresses real measurements without treating residual fields as tissue labels.
    # Detaching the weight here avoids reducing the data cost by inflating predicted noise.
    weight=(1/(1+(estimate.detach()/.018).square())).clamp_min(.12)
    reliability=(m*weight)
    dc_loss=avg((out['residual'].abs()/.03).clamp(max=5.),reliability).mean()
    total=1.8*absolute + .38*edge + .60*response_loss + .19*repeat_loss + .12*tissue_loss + .09*scale_loss + .035*dc_loss
    return total,dict(absolute=absolute,edges=edge,response=response_loss,repeat=repeat_loss,
                      tissue=tissue_loss,noise=scale_loss,field_residual=dc_loss)


def lr_at(step, steps, peak):
    warm=min(320,max(1,steps//12))
    if step <= warm:return peak*(.08+.92*step/warm)
    ratio=(step-warm)/max(1,steps-warm)
    return peak*(.06+.94*.5*(1+math.cos(math.pi*ratio)))


@torch.inference_mode()
def evaluate(model, development, seed, count):
    model.eval()
    terms={}
    losses=[]
    for i in range(count):
        sample=development.get(seed,i)
        loss,parts=objective(model,sample)
        losses.append(float(loss))
        for k,v in parts.items():terms.setdefault(k,[]).append(float(v))
    if not all(math.isfinite(v) for v in losses):raise FloatingPointError('Nonfinite development loss')
    return sum(losses)/count,{k:sum(v)/len(v) for k,v in terms.items()}


def train(args):
    from scratch_data import ScratchData
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if args.device.startswith('cuda'):torch.cuda.manual_seed_all(args.seed)
    trainset=ScratchData('train',args.device,patch=args.patch)
    devset=ScratchData('validation',args.device,patch=args.patch)
    root=Path(__file__).resolve().parent
    arch=dict(architecture=VERSION,widths=list(DEFAULT_WIDTHS))
    ident=dict(**arch,seed=args.seed,steps=args.steps,patch=args.patch,peak_lr=args.lr,
               development_examples=args.dev_count,development_interval=args.dev_every,training_sources=trainset.provenance,
               dev_sources=devset.provenance,code={n:digest(root/n) for n in ['scratch_data.py','scratch_model.py','train_scratch.py']})
    out=args.output
    idfile=out/'identity.json'
    if idfile.exists() and json.loads(idfile.read_text())!=json.loads(json.dumps(ident)):
        raise RuntimeError('Existing run uses different code, source population, or optimization settings')
    atomic(idfile,ident)
    model=TissueNoiseInversion().to(args.device).train()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    decay,unchanged=[],[]
    for _,p in model.named_parameters():
        (decay if p.ndim>1 else unchanged).append(p)
    optim=torch.optim.AdamW([dict(params=decay,weight_decay=.01),dict(params=unchanged,weight_decay=0.)],
                            lr=args.lr,betas=(.9,.95),eps=1e-8)
    params=list(model.parameters());ema_params=list(ema.parameters())
    first=0;prior_seconds=0.;best=float('inf');best_step=0
    resume=out/'resume.pt'
    def weights(step):
        return dict(**arch,model=ema.state_dict(),arm='scratch',step=step,seed=args.seed,
                    from_random_init=True,identity=ident)
    if resume.exists():
        ck=torch.load(resume,map_location=args.device,weights_only=False)
        if ck['identity']!=ident:raise RuntimeError('Resume mismatch')
        model.load_state_dict(ck['training']);ema.load_state_dict(ck['ema']);optim.load_state_dict(ck['optimizer'])
        first=ck['step'];prior_seconds=ck['seconds'];best=ck['best'];best_step=ck['best_step']
        del ck
    param_count=sum(p.numel() for p in params)
    clock=time.monotonic();recent=deque(maxlen=60)
    for step in range(first+1,args.steps+1):
        tic=time.monotonic()
        lr=lr_at(step,args.steps,args.lr)
        for group in optim.param_groups:group['lr']=lr
        s=trainset.get(args.seed,step)
        optim.zero_grad(set_to_none=True)
        loss,detail=objective(model,s)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,2.0,error_if_nonfinite=True)
        optim.step()
        with torch.no_grad():
            tau=min(.995,(step-1)/(step+4))
            torch._foreach_lerp_(ema_params,params,1-tau)
        if args.device.startswith('cuda'):torch.cuda.synchronize()
        recent.append(time.monotonic()-tic)
        seconds=prior_seconds+time.monotonic()-clock
        if step==first+1 or step%10==0:
            duration=sum(recent)/len(recent)
            status=dict(state='training',step=step,steps=args.steps,seconds=seconds,mean_step_seconds=duration,
                        remaining_seconds=(args.steps-step)*duration*(1+args.dev_count/args.dev_every),
                        lr=lr,loss=float(loss.detach()),parts={k:float(v.detach()) for k,v in detail.items()},
                        grad_norm=float(norm),kind=s['kind'],updated=stamp(),parameters=param_count,
                        best_dev_step=best_step)
            atomic(out/'status.json',status);print(json.dumps(status),flush=True)
        if step%args.dev_every==0 or step==args.steps:
            val,parts=evaluate(ema,devset,args.seed+1414727,args.dev_count)
            record=dict(step=step,loss=val,parts=parts,updated=stamp())
            atomic(out/f'dev_{step:06d}.json',record)
            if val<best:
                best=val;best_step=step;atomic(out/'best_dev.pt',weights(step))
        if step%args.save_every==0 or step%args.dev_every==0 or step==args.steps:
            seconds=prior_seconds+time.monotonic()-clock
            if step%args.save_every==0 or step==args.steps:atomic(out/f'step_{step:06d}.pt',weights(step))
            atomic(resume,dict(training=model.state_dict(),ema=ema.state_dict(),optimizer=optim.state_dict(),
                               step=step,best=best,best_step=best_step,seconds=seconds,identity=ident))
    final=out/'final.pt';atomic(final,weights(args.steps))
    result=dict(state='completed',steps=args.steps,step=args.steps,seconds=prior_seconds+time.monotonic()-clock,
                parameters=param_count,final_sha256=digest(final),best_dev_step=best_step,
                best_dev_loss=best,best_dev_sha256=digest(out/'best_dev.pt'),updated=stamp())
    atomic(out/'status.json',result);print(json.dumps(result),flush=True)


def main():
    import fcntl
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--steps',type=int,default=12000)
    parser.add_argument('--patch',type=int,default=64)
    parser.add_argument('--save-every',type=int,default=250)
    parser.add_argument('--dev-every',type=int,default=250)
    parser.add_argument('--dev-count',type=int,default=16)
    parser.add_argument('--seed',type=int,default=26112291)
    parser.add_argument('--lr',type=float,default=.00032)
    args=parser.parse_args()
    if min(args.steps,args.save_every,args.dev_every,args.dev_count)<1 or args.patch<16 or args.lr<=0:
        parser.error('Invalid training budget, crop size, or learning rate')
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:train(args)
        except Exception:
            atomic(args.output/'status.json',dict(state='failed',traceback=traceback.format_exc(),updated=stamp()))
            raise


if __name__=='__main__':main()

