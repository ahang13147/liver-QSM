"""Compare prior-stage paired losses using identical GAB-ON initial weights and observations."""
import argparse
import copy
import hashlib
import json
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np
import torch
from gate_model import ARMS, DEFAULT_WIDTHS, GAB, GAB_ON_SHA256, GateInversion, HERE, GAB_MODEL_SHA256, RPS_DELTA_SHA256, PINS, VERSION
from train_scratch import atomic, digest, lr_at, stamp
from prior_loss import ARCHIVED_LOSS_SHA256, DELTA_WEIGHT, NULL_CAP, SATURATION_PPM, evaluate, objective

SEED = 26112291


def hash_tensors(named_values):
    h = hashlib.sha256()
    for name, value in sorted(named_values):
        h.update(name.encode() + bytes([0]))
        if torch.is_tensor(value):
            array = value.detach().cpu().numpy()
        elif isinstance(value, np.ndarray):
            array = value
        else:
            h.update(json.dumps(value, sort_keys=True).encode() + bytes([0]))
            continue
        array = np.ascontiguousarray(array)
        h.update(array.dtype.str.encode() + bytes([0]))
        h.update(np.asarray(array.shape, dtype='<i8').tobytes() + bytes([0]))
        h.update(memoryview(array).cast('B'))
    return h.hexdigest()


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
    arch=dict(architecture=VERSION,widths=list(DEFAULT_WIDTHS),arm=args.arm)
    ident=dict(**arch,seed=args.seed,steps=args.steps,patch=args.patch,peak_lr=args.lr,
               development_examples=args.dev_count,development_interval=args.dev_every,training_sources=trainset.provenance,
               dev_sources=devset.provenance,s02_sources=PINS,baseline_sha256=GAB_ON_SHA256, gab_model_sha256=GAB_MODEL_SHA256, rps_delta_sha256=RPS_DELTA_SHA256, prior_loss_source_sha256=ARCHIVED_LOSS_SHA256,
               prior_delta_weight=DELTA_WEIGHT, null_cap=NULL_CAP if args.arm=='adaptive' else 0., saturation_ppm=SATURATION_PPM,
               code={n:digest(root/n) for n in ['gate_model.py','gate_train.py','prior_loss.py']})
    out=args.output
    idfile=out/'identity.json'
    if idfile.exists() and json.loads(idfile.read_text())!=json.loads(json.dumps(ident)):
        raise RuntimeError('Existing run uses different code, source population, or optimization settings')
    atomic(idfile,ident)
    model=GateInversion(args.arm).to(args.device).train()
    atomic(out/'initialization.json',dict(seed=args.seed,state_dict_sha256=hash_tensors(model.state_dict().items()),
                                         parameters=sum(p.numel() for p in model.parameters())))
    reference_dir=GAB/'runs/on'
    reference_identity=json.loads((reference_dir/'identity.json').read_text())
    for key in ('seed','steps','patch','peak_lr','widths','development_interval','development_examples',
                's02_sources','training_sources','dev_sources'):
        if ident[key]!=reference_identity[key]:
            raise RuntimeError(f'GAB-ON training recipe or source mismatch: {key}')
    reference_init=json.loads((reference_dir/'initialization.json').read_text())
    if json.loads((out/'initialization.json').read_text())!=reference_init:
        raise RuntimeError('Initial model differs from the archived GAB-ON tensors')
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
        return dict(**arch,model=ema.state_dict(),step=step,seed=args.seed,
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
        if step <= 8 or step % 1000 == 0:
            name=f'sample_{step:06d}.json'
            sample_record=dict(step=step,kind=s['kind'],sha256=hash_tensors(s.items()))
            if sample_record!=json.loads((reference_dir/name).read_text()):
                raise RuntimeError(f'Training observation differs from GAB-ON at step {step}')
            atomic(out/name,sample_record)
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
                best_dev_loss=best,final_state_sha256=hash_tensors(ema.state_dict().items()),best_dev_sha256=digest(out/'best_dev.pt'),updated=stamp())
    atomic(out/'status.json',result);print(json.dumps(result),flush=True)



def main():
    import fcntl
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',required=True,choices=ARMS)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    args.output=HERE/'runs'/args.arm
    args.seed=SEED
    args.steps=12000
    args.patch=64
    args.save_every=args.dev_every=250
    args.dev_count=16
    args.lr=.00032
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (args.output/'final.pt').is_file() and (args.output/'status.json').is_file():
            record=json.loads((args.output/'status.json').read_text())
            if record.get('state')=='completed' and digest(args.output/'final.pt')==record['final_sha256']:
                print('Verified completed run',args.output,flush=True)
                return
        try:
            train(args)
        except Exception:
            atomic(args.output/'status.json',dict(state='failed',traceback=traceback.format_exc(),updated=stamp()))
            raise


if __name__=='__main__':
    main()
