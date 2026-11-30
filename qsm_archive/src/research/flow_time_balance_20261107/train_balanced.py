"""Controlled time-density change; immutable prior experiment supplies the rest."""
from pathlib import Path
import argparse,copy,hashlib,math,os,sys,time,traceback
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'raw_echo_flow_20261107'
sys.path.insert(0,str(BASE))
import train_direct as previous
from train_direct import (read,write,digest,configure_gpu,Loader,DirectEndpointFlow,
    initialize,shared_digest,Dipole,endpoint_loss,evaluate,save)
from time_schedule import balanced_time


def verify():
    release=read(ROOT/'release.json')
    for name,sha in release['files'].items():assert digest(ROOT/name)==sha,name
    for name,sha in release['inherited'].items():assert digest(ROOT.parent/name)==sha,name
    design,manifest=previous.verify_release()
    plan=read(ROOT/'plan.json')
    assert digest(BASE/'paired_data/manifest.json')==plan['paired_data_manifest_sha256']
    return plan,design,manifest


def main(args):
    plan,design,paired=verify()
    assert args.seed in plan['seeds'] and args.arm in plan['arms']
    dest=ROOT/'training'/f'{args.arm}_seed{args.seed}';dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'started.json').exists(),'Inspect prior process before any explicit recovery'
    lease,environment=configure_gpu()
    torch.manual_seed(args.seed);np.random.seed(args.seed)
    model=initialize(DirectEndpointFlow(27 if args.arm=='raw_gram' else 7,checkpoint_blocks=True),args.seed)
    initial=shared_digest(model);model.cuda()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=design['learning_rate'],weight_decay=design['weight_decay'])
    generator=torch.Generator(device='cuda').manual_seed(args.seed+70000)
    loader=Loader(paired);rows=read(previous.V2/'learning_manifest.json')
    train,validation=rows['train'],rows['validation']
    provenance=dict(release_sha256=digest(ROOT/'release.json'),baseline_release_sha256=digest(BASE/'training_release.json'),
        data_manifest_sha256=digest(BASE/'paired_data/manifest.json'))
    write(dest/'started.json',dict(pid=os.getpid(),started_unix=time.time(),environment=environment,
        arm=args.arm,seed=args.seed,shared_initial_weights_sha256=initial,provenance=provenance,
        parameters=sum(p.numel() for p in model.parameters()),source='Same random per-module paired initialization as uniform-time baseline'))
    total=plan['epochs']*len(train);updates=0;best=math.inf;history=[];start=time.time()
    baseline_draw_chain='initial';actual_draw_chain='initial'
    time_bins=np.zeros(8,dtype=np.int64);edges=np.array([0,.01,.05,.1,.25,.5,.75,.95,1.])

    def checkpoint():
        save(dest/'last.pt',dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
            generator_state=generator.get_state(),updates=updates,best=best,history=history,
            baseline_draw_chain=baseline_draw_chain,actual_draw_chain=actual_draw_chain,
            time_histogram=time_bins.tolist(),seconds=time.time()-start,provenance=provenance))

    while updates<total:
        epoch,position=divmod(updates,len(train))
        order=np.random.default_rng(args.seed+epoch).permutation(len(train));row=train[int(order[position])]
        model.train();optimizer.zero_grad(set_to_none=True)
        condition,truth,masks,geometry,acquisition=loader.load(row,args.arm)
        if updates<design['warmup_updates']:lr=design['learning_rate']*(updates+1)/design['warmup_updates']
        else:
            progress=(updates-design['warmup_updates'])/(total-design['warmup_updates'])
            lr=design['minimum_learning_rate']+.5*(design['learning_rate']-design['minimum_learning_rate'])*(1+math.cos(math.pi*progress))
        for group in optimizer.param_groups:group['lr']=lr
        u=torch.rand((1,),device='cuda',generator=generator)
        t=balanced_time(u,design['noise_sigma_ppm'],plan['target_scale_ppm'])
        z0=torch.randn(truth.shape,device='cuda',generator=generator)*design['noise_sigma_ppm']*masks['body']
        rng_bytes=generator.get_state().cpu().numpy().tobytes()
        baseline_draw_chain=hashlib.sha256(baseline_draw_chain.encode()+row['case'].encode()+u.cpu().numpy().tobytes()+rng_bytes).hexdigest()
        actual_draw_chain=hashlib.sha256(actual_draw_chain.encode()+row['case'].encode()+t.cpu().numpy().tobytes()+rng_bytes).hexdigest()
        time_bins[min(7,int(np.searchsorted(edges,float(t),side='right')-1))]+=1
        state=(1-t.reshape(1,1,1,1,1))*z0+t.reshape(1,1,1,1,1)*truth
        op=Dipole(row['shape'],row['spacing_mm'],row['b0'])
        with torch.autocast('cuda',dtype=torch.bfloat16):output=model(state,condition,masks['body'],t,geometry,acquisition)
        loss,parts=endpoint_loss(output,truth,masks,row['spacing_mm'],op)
        assert torch.isfinite(loss),(row['case'],updates)
        loss.backward();gradient=float(torch.nn.utils.clip_grad_norm_(model.parameters(),design['gradient_clip_norm'],error_if_nonfinite=True))
        loss_value=float(loss.detach());optimizer.step();updates+=1
        decay=min(design['ema_decay_maximum'],1-1/(updates+1))
        with torch.no_grad():
            for target,current in zip(ema.parameters(),model.parameters()):target.lerp_(current,1-decay)
            for target,current in zip(ema.buffers(),model.buffers()):target.copy_(current)
        del condition,truth,masks,geometry,acquisition,u,t,z0,state,op,output,loss,parts
        optimizer.zero_grad(set_to_none=True)
        validation_due=updates%len(train)==0 and ((epoch+1)%design['validation_every_epochs']==0 or updates==total)
        if updates%26==0:
            if not validation_due:checkpoint()
            write(dest/'status.json',dict(state='running',stage='training',pid=os.getpid(),updates=updates,total_updates=total,
                epoch=epoch+1,loss=loss_value,gradient_norm=gradient,learning_rate=lr,seconds=time.time()-start,
                time_histogram=time_bins.tolist(),updated_unix=time.time()))
        if validation_due:
            write(dest/'status.json',dict(state='running',stage='validation',pid=os.getpid(),updates=updates,total_updates=total,updated_unix=time.time()))
            evaluation=evaluate(ema,validation,loader,args.arm);score=evaluation['patient_means']['primary_score']
            entry=dict(epoch=epoch+1,updates=updates,ema_score=score,ema_metrics=evaluation['patient_means'],seconds=time.time()-start)
            history.append(entry)
            if score<best:
                best=score
                save(dest/'best.pt',dict(model=ema.state_dict(),arm=args.arm,seed=args.seed,updates=updates,score=score,
                    uses_ema=True,provenance=provenance,noise_sigma_ppm=design['noise_sigma_ppm'],source_prior='zero mean white Gaussian',
                    training_time_density='training-only RMS-balanced',target_scale_ppm=plan['target_scale_ppm']))
                write(dest/'best_validation.json',dict(**evaluation,updates=updates,epoch=epoch+1))
            write(dest/'history.json',history);checkpoint();print(json.dumps(entry),flush=True)
    baseline=read(BASE/'training'/f'{args.arm}_seed{args.seed}'/'complete.json')
    assert baseline['shared_initial_weights_sha256']==initial,'Initial shared weights changed'
    assert baseline['draw_chain']==baseline_draw_chain,'Case order, underlying uniform draws or Gaussian noise changed'
    complete=dict(state='complete',arm=args.arm,seed=args.seed,pid=os.getpid(),updates=updates,epochs=plan['epochs'],
        best_validation_score=best,seconds=time.time()-start,checkpoint_sha256=digest(dest/'best.pt'),
        shared_initial_weights_sha256=initial,baseline_draw_chain=baseline_draw_chain,actual_draw_chain=actual_draw_chain,
        time_bin_edges=edges.tolist(),time_histogram=time_bins.tolist(),provenance=provenance,
        matched_baseline_initialization_and_random_draws_verified=True,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),finished_unix=time.time())
    write(dest/'complete.json',complete);write(dest/'status.json',complete)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',required=True);parser.add_argument('--seed',required=True,type=int);args=parser.parse_args()
    try:main(args)
    except Exception as error:
        write(ROOT/'training'/f'{args.arm}_seed{args.seed}'/'status.json',dict(state='failed',pid=os.getpid(),
            error=repr(error),traceback=traceback.format_exc(),updated_unix=time.time()));raise
