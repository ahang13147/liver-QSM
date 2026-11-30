"""Matched continuation arms with identical draws and a fixed final EMA checkpoint."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import random
import time
import traceback
import numpy as np
import torch
from study_common import ROOT,read,write,digest,verified_design,initial_model,RegionCache,configure_gpu
from v2_data import load_packet
from noise_law import training_noise
from v2_loss import endpoint_loss
from v2_physics import Dipole
from contrast_objective import contrast_loss
from evaluate_development import evaluate
from operator_layer import BasisCache


def save(path,payload):
    temporary=path.with_name(path.name+'.tmp')
    torch.save(payload,temporary);os.replace(temporary,path)


def main(args):
    design,manifest,release=verified_design()
    assert args.seed in design['seeds'] and args.arm in design['arms']
    source_digest=digest(ROOT/'source_release.json')
    preflight=read(ROOT/'preflight_status.json')
    assert preflight['state']=='complete' and preflight['source_release_sha256']==source_digest
    assert digest(ROOT/'data_audit.json')==preflight['data_audit_sha256']
    destination=ROOT/'training'/f'{args.arm}_seed{args.seed}'
    destination.mkdir(parents=True,exist_ok=True)
    run_lock=(destination/'run.lock').open('a+b')
    fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (destination/'complete.json').exists():
        complete=read(destination/'complete.json')
        assert complete['state']=='complete' and complete['updates']==design['epochs']*104
        assert complete['source_release_sha256']==source_digest
        assert digest(destination/'final.pt')==complete['checkpoint_sha256']
        return
    assert not (destination/'started.json').exists() or args.resume,'Interrupted run requires explicit --resume'
    lease,environment=configure_gpu()
    torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed);random.seed(args.seed)
    model=initial_model(args.seed,design)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=design['learning_rate'],weight_decay=design['weight_decay'])
    generator=torch.Generator(device='cuda').manual_seed(args.seed+90000)
    cache=RegionCache();operator_cache=BasisCache(ROOT/'operator_cache');updates=0;history=[];draw_hashes=[];completed_seconds=0.
    matched_draws=read(ROOT.parent/'flow_v3_contrast_20261106/training'/f'control_seed{args.seed}'/'paired_draw_hashes.json')
    baseline=None
    if args.resume:
        last=torch.load(destination/'last.pt',map_location='cpu',weights_only=False)
        assert last['source_release_sha256']==source_digest and last['arm']==args.arm and last['seed']==args.seed
        model.load_state_dict(last['model']);ema.load_state_dict(last['ema']);optimizer.load_state_dict(last['optimizer'])
        generator.set_state(last['generator_state']);torch.set_rng_state(last['cpu_rng_state'])
        torch.cuda.set_rng_state_all(last['cuda_rng_states']);np.random.set_state(last['numpy_rng_state'])
        random.setstate(last['python_rng_state'])
        updates=last['updates'];history=last['history'];draw_hashes=last['draw_hashes']
        completed_seconds=last['seconds'];baseline=last['baseline']
    else:
        write(destination/'started.json',dict(arm=args.arm,seed=args.seed,pid=os.getpid(),environment=environment,
              initial_checkpoint_sha256=design['initial_checkpoint_sha256'][str(args.seed)],
              source_release_sha256=source_digest,started_unix=time.time(),parameters=sum(p.numel() for p in model.parameters())))
    start=time.time();total_updates=design['epochs']*len(manifest['train'])

    def checkpoint():
        save(destination/'last.pt',dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
             arm=args.arm,seed=args.seed,source_release_sha256=source_digest,updates=updates,history=history,
             draw_hashes=draw_hashes,baseline=baseline,seconds=completed_seconds+time.time()-start,
             generator_state=generator.get_state(),cpu_rng_state=torch.get_rng_state(),
             cuda_rng_states=torch.cuda.get_rng_state_all(),numpy_rng_state=np.random.get_state(),python_rng_state=random.getstate()))

    # Save before baseline evaluation, so a failure here is safely resumable as well.
    if not args.resume: checkpoint()
    if baseline is None:
        write(destination/'status.json',dict(state='running',pid=os.getpid(),stage='baseline_validation',updates=updates,updated_unix=time.time()))
        baseline=evaluate(ema,manifest['validation'],cache,operator_cache)
        write(destination/'validation_epoch00.json',baseline);checkpoint()
    while updates<total_updates:
        epoch,position=divmod(updates,len(manifest['train']))
        order=np.random.default_rng(args.seed+epoch).permutation(len(manifest['train']))
        row=manifest['train'][int(order[position])]
        draw_hashes.append(hashlib.sha256(row['case'].encode()+generator.get_state().numpy().tobytes()).hexdigest())
        assert draw_hashes[-1]==matched_draws[updates],('Training draws diverged from control',updates)
        condition,truth,masks,geometry=load_packet(row)
        regions,_,_=cache.get(row)
        model.bind(operator_cache.measurement(row,condition))
        model.train();optimizer.zero_grad(set_to_none=True)
        if updates<design['warmup_updates']:
            lr=design['learning_rate']*(updates+1)/design['warmup_updates']
        else:
            progress=(updates-design['warmup_updates'])/(total_updates-design['warmup_updates'])
            lr=design['minimum_learning_rate']+.5*(design['learning_rate']-design['minimum_learning_rate'])*(1+math.cos(math.pi*progress))
        for group in optimizer.param_groups: group['lr']=lr
        t=torch.rand((1,),device='cuda',generator=generator)
        noise=training_noise(truth.shape,masks['body'],generator)
        origin=(condition[:,:1]+noise)*masks['body']
        state=(1-t.reshape(1,1,1,1,1))*origin+t.reshape(1,1,1,1,1)*truth
        with torch.autocast('cuda',dtype=torch.bfloat16): output=model(state,condition,t,geometry)
        op=Dipole(row['shape'],row['spacing_mm'],row['b0'])
        original,parts=endpoint_loss(output,truth,masks,row['spacing_mm'],op)
        contrast=contrast_loss(output,truth,regions)
        coefficient=design['contrast_coefficient'] if args.arm=='physics_contrast' else 0.
        loss=original+coefficient*contrast
        assert torch.isfinite(loss),(args.arm,row['case'],updates)
        loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),design['gradient_clip_norm'],error_if_nonfinite=True))
        optimizer.step();updates+=1
        decay=min(design['ema_decay_maximum'],1-1/(updates+1))
        with torch.no_grad():
            for target,current in zip(ema.parameters(),model.parameters()): target.lerp_(current,1-decay)
            for target,current in zip(ema.buffers(),model.buffers()): target.copy_(current)
        validation_due=updates%len(manifest['train'])==0 and (epoch+1) in design['validation_epochs']
        if updates%26==0:
            write(destination/'status.json',dict(state='running',pid=os.getpid(),stage='training',updates=updates,
                  total_updates=total_updates,epoch=epoch+1,original_loss=float(original.detach()),contrast_loss=float(contrast.detach()),
                  weighted_contrast_loss=coefficient*float(contrast.detach()),gradient_norm=norm,learning_rate=lr,
                  seconds=completed_seconds+time.time()-start,updated_unix=time.time()))
            if not validation_due: checkpoint()
        # Release the full-volume training graph before validation.
        del output,original,parts,contrast,loss,state,origin,noise,op,condition,truth,masks,geometry
        optimizer.zero_grad(set_to_none=True)
        if validation_due:
            write(destination/'status.json',dict(state='running',pid=os.getpid(),stage='validation',updates=updates,updated_unix=time.time()))
            result=evaluate(ema,manifest['validation'],cache,operator_cache)
            write(destination/f'validation_epoch{epoch+1:02d}.json',result)
            history.append(dict(epoch=epoch+1,updates=updates,patient_means=result['patient_means'],patient_counts=result['patient_counts']))
            checkpoint();print(json.dumps(history[-1]),flush=True)
    assert len(draw_hashes)==total_updates
    assert history[-1]['epoch']==design['epochs']
    save(destination/'final.pt',dict(model=ema.state_dict(),arm=args.arm,seed=args.seed,updates=updates,
         source_release_sha256=source_digest,uses_ema=True,nfe_for_development_evaluation=2,
         initial_checkpoint_sha256=design['initial_checkpoint_sha256'][str(args.seed)],checkpoint_selection='fixed_final_epoch'))
    write(destination/'paired_draw_hashes.json',draw_hashes)
    report=dict(state='complete',arm=args.arm,seed=args.seed,updates=updates,epochs=design['epochs'],
                source_release_sha256=source_digest,checkpoint_sha256=digest(destination/'final.pt'),
                paired_draw_sha256=digest(destination/'paired_draw_hashes.json'),
                seconds=completed_seconds+time.time()-start,environment=environment,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                initial_checkpoint_sha256=design['initial_checkpoint_sha256'][str(args.seed)],
                current_v2_test_results_informed_hypothesis=True,validation_only_model_development=True,finished_unix=time.time())
    write(destination/'complete.json',report);write(destination/'status.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm',required=True,choices=('physics','physics_contrast'))
    parser.add_argument('--seed',required=True,type=int)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    try: main(args)
    except Exception as error:
        write(ROOT/'training'/f'{args.arm}_seed{args.seed}'/'failure.json',dict(state='failed',error=str(error),
              traceback=traceback.format_exc(),pid=os.getpid(),failed_unix=time.time()))
        raise
