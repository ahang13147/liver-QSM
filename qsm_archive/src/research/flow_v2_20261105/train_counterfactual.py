"""Paired training-data ablation; the original trainer and validation inputs remain frozen."""
import argparse
import copy
import math
import os
import random
import time
import traceback
import numpy as np
import torch
from v2_common import ROOT,LEGACY,read,write,digest,configure_gpu
from v2_model import EndpointFlow,make_noise,sample
from v2_data import load_packet,evaluation_noise
from counterfactual_data import load_training_packet,load_manifest
from v2_loss import endpoint_loss,metrics
from v2_physics import Dipole
from legacy_whole_volume_model import WholeVolumeNet,predict as legacy_predict


def configuration(arm):
    return dict(sigma=.05,noise_kind='white') if arm=='legacy_long' else dict(sigma=.30,noise_kind='multiscale')


def prediction(model,condition,geometry,noise,arm,nfe=4):
    if arm=='legacy_long':
        return legacy_predict(model,condition,geometry,'flow',nfe,noise)
    return sample(model,condition,geometry,noise,nfe)


@torch.no_grad()
def evaluate(model,rows,arm):
    model.eval()
    config=configuration(arm)
    records=[]
    for row in rows:
        condition,truth,masks,geometry=load_packet(row)
        noise=evaluation_noise(row,masks['body'],config['sigma'],config['noise_kind'])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            output=prediction(model,condition,geometry,noise,arm)
        record=metrics(output,truth,masks)
        record.update(case=row['case'],patient_key=row['patient_key'])
        records.append(record)
    patients=sorted({r['patient_key'] for r in records})
    scores=[np.mean([r['body_mae_ppm']+r['liver_mae_ppm']+.25*r['liver_p95_abs_error_ppm']
                     for r in records if r['patient_key']==patient]) for patient in patients]
    means={key:float(np.mean([np.mean([r[key] for r in records if r['patient_key']==patient and r[key] is not None])
                              for patient in patients if any(r['patient_key']==patient and r[key] is not None for r in records)]))
           for key in ('body_mae_ppm','liver_mae_ppm','liver_bias_ppm','liver_p95_abs_error_ppm',
                       'lesion_mae_ppm','synthetic_focal_excess_fraction_gt_0p2ppm')}
    return float(np.mean(scores)),records,means


def save_checkpoint(path,payload):
    temporary=path.with_name(path.name+'.tmp')
    torch.save(payload,temporary)
    os.replace(temporary,path)


def main(args):
    design=read(ROOT/'counterfactual_training_design.json')
    assert design['parent_design_sha256']==digest(ROOT/'development_design.json')
    assert design['counterfactual_protocol_sha256']==digest(ROOT/'counterfactual_protocol.json')
    load_manifest()
    assert args.arm in design['arms'] and args.seed in design['initialization_seeds']
    assert digest(ROOT/'learning_manifest.json')==design['data_manifest_sha256']
    preflight=read(ROOT/'preflight_status.json')
    assert preflight['state']=='complete','Full-volume preflight must pass first'
    source_files=['v2_common.py','v2_model.py','v2_physics.py','v2_data.py','v2_loss.py',
                  'train_counterfactual.py','legacy_whole_volume_model.py','counterfactual_training_design.json','learning_manifest.json',
                  'counterfactual_data.py','counterfactual_protocol.json','counterfactual_manifest.json','counterfactual_independent_audit.json']
    source_hashes={name:digest(ROOT/name) for name in source_files}
    for name,value in preflight['source_sha256'].items():
        assert source_hashes[name]==value,('Source changed after preflight',name)
    manifest=read(ROOT/'learning_manifest.json')
    train,validation=manifest['train'],manifest['validation']
    assert len(train)==104 and len(validation)==20
    assert not {r['patient_key'] for r in train}&{r['patient_key'] for r in validation}
    destination=ROOT/'training'/f'{args.arm}_seed{args.seed}'
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'complete.json').exists():
        print(read(destination/'complete.json'),flush=True)
        return
    started_exists=(destination/'started.json').exists()
    assert not started_exists or args.resume,'Partial run: use explicit --resume after inspecting the process'
    lease,environment=configure_gpu()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    model=(WholeVolumeNet() if args.arm=='legacy_long' else EndpointFlow()).cuda()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=design['learning_rate'],weight_decay=design['weight_decay'])
    generator=torch.Generator(device='cuda').manual_seed(args.seed+70000)
    initial_hash=__import__('hashlib').sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.state_dict().values())).hexdigest()
    reference=ROOT/'training'/f'endpoint_v2_seed{args.seed}'/'started.json'
    if reference.exists():
        assert initial_hash==read(reference)['initial_sha256'], 'Counterfactual control must have identical initialization'
    history=[]
    best=math.inf
    updates=0
    completed_seconds=0.
    if args.resume:
        last=torch.load(destination/'last.pt',map_location='cpu',weights_only=False)
        assert last['source_sha256']==source_hashes,'Scientific code or inputs changed since checkpoint'
        model.load_state_dict(last['model'])
        ema.load_state_dict(last['ema'])
        optimizer.load_state_dict(last['optimizer'])
        generator.set_state(last['generator_state'])
        torch.set_rng_state(last['cpu_rng_state'])
        torch.cuda.set_rng_state_all(last['cuda_rng_states'])
        np.random.set_state(last['numpy_rng_state'])
        random.setstate(last['python_rng_state'])
        updates=last['updates']
        best=last['best']
        history=last['history']
        completed_seconds=last['seconds']
        initial_hash=read(destination/'started.json')['initial_sha256']
    else:
        write(destination/'started.json',dict(arm=args.arm,seed=args.seed,pid=os.getpid(),environment=environment,
              initial_sha256=initial_hash,source_sha256=source_hashes,started_unix=time.time(),
              parameters=sum(p.numel() for p in model.parameters())))
    start=time.time()
    config=configuration(args.arm)
    total_updates=design['epochs']*len(train)
    rolling=[]
    def checkpoint():
        save_checkpoint(destination/'last.pt',dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
             generator_state=generator.get_state(),cpu_rng_state=torch.get_rng_state(),cuda_rng_states=torch.cuda.get_rng_state_all(),
             numpy_rng_state=np.random.get_state(),python_rng_state=random.getstate(),updates=updates,best=best,history=history,
             seconds=completed_seconds+time.time()-start,source_sha256=source_hashes))
    while updates<total_updates:
        epoch,position=divmod(updates,len(train))
        order=np.random.default_rng(args.seed+epoch).permutation(len(train))
        row=train[int(order[position])]
        model.train()
        condition,truth,masks,geometry=load_training_packet(row,updates,args.seed)
        optimizer.zero_grad(set_to_none=True)
        if updates<design['warmup_updates']:
            lr=design['learning_rate']*(updates+1)/design['warmup_updates']
        else:
            progress=(updates-design['warmup_updates'])/(total_updates-design['warmup_updates'])
            lr=design['minimum_learning_rate']+.5*(design['learning_rate']-design['minimum_learning_rate'])*(1+math.cos(math.pi*progress))
        for group in optimizer.param_groups: group['lr']=lr
        time_value=torch.rand((1,),device='cuda',generator=generator)
        noise=make_noise(truth.shape,masks['body'],generator,config['sigma'],config['noise_kind'])
        origin=(condition[:,0:1]+noise)*masks['body']
        t=time_value.reshape(1,1,1,1,1)
        state=(1-t)*origin+t*truth
        with torch.autocast('cuda',dtype=torch.bfloat16):
            output=model(state,condition,time_value,geometry)
        if args.arm=='legacy_long':
            weight=masks['body']+2*masks['liver']+.5*masks['spleen']+2*masks['lesion']
            loss=((output.float()-(truth-origin)).square()*weight).sum()/weight.sum().clamp_min(1)
            parts=dict(total=loss)
        else:
            op=Dipole(row['shape'],row['spacing_mm'],row['b0'])
            loss,parts=endpoint_loss(output,truth,masks,row['spacing_mm'],op)
        assert torch.isfinite(loss),(args.arm,epoch,row['case'])
        loss.backward()
        gradient_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),design['gradient_clip_norm'],error_if_nonfinite=True))
        optimizer.step()
        updates+=1
        decay=min(design['ema_decay_maximum'],1-1/(updates+1))
        with torch.no_grad():
            for target,current in zip(ema.parameters(),model.parameters()): target.lerp_(current,1-decay)
            for target,current in zip(ema.buffers(),model.buffers()): target.copy_(current)
        rolling.append(float(loss.detach()))
        validation_due = updates%len(train)==0 and ((epoch+1)%design['validation_every_epochs']==0 or updates==total_updates)
        if updates%26==0:
            # Commit epoch-end checkpoints after validation, so a restart can
            # never silently skip the pending checkpoint-selection evaluation.
            if not validation_due:
                checkpoint()
            write(destination/'status.json',dict(state='running',pid=os.getpid(),updates=updates,total_updates=total_updates,
                  epoch=epoch+1,stage='training',mean_recent_loss=float(np.mean(rolling)),learning_rate=lr,
                  gradient_norm=gradient_norm,seconds=completed_seconds+time.time()-start,updated_unix=time.time()))
            rolling=[]
        if validation_due:
            # Release activation graphs before evaluating full volumes.
            del output,loss,parts,state,origin,noise,condition,truth,masks,geometry
            if args.arm!='legacy_long': del op
            optimizer.zero_grad(set_to_none=True)
            write(destination/'status.json',dict(state='running',pid=os.getpid(),updates=updates,epoch=epoch+1,
                  stage='validation',updated_unix=time.time()))
            score,records,means=evaluate(ema,validation,args.arm)
            raw_score,_,raw_means=evaluate(model,validation,args.arm)
            entry=dict(epoch=epoch+1,updates=updates,ema_score=score,raw_score=raw_score,
                       ema_metrics=means,raw_metrics=raw_means,seconds=completed_seconds+time.time()-start)
            history.append(entry)
            if score<best:
                best=score
                save_checkpoint(destination/'best.pt',dict(model=ema.state_dict(),arm=args.arm,seed=args.seed,updates=updates,
                                score=score,source_sha256=source_hashes,endpoint_noise=config,uses_ema=True))
                write(destination/'best_validation.json',dict(score=score,means=means,records=records,updates=updates))
            write(destination/'history.json',history)
            checkpoint()
            print(json_safe(entry),flush=True)
    report=dict(state='complete',arm=args.arm,seed=args.seed,updates=updates,epochs=design['epochs'],
                best_validation_score=best,seconds=completed_seconds+time.time()-start,initial_sha256=initial_hash,
                checkpoint_sha256=digest(destination/'best.pt'),source_sha256=source_hashes,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                validation_patients=5,final_test_outcomes_used=False,environment=environment)
    write(destination/'complete.json',report)
    write(destination/'status.json',report)


def json_safe(value):
    import json
    return json.dumps(value,allow_nan=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm',required=True,choices=['endpoint_augmented'])
    parser.add_argument('--seed',type=int,default=361105)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    try:
        main(args)
    except Exception as error:
        write(ROOT/'training'/f'{args.arm}_seed{args.seed}'/'failure.json',dict(error_type=type(error).__name__,
              error=str(error),traceback=traceback.format_exc(),failed_unix=time.time(),pid=os.getpid()))
        raise
