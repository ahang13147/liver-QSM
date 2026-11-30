"""Use the original SR03 data, update sequence, objective and Adam step."""
from collections import deque
from datetime import datetime
from pathlib import Path
import argparse, fcntl, json, os, sys, time
import numpy as np
import torch
from frozen_model import *
from data_lr import Pairs
from train_lr import atomic_json, save, loss_terms, verify_n00

SEED=26111251
STEPS=1200
def stamp():return datetime.now().astimezone().isoformat(timespec='seconds')
def run(arm):
    cuda_context()
    out=ROOT/'runs'/arm; out.mkdir(parents=True,exist_ok=True)
    lock=(out/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    train=Pairs('train','cuda'); dev=Pairs('validation','cuda')
    identity={'arm':arm,'seed':SEED,'budget':0 if arm=='FNR01' else STEPS,'parent_sha256':sr.PARENT_SHA,
        'sources':train.provenance,'code':{str(x.name):sr.digest(x) for x in
                [ROOT/'frozen_model.py',ROOT/'train_frozen.py',SR/'model_lr.py',SR/'train_lr.py',SR/'data_lr.py']},
        'lr':2.e-5,'optimizer':'Adam','loss':'unchanged SR03','gpu':GPU}
    if (out/'identity.json').exists() and identity != json.loads((out/'identity.json').read_text()):
        raise ValueError('Existing run differs from requested configuration')
    atomic_json(out/'identity.json',identity)
    if (out/'final.pt').is_file() and (out/'status.json').is_file() and json.loads((out/'status.json').read_text()).get('state')=='complete':return
    # Same RNG path as the successful SR03 run. Verify original unmodified N00.
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    probe=dev.get(SEED,3); orig=verify_n00(probe,'cuda')
    model=make(arm)
    parent_hash=state_digest(model.parent)
    s=probe
    with torch.no_grad():
        f,m,k=s['fields'][:1],s['mag'][:1],s['mask']
        expected=model.parent(torch.cat([f,m],1),k,s['spacing'],s['b0'])
        actual=model(f,m,k,s['spacing'],s['b0'])
        delta=float((actual-expected).abs().max())
        if arm=='FNR02' and not torch.equal(actual,expected):
            raise RuntimeError(f'Identity initial forward failed: {delta}')
    trainable=[(key,v) for key,v in model.named_parameters() if v.requires_grad]
    assert all(key.startswith('head.') for key,_ in trainable)
    if arm=='FNR01':assert not trainable
    else:assert trainable
    proof={**orig,'initial_vs_parent_max_abs_ppm':delta,'frozen_parent_state_sha256':parent_hash,
        'head_parameters':sum(v.numel() for _,v in trainable),'trainable_names':[key for key,_ in trainable]}
    atomic_json(out/'initialization.json',proof)
    def checkpoint(step):
        assert state_digest(model.parent)==parent_hash
        return {'arm':arm,'step':step,'parent_checkpoint_sha256':sr.PARENT_SHA,'parent_state_sha256':parent_hash,
            'head':None if not trainable else model.head.state_dict(),'identity':identity}
    first=0;prior=0.;ticks=deque(maxlen=50)
    if trainable:
        optimizer=torch.optim.Adam([v for _,v in trainable],lr=identity['lr'])
        resume=out/'resume.pt'
        if resume.exists():
            old=torch.load(resume,map_location='cuda',weights_only=False)
            assert old['identity']==identity
            model.head.load_state_dict(old['head']);optimizer.load_state_dict(old['optimizer'])
            first=old['step'];prior=old['seconds']
        model.head.train()
    start=time.monotonic()
    steps=identity['budget']
    for step in range(first+1,steps+1):
        tick=time.monotonic(); example=train.get(SEED,step)
        optimizer.zero_grad(set_to_none=True);loss,parts=loss_terms(model,example)
        loss.backward();norm=torch.nn.utils.clip_grad_norm_([v for _,v in trainable],1.,error_if_nonfinite=True)
        if step==1:
            assert norm>0 and torch.isfinite(loss)
            proof['initial_gradient_norm']=float(norm);atomic_json(out/'initialization.json',proof)
        optimizer.step();torch.cuda.synchronize();ticks.append(time.monotonic()-tick)
        elapsed=prior+time.monotonic()-start
        if step==first+1 or step%20==0:
            info=dict(arm=arm,step=step,state='training',time=stamp(),seconds=elapsed,
                sec_per_step=float(np.mean(ticks)),eta_sec=float(np.mean(ticks))*(steps-step),
                loss=float(loss.detach()),gradient_norm=float(norm))
            atomic_json(out/'status.json',info);print(info,flush=True)
        if step%100==0:
            ck=checkpoint(step);save(resume,{**ck,'optimizer':optimizer.state_dict(),'seconds':elapsed})
        model.ops.clear_kernels()
    save(out/'final.pt',checkpoint(steps))
    atomic_json(out/'status.json',dict(state='complete',arm=arm,step=steps,seconds=prior+time.monotonic()-start,
            time=stamp(),final_sha256=sr.digest(out/'final.pt'),frozen_parent_state_sha256=parent_hash))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=ARMS);run(p.parse_args().arm)
