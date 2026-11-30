"""Matched absolute versus paired CFM fine-tuning, with original-data replay."""
from pathlib import Path
import argparse,copy,gc,hashlib,math,os,sys,time,traceback
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'flow_v2_20261105'))
sys.path.insert(0,str(ROOT.parent/'flow_diverse_data_20261107'))
sys.path.insert(0,str(ROOT.parent/'flow_quality_teacher_20261107'))
import numpy as np
import torch
from v2_common import configure_gpu,read,write,digest
from v2_model import EndpointFlow,make_noise,sample
from v2_loss import endpoint_loss
from v2_physics import Dipole
from paired_cfm import coupled_bridges,paired_response_loss
from field_response_metrics import response_metrics
import reference_budget as reference


def save(path,value):
    temporary=path.with_name(path.name+'.tmp');torch.save(value,temporary);os.replace(temporary,path)


def state_hash(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class Loader:
    def __init__(self,design):self.design=design;self.verified=set()
    def array(self,folder,name,files):
        p=folder/name
        if str(p) not in self.verified:assert digest(p)==files[name],str(p);self.verified.add(str(p))
        return np.load(p)
    def load(self,item,new):
        if new:
            row=self.design['cases'][item];field=ROOT.parent/row['field_folder'];raw=ROOT.parent/row['raw_folder']
            ff,rf=row['field_files'],row['raw_files']
        else:
            row=item;field=raw=ROOT.parent/'upstream_calibrated_20261105/data/learning_packets'/row['relative_folder'];ff=rf=row['files']
        condition=self.array(field,'matched.npy',ff).astype('float32');truth=self.array(raw,'chi.npy',rf).astype('float32')
        geometry=self.array(field,'geometry.npy',ff).astype('float32')
        with self.array(raw,'masks.npz',rf) as values:masks_np={k:values[k] for k in values.files}
        assert np.array_equal(condition[4]>.5,masks_np['body'])
        x=torch.from_numpy(condition)[None].cuda();y=torch.from_numpy(truth)[None,None].cuda()
        g=torch.from_numpy(geometry)[None].cuda()
        masks={k:torch.from_numpy(v.astype('float32'))[None,None].cuda() for k,v in masks_np.items()}
        return x,y,masks,g,np.exp(geometry[:3].astype('float64')),geometry[3:].astype('float64'),masks_np


@torch.no_grad()
def evaluate(model,loader,design,plan,out,status):
    model.eval();records=[];predictions={};config=plan['evaluation']
    def infer(x,g,noise):
        with torch.autocast('cuda',dtype=torch.bfloat16):p=sample(model,x,g,noise,nfe=config['nfe'],solver=config['solver'])
        assert torch.isfinite(p).all() and not p[x[:,4:5]<=0].any();return p
    for i,row in enumerate(design['validation']):
        status('original_validation',case_index=i,case=row['case'])
        x,y,m,g,spacing,b0,mnp=loader.load(row,False)
        noise=reference.fixed_noise(row,m['body'],0,config['noise_sigma'],config['noise_kind']);p=infer(x,g,noise)
        records.append(reference.measure(p,y,m,row,reference.region_indices(mnp['lesion'],mnp['liver'],spacing)))
        del x,y,m,g,noise,p;gc.collect();torch.cuda.empty_cache()
    for identity,row in design['cases'].items():
        status('paired_development_inference',case=identity)
        x,y,m,g,spacing,b0,mnp=loader.load(identity,True)
        a=design['cases'][row['noise_anchor']]
        full=loader.array(ROOT.parent/a['field_folder'],'matched.npy',a['field_files'])[4:5].astype('float32')
        mask=torch.from_numpy(full)[None].cuda();noise=reference.fixed_noise(dict(case=a['case']),mask,0,config['noise_sigma'],config['noise_kind'])
        first=(mask.shape[-1]-x.shape[-1])//2;noise=noise[...,first:first+x.shape[-1]].contiguous()
        assert torch.equal(mask[...,first:first+x.shape[-1]],m['body'])
        p=infer(x,g,noise);predictions[identity]=p[0,0].cpu().numpy()
        dest=out/'predictions'/identity;dest.parent.mkdir(parents=True,exist_ok=True);np.save(dest.with_suffix('.npy'),predictions[identity])
        del x,y,m,g,noise,p,mask;gc.collect();torch.cuda.empty_cache()
    pairs=[]
    for pair in design['pairs']:
        a=design['cases'][pair['a']];b=design['cases'][pair['b']]
        ya=loader.array(ROOT.parent/a['raw_folder'],'chi.npy',a['raw_files']);yb=loader.array(ROOT.parent/b['raw_folder'],'chi.npy',b['raw_files'])
        delta=yb-ya;change=predictions[pair['b']]-predictions[pair['a']]
        with loader.array(ROOT.parent/a['raw_folder'],'masks.npz',a['raw_files']) as values:body=values['body'];liver=values['liver']
        if pair['kind']=='same_chi_nuisance':assert np.array_equal(ya,yb)
        if b['case']=='increment_zero':assert not change.any() and not delta.any()
        masks={'body':body,'liver':liver};amp=pair['amplitude_ppm']
        if amp:masks.update(increment_core=body&(abs(delta)>=.5*abs(amp)),outside_increment=body&(abs(delta)<.01*abs(amp)))
        pairs.append(dict(pair,regions={name:response_metrics(change,delta,mask) for name,mask in masks.items()}))
    write(out/'evaluation.json',dict(original_validation=reference.summarize(records),pairs=pairs,
        prediction_files={p.relative_to(out).as_posix():digest(p) for p in (out/'predictions').rglob('*.npy')},
        evaluation=config,clinical_accuracy_established=False))


def main(args):
    plan=read(ROOT/'training_plan.json');design=read(ROOT/'data_design.json');release=read(ROOT/'training_release.json')
    for n,h in release['files'].items():assert digest(ROOT/n)==h,n
    for n,h in release['inherited'].items():assert digest(ROOT.parent/n)==h,n
    for n,h in design['dependencies'].items():assert digest(ROOT.parent/n)==h,n
    assert args.seed in plan['seeds'] and args.arm in plan['arms']
    out=ROOT/('smoke' if args.smoke else 'training')/f'{args.arm}_seed{args.seed}';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'started.json').exists(),'Inspect prior process before recovery'
    if not args.smoke:
        smoke=read(ROOT/'smoke'/f'{args.arm}_seed{args.seed}'/'complete.json')
        assert smoke['state']=='smoke_passed' and smoke['release_sha256']==digest(ROOT/'training_release.json')
    assert read(ROOT/'replay_inputs/status.json')['state']=='complete'
    lease,gpu=configure_gpu();torch.manual_seed(args.seed);loader=Loader(design)
    checkpoint=ROOT.parent/'flow_v2_20261105/training'/f'endpoint_v2_seed{args.seed}'/'best.pt'
    assert digest(checkpoint)==plan['checkpoint_sha256'][str(args.seed)]
    model=EndpointFlow().cuda();model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
    initial=state_hash(model);ema=copy.deepcopy(model).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=plan['learning_rate'],weight_decay=plan['weight_decay'])
    gen=torch.Generator(device='cuda').manual_seed(args.seed+80000)
    write(out/'started.json',dict(pid=os.getpid(),initial_sha256=initial,environment=gpu,started_unix=time.time(),release_sha256=digest(ROOT/'training_release.json')))
    pairs=[p for p in design['pairs'] if p['partition']=='train'];history=[];chain='initial';start=time.time();updates=0
    def status(stage,**kw):write(out/'status.json',dict(state='running',stage=stage,pid=os.getpid(),updates=updates,total_updates=4 if args.smoke else plan['updates'],updated_unix=time.time(),**kw))
    def checkpoint_save():
        save(out/'last.pt',dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
            generator_state=gen.get_state(),cpu_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state_all(),
            updates=updates,draw_chain=chain,release_sha256=digest(ROOT/'training_release.json')))
        write(out/'history.json',history)
    for update in range(4 if args.smoke else plan['updates']):
        status('training');model.train();optimizer.zero_grad(set_to_none=True);rng=np.random.default_rng(args.seed+update*104729)
        is_pair=update%2==1
        if is_pair:
            pair=pairs[int(rng.integers(len(pairs)))]
            if args.smoke:pair=next(p for p in pairs if p['kind']==('known_increment' if update==1 else 'same_chi_nuisance'))
            a,b=pair['a'],pair['b']
        else:
            indices=rng.choice(len(design['replay']),2,replace=False);a,b=[design['replay'][int(i)] for i in indices]
        u=torch.rand((1,),device='cuda',generator=gen);t=((u-plan['boundary_fraction'])/(1-plan['boundary_fraction'])).clamp_min(0)
        if args.smoke:t=torch.full_like(t,[0.,0.,.37,.7][update])
        xa,ya,ma,ga,sa,ba,_=loader.load(a,is_pair);xb,yb,mb,gb,sb,bb,_=loader.load(b,is_pair)
        noise=make_noise(ya.shape,ma['body'],gen,plan['noise_sigma'],plan['noise_kind'])
        if is_pair:
            assert torch.equal(ma['body'],mb['body']) and torch.equal(ga,gb)
            delta=yb-ya
            if pair['kind']=='same_chi_nuisance':assert not delta.any()
            bridge=coupled_bridges(xa[:,:1],xb[:,:1],ya,delta,t,noise,ma['body'])
            za,zb=bridge['state_a'],bridge['state_b']
            assert torch.equal(bridge['target_a'],ya*ma['body'])
            assert torch.allclose(bridge['target_b'],yb*mb['body'],atol=5e-7,rtol=0)
        else:
            noise_b=make_noise(yb.shape,mb['body'],gen,plan['noise_sigma'],plan['noise_kind'])
            tt=t.reshape(1,1,1,1,1);za=(1-tt)*(xa[:,:1]+noise)*ma['body']+tt*ya;zb=(1-tt)*(xb[:,:1]+noise_b)*mb['body']+tt*yb
        with torch.autocast('cuda',dtype=torch.bfloat16):pa=model(za,xa,t,ga);pb=model(zb,xb,t,gb)
        la,_=endpoint_loss(pa,ya,ma,sa,Dipole(ya.shape[-3:],sa,ba));lb,_=endpoint_loss(pb,yb,mb,sb,Dipole(yb.shape[-3:],sb,bb))
        absolute=(la+lb)/2;pair_loss=paired_response_loss(pa,pb,delta,ma['body']) if is_pair else absolute.new_zeros(())
        extra={}
        if args.smoke and is_pair:
            grads=torch.autograd.grad(pair_loss,(pa,pb),retain_graph=True)
            extra['pair_endpoint_gradient_l1']=[float(g.abs().sum()) for g in grads];assert all(v>0 for v in extra['pair_endpoint_gradient_l1'])
        loss=absolute+(plan['pair_weight'] if args.arm=='paired' else 0.)*pair_loss;assert torch.isfinite(loss);loss.backward()
        gradient=float(torch.nn.utils.clip_grad_norm_(model.parameters(),plan['gradient_clip'],error_if_nonfinite=True))
        lr=plan['learning_rate']*(update+1)/plan['warmup_updates'] if update<plan['warmup_updates'] else plan['minimum_learning_rate']+.5*(plan['learning_rate']-plan['minimum_learning_rate'])*(1+math.cos(math.pi*(update-plan['warmup_updates'])/(plan['updates']-plan['warmup_updates'])))
        for group in optimizer.param_groups:group['lr']=lr
        optimizer.step();decay=min(plan['ema_max'],1-1/(update+2))
        with torch.no_grad():
            for target,current in zip(ema.parameters(),model.parameters()):target.lerp_(current,1-decay)
            for target,current in zip(ema.buffers(),model.buffers()):target.copy_(current)
        draw=dict(a=a if is_pair else a['case'],b=b if is_pair else b['case'],time=float(t))
        chain=hashlib.sha256(chain.encode()+json_bytes(draw)+gen.get_state().cpu().numpy().tobytes()).hexdigest()
        history.append(dict(update=update+1,kind=pair['kind'] if is_pair else 'original_replay',absolute_loss=float(absolute.detach()),
            pair_loss=float(pair_loss.detach()),gradient_norm=gradient,learning_rate=lr,time=float(t),**extra))
        updates=update+1
        if updates%104==0 or args.smoke:checkpoint_save()
        del xa,ya,ma,ga,xb,yb,mb,gb,pa,pb,za,zb,noise,la,lb,absolute,pair_loss,loss
        if is_pair:del bridge,delta
        else:del noise_b
        gc.collect();torch.cuda.empty_cache()
    checkpoint_save();save(out/'final_ema.pt',dict(model=ema.state_dict(),updates=updates,arm=args.arm,seed=args.seed,release_sha256=digest(ROOT/'training_release.json')))
    if args.smoke:
        restored=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        assert all(torch.equal(v.detach().cpu(),restored['model'][k]) for k,v in model.state_dict().items())
        assert torch.equal(gen.get_state().cpu(),restored['generator_state']) and restored['updates']==4
        assert state_hash(model)!=initial and len(restored['optimizer']['state'])>0
        assert all(torch.isfinite(v).all() for v in model.parameters())
        checks=[next(p for p in design['pairs'] if p['kind']=='known_increment' and p['partition']=='train'),
                next(p for p in design['pairs'] if p['kind']=='known_increment' and p['amplitude_ppm']==0),
                next(p for p in design['pairs'] if p['kind']=='same_chi_nuisance' and p['partition']=='train')]
        identities={identity for p in checks for identity in [p['a'],p['b']]}
        mini=dict(design,cases={k:v for k,v in design['cases'].items() if k in identities},pairs=checks,validation=design['replay'][:1])
        evaluate(ema,loader,mini,plan,out,status)
    else:evaluate(ema,loader,design,plan,out,status)
    result=dict(state='smoke_passed' if args.smoke else 'complete_pending_matched_review',pid=os.getpid(),arm=args.arm,seed=args.seed,
        initial_sha256=initial,final_sha256=state_hash(model),draw_chain=chain,updates=updates,
        release_sha256=digest(ROOT/'training_release.json'),checkpoint_sha256=digest(out/'final_ema.pt'),
        full_volume=True,heldout_patients_used_in_optimizer=False,peak_allocated_bytes=torch.cuda.max_memory_allocated(),seconds=time.time()-start,finished_unix=time.time())
    write(out/'complete.json',result);write(out/'status.json',result)


def json_bytes(value):
    import json
    return json.dumps(value,sort_keys=True).encode()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['absolute','paired'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    try:main(args)
    except Exception as error:
        write(ROOT/('smoke' if args.smoke else 'training')/f'{args.arm}_seed{args.seed}'/'status.json',dict(state='failed',pid=os.getpid(),error=repr(error),traceback=traceback.format_exc(),updated_unix=time.time()));raise
