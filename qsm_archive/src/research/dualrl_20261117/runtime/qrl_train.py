import argparse,copy,itertools,json,time,traceback
import numpy as np
import torch
from qrl_common import *
from qrl_models import load,trainable_state,restore_trainable,NControl,flow_context
from qrl_data import Dataset
from qrl_reward import reward_loss
from qrl_flow import sample as flow_sample,cfm_loss
from qrl_ppo import advantages,objectives,trust_step

def update(model,opt,sample,synthetic,seed):
 cfg=plan();route='n' if isinstance(model,NControl) else 'flow';method=model.method if route=='n' else model.method
 device=str(sample['fields'].device);G=cfg['optimization']['group_size'];trajectories=[];rewards=[];context=None if route=='n' else flow_context(sample)
 synctx=None if route=='n' else flow_context(synthetic)
 def cfm():return cfm_loss(model,synthetic,synctx,generator(device,seed+80000))*cfg['flow']['cfm_weight']
 stats={}
 if method=='cfm':
  opt.zero_grad(set_to_none=True);loss=cfm();loss.backward();stats['cfm']=float(loss.detach())
 elif method=='direct':
  opt.zero_grad(set_to_none=True)
  for g in range(G):
   rng=generator(device,seed+g)
   pred,ref_kl=model(sample,stochastic=True,rng=rng,reference_penalty=True) if route=='n' else flow_sample(model,context,rng,stochastic=True,reference_penalty=True)
   loss,terms=reward_loss(pred,sample);((loss+cfg['optimization']['reference_kl_weight']*ref_kl)/G).backward();rewards.append(-float(loss.detach()));stats.update(terms);stats['reference_kl']=float(ref_kl.detach())
   del pred,loss,ref_kl
  if route=='flow':loss=cfm();loss.backward();stats['cfm']=float(loss.detach())
 elif method=='ppo':
  with torch.no_grad():
   for g in range(G):
    rng=generator(device,seed+g)
    pred,traj=model(sample,stochastic=True,rng=rng,trace=True) if route=='n' else flow_sample(model,context,rng,stochastic=True,record=True)
    loss,terms=reward_loss(pred,sample);rewards.append(-float(loss));trajectories.append(traj);stats.update(terms)
  adv,sd=advantages(rewards);stats['reward_group_std']=sd;steps=[]
  for _ in range(cfg['optimization']['ppo_epochs']):
   def closure():
    value,_=objectives(model,trajectories,adv,context)
    if route=='flow':value=value+cfm()
    return value
   def measure():return objectives(model,trajectories,adv,context)[1]
   result=trust_step(model,opt,closure,measure);steps.append(result)
   if not result['accepted']:break
  stats.update(ppo=steps,accepted_updates=sum(x['accepted'] for x in steps))
 else:raise ValueError(method)
 if method!='ppo':
  norm=torch.nn.utils.clip_grad_norm_(list(model.trainable()),cfg['optimization']['grad_clip']);assert torch.isfinite(norm);opt.step();stats['gradient_norm']=float(norm)
 if rewards:stats.update(reward_mean=float(np.mean(rewards)),reward_min=min(rewards),reward_max=max(rewards))
 return stats

def select_grid(model,seed,out,device):
 data=Dataset('validation',device);rows=[];best=None
 for factors in itertools.product(plan()['n']['grid'],repeat=2):
  model.fixed.copy_(torch.tensor(factors,device=device));values=[]
  with torch.no_grad():
   for index in range(plan()['data']['validation_samples']):
    s=data.get(seed,index);values.append(float(reward_loss(model(s),s)[0]))
  row=dict(alpha=factors[0],correction=factors[1],validation_loss=float(np.mean(values)));rows.append(row)
  if best is None or row['validation_loss']<best['validation_loss']:best=row
 model.fixed.copy_(torch.tensor([best['alpha'],best['correction']],device=device));write(out/'grid_selection.json',dict(selected=best,candidates=rows,split='old RI validation patients + independent procedural validation; v1/v2 not read'))

def main(code,seed,device='cuda',probe_steps=0):
 initialize(seed,device);verify();cfg=arm(code);model=load(code,seed,device);model.method=cfg['method'];model.train()
 out=ROOT/('probes' if probe_steps else 'runs')/run_name(code,seed);out.mkdir(parents=True,exist_ok=True);ident=identity(code,seed)
 before=state_digest(model.parent);method=cfg['method'];budget=plan()[cfg['route']]['updates'];count=probe_steps or budget
 opt=torch.optim.Adam(list(model.trainable()),lr=plan()[cfg['route']]['lr']);start_step=0;prior_seconds=0.;times=[]
 if (out/'final.pt').exists() and not probe_steps:
  ck=torch.load(out/'final.pt',map_location='cpu',weights_only=False);assert ck['identity']==ident
  if not (out/'training_complete.json').exists():write(out/'training_complete.json',dict(state='trained_pending_evaluation',identity=ident,checkpoint_sha256=sha(out/'final.pt'),step=ck['step'],recovered_atomic_checkpoint=True,updated=stamp()))
  return
 resume=out/'resume.pt'
 if resume.exists() and not probe_steps:
  ck=torch.load(resume,map_location='cpu',weights_only=False);assert ck['identity']==ident
  restore_trainable(model,ck['trainable']);opt.load_state_dict(ck['optimizer']);start_step=ck['step'];prior_seconds=ck['seconds'];times=ck['times']
  for state in opt.state.values():
   for k,v in state.items():
    if torch.is_tensor(v) and k!='step':state[k]=v.to(device)
 start=time.perf_counter()
 initial_trainable={k:v.detach().clone() for k,v in trainable_state(model).items()}
 try:
  if method=='grid':select_grid(model,seed,out,device);count=0
  elif method=='parent':count=0
  else:
   data=Dataset('train',device)
   for step in range(start_step+1,count+1):
    tick=time.perf_counter();step_seed=seed*10000+step*100;initialize(step_seed,device)
    s=data.get(seed,step);syn=data.get(seed,100000+step,synthetic_only=True) if cfg['route']=='flow' else None
    stats=update(model,opt,s,syn,step_seed)
    assert all(p.grad is None for p in model.parent.parameters());assert all(torch.isfinite(p).all() for p in model.trainable())
    if device.startswith('cuda'):torch.cuda.synchronize()
    times.append(time.perf_counter()-tick)
    row=dict(step=step,seconds=prior_seconds+time.perf_counter()-start,step_seconds=times[-1],lr=opt.param_groups[0]['lr'],sample=s['meta'],**stats)
    with (out/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    if step==start_step+1 or step%10==0 or step==count:
     write(out/'status.json',row|dict(state='probing' if probe_steps else 'training',total=count,mean_step_seconds=float(np.mean(times[-50:])),updated=stamp()));print(code,seed,step,round(times[-1],2),flush=True)
    if not probe_steps and (step%plan()['optimization']['save_every']==0 or step==count):
     torch_save(resume,dict(trainable=trainable_state(model),optimizer=opt.state_dict(),step=step,identity=ident,times=times,seconds=prior_seconds+time.perf_counter()-start))
  assert state_digest(model.parent)==before,'Frozen parent changed'
  if method not in ['parent','grid'] and count>start_step:
   assert any(not torch.equal(v,initial_trainable[k]) for k,v in trainable_state(model).items()),'No trainable parameter changed; inspect rewards/KL rejection before continuing'
  assert sha(parent_path(code,seed))==ident['parent_checkpoint_sha256'];verify()
  if probe_steps:
   write(out/'timing.json',dict(passed=True,steps=count,mean_step_seconds=float(np.mean(times)) if times else None,peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3 if device.startswith('cuda') else None,parent_unchanged=True));return
  torch_save(out/'final.pt',dict(trainable=trainable_state(model),fixed=model.fixed if isinstance(model,NControl) else None,identity=ident,step=count,method=method))
  write(out/'training_complete.json',dict(state='trained_pending_evaluation',identity=ident,checkpoint_sha256=sha(out/'final.pt'),step=count,seconds=prior_seconds+time.perf_counter()-start,parent_unchanged=True));write(out/'status.json',dict(state='trained_pending_evaluation',updated=stamp()))
 except Exception as e:
  write(out/'status.json',dict(state='failed',error=str(e),traceback=traceback.format_exc(),updated=stamp()));raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--code',choices=list(plan()['arms']),required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--device',default='cuda');p.add_argument('--probe-steps',type=int,default=0);a=p.parse_args();main(a.code,a.seed,a.device,a.probe_steps)
