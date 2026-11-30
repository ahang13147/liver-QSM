from common_gc import *
from model_gc import load
from data_nf import Quartets,training_quartet
from loss_gc import step_gradients
from loss_ni import training_views
import torch,numpy as np,copy,argparse,traceback,random

def main(code,seed,until=2000,probe=False,smoke=False):
 env=setup();verify();assert code in ['T00','T01','T02','T03','T04']
 out=ROOT/('smoke_resume' if smoke else 'probes' if probe else 'runs')/run_name(code,seed);out.mkdir(parents=True,exist_ok=True)
 if probe:(out/'gradient_trace.jsonl').write_text('')
 ident=identity(code,seed)|{'environment':env};model=load(code,seed).train();ema=copy.deepcopy(model).eval()
 teacher=load('T00',seed).eval()
 if teacher is not None:
  for p in teacher.parameters():p.requires_grad_(False)
 opt=torch.optim.Adam(model.parameters(),lr=lr_at(0));resume=out/'resume.pt';step0=0;times=[];history=[];prior_seconds=0.
 if resume.exists() and not probe:
  ck=torch.load(resume,map_location='cpu',weights_only=False);assert {k:v for k,v in ck['identity'].items() if k!='environment'}=={k:v for k,v in ident.items() if k!='environment'}
  model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['optimizer']);step0=ck['step'];times=ck['times'];history=ck['history'];prior_seconds=ck['seconds']
  for st in opt.state.values():
   for k,v in st.items():
    if torch.is_tensor(v) and k!='step':st[k]=v.cuda()
  assert all(torch.equal(v.cpu(),ck['model'][k]) for k,v in model.state_dict().items())
  assert all(torch.equal(v.cpu(),ck['ema'][k]) for k,v in ema.state_dict().items())
  restored=opt.state_dict();assert restored['param_groups']==ck['optimizer']['param_groups']
  for pid,st in restored['state'].items():
   for k,v in st.items():assert torch.equal(v.cpu(),ck['optimizer']['state'][pid][k].cpu()) if torch.is_tensor(v) else v==ck['optimizer']['state'][pid][k]
  write(out/'resume_checks.json',dict(passed=True,step=step0,model_ema_optimizer_exact=True,next_sample_step=step0+1))
 if step0>=until and (out/'final.pt').exists():return
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 dataset=Quartets();patients=[r for r in read(RI/'real_manifest.json')['records'] if r['split']=='train'];start=time.time()
 try:
  for step in range(step0+1,until+1):
   tick=time.perf_counter()
   for g in opt.param_groups:g['lr']=lr_at(step-1)
   q=training_quartet(dataset,seed,step);views,amp=training_views(seed,4000+step,patients)
   stats=step_gradients(model,teacher,q,views,amp,code);sample=q['meta'];del q,views
   monitor=step==step0+1 or step%20==0 or step==until
   before=[p.detach().clone() for p in model.parameters()] if monitor else None
   norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(norm);opt.step()
   update_norm=float(sum((p.detach()-old).double().square().sum() for p,old in zip(model.parameters(),before)).sqrt()) if before is not None else None
   del before
   stats.update(global_clip_scale=min(1.,1./(float(norm)+1e-6)),actual_adam_update_norm=update_norm)
   with (out/'gradient_trace.jsonl').open('a') as trace:trace.write(json.dumps(dict(step=step,resume_origin_step=step0,source=sample['source'],noise_kind=sample['kind'],gradient_norm_before_global_clip=float(norm),**stats))+'\n')
   with torch.no_grad():
    for a,b in zip(ema.parameters(),model.parameters()):a.lerp_(b,.01)
   torch.cuda.synchronize();times.append(time.perf_counter()-tick);clear_kernels()
   if step==step0+1 or step%20==0 or step==until:
    assert all(torch.isfinite(p).all() for p in model.parameters())
    st=dict(state='preflight_training' if probe else 'training',code=code,seed=seed,step=step,total_steps=plan()['optimization']['additional_updates'],seconds=prior_seconds+time.time()-start,mean_step_seconds=float(np.mean(times[-100:])),remaining_seconds=float(np.mean(times[-100:]))*(until-step),peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3,gradient_norm=float(norm),learning_rate=opt.param_groups[0]['lr'],sample=sample,updated=time.time(),**stats)
    write(out/'status.json',st);history.append(st);print(json.dumps(st),flush=True)
   if not probe and (step%100==0 or step==until):
    tmp=resume.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),step=step,identity=ident,times=times,history=history,seconds=prior_seconds+time.time()-start),tmp);tmp.replace(resume)
  if probe:write(out/'timing.json',dict(passed=True,code=code,seed=seed,steps=until,mean_step_seconds=float(np.mean(times[2:])),peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3,seconds=time.time()-start,identity=ident));return
  target=out/'final.pt';tmp=target.with_suffix('.tmp');torch.save(dict(model=ema.state_dict(),step=until,**ident),tmp);tmp.replace(target)
  if teacher is not None:assert all(p.grad is None for p in teacher.parameters())
  write(out/'training_complete.json',dict(state='trained_pending_evaluation',step=until,checkpoint_sha256=sha(target),identity=ident,seconds=prior_seconds+time.time()-start));write(out/'status.json',dict(state='trained_pending_evaluation',step=until,updated=time.time()))
 except Exception as e:write(out/'status.json',dict(state='failed',error=str(e),traceback=traceback.format_exc(),updated=time.time()));raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--code',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--until',type=int,default=2000);p.add_argument('--probe',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();main(a.code,a.seed,a.until,a.probe,a.smoke)
