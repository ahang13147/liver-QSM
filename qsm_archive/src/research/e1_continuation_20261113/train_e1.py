from common_e1 import *
from model_e1 import load
from data_e1 import ReplayGeometry
from data_bg import GeometrySynthetic
from loss_ni import Synthetic,synthetic_loss,real_backward,training_views
import torch,numpy as np,copy,argparse,traceback,random

def main(arm,seed,until,probe_steps=0,smoke_directory=None):
 env=setup();verify();cfg=plan();count=probe_steps or until;assert until<= (cfg['long_steps'] if arm=='C' else cfg['short_steps'])
 out=ROOT/(smoke_directory or ('probes' if probe_steps else 'runs'))/f'{arm}_s{seed}';out.mkdir(parents=True,exist_ok=True);ident=identity(arm,seed);ident['environment']=env
 model=load(arm,seed).train();ema=copy.deepcopy(model).eval();opt=torch.optim.Adam(model.parameters(),lr=lr_at(0));resume=out/'resume.pt';step0=0;times=[];history=[];prior_seconds=0.
 if resume.exists() and not probe_steps:
  ck=torch.load(resume,map_location='cpu',weights_only=False);assert {k:v for k,v in ck['identity'].items() if k!='environment'}=={k:v for k,v in ident.items() if k!='environment'}
  model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['optimizer']);step0=ck['step'];times=ck['times'];history=ck['history'];prior_seconds=ck['seconds']
  for st in opt.state.values():
   for k,v in st.items():
    if torch.is_tensor(v) and k!='step':st[k]=v.cuda()
  assert all(torch.equal(v.detach().cpu(),ck['model'][k]) for k,v in model.state_dict().items())
  assert all(torch.equal(v.detach().cpu(),ck['ema'][k]) for k,v in ema.state_dict().items())
  restored=opt.state_dict();assert restored['param_groups']==ck['optimizer']['param_groups']
  for pid,st in restored['state'].items():
   for k,v in st.items():
    saved=ck['optimizer']['state'][pid][k];assert torch.equal(v.cpu(),saved.cpu()) if torch.is_tensor(v) else v==saved
  write(out/'resume_restoration_checks.json',dict(passed=True,step=step0,model_exact=True,ema_exact=True,optimizer_exact=True,next_sample_step=cfg['short_steps']+step0+1,next_learning_rate=lr_at(step0),native_cuda_backward_bitwise_deterministic=False,updated=time.time()))
 if step0>=count:
  ckpath=out/f'ema_step{count:07d}.pt'
  if not ckpath.exists() and step0==count:
   torch.save(dict(model=ema.state_dict(),step=count,**ident),ckpath);write(out/f'checkpoint_step{count:07d}.json',dict(state='trained_pending_evaluation',step=count,checkpoint_sha256=sha(ckpath),identity=ident,seconds=prior_seconds,selection='fixed_step_EMA'))
  assert ckpath.exists();return
 patients=[r for r in read(RI/'real_manifest.json')['records'] if r['split']=='train'];synth=Synthetic();geom=ReplayGeometry() if arm in ['R','NR'] else GeometrySynthetic();start=time.time()
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 try:
  for step in range(step0+1,count+1):
   tick=time.perf_counter();sample_step=cfg['short_steps']+step;opt.zero_grad(set_to_none=True)
   for g in opt.param_groups:g['lr']=lr_at(step-1)
   rng=np.random.default_rng(seed*100000+sample_step+1900000000);use_geometry=rng.random()<cfg['synthetic_geometry_probability'][arm]
   pair=geom.pair(rng) if use_geometry else synth.pair(np.random.default_rng(seed*100000+sample_step))
   loss=synthetic_loss(model,pair);assert torch.isfinite(loss);loss.backward();views,amp=training_views(seed,sample_step,patients);stats=real_backward(model,views,amp,'N2',{'fixed':cfg['delta_weight']});norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(norm);opt.step()
   with torch.no_grad():
    for p,q in zip(ema.parameters(),model.parameters()):p.lerp_(q,1-cfg['ema_decay'])
   torch.cuda.synchronize();times.append(time.perf_counter()-tick);clear_kernels()
   if step==step0+1 or step%20==0 or step==count:
    assert all(torch.isfinite(p).all() for p in model.parameters());elapsed=prior_seconds+time.time()-start
    status=dict(state='preflight_training' if probe_steps else 'training',arm=arm,seed=seed,step=step,segment_until=count,total_steps=cfg['long_steps'] if arm=='C' else cfg['short_steps'],seconds=elapsed,mean_step_seconds=float(np.mean(times[-100:])),remaining_segment_seconds=float(np.mean(times[-100:]))*(count-step),synthetic=float(loss.detach()),synthetic_source='geometry' if use_geometry else 'original',learning_rate=opt.param_groups[0]['lr'],gradient_norm=float(norm),peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3,updated=time.time(),**stats)
    write(out/'status.json',status);history.append(status);print(json.dumps(status),flush=True)
   if not probe_steps and (step%100==0 or step==count):
    tmp=resume.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),step=step,identity=ident,times=times,history=history,seconds=prior_seconds+time.time()-start),tmp);tmp.replace(resume)
  if probe_steps:
   write(out/'timing.json',dict(passed=True,steps=count,seconds=time.time()-start,mean_step_seconds=float(np.mean(times[2:])),peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3,identity=ident));return
  ckpath=out/f'ema_step{count:07d}.pt';tmp=ckpath.with_suffix('.tmp');torch.save(dict(model=ema.state_dict(),step=count,**ident),tmp);tmp.replace(ckpath)
  write(out/f'checkpoint_step{count:07d}.json',dict(state='trained_pending_evaluation',step=count,checkpoint_sha256=sha(ckpath),identity=ident,seconds=prior_seconds+time.time()-start,selection='fixed_step_EMA'))
  write(out/'status.json',dict(state='trained_pending_evaluation',step=count,total_steps=cfg['long_steps'] if arm=='C' else cfg['short_steps'],updated=time.time()))
 except Exception as e:write(out/'status.json',dict(state='failed',error=str(e),traceback=traceback.format_exc(),updated=time.time()));raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--arm',choices=['C','N','R','NR'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--until',type=int,default=2000);p.add_argument('--probe-steps',type=int,default=0);p.add_argument('--smoke-directory',choices=['smoke_direct','smoke_resumed']);a=p.parse_args();main(a.arm,a.seed,a.until,a.probe_steps,a.smoke_directory)
