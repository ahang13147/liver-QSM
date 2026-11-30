from common_bg import *
from common_bg import identity as base_identity
from loss_ni import Synthetic,synthetic_loss,real_backward,training_views
from model_bg import load
from data_bg import GeometrySynthetic
import numpy as np,torch
import copy,random,argparse,traceback

def main(arm,seed,probe_steps=0):
 env=setup();verify();cfg=plan();coeffs={'fixed':cfg['delta_weight'],'balanced':0.};count=probe_steps or cfg['steps']
 out=ROOT/('probes' if probe_steps else 'runs')/f'{arm}_s{seed}';out.mkdir(parents=True,exist_ok=True)
 identity=base_identity()|dict(arm=arm,seed=seed,parent_checkpoint_sha256=sha(parent(seed)),calibration_sha256=sha(NI/'calibration.json'),training_code_sha256=sha(__file__),source_lock_sha256=sha(ROOT/'source_lock.json') if (ROOT/'source_lock.json').exists() else None,selection='fixed_final_EMA',environment=env)
 if (out/'training_complete.json').exists() and not probe_steps:
  d=read(out/'training_complete.json');assert d['checkpoint_sha256']==sha(out/'final.pt')
  assert {k:v for k,v in d['identity'].items() if k!='environment'}=={k:v for k,v in identity.items() if k!='environment'};return
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 model=load(arm,seed).train();ema=copy.deepcopy(model).eval()
 opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
 schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['steps'],eta_min=cfg['minimum_learning_rate'])
 patients=[r for r in read(RI/'real_manifest.json')['records'] if r['split']=='train'];synth=Synthetic();geometry=GeometrySynthetic()
 step0=0;times=[];history=[];prior_seconds=0.;resume=out/'resume.pt'
 if resume.exists() and not probe_steps:
  ck=torch.load(resume,map_location='cpu',weights_only=False)
  assert {k:v for k,v in identity.items() if k!='environment'}=={k:v for k,v in ck['identity'].items() if k!='environment'}
  model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['optimizer']);schedule.load_state_dict(ck['scheduler'])
  for state in opt.state.values():
   for k,v in state.items():
    if torch.is_tensor(v):state[k]=v.cuda()
  step0=ck['step'];times=ck['times'];history=ck['history'];prior_seconds=ck['seconds']
 started=time.time()
 try:
  for step in range(step0+1,count+1):
   tick=time.perf_counter();opt.zero_grad(set_to_none=True)
   rng=np.random.default_rng(seed*100000+step+1900000000)
   use_geometry=arm in ['E1','E3'] and rng.random()<cfg['new_data_probability']
   pair=geometry.pair(rng) if use_geometry else synth.pair(np.random.default_rng(seed*100000+step))
   syn=synthetic_loss(model,pair)
   assert torch.isfinite(syn);syn.backward();views,amplitude=training_views(seed,step,patients)
   stats=real_backward(model,views,amplitude,'N2',coeffs);stats['synthetic_source']='real_geometry' if use_geometry else 'original'
   norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(norm)
   opt.step();schedule.step()
   with torch.no_grad():
    for p,q in zip(ema.parameters(),model.parameters()):p.lerp_(q,1-cfg['ema_decay'])
   torch.cuda.synchronize();elapsed=time.perf_counter()-tick;times.append(elapsed);clear_kernels()
   if step==1 or step%10==0 or step==count:
    assert all(torch.isfinite(p).all() for p in model.parameters())
    seconds=prior_seconds+time.time()-started
    status=dict(state='preflight_training' if probe_steps else 'training',arm=arm,seed=seed,step=step,total_steps=count,seconds=seconds,median_step_seconds=float(np.median(times[-40:])),remaining_training_seconds=float(np.median(times[-40:]))*(count-step),synthetic=float(syn.detach()),amplitude_ppm=amplitude,gradient_norm_before_clip=float(norm),peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3,updated=time.time(),**stats)
    write(out/'status.json',status);history.append(status);print(json.dumps(status),flush=True)
   if not probe_steps and (step%100==0 or step==count):
    tmp=resume.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),scheduler=schedule.state_dict(),step=step,identity=identity,history=history,times=times,seconds=prior_seconds+time.time()-started),tmp);tmp.replace(resume)
  if probe_steps:
   write(out/'timing.json',dict(identity=identity,steps=count,seconds=time.time()-started,median_step_seconds=float(np.median(times[2:])),times=times,history=history,peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3,checkpoint_saved=False,passed=True));return
  torch.save(dict(model=ema.state_dict(),step=count,**identity),out/'final.pt')
  torch.save(dict(model=model.state_dict(),step=count,**(identity|{'selection':'raw_endpoint_not_selected'})),out/'raw_endpoint.pt')
  write(out/'training_complete.json',dict(state='trained_pending_evaluation',checkpoint_sha256=sha(out/'final.pt'),step=count,identity=identity,seconds=prior_seconds+time.time()-started,history=history,step_times=times))
  write(out/'status.json',dict(state='trained_pending_evaluation',step=count,total_steps=count,updated=time.time()))
 except Exception as e:
  write(out/'status.json',dict(state='failed',error=str(e),traceback=traceback.format_exc(),updated=time.time()));raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--arm',required=True,choices=['E1','E2','E3']);p.add_argument('--seed',required=True,type=int);p.add_argument('--probe-steps',type=int,default=0);a=p.parse_args();main(a.arm,a.seed,a.probe_steps)
