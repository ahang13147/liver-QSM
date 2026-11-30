from ri_common import *
from ri_data import *
from models_r2 import edge_mse
import copy,argparse,random,traceback

def synthetic_loss(model,pair):
 x,m,y,delta,core,sp,b=pair;p=model(x,m,sp,b)
 absolute=((p-y).square()*m).sum()/m.sum();err=(p[1:]-p[:1]-delta).square();core*=m[:1];outside=m[:1]*(1-core)
 balanced=(err*core).sum()/core.sum().clamp_min(1)+.1*(err*outside).sum()/outside.sum().clamp_min(1)
 return (absolute+.1*balanced+edge_mse(p,y,m))/.01

def real_loss(outputs,images,mask,delta,regions,ref,spacing,b0,arm,q=None):
 plan=read(ROOT/'plan_ri.json');q=qbasis(mask,spacing) if q is None else q;n=mask.sum();mu=plan['background_mu']
 residual=(torch_forward(outputs,spacing,b0)-images[:,0:1])*mask
 flat=residual.reshape(4,-1);proj=((flat@q.T)@q).reshape_as(residual)
 bg=-proj/(1+mu);dc=(((residual+bg).square()*mask).sum()+mu*bg.square().sum())/(n*4)/.01
 losses={'dc':dc}
 if arm in plan['delta_arms']:
  diffs=torch.cat([outputs[1:2]-outputs[0:1],outputs[3:4]-outputs[2:3]])
  errors=refzero(diffs-delta,ref,mask);v=outputs.new_tensor(0.)
  for weight,region in zip([.5,.25,.25],regions):v+=weight*(errors.square()*region).sum()/(region.sum()*2).clamp_min(1)
  losses['delta']=v/.01
 if arm in plan['background_arms']:
  diffs=torch.cat([outputs[2:3]-outputs[0:1],outputs[3:4]-outputs[1:2]])
  errors=refzero(diffs,ref,mask);losses['background']=(errors.square()*mask).sum()/(n*2)/.01
 total=sum(plan['loss_weights'][k]*v for k,v in losses.items())
 return total,{k:float(v.detach()) for k,v in losses.items()}

def replay_real_grad(model,views,arm):
 x,m,delta,regions,ref,sp,b=views
 # Exact chain rule: paired loss gradients computed jointly, then each model
 # output Jacobian replayed. No stop-gradient baseline and no loss reweighting.
 with torch.no_grad():values=torch.cat([model(x[i:i+1],m,sp,b) for i in range(4)])
 values=values.detach().requires_grad_(True);loss,stats=real_loss(values,x,m,delta,regions,ref,sp,b,arm)
 gradients=torch.autograd.grad(loss,values)[0].detach();del values
 for i in range(4):
  output=model(x[i:i+1],m,sp,b);output.backward(gradients[i:i+1])
 return float(loss.detach()),stats

def main(arm,seed,steps=None,probe=False):
 info=setup();verify();plan=read(ROOT/'plan_ri.json');count=steps or plan['steps'];out=ROOT/('probes' if probe else 'runs')/f'{arm}_s{seed}';out.mkdir(parents=True,exist_ok=True)
 if (out/'training_complete.json').exists() and not probe:
  assert sha(out/'final.pt')==read(out/'training_complete.json')['checkpoint_sha256'];return
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 model=load_model(seed);model.train();ema=copy.deepcopy(model).eval();opt=torch.optim.Adam(model.parameters(),lr=plan['learning_rate']);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,count,eta_min=plan['minimum_learning_rate'])
 synth=Synthetic();patients=[r for r in read(ROOT/'real_manifest.json')['records'] if r['split']=='train'];assert len(patients)==8
 identity=dict(arm=arm,seed=seed,parent_checkpoint_sha256=sha(parent(seed)),plan_sha256=sha(ROOT/'plan_ri.json'),source_lock_sha256=sha(ROOT/'source_lock.json') if (ROOT/'source_lock.json').exists() else None,real_manifest_sha256=sha(ROOT/'real_manifest.json'),intervention_manifest_sha256=sha(ROOT/'intervention_manifest.json'),synthetic_manifest_sha256=sha(R2/'augmentation_manifest.json'),environment=info,selection='fixed_final_EMA')
 start_step=0;resume=out/'resume.pt'
 if resume.exists() and not probe:
  ck=torch.load(resume,map_location='cpu',weights_only=False);assert {k:v for k,v in ck['identity'].items() if k!='environment'}=={k:v for k,v in identity.items() if k!='environment'}
  model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);start_step=ck['step']
  for state in opt.state.values():
   for k,v in state.items():
    if torch.is_tensor(v):state[k]=v.cuda()
 start=time.time();times=[];history=[]
 try:
  for step in range(start_step+1,count+1):
   tick=time.perf_counter();rng=np.random.default_rng(seed*100000+step);opt.zero_grad(set_to_none=True)
   loss=synthetic_loss(model,synth.pair(rng));assert torch.isfinite(loss);loss.backward();stats={'synthetic':float(loss.detach())}
   if arm=='R1':
    extra=0.
    for _ in range(2):
     v=synthetic_loss(model,synth.pair(rng))*.5;v.backward();extra+=float(v.detach())
    stats['extra_synthetic']=extra
   else:
    rr=np.random.default_rng(seed*100000+step+900000000);row=patients[int(rr.integers(len(patients)))];index=int(rr.integers(plan['train_shape_pool_per_patient']))
    amp=float(rr.choice(plan['train_amplitudes_ppm'],p=[.3,.25,.2,.15,.1]))*float(rr.choice([-1,1]))
    if rr.random()<plan['train_zero_probability']:amp=0.
    _,real_stats=replay_real_grad(model,real_views(row,index,amp,rr),arm);stats.update(real_stats)
   norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(norm)
   opt.step();scheduler.step()
   with torch.no_grad():
    for p,q in zip(ema.parameters(),model.parameters()):p.lerp_(q,1-plan['ema_decay'])
   torch.cuda.synchronize();elapsed=time.perf_counter()-tick;times.append(elapsed);clear_kernels()
   if step==1 or step%10==0:
    median=float(np.median(times[-40:]));row=dict(state='training',arm=arm,seed=seed,step=step,total_steps=count,seconds=time.time()-start,median_step_seconds=median,remaining_training_seconds=median*(count-step),peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3,updated=time.time(),**stats)
    write(out/'status.json',row);history.append(row);print(json.dumps(row),flush=True)
   if not probe and (step%100==0 or step==count):
    tmp=resume.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),step=step,identity=identity),tmp);tmp.replace(resume)
  if probe:
   write(out/'timing.json',dict(**identity,steps=count,seconds=time.time()-start,step_times=times,median_step_seconds=float(np.median(times[2:])),peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3));return
  torch.save(dict(model=ema.state_dict(),step=count,**identity),out/'final.pt');torch.save(dict(model=model.state_dict(),step=count,**(identity|{'selection':'raw_endpoint_not_selected'})),out/'raw_endpoint.pt')
  write(out/'training_complete.json',dict(state='trained_pending_evaluation',checkpoint_sha256=sha(out/'final.pt'),seconds=time.time()-start,step_times=times,history=history,**identity))
  write(out/'status.json',dict(state='trained_pending_evaluation',step=count,total_steps=count,updated=time.time()))
 except Exception as e:
  write(out/'status.json',dict(state='failed',error=str(e),traceback=traceback.format_exc(),updated=time.time()));raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--arm',required=True,choices=['R1','R2','R3','R4','R5']);p.add_argument('--seed',required=True,type=int);p.add_argument('--steps',type=int);p.add_argument('--probe',action='store_true');a=p.parse_args();main(a.arm,a.seed,a.steps,a.probe)
