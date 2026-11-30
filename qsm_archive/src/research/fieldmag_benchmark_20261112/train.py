"""Short controlled quality pilots. Automatically evaluate each final checkpoint."""
from common import ROOT,read,write,sha
from evaluate import validate_manifest,evaluate
from models import make_model
import argparse,random,time,traceback
import numpy as np
import torch

def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
 config=read(ROOT/'protocol.json')['training_pilot'];assert a.arm in config['arms']
 run=ROOT/'runs'/f'{a.arm}_s{a.seed}';run.mkdir(parents=True,exist_ok=True)
 if (run/'metrics.json').exists() and read(run/'metrics.json')['state']=='complete':print('ALREADY_COMPLETE',run);return
 start=time.time()
 try:
  random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed);torch.set_num_threads(4)
  torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
  torch.cuda.set_per_process_memory_fraction(.65,0)
  manifest=validate_manifest();records=[r for r in manifest['cases'] if r['split']=='train' and (not a.arm.startswith('A_') or r['category']=='geometric')]
  by_world={}
  for r in records:by_world.setdefault(r['world'],{})[r['amplitude_ppm']]=r
  worlds=sorted(by_world);rng=np.random.default_rng(a.seed);cache={}
  def load(r):
   if r['case'] not in cache:
    with np.load(ROOT/r['input']) as d:
     x=np.stack([d['local_field_ppm'],d['magnitude']]);mask=d['mask'][None].astype('float32');sp=d['spacing_mm'];b=d['b0']
    with np.load(ROOT/r['label']) as d:y=d['chi_ppm'][None];delta=d['delta_chi_ppm'][None]
    cache[r['case']]=(x,mask,y,delta,sp,b)
   return cache[r['case']]
  model=make_model(a.arm).cuda();optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'])
  log=[];write(run/'status.json',dict(state='training',step=0,total_steps=config['steps'],pid=__import__('os').getpid()))
  for step in range(1,config['steps']+1):
   pair=by_world[worlds[int(rng.integers(len(worlds)))]];amp=float(rng.choice([-.3,.3]));base=load(pair[0]);plus=load(pair[amp])
   x=torch.from_numpy(np.stack([base[0],plus[0]])).cuda();mask=torch.from_numpy(np.stack([base[1],plus[1]])).cuda()
   y=torch.from_numpy(np.stack([base[2],plus[2]])).cuda();delta=torch.from_numpy(plus[3][None]).cuda()
   optimizer.zero_grad(set_to_none=True);pred=model(x,mask,base[4],base[5])
   absolute=((pred-y).square()*mask).sum()/mask.sum()
   relative=((pred[1:2]-pred[:1]-delta).square()*mask[:1]).sum()/mask[:1].sum()
   use_delta=a.arm.startswith(('C_','D_'));loss=absolute+(config['delta_loss_weight']*relative if use_delta else 0)
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
   if step%25==0 or step==1:
    record=dict(step=step,loss=float(loss.detach()),absolute_mse=float(absolute.detach()),delta_mse=float(relative.detach()),elapsed_seconds=time.time()-start)
    log.append(record);write(run/'status.json',dict(state='training',total_steps=config['steps'],**record));print(a.arm,a.seed,record,flush=True)
  elapsed=time.time()-start
  torch.save(dict(model=model.state_dict(),arm=a.arm,seed=a.seed,step=config['steps'],manifest_sha256=sha(ROOT/'benchmark_manifest.json'),protocol_sha256=sha(ROOT/'protocol.json'),model_code_sha256=sha(ROOT/'models.py')),run/'final.pt')
  write(run/'training.json',dict(log=log,seconds=elapsed,parameters=sum(p.numel() for p in model.parameters()),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
   loss='masked MSE on both absolute labels; C/D additionally MSE on prediction difference vs delta',worlds=len(worlds),synthetic_cases=len(records),batch='one source world with two interventions',
   train_code_sha256=sha(ROOT/'train.py'),model_code_sha256=sha(ROOT/'models.py'),gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__)))
  write(run/'status.json',dict(state='evaluating',step=config['steps'],training_seconds=elapsed))
  del model,optimizer;torch.cuda.empty_cache()
  metrics=evaluate(run,checkpoint=run/'final.pt')
  write(run/'status.json',dict(state='complete',step=config['steps'],training_seconds=elapsed,total_seconds=time.time()-start,scored_cases=metrics['scored_cases']))
 except Exception as exc:
  write(run/'status.json',dict(state='failed',error=str(exc),traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
