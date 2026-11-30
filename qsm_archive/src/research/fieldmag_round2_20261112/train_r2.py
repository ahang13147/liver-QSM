from r2_common import ROOT,BENCH,read,write,sha,verify,gpu
from models_r2 import make_model,edge_mse
from eval_new import run as evaluate
import torch,numpy as np,time,argparse,traceback,random,os

def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--seed',required=True,type=int);args=p.parse_args();plan=read(ROOT/'plan_r2.json');assert args.arm in plan['arms']
 out=ROOT/'runs'/f'{args.arm}_s{args.seed}';out.mkdir(parents=True,exist_ok=True)
 if (out/'status.json').exists() and read(out/'status.json')['state']=='complete':return
 start=time.time()
 try:
  environment=gpu();random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed);torch.backends.cudnn.deterministic=True
  bench=verify();original=args.arm.startswith('E_');ds=bench if original else read(ROOT/'augmentation_manifest.json')
  records=[r for r in bench['cases'] if r['split']=='train'] if original else ds['records'];by_world={}
  for r in records:by_world.setdefault(r['world'],{})[r['amplitude_ppm']]=r
  worlds=sorted(by_world);rng=np.random.default_rng(args.seed);cache={}
  def load(row):
   if row['case'] not in cache:
    if original:
     with np.load(BENCH/row['input']) as d:x=np.stack([d['local_field_ppm'],d['magnitude']]);mask=d['mask'];sp=d['spacing_mm'];b=d['b0']
     with np.load(BENCH/row['label']) as d:truth=d['chi_ppm'];delta=d['delta_chi_ppm'];core=d['lesion_core']
    else:
     with np.load(ROOT/row['file']) as d:x=d['images'];mask=d['mask'];truth=d['chi'];delta=d['delta'];core=d['core'];sp=d['spacing'];b=d['b0']
    cache[row['case']]=(x,mask[None].astype('float32'),truth[None],delta[None],core[None].astype('float32'),sp,b)
   return cache[row['case']]
  model=make_model(args.arm).cuda();opt=torch.optim.Adam(model.parameters(),lr=plan['learning_rate']);log=[]
  identity=dict(arm=args.arm,seed=args.seed,plan_sha256=sha(ROOT/'plan_r2.json'),training_code_sha256=sha(__file__),model_code_sha256=sha(ROOT/'models_r2.py'),dataset_manifest_sha256=sha(BENCH/'benchmark_manifest.json' if original else ROOT/'augmentation_manifest.json'))
  write(out/'identity.json',identity);write(out/'status.json',dict(state='training',step=0,total_steps=plan['steps'],pid=os.getpid()))
  for step in range(1,plan['steps']+1):
   world=by_world[worlds[int(rng.integers(len(worlds)))]];choices=sorted(a for a in world if a!=0);amp=choices[int(rng.integers(len(choices)))];base=load(world[0]);plus=load(world[amp])
   x=torch.from_numpy(np.stack([base[0],plus[0]])).cuda();mask=torch.from_numpy(np.stack([base[1],plus[1]])).cuda();y=torch.from_numpy(np.stack([base[2],plus[2]])).cuda()
   delta=torch.from_numpy(plus[3][None]).cuda();core=torch.from_numpy(plus[4][None]).cuda()*mask[:1]
   opt.zero_grad(set_to_none=True);pred=model(x,mask,base[5],base[6]);absolute=((pred-y).square()*mask).sum()/mask.sum();derr=(pred[1:]-pred[:1]-delta).square()
   relative=(derr*mask[:1]).sum()/mask[:1].sum();edge=edge_mse(pred,y,mask)
   if args.arm.startswith('H_'):
    control=mask[:1]*(1-core);balanced=(derr*core).sum()/core.sum().clamp_min(1)+.1*(derr*control).sum()/control.sum().clamp_min(1)
    loss=absolute+.1*balanced+edge
   else:loss=absolute+relative
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
   if step%100==0 or step==1:
    row=dict(step=step,loss=float(loss.detach()),absolute_mse=float(absolute.detach()),delta_mse=float(relative.detach()),edge_mse=float(edge.detach()),seconds=time.time()-start)
    log.append(row);write(out/'status.json',dict(state='training',total_steps=plan['steps'],**row));print(args.arm,args.seed,row,flush=True)
   if step%1000==0:
    tmp=out/'latest.tmp';torch.save(dict(model=model.state_dict(),step=step,**identity),tmp);tmp.replace(out/'latest.pt')
  training_seconds=time.time()-start;torch.save(dict(model=model.state_dict(),step=plan['steps'],**identity),out/'final.pt')
  write(out/'training.json',dict(**identity,environment=environment,log=log,training_seconds=training_seconds,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),source_worlds=len(worlds),cases=len(records),fixed_final_step=True,checkpoint_selected_on_regression=False))
  del model,opt;torch.cuda.empty_cache();write(out/'status.json',dict(state='evaluating',step=plan['steps']))
  evaluate(out);write(out/'status.json',dict(state='complete',step=plan['steps'],scored_cases=62,training_seconds=training_seconds,total_seconds=time.time()-start))
 except Exception as e:write(out/'status.json',dict(state='failed',error=str(e),traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
