import numpy as np
import torch
import sys,time
from qrl_common import *
from qrl_models import load,restore_trainable,NControl

class QuietProgress:
 def __init__(self,*a,**kw):pass
 def update(self,*a,**kw):pass
 def close(self,*a,**kw):pass
 def set_postfix(self,*a,**kw):pass

class Predictor:
 def __init__(self,code,seed,device='cuda'):
  verify();self.code=code;self.seed=seed;self.device=device;self.model=load(code,seed,device).eval()
  self.checkpoint=ROOT/'runs'/run_name(code,seed)/'final.pt';ck=torch.load(self.checkpoint,map_location='cpu',weights_only=False)
  assert ck['identity']==identity(code,seed);restore_trainable(self.model,ck['trainable'])
  if isinstance(self.model,NControl):self.model.fixed.copy_(ck['fixed'].to(device))
  for p in self.model.parameters():p.requires_grad_(False)
  self.ops=upstream_n()
  if arm(code)['route']=='flow':
   sys.path.insert(0,str(flow_root()));import inference_cond
   inference_cond.tqdm=QuietProgress;self.inf=inference_cond
 def tensor(self,a):return torch.as_tensor(np.array(a,copy=True),device=self.device,dtype=torch.float32)[None,None]
 @torch.inference_mode()
 def __call__(self,field,mag,mask,spacing,b0):
  start=time.perf_counter();f=self.tensor(field);m=self.tensor(mask)
  if isinstance(self.model,NControl):
   if mag is None:raise ValueError('N still requires magnitude')
   raw=self.model(dict(fields=f,mag=self.tensor(mag),mask=m,spacing=spacing,b0=b0))
  else:
   if not self.model.use_mag:mag=np.zeros_like(field,dtype='float32')
   elif mag is None:raise ValueError('This flow arm was trained with magnitude')
   cfg=plan()['flow'];std=float(np.std(field[np.asarray(mask,dtype=bool)],dtype=np.float64));scale=(std if np.isfinite(std) and std>=1e-6 else 1.)*cfg['adaptive_ratio']
   window=(cfg['window'],)*3;stride=(cfg['stride'],)*3;magpad,_=self.inf._pad_to(mag,window,stride);magpad=self.tensor(magpad);model=self.model
   class Window:
    def __call__(self,x,timesteps,position_labels):
     mags=[]
     for pos in position_labels:
      starts=[int(round(float(pos[i+3])*(magpad.shape[-3+i]-window[i]))) for i in range(3)]
      sl=tuple(slice(st,st+size) for st,size in zip(starts,window));mags.append(magpad[(0,0)+sl])
     context=dict(phi=x[:,1:2],tkd=x[:,2:3],mag=torch.stack(mags)[:,None],position=position_labels)
     return model.velocity(x[:,:1],context,int(timesteps[0]))[0]
   # Same global random seed and original window/time schedule for every arm/case pair.
   torch.manual_seed(cfg['evaluation_noise_seed'])
   if self.device.startswith('cuda'):torch.cuda.manual_seed_all(cfg['evaluation_noise_seed'])
   a=self.inf.cond_flow_sample(Window(),None,(field/scale).astype('float32'),cfg['inference_steps'],window,stride,torch.device(self.device),batch_windows=cfg['batch_windows'],use_bf16=False,time_travel=0,use_tkd_input=True,tkd_thresh=cfg['tkd_threshold'],dc_project=0,b0_dir=tuple(b0),norm_scale=1.)
   raw=self.tensor(a*scale)*m
  if self.device.startswith('cuda'):torch.cuda.synchronize()
  middle=time.perf_counter();post,meta=self.ops.postprocess('N',f,raw,m,spacing,b0)
  if self.device.startswith('cuda'):torch.cuda.synchronize()
  out=dict(raw=raw[0,0].cpu().numpy(),post=post[0,0].cpu().numpy());assert all(np.isfinite(v).all() and v.shape==field.shape for v in out.values())
  return out,dict(raw_seconds=middle-start,post_seconds=time.perf_counter()-middle,postprocess='unchanged EC1-N common physical postprocess',lambda_value=meta.get('lambda'))
