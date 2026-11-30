"""Single-volume adapter for the original CondFlow-v4 package, with frozen settings."""
import hashlib
import sys

import numpy as np
import torch


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected file digest for {path.name}")


def predict_flow(path):
 weight=path/'output/cfm_v4/best_model_30k.pt'
 verify(weight, '5250adf1c77af7877dd38022c9d2ec259fc212351e09fa7c29f6d5d5b4af3f49')
 verify(path/'inference_cond.py', '86b4af0bab4ac3588628dceeaa3b6843819128ee37c8c3853a7f5b6b32e5b53b')
 sys.path.insert(0,str(path))
 from modules.config import load_model
 from schedulers._utils import load_scheduler
 from dataset_cond import ADAPTIVE_RATIO
 import inference_cond as inf
 class Progress:
  def __init__(self,*a,**kw):pass
  def update(self,*a,**kw):pass
  def close(self,*a,**kw):pass
  def set_postfix(self,*a,**kw):pass
 inf.tqdm=Progress
 net=load_model(str(path/'config/model_cond_v3.json'))
 state=torch.load(weight,map_location='cpu',weights_only=True)
 net.load_state_dict(state.get('module',state.get('state_dict',state)),strict=True);net.cuda().eval()
 scheduler=load_scheduler(str(path/'config/flow_scheduler.json'))
 @torch.inference_mode()
 def pred(a,m,mask,sp,b0):
  mask=np.asarray(mask,bool)
  std=float(np.std(a[mask],dtype=np.float64));scale=(std if std>=1e-6 else 1.)*float(ADAPTIVE_RATIO)
  acc=np.zeros_like(a,dtype=np.float64)
  for seed in [0,1,2,3]:
   torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
   y=inf.cond_flow_sample(net,scheduler,(a/scale).astype('float32'),20,(64,)*3,(48,)*3,torch.device('cuda:0'),sigma_start=1.,batch_windows=2,use_bf16=False,time_travel=1,travel_back=2,use_tkd_input=True,tkd_thresh=.1,dc_project=0,dc_thresh=.1,dc_relax=1.,dc_sigma_max=1.,b0_dir=tuple(float(u) for u in b0),norm_scale=1.)
   acc+=(y*scale).astype('float32')
  return (acc*.25).astype('float32')*mask
 return pred
