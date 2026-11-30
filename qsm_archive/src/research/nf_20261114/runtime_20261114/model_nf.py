from common_nf import *
from models_nb import NoiseAwareUnrolled,tikhonov
from noise_e1 import calibrated_sigma
from noise_background import sigma_hat
from spectral_nf import estimate_shape,spectral_tikhonov
from physics import torch_forward
from model_e1 import postprocess as n_postprocess
from ri_common import postprocess as old_postprocess
import torch
from torch.nn import functional as F

class NFModel(NoiseAwareUnrolled):
 def __init__(self,code):super().__init__();self.code=code;self.collect_meta=False;self.last_meta={}
 def forward(self,images,mask,spacing,b0):
  field=images[:,0:1];mag=images[:,1:2];z=torch.zeros_like(field)
  calibrated=calibrated_sigma(field,mask);initial=sigma_hat(field,mask) if self.code=='D01' else calibrated
  channel=sigma_hat(field,mask) if self.code=='D02' else calibrated
  n=mask.sum((-3,-2,-1),keepdim=True).clamp_min(1);mean=(field*mask).sum((-3,-2,-1),keepdim=True)/n;variance=((field-mean).square()*mask).sum((-3,-2,-1),keepdim=True)/n
  lam=(self.log_eta.exp().clamp(.25,4)*(.005+initial.square()/((variance-initial.square()).clamp_min(0)/.1+.001))).clamp(.005,.15)
  rho=length=None
  if self.code in ['T02','T03']:
   rho,length=estimate_shape(field,mask);state=spectral_tikhonov(field,spacing,b0,lam,rho,length)*mask
  else:state=tikhonov(field,spacing,b0,lam)*mask
  condition=(channel/.01).expand_as(field);anchor=self.net(torch.cat([z,z,z,mag,condition],1))
  for _ in range(3):
   gradient=torch_forward((torch_forward(state,spacing,b0)-field)*mask,spacing,b0)*mask
   correction=self.net(torch.cat([state,gradient,field,mag,condition],1))-anchor
   state=(state-F.softplus(self.log_alpha).clamp(max=3)*gradient+correction)*mask
  if self.collect_meta:
   self.last_meta={k:v.detach().flatten().cpu().tolist() for k,v in [('sigma_calibrated_ppm',calibrated),('sigma_initial_ppm',initial),('sigma_condition_ppm',channel),('lambda_initial',lam)]}
   if rho is not None:self.last_meta.update(rho=rho.cpu().tolist(),length_vox=length.cpu().tolist())
  return state

def load(code,seed,checkpoint=None):
 model=NFModel(code).cuda();ck=torch.load(checkpoint or parent(seed),map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);return model
def postprocess(code,field,prior,mask,spacing,b0):
 return old_postprocess(field,prior,mask,spacing,b0) if code=='D03' else n_postprocess('N',field,prior,mask,spacing,b0)
