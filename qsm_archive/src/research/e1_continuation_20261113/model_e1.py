from common_e1 import *
from noise_e1 import calibrated_sigma
from models_nb import NoiseAwareUnrolled,tikhonov
from physics import torch_forward
from ri_common import postprocess as legacy_postprocess
from torch.nn import functional as F
import torch

class CalibratedUnrolled(NoiseAwareUnrolled):
 def forward(self,images,mask,spacing,b0):
  field=images[:,0:1];mag=images[:,1:2];z=torch.zeros_like(field);sigma=calibrated_sigma(field,mask)
  n=mask.sum((-3,-2,-1),keepdim=True).clamp_min(1);mean=(field*mask).sum((-3,-2,-1),keepdim=True)/n;variance=((field-mean).square()*mask).sum((-3,-2,-1),keepdim=True)/n
  lam=(self.log_eta.exp().clamp(.25,4)*(.005+sigma.square()/((variance-sigma.square()).clamp_min(0)/.1+.001))).clamp(.005,.15)
  state=tikhonov(field,spacing,b0,lam)*mask;condition=(sigma/.01).expand_as(field);anchor=self.net(torch.cat([z,z,z,mag,condition],1))
  for _ in range(3):
   gradient=torch_forward((torch_forward(state,spacing,b0)-field)*mask,spacing,b0)*mask
   correction=self.net(torch.cat([state,gradient,field,mag,condition],1))-anchor
   state=(state-F.softplus(self.log_alpha).clamp(max=3)*gradient+correction)*mask
  return state

def load(arm,seed,checkpoint=None):
 model=(CalibratedUnrolled() if arm in ['N','NR'] else NoiseAwareUnrolled()).cuda();ck=torch.load(checkpoint or parent(seed),map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);return model

def postprocess(arm,field,prior,mask,spacing,b0):
 if arm not in ['N','NR']:return legacy_postprocess(field,prior,mask,spacing,b0)
 from proximal_nb import reconstruct
 p=read(RI/'plan_ri.json')['postprocess'];sigma=float(calibrated_sigma(field,mask));mean=(field*mask).sum()/mask.sum();var=float(((field-mean).square()*mask).sum()/mask.sum())
 lam=p['lambda_base']+p['lambda_noise_coefficient']*min(1.,sigma*sigma/max(var,1e-12));result,bg,meta=reconstruct(field,prior,mask,spacing,b0,True,p|{'lambda':lam});return result,meta|{'lambda':lam,'sigma_calibrated_ppm':sigma}
