from common_bg import *
import torch
from torch.nn import functional as F
from models_nb import NoiseAwareUnrolled,tikhonov
from noise_background import sigma_hat
from ri_data import qbasis
from physics import torch_forward

def background(residual,q,mu=.1):
 return -((residual.reshape(len(residual),-1)@q.T)@q).reshape_as(residual)/(1+mu)

class BackgroundUnrolled(NoiseAwareUnrolled):
 def forward(self,images,mask,spacing,b0):
  field=images[:,0:1];mag=images[:,1:2];z=torch.zeros_like(field);sigma=sigma_hat(field,mask)
  n=mask.sum((-3,-2,-1),keepdim=True).clamp_min(1);mean=(field*mask).sum((-3,-2,-1),keepdim=True)/n
  variance=((field-mean).square()*mask).sum((-3,-2,-1),keepdim=True)/n
  lam=(self.log_eta.exp().clamp(.25,4)*(.005+sigma.square()/((variance-sigma.square()).clamp_min(0)/.1+.001))).clamp(.005,.15)
  state=tikhonov(field,spacing,b0,lam)*mask;condition=(sigma/.01).expand_as(field)
  if len(mask)>1:assert torch.equal(mask,mask[:1].expand_as(mask))
  q=qbasis(mask[:1],spacing)
  anchor=self.net(torch.cat([z,z,z,mag,condition],1))
  for _ in range(3):
   residual=(torch_forward(state,spacing,b0)-field)*mask
   bg=background(residual,q,plan()['background_mu'])
   gradient=torch_forward((residual+bg)*mask,spacing,b0)*mask
   correction=self.net(torch.cat([state,gradient,(field-bg)*mask,mag,condition],1))-anchor
   state=(state-F.softplus(self.log_alpha).clamp(max=3)*gradient+correction)*mask
  return state

def load(arm,seed,checkpoint=None):
 model=(BackgroundUnrolled() if arm in ['E2','E3'] else NoiseAwareUnrolled()).cuda()
 ck=torch.load(checkpoint or parent(seed),map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);return model
