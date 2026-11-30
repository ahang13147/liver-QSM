from common_e1 import *
import numpy as np,torch
from scipy import ndimage as ndi
from data_bg import GeometrySynthetic,world_input,world_label
from ri_data import real_case,T

def independent_noise(shape,mag,mask,rng,kind=None,sigma=None):
 kind=int(rng.integers(3)) if kind is None else kind
 sigma=float(rng.uniform(.003,.03)) if sigma is None else sigma
 eps=rng.normal(size=shape).astype('float32');rho=0.
 if kind==1:rho=float(rng.choice([.4,.7,1.]));eps=ndi.gaussian_filter(eps,rho)
 if kind==2:eps*=np.clip(1/np.sqrt(mag+.15),.5,2.5)
 eps*=sigma/max(float(np.sqrt(np.mean(eps[mask]**2))),1e-8);eps*=mask
 return eps,dict(kind=kind,sigma=sigma,correlation_sigma_vox=rho)

class ReplayGeometry(GeometrySynthetic):
 def pair(self,rng):
  row=self.worlds[int(rng.integers(len(self.worlds)))];r=real_case(row['source_case']);wi=world_input(row['world']);wl=world_label(row['world']);mask=r['mask'];condition=int(rng.integers(4));amp=row['amplitude_absolute_ppm']*int(rng.choice([-1,1]));extra=np.zeros_like(wi['field'])
  if condition in [1,3]:extra+=independent_noise(mask.shape,r['magnitude'],mask,rng)[0]
  if condition in [2,3]:extra+=wi['background']*float(rng.choice([-1,1]))*float(rng.uniform(.005,.04))/row['background_rms_ppm']
  fields=[wi['field']+extra,wi['field']+amp*wi['delta_field']+extra]
  images=torch.as_tensor(np.stack([np.stack([f,r['magnitude']]) for f in fields]),device='cuda');m=torch.as_tensor(np.stack([mask,mask])[:,None],device='cuda',dtype=torch.float32);truth=torch.as_tensor(np.stack([wl['chi'],wl['chi']+amp*wl['unit']])[:,None],device='cuda')
  return images,m,truth,T(amp*wl['unit']),T(wl['core']),r['spacing'],r['b0']
