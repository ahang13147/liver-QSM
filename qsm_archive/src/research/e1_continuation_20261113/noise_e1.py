from common_e1 import ROOT,read,plan
import torch,numpy as np
from functools import lru_cache
from noise_background import sigma_hat

@torch.no_grad()
def multiscale(field,mask):
 values=[]
 for lag in plan()['calibration_lags']:
  detail=field[:,:,lag:]-field[:,:,:-lag];detail=detail[:,:,:,lag:]-detail[:,:,:,:-lag];detail=(detail[:,:,:,:,lag:]-detail[:,:,:,:,:-lag])/np.sqrt(8.)
  valid=mask[:,:,lag:]*mask[:,:,:-lag];valid=valid[:,:,:,lag:]*valid[:,:,:,:-lag];valid=valid[:,:,:,:,lag:]*valid[:,:,:,:,:-lag]
  estimates=[]
  for i in range(len(field)):
   a=detail[i][valid[i]>.999999];estimates.append((a-a.median()).abs().median()/.6744897501960817 if a.numel()>16 else field.new_tensor(0.))
  values.append(torch.stack(estimates))
 return torch.stack(values,1)

@lru_cache(maxsize=1)
def coefficients():return read(ROOT/'noise_calibration.json')['coefficients']

@torch.no_grad()
def calibrated_sigma(field,mask):
 s=multiscale(field,mask);a=s[:,0].clamp_min(1e-8);features=torch.stack([torch.ones_like(a),torch.log((s[:,1]/a).clamp(1,20)),torch.log((s[:,2]/a).clamp(1,20))],1)
 beta=s.new_tensor(coefficients());gain=torch.exp(features@beta).clamp(1,plan()['calibration_max_gain'])
 return (s[:,0]*gain).reshape(-1,1,1,1,1)
