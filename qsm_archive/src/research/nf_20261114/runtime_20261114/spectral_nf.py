from common_nf import *
from noise_e1 import multiscale
from functools import lru_cache
import torch,numpy as np
from scipy import fft

def features_numpy(s):
 s=np.asarray(s);a=np.maximum(s[...,0],1e-8);u=np.log(np.maximum(s[...,1]/a,1));v=np.log(np.maximum(s[...,2]/a,1))
 return np.stack([np.ones_like(u),u,v,u*u,u*v,v*v],-1)

def psd_numpy(shape,rho,length):
 freq=np.ogrid[tuple(slice(0,n) for n in shape)];rad=np.zeros(shape,dtype='float64')
 for axis,n in enumerate(shape):
  a=np.fft.fftfreq(n);view=[1,1,1];view[axis]=n;rad+=a.reshape(view)**2
 g=np.exp(-4*np.pi**2*length**2*rad);g/=g.mean()
 q=np.clip((1-rho)+rho*g,.05,20);q/=q.mean();return q.astype('float32')

def draw_noise(shape,mag,mask,rng,kind=None,sigma=None,rho=None,length=None):
 kind=str(rng.choice(['white','correlated','heteroscedastic'])) if kind is None else kind
 sigma=(0. if rng.random()<.1 else float(rng.uniform(.003,.03))) if sigma is None else float(sigma)
 rho=float(rng.uniform(.3,.95)) if rho is None and kind=='correlated' else float(rho or 0.)
 length=float(rng.uniform(.5,2.)) if length is None and kind=='correlated' else float(length or .5)
 noise=rng.normal(size=shape).astype('float32')
 if kind=='correlated':noise=fft.ifftn(fft.fftn(noise,workers=1)*np.sqrt(psd_numpy(shape,rho,length)),workers=1).real.astype('float32')
 if kind=='heteroscedastic':noise*=np.clip(1/np.sqrt(mag+.15),.5,2.5)
 noise*=sigma/max(float(np.sqrt(np.mean(noise[mask]**2))),1e-8);noise*=mask
 return noise,dict(kind=kind,sigma_ppm=sigma,rho=rho,length_vox=length)

@lru_cache(maxsize=1)
def calibration():return read(ROOT/'spectral_calibration.json')['final_fit']

@torch.no_grad()
def estimate_shape(field,mask):
 s=multiscale(field,mask);a=s[:,0].clamp_min(1e-8);u=torch.log((s[:,1]/a).clamp_min(1));v=torch.log((s[:,2]/a).clamp_min(1))
 x=torch.stack([torch.ones_like(u),u,v,u*u,u*v,v*v],1);c=calibration()
 x=(x-x.new_tensor(c['mean']))/x.new_tensor(c['scale'])
 rho=(x@x.new_tensor(c['rho_beta'])).clamp(0,.95);length=(x@x.new_tensor(c['log_length_beta'])).exp().clamp(.5,2.)
 return rho,length

def psd_torch(shape,rho,length,device):
 # No cached per-subject large tensors: preflight includes full-FOV memory checks.
 radial=torch.zeros(shape,device=device,dtype=torch.float32)
 for axis,n in enumerate(shape):
  view=[1,1,1];view[axis]=n;radial+=torch.fft.fftfreq(n,device=device).reshape(view).square()
 l=length.reshape(-1,1,1,1,1);r=rho.reshape(-1,1,1,1,1)
 g=torch.exp(-4*math.pi**2*l.square()*radial);g=g/g.mean((-3,-2,-1),keepdim=True)
 q=((1-r)+r*g).clamp(.05,20);return q/q.mean((-3,-2,-1),keepdim=True)

def spectral_tikhonov(field,spacing,b0,lam,rho,length):
 from models_nb import _TORCH_KERNELS
 from physics import torch_forward
 from torch.nn import functional as F
 torch_forward(field,spacing,b0);shape=field.shape[-3:];pads=[(n//2,n-n//2) for n in shape]
 full=F.pad(field,[v for pair in pads[::-1] for v in pair]);key=(tuple(full.shape[-3:]),tuple(float(s) for s in spacing),tuple(float(s) for s in b0),str(field.device));d=_TORCH_KERNELS[key]
 q=psd_torch(tuple(full.shape[-3:]),rho,length,field.device)
 out=torch.fft.ifftn(torch.fft.fftn(full,dim=(-3,-2,-1))*d/(d.square()+lam*q),dim=(-3,-2,-1)).real
 return out[...,pads[0][0]:pads[0][0]+shape[0],pads[1][0]:pads[1][0]+shape[1],pads[2][0]:pads[2][0]+shape[2]]
