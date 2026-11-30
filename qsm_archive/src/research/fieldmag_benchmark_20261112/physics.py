"""Centered zero-padded dipole operator. Generation and reconstruction explicit."""
import numpy as np
from scipy import fft
_TORCH_KERNELS={}

def kernel(shape,spacing,b0):
 b=np.asarray(b0,float);b=b/np.linalg.norm(b)
 k=np.meshgrid(*[np.fft.fftfreq(n,d=s) for n,s in zip(shape,spacing)],indexing='ij')
 k2=sum(x*x for x in k);dot=sum(x*y for x,y in zip(k,b))
 d=np.zeros(shape,'float64');nz=k2>0;d[nz]=1/3-dot[nz]**2/k2[nz]
 return d

def forward(chi,spacing,b0,pad=2):
 a=np.asarray(chi,dtype='float64');margins=[(n*(pad-1)//2,n*(pad-1)-n*(pad-1)//2) for n in a.shape]
 full=np.pad(a,margins);d=kernel(full.shape,spacing,b0)
 out=fft.ifftn(fft.fftn(full,workers=2)*d,workers=2).real
 return out[tuple(slice(l,l+n) for (l,_),n in zip(margins,a.shape))].astype('float32')

def tkd(field,spacing,b0,threshold=.2):
 a=np.asarray(field);pads=[(n//2,n-n//2) for n in a.shape];full=np.pad(a,pads);d=kernel(full.shape,spacing,b0)
 den=np.where(d>=0,1.,-1.)*np.maximum(abs(d),threshold);inv=1/den;inv[0,0,0]=0
 x=fft.ifftn(fft.fftn(full,workers=2)*inv,workers=2).real
 return x[tuple(slice(l,l+n) for (l,_),n in zip(pads,a.shape))].astype('float32')

def torch_forward(x,spacing,b0):
 import torch
 import torch.nn.functional as F
 shape=x.shape[-3:];pads=[(n//2,n-n//2) for n in shape]
 full=F.pad(x,[z for pair in pads[::-1] for z in pair]);fullshape=full.shape[-3:]
 key=(tuple(fullshape),tuple(float(s) for s in spacing),tuple(float(s) for s in b0),str(x.device))
 if key not in _TORCH_KERNELS:
  k=torch.meshgrid(*[torch.fft.fftfreq(n,d=float(s),device=x.device) for n,s in zip(fullshape,spacing)],indexing='ij')
  b=torch.as_tensor(b0,device=x.device,dtype=torch.float32);b=b/b.norm();k2=sum(v*v for v in k);dot=sum(k[i]*b[i] for i in range(3))
  _TORCH_KERNELS[key]=torch.where(k2>0,1/3-dot.square()/k2.clamp_min(1e-20),0.)
 d=_TORCH_KERNELS[key]
 out=torch.fft.ifftn(torch.fft.fftn(full,dim=(-3,-2,-1))*d,dim=(-3,-2,-1)).real
 return out[...,pads[0][0]:pads[0][0]+shape[0],pads[1][0]:pads[1][0]+shape[1],pads[2][0]:pads[2][0]+shape[2]]

def inject_local_field(field,magnitude,delta,spacing,b0):
 """Relative-label intervention; does not assert the unknown base chi."""
 return np.asarray(field)+forward(delta,spacing,b0),np.array(magnitude,copy=True)
