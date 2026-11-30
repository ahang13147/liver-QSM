import numpy as np
import torch
from torch.nn import functional as F

def dipole(shape,spacing,b0,device):
 k=torch.meshgrid(*[torch.fft.fftfreq(n,d=float(s),device=device) for n,s in zip(shape,spacing)],indexing='ij')
 b=torch.as_tensor(np.array(b0,copy=True),device=device,dtype=torch.float32);b=b/b.norm()
 k2=sum(v.square() for v in k);dot=sum(v*bb for v,bb in zip(k,b))
 return torch.where(k2>0,1/3-dot.square()/k2.clamp_min(1e-20),0.)
def forward(x,spacing,b0,pad=2):
 shape=x.shape[-3:];pp=[(n*(pad-1)//2,n*(pad-1)-n*(pad-1)//2) for n in shape]
 z=F.pad(x.float(),[v for p in pp[::-1] for v in p]);d=dipole(z.shape[-3:],spacing,b0,x.device)
 z=torch.fft.ifftn(torch.fft.fftn(z,dim=(-3,-2,-1))*d,dim=(-3,-2,-1)).real
 return z[(...,)+tuple(slice(p[0],p[0]+n) for p,n in zip(pp,shape))]
def numpy_forward(x,spacing,b0,pad=3):
 from scipy import fft
 pp=[(n*(pad-1)//2,n*(pad-1)-n*(pad-1)//2) for n in x.shape];z=np.pad(x,pp)
 k=np.meshgrid(*[fft.fftfreq(n,d=float(s)) for n,s in zip(z.shape,spacing)],indexing='ij')
 b=np.asarray(b0,float);b=b/np.linalg.norm(b);k2=sum(a*a for a in k);dot=sum(a*v for a,v in zip(k,b))
 d=np.where(k2>0,1/3-dot*dot/np.maximum(k2,1e-20),0)
 out=fft.ifftn(fft.fftn(z)*d).real
 return out[tuple(slice(p[0],p[0]+n) for p,n in zip(pp,x.shape))].astype('float32')
def masked_mean(x,m): return (x*m).sum()/m.sum().clamp_min(1)
def refzero(x,ref,mask):
 dims=(-3,-2,-1);return (x-(x*ref).sum(dims,keepdim=True)/ref.sum(dims,keepdim=True).clamp_min(1))*mask
