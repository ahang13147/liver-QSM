"""Orientation-equivariant continuous dipole on even sampled grids.

At an axis Nyquist frequency its sign is not distinguishable on the sampled
grid. Mixed derivative terms involving that axis must vanish, while squared
frequency terms remain. This enforces realness and axis-reflection covariance.
Version 1 remains frozen for provenance of intermediate water/fat packages.
"""
from physics import Dipole as _Dipole,cg
import torch,numpy as np

class Dipole(_Dipole):
 def __init__(self,shape,spacing,b0,device='cuda',pad_factor=2):
  super().__init__(shape,spacing,b0,device,pad_factor)
  b=np.asarray(b0,dtype=float);b/=np.linalg.norm(b)
  ks=[torch.fft.fftfreq(n,d=float(s),device=device) for n,s in zip(self.ext,spacing)]
  ks[2]=torch.fft.rfftfreq(self.ext[2],d=float(spacing[2]),device=device)
  mixed=[v.clone() for v in ks]
  for axis,n in enumerate(self.ext):
   if n%2==0:mixed[axis][n//2]=0
  x,y,z=ks[0][:,None,None],ks[1][None,:,None],ks[2][None,None,:]
  u,v,w=mixed[0][:,None,None],mixed[1][None,:,None],mixed[2][None,None,:]
  numerator=b[0]**2*x*x+b[1]**2*y*y+b[2]**2*z*z+2*b[0]*b[1]*u*v+2*b[0]*b[2]*u*w+2*b[1]*b[2]*v*w
  self.kernel=1/3-numerator/(x*x+y*y+z*z).clamp_min(1e-30);self.kernel[0,0,0]=0

def pdf(field,body,weights,spacing,b0,device='cuda',iterations=60,ridge=1e-4):
 op=Dipole(field.shape,spacing,b0,device);y=torch.as_tensor(field,dtype=torch.float32,device=device);m=torch.as_tensor(body,dtype=torch.float32,device=device);w=torch.as_tensor(weights,dtype=torch.float32,device=device)*m
 assert torch.isfinite(y).all() and float(w.sum())>0
 wp=op.pad(w);yp=op.pad(y*m)
 def center(v):return v-(wp*v).sum()/wp.sum()
 ext=1-op.pad(m)
 def A(x):return ext*op.filter(wp*center(op.filter(ext*x)))+ridge*x
 rhs=ext*op.filter(wp*center(yp))
 with torch.no_grad():
  x,hist=cg(A,rhs,max_iter=iterations);bg=op.crop(op.filter(x*ext));offset=((y-bg)*w).sum()/w.sum();local=(y-offset-bg)*m
  metrics=dict(kernel='v2 mixed Nyquist terms removed',constant_offset=float(offset),cg_relative_normal_residual=hist[-1],cg_iterations=len(hist),ridge=ridge,pad_factor=2,weighted_total_rms=float(torch.sqrt((w*(y-offset).square()).sum()/w.sum())),weighted_local_rms=float(torch.sqrt((w*local.square()).sum()/w.sum())))
 return local.cpu().numpy(),(bg+offset).cpu().numpy(),metrics
