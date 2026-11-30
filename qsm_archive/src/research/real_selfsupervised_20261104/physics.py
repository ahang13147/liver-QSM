"""Clinical-grid continuous dipole with explicit spacing, B0 and padding.

This does not use the phantom generator's mirrored/discrete boundary operator.
Projection onto external dipole fields follows Liu et al., NMR Biomed 2011,
doi:10.1002/nbm.1670. An additive frequency constant is kept separately.
"""
import torch
import torch.nn.functional as F
import numpy as np

class Dipole:
 def __init__(self,shape,spacing,b0,device='cuda',pad_factor=2):
  self.shape=tuple(map(int,shape));self.ext=tuple(int(n*pad_factor) for n in shape)
  self.left=tuple((b-a)//2 for a,b in zip(self.shape,self.ext));self.sl=tuple(slice(l,l+n) for l,n in zip(self.left,self.shape))
  b=np.array(b0,dtype=float);assert abs(np.linalg.norm(b)-1)<1e-3;b=b/np.linalg.norm(b)
  k=[torch.fft.fftfreq(n,d=float(s),device=device) for n,s in zip(self.ext,spacing)]
  k[2]=torch.fft.rfftfreq(self.ext[2],d=float(spacing[2]),device=device)
  x,y,z=k[0][:,None,None],k[1][None,:,None],k[2][None,None,:]
  self.kernel=1/3-(x*b[0]+y*b[1]+z*b[2]).square()/(x*x+y*y+z*z).clamp_min(1e-30)
  self.kernel[0,0,0]=0
 def pad(self,x):
  pads=[]
  for n,e,l in reversed(list(zip(self.shape,self.ext,self.left))):pads.extend([l,e-n-l])
  return F.pad(x,pads)
 def crop(self,x):return x[(...,)+self.sl]
 def filter(self,x):return torch.fft.irfftn(torch.fft.rfftn(x.float(),dim=(-3,-2,-1))*self.kernel,s=self.ext,dim=(-3,-2,-1))
 def forward(self,x):return self.crop(self.filter(self.pad(x)))
 def adjoint(self,x):return self.forward(x)
 def prior(self,y,tau=.15):
  return self.crop(torch.fft.irfftn(torch.fft.rfftn(self.pad(y),dim=(-3,-2,-1))*self.kernel/(self.kernel.square()+tau*tau),s=self.ext,dim=(-3,-2,-1)))

def cg(A,b,max_iter=60,rtol=1e-4):
 x=torch.zeros_like(b);r=b.clone();p=r.clone();rs=torch.sum(r*r);initial=rs.clone();history=[]
 if float(initial)==0:return x,[0.]
 for _ in range(max_iter):
  ap=A(p);den=torch.sum(p*ap)
  if float(den)<=0:raise RuntimeError('CG operator is not positive definite')
  alpha=rs/den;x=x+alpha*p;r=r-alpha*ap;rsnew=torch.sum(r*r)
  history.append(float(torch.sqrt(rsnew/initial)))
  if history[-1]<rtol:break
  p=r+(rsnew/rs)*p;rs=rsnew
 return x,history

def pdf(field,body,weights,spacing,b0,device='cuda',iterations=60,ridge=1e-5):
 """Weighted exterior-source fit; weights are reliability, not inverse variance.

 Body defines allowed internal sources. Data weights may exclude bad fits but
 excluded internal voxels are not relabeled as external susceptibility.
 Report convergence and local-field loss near boundaries; PDF is approximate.
 """
 op=Dipole(field.shape,spacing,b0,device)
 y=torch.as_tensor(field,dtype=torch.float32,device=device);m=torch.as_tensor(body,dtype=torch.float32,device=device)
 w=torch.as_tensor(weights,dtype=torch.float32,device=device)*m
 assert torch.isfinite(y).all() and float(w.sum())>0
 wp=op.pad(w);yp=op.pad(y*m)
 def center(v):return v-(wp*v).sum()/wp.sum()
 ext=1-op.pad(m)
 def A(x):return ext*op.filter(wp*center(op.filter(ext*x)))+ridge*x
 rhs=ext*op.filter(wp*center(yp))
 with torch.no_grad():
  x,hist=cg(A,rhs,max_iter=iterations)
  bg=op.crop(op.filter(x*ext));offset=((y-bg)*w).sum()/w.sum();local=(y-offset-bg)*m
  metrics=dict(constant_offset=float(offset),cg_relative_normal_residual=hist[-1],cg_iterations=len(hist),ridge=ridge,pad_factor=2,weighted_total_rms=float(torch.sqrt((w*(y-offset).square()).sum()/w.sum())),weighted_local_rms=float(torch.sqrt((w*local.square()).sum()/w.sum())))
 return local.cpu().numpy(),(bg+offset).cpu().numpy(),metrics

def lbv(field,body,spacing,device='cuda',iterations=500,rtol=1e-5):
 """Dirichlet harmonic extension of boundary total field (LBV).

 Finite-difference Laplacian in physical coordinates. The outermost voxel
 layer is a Dirichlet boundary, including any truncated slab faces. Returns
 the full body but quantitative use must exclude an eroded boundary region.
 """
 from scipy.ndimage import binary_erosion
 inner=binary_erosion(body);boundary=body&~inner
 y=torch.as_tensor(field,dtype=torch.float32,device=device)
 m=torch.as_tensor(inner,dtype=torch.float32,device=device)
 bd=torch.as_tensor(boundary,dtype=torch.float32,device=device)*y
 def lap(v):
  return sum((2*v-torch.roll(v,1,d)-torch.roll(v,-1,d))/float(h)**2 for d,h in enumerate(spacing))
 def A(v):return m*lap(m*v)+(1-m)*v
 with torch.no_grad():
  x,hist=cg(A,-m*lap(bd),max_iter=iterations,rtol=rtol)
  bg=bd+m*x;local=(y-bg)*torch.as_tensor(body,device=device)
 return local.cpu().numpy(),bg.cpu().numpy(),dict(method='LBV finite difference Dirichlet',cg_iterations=len(hist),cg_relative_normal_residual=hist[-1],rtol=rtol,spacing_mm=list(map(float,spacing)))
