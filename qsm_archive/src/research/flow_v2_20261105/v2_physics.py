"""Native-grid padded dipole, matching the audited previous study's kernel.

The B0 mixed terms at a sampled Nyquist frequency vanish. Both forward and
adjoint use zero padding, filtering and the same crop. No patch physics.
"""
import torch
from torch.nn import functional as F


class Dipole:
    def __init__(self,shape,spacing,b0,device='cuda',pad_factor=2):
        self.shape = tuple(map(int,shape))
        self.ext = tuple(n*pad_factor for n in self.shape)
        self.left = tuple((e-n)//2 for n,e in zip(self.shape,self.ext))
        self.slices = tuple(slice(left,left+n) for left,n in zip(self.left,self.shape))
        b = torch.as_tensor(b0,dtype=torch.float32,device=device)
        assert abs(float(b.norm())-1)<1e-3
        b = b/b.norm()
        frequencies = [torch.fft.fftfreq(n,d=float(h),device=device) for n,h in zip(self.ext,spacing)]
        frequencies[2] = torch.fft.rfftfreq(self.ext[2],d=float(spacing[2]),device=device)
        mixed = [k.clone() for k in frequencies]
        for axis,n in enumerate(self.ext):
            if n%2 == 0:
                mixed[axis][n//2] = 0
        x,y,z = frequencies[0][:,None,None],frequencies[1][None,:,None],frequencies[2][None,None,:]
        u,v,w = mixed[0][:,None,None],mixed[1][None,:,None],mixed[2][None,None,:]
        numerator = b[0]**2*x*x+b[1]**2*y*y+b[2]**2*z*z+2*b[0]*b[1]*u*v+2*b[0]*b[2]*u*w+2*b[1]*b[2]*v*w
        self.kernel = 1/3-numerator/(x*x+y*y+z*z).clamp_min(1e-30)
        self.kernel[0,0,0] = 0

    def pad(self,value):
        padding = []
        for n,e,left in reversed(list(zip(self.shape,self.ext,self.left))):
            padding.extend([left,e-n-left])
        return F.pad(value,padding)

    def crop(self,value):
        return value[(...,)+self.slices]

    def forward(self,value):
        spectrum = torch.fft.rfftn(self.pad(value.float()),dim=(-3,-2,-1))
        return self.crop(torch.fft.irfftn(spectrum*self.kernel,s=self.ext,dim=(-3,-2,-1)))

    adjoint = forward
