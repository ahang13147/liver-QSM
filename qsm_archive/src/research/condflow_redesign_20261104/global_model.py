"""Whole-volume coarse/fine reconstruction and the phantom's discrete operator."""
import torch
from torch import nn
import torch.nn.functional as F

def dipole(shape,spacing,device,discrete=True):
    k=[torch.fft.fftfreq(n,d=float(d),device=device,dtype=torch.float64) for n,d in zip(shape,spacing)]
    a,b,c=torch.meshgrid(*k,indexing='ij')
    if discrete:
        # Algebraically equivalent to Julia's cos formula, avoiding cancellation.
        a,b,c=(torch.sin(torch.pi*x).square() for x in (a,b,c))
    else:a,b,c=a*a,b*b,c*c
    den=a+b+c
    d=1/3-c/den.clamp_min(1e-30);d[0,0,0]=0
    return d.to(torch.float32)

class PhantomOperator:
    """C F^-1 D F E; E zero-pads xy, mirrors whole volume at both z ends.

    Matches generator for its zero exterior susceptibility. Fails validation if
    the actual input's corner is not zero; no clinical boundary claim.
    """
    def __init__(self,shape,spacing,device='cuda'):
        self.shape=tuple(shape);self.ext=tuple(3*n for n in shape)
        # Avoid a large temporary xyz float64 mesh at full extended resolution.
        a=[torch.sin(torch.pi*torch.fft.fftfreq(n,d=float(s),dtype=torch.float64,device=device)).square() for n,s in zip(self.ext,spacing)]
        aa=a[0][:,None,None];bb=a[1][None,:,None];cc=a[2][None,None,:self.ext[2]//2+1]
        self.d=(1/3-cc/(aa+bb+cc).clamp_min(1e-30)).float();self.d[0,0,0]=0
        self.native=dipole(shape,spacing,device)

    def filt(self,x):
        return torch.fft.irfftn(torch.fft.rfftn(x.float(),dim=(-3,-2,-1))*self.d,s=self.ext,dim=(-3,-2,-1))

    def forward(self,x):
        a,b,c=self.shape
        xy=F.pad(x.float(),(0,0,b,b,a,a))
        ext=torch.cat([xy.flip(-1),xy,xy.flip(-1)],dim=-1)
        y=self.filt(ext)
        return y[...,a:2*a,b:2*b,c:2*c]

    def adjoint(self,y):
        a,b,c=self.shape
        z=self.filt(F.pad(y.float(),(c,c,b,b,a,a)))[...,a:2*a,b:2*b,:]
        return z[...,:c].flip(-1)+z[...,c:2*c]+z[...,2*c:].flip(-1)

    def prior(self,y,tau=.1):
        d=self.native
        return torch.fft.ifftn(torch.fft.fftn(y.float(),dim=(-3,-2,-1))*d/(d*d+tau*tau),dim=(-3,-2,-1)).real

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.n=nn.GroupNorm(4,c)
        self.depth=nn.Conv3d(c,c,3,padding=1,groups=c)
        self.p1=nn.Conv3d(c,2*c,1);self.p2=nn.Conv3d(2*c,c,1)
    def forward(self,x):return x+self.p2(F.silu(self.p1(self.depth(F.silu(self.n(x))))))

class GlobalQSM(nn.Module):
    """Full-volume 3D residual prediction, no windows or stride stitching.

    Coarse whole-volume context plus a native-resolution shallow branch.
    One network evaluation; optionally followed by two exact global DC steps.
    """
    def __init__(self):
        super().__init__()
        self.high=nn.Sequential(nn.Conv3d(3,12,3,padding=1),Block(12))
        self.enc0=nn.Sequential(nn.Conv3d(3,16,3,padding=1),Block(16))
        self.down1=nn.Conv3d(16,32,3,stride=(2,2,1),padding=1);self.enc1=Block(32)
        self.down2=nn.Conv3d(32,64,3,stride=(2,2,2),padding=1);self.mid=nn.Sequential(Block(64),Block(64))
        self.up1=nn.Sequential(nn.Conv3d(96,32,1),Block(32))
        self.up0=nn.Sequential(nn.Conv3d(48,16,1),Block(16))
        self.head=nn.Conv3d(28,1,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def forward(self,field,prior,mask,op=None,dc_steps=0):
        x=torch.cat([field,prior,mask],dim=1)
        hi=self.high(x)
        c=F.avg_pool3d(x,(2,2,1))
        a=self.enc0(c);b=self.enc1(self.down1(a));c=self.mid(self.down2(b))
        b=self.up1(torch.cat([F.interpolate(c,size=b.shape[-3:],mode='trilinear',align_corners=False),b],dim=1))
        a=self.up0(torch.cat([F.interpolate(b,size=a.shape[-3:],mode='trilinear',align_corners=False),a],dim=1))
        a=F.interpolate(a,size=hi.shape[-3:],mode='trilinear',align_corners=False)
        out=prior+self.head(torch.cat([hi,a],dim=1))
        out=out.float()
        for _ in range(dc_steps):out=out-0.5*op.adjoint(mask*(op.forward(out)-field))
        return out
