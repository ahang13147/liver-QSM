"""Use the same eliminated-background measurement operator in loss and DC.

For v=W(y-D chi), minimizing ||v-B beta||^2+lambda||beta||^2
gives v^T P v. With ridge-penalized sources P is not an idempotent
projector: ||P v||^2 is a different objective and must not replace it.
"""
from common import ROOT
from physics_v2 import Dipole
from joint_exterior import Background
import numpy as np
import torch


class ProjectedPhysics:
    def __init__(self,body,weight,fat_reference,spacing,b0,penalty=.01,gap_mm=12.,device='cuda'):
        self.mask=torch.as_tensor(body,device=device,dtype=torch.float32)
        self.weight=torch.as_tensor(weight,device=device,dtype=torch.float32)*self.mask
        self.fat=torch.as_tensor(fat_reference,device=device,dtype=torch.float32)*self.mask
        self.op=Dipole(body.shape,spacing,b0,device=device)
        with torch.no_grad():
            self.background=Background(body,self.weight,spacing,b0,penalty,gap_mm,device)
        self.normalizer=self.weight.square().sum().clamp_min(1)

    def loss(self,chi,field):
        residual=self.weight*(self.op.forward(chi*self.mask)-field)
        return (residual*self.background.project(residual)).sum()/self.normalizer

    def dc(self,prior,field,anchor=.01,reference_strength=.1,iterations=64,rtol=1e-5):
        assert anchor>0
        m,w=self.mask,self.weight
        def normal(v):
            x=v*m
            return m*(self.op.adjoint(w*self.background.project(w*self.op.forward(x)))+
                      anchor*x+reference_strength*self.fat*x)+(1-m)*v
        rhs=m*(self.op.adjoint(w*self.background.project(w*field))+anchor*prior)
        with torch.no_grad():
            x=prior.clone()*m;r=rhs-normal(x)
            initial=r.double().square().sum();p=r.clone();rr=initial;history=[]
            if float(initial)>1e-30:
                for _ in range(iterations):
                    ap=normal(p);den=(p.double()*ap.double()).sum()
                    assert float(den)>0,'Non-positive anchored normal operator'
                    alpha=(rr/den).float();x+=alpha*p;r-=alpha*ap
                    new=r.double().square().sum();history.append(float(torch.sqrt(new/initial)))
                    if history[-1]<rtol:
                        actual=rhs-normal(x);nr=actual.double().square().sum()
                        if float(torch.sqrt(nr/initial))<rtol:break
                        r=actual;p=r.clone();rr=nr;continue
                    p=r+(new/rr).float()*p;rr=new
            actual=float(torch.sqrt((rhs-normal(x)).double().square().sum()/initial)) if float(initial)>1e-30 else 0.
        return x*m,dict(iterations=len(history),relative_normal_residual=actual,converged=actual<rtol,
                        anchor=anchor,reference_strength=reference_strength,field_objective=float(self.loss(x,field)))

    def initializer(self,field,alpha=.01):
        """Fixed regularized adjoint approximation, not a converged solution."""
        local=self.background.project(self.weight*field)
        frequency=torch.fft.rfftn(self.op.pad(local),dim=(-3,-2,-1))
        inverse=self.op.kernel/(self.op.kernel.square()+alpha)
        return self.op.crop(torch.fft.irfftn(frequency*inverse,s=self.op.ext,dim=(-3,-2,-1)))*self.mask
