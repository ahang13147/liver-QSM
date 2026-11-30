"""Whole-volume residual adapter around a frozen, previously trained xQSM.

Zero initialization exactly retains the comparator. No sliding windows, image
generator, adversarial loss, or pseudo-label fitting on clinical susceptibility.
"""
import torch
from torch import nn
import torch.nn.functional as F

class Block(nn.Module):
 def __init__(self,c):
  super().__init__();self.norm=nn.GroupNorm(4,c);self.dw=nn.Conv3d(c,c,3,padding=1,groups=c);self.up=nn.Conv3d(c,2*c,1);self.down=nn.Conv3d(2*c,c,1)
 def forward(self,x):return x+self.down(F.silu(self.up(self.dw(F.silu(self.norm(x))))))

class Adapter(nn.Module):
 def __init__(self):
  super().__init__()
  self.high=nn.Sequential(nn.Conv3d(4,12,3,padding=1),Block(12))
  self.low=nn.Sequential(nn.Conv3d(4,24,3,padding=1),Block(24))
  self.down1=nn.Conv3d(24,48,3,stride=(2,2,1),padding=1);self.enc1=Block(48)
  self.down2=nn.Conv3d(48,96,3,stride=2,padding=1);self.mid=nn.Sequential(Block(96),Block(96))
  self.up1=nn.Sequential(nn.Conv3d(144,48,1),Block(48));self.up0=nn.Sequential(nn.Conv3d(72,24,1),Block(24))
  self.metadata=nn.Sequential(nn.Linear(6,48),nn.SiLU(),nn.Linear(48,48))
  self.head=nn.Conv3d(36,1,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
 def forward(self,field,prior,body,confidence,spacing,b0):
  # Values in ppm; scale is detached so neither loss nor targets set the input.
  scale=torch.sqrt((body*field.square()).sum()/body.sum().clamp_min(1)).clamp_min(.02).detach()
  x=torch.cat([field/scale,prior/scale,body,confidence],1)
  hi=self.high(x);a=self.low(F.avg_pool3d(x,(2,2,1)))
  metadata=torch.cat([spacing/2,b0],-1);gamma,beta=self.metadata(metadata).chunk(2,-1)
  a=a*(1+.1*gamma[:,:,None,None,None])+.1*beta[:,:,None,None,None]
  b=self.enc1(self.down1(a));c=self.mid(self.down2(b))
  b=self.up1(torch.cat([b,F.interpolate(c,size=b.shape[-3:],mode='trilinear',align_corners=False)],1))
  a=self.up0(torch.cat([a,F.interpolate(b,size=a.shape[-3:],mode='trilinear',align_corners=False)],1))
  a=F.interpolate(a,size=hi.shape[-3:],mode='trilinear',align_corners=False)
  correction=.5*torch.tanh(self.head(torch.cat([hi,a],1)).float())
  return (prior+correction)*body
