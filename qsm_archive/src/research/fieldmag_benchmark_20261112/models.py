"""External image input is always [local field in ppm, normalized magnitude]."""
import torch
from torch import nn
from torch.nn import functional as F
from physics import torch_forward


def block(a,b):
 return nn.Sequential(nn.Conv3d(a,b,3,padding=1),nn.LeakyReLU(.1),nn.Conv3d(b,b,3,padding=1),nn.LeakyReLU(.1))

class SmallUNet(nn.Module):
 def __init__(self,channels=2,width=8):
  super().__init__();self.a=block(channels,width);self.b=block(width,width*2);self.c=block(width*2,width*3)
  self.d=block(width*5,width*2);self.e=block(width*3,width);self.out=nn.Conv3d(width,1,1)
  nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
 def forward(self,x):
  a=self.a(x);b=self.b(F.avg_pool3d(a,2));c=self.c(F.avg_pool3d(b,2))
  d=self.d(torch.cat([F.interpolate(c,size=b.shape[-3:],mode='trilinear',align_corners=False),b],1))
  e=self.e(torch.cat([F.interpolate(d,size=a.shape[-3:],mode='trilinear',align_corners=False),a],1))
  return self.out(e)

class FieldMagCNN(nn.Module):
 def __init__(self):super().__init__();self.net=SmallUNet(2)
 def forward(self,images,mask,spacing,b0):return self.net(images)*mask

class SharedUnrolled(nn.Module):
 def __init__(self,steps=3):
  super().__init__();self.net=SmallUNet(4);self.log_alpha=nn.Parameter(torch.tensor(.54));self.steps=steps
 def forward(self,images,mask,spacing,b0):
  field=images[:,0:1];mag=images[:,1:2];state=torch.zeros_like(field)
  for _ in range(self.steps):
   residual=(torch_forward(state,spacing,b0)-field)*mask
   gradient=torch_forward(residual,spacing,b0)*mask
   correction=self.net(torch.cat([state,gradient,field,mag],1))
   state=(state-F.softplus(self.log_alpha).clamp(max=3)*gradient+correction)*mask
  return state

def make_model(arm):return SharedUnrolled() if arm.startswith('D_') else FieldMagCNN()
