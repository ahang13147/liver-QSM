from r2_common import BENCH
import sys,torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(BENCH))
from models import SmallUNet,SharedUnrolled
from physics import torch_forward,_TORCH_KERNELS

def tkd_torch(x,spacing,b0):
 # Populate the frozen physical kernel cache without any label information.
 torch_forward(x,spacing,b0);shape=x.shape[-3:];pads=[(n//2,n-n//2) for n in shape]
 full=F.pad(x,[v for pair in pads[::-1] for v in pair]);key=(tuple(full.shape[-3:]),tuple(float(s) for s in spacing),tuple(float(s) for s in b0),str(x.device))
 d=_TORCH_KERNELS[key];inverse=torch.where(d>=0,1.,-1.)/d.abs().clamp_min(.2);inverse=inverse.clone();inverse[0,0,0]=0
 out=torch.fft.ifftn(torch.fft.fftn(full,dim=(-3,-2,-1))*inverse,dim=(-3,-2,-1)).real
 return out[...,pads[0][0]:pads[0][0]+shape[0],pads[1][0]:pads[1][0]+shape[1],pads[2][0]:pads[2][0]+shape[2]]

class ZeroTKDUnrolled(nn.Module):
 def __init__(self):super().__init__();self.net=SmallUNet(4);self.log_alpha=nn.Parameter(torch.tensor(.54))
 def forward(self,images,mask,spacing,b0):
  field=images[:,0:1];mag=images[:,1:2];z=torch.zeros_like(field);state=tkd_torch(field,spacing,b0)*mask
  anchor=self.net(torch.cat([z,z,z,mag],1))
  for _ in range(3):
   gradient=torch_forward((torch_forward(state,spacing,b0)-field)*mask,spacing,b0)*mask
   correction=self.net(torch.cat([state,gradient,field,mag],1))-anchor
   state=(state-F.softplus(self.log_alpha).clamp(max=3)*gradient+correction)*mask
  return state
def make_model(arm):return ZeroTKDUnrolled() if arm.startswith(('G_','H_')) else SharedUnrolled()

def edge_mse(pred,truth,mask):
 result=pred.new_tensor(0.)
 for dim in [-3,-2,-1]:
  a=[slice(None)]*5;b=[slice(None)]*5;a[dim]=slice(1,None);b[dim]=slice(None,-1)
  a=tuple(a);b=tuple(b);m=mask[a]*mask[b];e=(pred[a]-pred[b])-(truth[a]-truth[b]);result+=(e.square()*m).sum()/m.sum().clamp_min(1)
 return result/3
