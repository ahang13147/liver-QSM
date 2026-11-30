from common_nf import *
from models_r2 import edge_mse
from ri_data import refzero
import torch

def loss_parts(p,q):
 mask=q['mask'];truth=q['truth'];delta=q['delta'];core=q['core']*mask;outside=mask*(1-core);parts=[]
 for start in [0,2]:
  pair=p[start:start+2];m=mask.expand(2,-1,-1,-1,-1);absolute=((pair-truth).square()*m).sum()/m.sum();err=(pair[1:]-pair[:1]-delta).square()
  balanced=(err*core).sum()/core.sum().clamp_min(1)+.1*(err*outside).sum()/outside.sum().clamp_min(1)
  parts.append((absolute+.1*balanced+edge_mse(pair,truth,m))/.01)
 response=(p[3:4]-p[2:3])-(p[1:2]-p[0:1]);error=refzero(response,q['reference'],mask);resp=p.new_tensor(0.)
 for weight,region in zip([.5,.25,.25],q['regions']):resp+=weight*(error.square()*region).sum()/region.sum().clamp_min(1)/.01
 return dict(base=(parts[0]+parts[1])*.5,response=resp)

def output_values(model,q):
 with torch.no_grad():return torch.cat([model(q['images'][i:i+1],q['mask'],q['spacing'],q['b0']) for i in range(4)])
def replay(model,q,grads):
 for i in range(4):model(q['images'][i:i+1],q['mask'],q['spacing'],q['b0']).backward(grads[i:i+1])
def synthetic_backward(model,q,weight):
 values=output_values(model,q).detach().requires_grad_(True);parts=loss_parts(values,q);total=parts['base']+weight*parts['response'];grads=torch.autograd.grad(total,values)[0].detach()
 stats={k:float(v.detach()) for k,v in parts.items()};assert torch.isfinite(grads).all();replay(model,q,grads);return stats
