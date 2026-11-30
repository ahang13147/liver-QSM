from common_ni import *
import numpy as np,torch
from ri_data import Synthetic,real_views,real_case,intervention,T,refzero,qbasis
from physics import torch_forward
from train_ri import synthetic_loss

def loss_parts(outputs,views,amplitude,base_only=False):
 x,m,delta,regions,ref,sp,b=views
 selected=[0,2] if base_only else [0,1,2,3]
 q=qbasis(m,sp);mu=plan()['background_mu'];count=len(selected)
 residual=(torch_forward(outputs[selected],sp,b)-x[selected,0:1])*m
 flat=residual.reshape(count,-1);proj=((flat@q.T)@q).reshape_as(residual)
 bg=-proj/(1+mu)
 dc=(((residual+bg).square()*m).sum()+mu*bg.square().sum())/(m.sum()*count)/.01
 diffs=torch.cat([outputs[1:2]-outputs[0:1],outputs[3:4]-outputs[2:3]])
 errors=refzero(diffs-delta,ref,m);delta_mse=outputs.new_tensor(0.)
 for weight,region in zip(plan()['delta_region_weights'],regions):
  delta_mse+=weight*(errors.square()*region).sum()/(2*region.sum()).clamp_min(1)
 return {'dc':dc,'delta_fixed':delta_mse/.01,'delta_balanced':delta_mse/max(abs(amplitude),plan()['amplitude_floor_ppm'])**2}

def objective(parts,arm,coeffs):
 dc=plan()['dc_weight']*parts['dc']
 if arm=='N2':return dc+coeffs['fixed']*parts['delta_fixed']
 if arm in ['N3','N4']:return dc+coeffs['balanced']*parts['delta_balanced']
 assert arm=='N5';return dc

def transform_views(views,arm):
 if arm!='N5':return views
 x,*rest=views;x=x.clone();x[1]=x[0];x[3]=x[2]
 return (x,*rest)

def output_values(model,views):
 x,m,_,_,_,sp,b=views
 with torch.no_grad():return torch.cat([model(x[i:i+1],m,sp,b) for i in range(4)])

def replay(model,views,output_grads):
 x,m,_,_,_,sp,b=views
 for i in range(4):model(x[i:i+1],m,sp,b).backward(output_grads[i:i+1])

def real_backward(model,views,amplitude,arm,coeffs):
 views=transform_views(views,arm)
 values=output_values(model,views).detach().requires_grad_(True)
 parts=loss_parts(values,views,amplitude,base_only=(arm=='N4'))
 total=objective(parts,arm,coeffs)
 grads=torch.autograd.grad(total,values)[0].detach()
 stats={k:float(v.detach()) for k,v in parts.items()};stats['weighted_real']=float(total.detach())
 del total,parts,values
 replay(model,views,grads)
 return stats

def training_views(seed,step,patients):
 rr=np.random.default_rng(seed*100000+step+900000000)
 row=patients[int(rr.integers(len(patients)))];index=int(rr.integers(24))
 amp=float(rr.choice([.03,.06,.12,.3,.6],p=[.3,.25,.2,.15,.1]))*float(rr.choice([-1,1]))
 if rr.random()<.1:amp=0.
 return real_views(row,index,amp,rr),amp

def gradient_vector(model):
 return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in model.parameters()]).detach()
