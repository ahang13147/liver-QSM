import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from qrl_common import plan,parent_path,flow_root,upstream_n
from qrl_physics import dipole

class NControl(nn.Module):
 def __init__(self,parent,ops,method='parent'):
  super().__init__();self.parent=parent.eval();self.ops=ops;self.method=method
  for p in parent.parameters():p.requires_grad_(False)
  self.actor=nn.Sequential(nn.Linear(8,32),nn.Tanh(),nn.Linear(32,2));nn.init.zeros_(self.actor[-1].weight);nn.init.zeros_(self.actor[-1].bias)
  self.register_buffer('fixed',torch.ones(2));self.bound=plan()['n']['log_multiplier_bound'];self.std=plan()['n']['action_std']
 def train(self,mode=True):super().train(mode);self.parent.eval();return self
 def trainable(self):return self.actor.parameters()
 def observation(self,state,gradient,field,mag,mask,sigma,step):
  def avg(x):return (x*mask).sum((-3,-2,-1))/mask.sum((-3,-2,-1)).clamp_min(1)
  def rms(x):return avg(x.square()).clamp_min(1e-16).sqrt()
  return torch.cat([avg(state)/.1,rms(state)/.1,rms(gradient)/.01,rms(field)/.1,avg(mag),rms(mag),sigma.reshape(-1,1).expand(field.shape[0],1)/.01,torch.full_like(avg(field),step/2)],1)
 def forward(self,sample,stochastic=False,rng=None,trace=False,reference_penalty=False):
  field=sample['fields'];mag=sample['mag'];mask=sample['mask'].expand_as(field);sp=sample['spacing'];b=sample['b0'];p=self.parent
  sigma=self.ops.calibrated_sigma(field,mask);z=torch.zeros_like(field);count=mask.sum((-3,-2,-1),keepdim=True).clamp_min(1)
  mean=(field*mask).sum((-3,-2,-1),keepdim=True)/count;variance=((field-mean).square()*mask).sum((-3,-2,-1),keepdim=True)/count
  lam=(p.log_eta.exp().clamp(.25,4)*(.005+sigma.square()/((variance-sigma.square()).clamp_min(0)/.1+.001))).clamp(.005,.15)
  state=self.ops.tikhonov(field,sp,b,lam)*mask;cond=(sigma/.01).expand_as(field);anchor=p.net(torch.cat([z,z,z,mag,cond],1));trajectory=[];reference_kls=[]
  for t in range(3):
   grad=self.ops.torch_forward((self.ops.torch_forward(state,sp,b)-field)*mask,sp,b)*mask
   correction=p.net(torch.cat([state,grad,field,mag,cond],1))-anchor
   obs=self.observation(state,grad,field,mag,mask,sigma,t);mu=self.actor(obs)
   if reference_penalty:reference_kls.append(.5*mu.double().square().sum()/self.std**2)
   if self.method=='parent':factors=torch.ones_like(mu);action=mu*0
   elif self.method=='grid':factors=self.fixed[None].expand_as(mu);action=mu*0
   else:
    action=mu+(torch.randn(mu.shape,device=mu.device,generator=rng)*self.std if stochastic else 0)
    factors=torch.exp(self.bound*torch.tanh(action))
   state=(state-F.softplus(p.log_alpha).clamp(max=3)*factors[:,0,None,None,None,None]*grad+factors[:,1,None,None,None,None]*correction)*mask
   if trace:trajectory.append(dict(obs=obs.detach(),action=action.detach(),old_mean=mu.detach()))
  if reference_penalty:return state,torch.stack(reference_kls).mean()
  return (state,trajectory) if trace else state

class FlowAdapter(nn.Module):
 """Frozen original v4 velocity plus zero-init residual; optional mag input."""
 def __init__(self,parent,use_mag=False,width=None):
  super().__init__();self.parent=parent.eval();self.use_mag=use_mag
  for p in parent.parameters():p.requires_grad_(False)
  width=width or plan()['flow']['adapter_width']
  self.adapter=nn.Sequential(nn.Conv3d(5,width,3,padding=1),nn.SiLU(),nn.Conv3d(width,width,3,padding=1),nn.SiLU(),nn.Conv3d(width,1,1))
  nn.init.zeros_(self.adapter[-1].weight);nn.init.zeros_(self.adapter[-1].bias)
  self.bound=plan()['flow']['adapter_bound']
 def train(self,mode=True):super().train(mode);self.parent.eval();return self
 def trainable(self):return self.adapter.parameters()
 def velocity(self,x,context,t,base_velocity=None):
  phi,tkd,mag,pos=context['phi'],context['tkd'],context['mag'],context['position']
  tt=torch.full((x.shape[0],),int(t),device=x.device,dtype=torch.long)
  if base_velocity is None:
   def call(a):return self.parent(x=a,timesteps=tt,position_labels=pos).float()
   mi=torch.cat([x,phi,tkd],1)
   base_velocity=activation_checkpoint(call,mi,use_reentrant=False) if torch.is_grad_enabled() and x.requires_grad else call(mi)
  mag=mag if self.use_mag else torch.zeros_like(mag)
  sigma=torch.full_like(x,(int(t)+1)/1000.)
  residual=self.bound*torch.tanh(self.adapter(torch.cat([x,phi,tkd,mag,sigma],1)))
  return base_velocity+residual,base_velocity

def flow_context(sample):
 f=sample['fields'];mask=sample['mask'].expand_as(f);count=mask.sum((-3,-2,-1),keepdim=True).clamp_min(1)
 mean=(f*mask).sum((-3,-2,-1),keepdim=True)/count
 std=(((f-mean).square()*mask).sum((-3,-2,-1),keepdim=True)/count).sqrt()
 scale=torch.where(std>=1e-6,std,torch.ones_like(std))*plan()['flow']['adaptive_ratio'];phi=f/scale
 # Original v4 prior uses voxel-unit frequencies. Keep this exact input convention.
 # Physical reward and N operators use the actual spacing.
 d=dipole(phi.shape[-3:],[1,1,1],sample['b0'],phi.device);inverse=d/(d.square()+plan()['flow']['tkd_threshold']**2)
 tkd=torch.fft.ifftn(torch.fft.fftn(phi.float(),dim=(-3,-2,-1),norm='ortho')*inverse,dim=(-3,-2,-1),norm='ortho').real
 return dict(phi=phi,tkd=tkd,mag=sample['mag'],position=sample['position'],scale=scale)

def load(code,seed,device='cuda'):
 from qrl_common import arm
 cfg=arm(code)
 if cfg['route']=='n':
  ops=upstream_n();parent=ops.CalibratedUnrolled().to(device);state=torch.load(parent_path(code,seed),map_location='cpu',weights_only=False)
  parent.load_state_dict(state['model'],strict=True);return NControl(parent,ops,cfg['method']).to(device)
 import sys
 sys.path.insert(0,str(flow_root()))
 from modules.config import load_model
 parent=load_model(str(flow_root()/'config/model_cond_v3.json'))
 ck=torch.load(parent_path(code,seed),map_location='cpu',weights_only=True);sd=ck['module'] if 'module' in ck else ck.get('state_dict',ck)
 parent.load_state_dict(sd,strict=True);return FlowAdapter(parent.to(device),cfg['mag']).to(device)

def trainable_state(model):
 return model.actor.state_dict() if isinstance(model,NControl) else model.adapter.state_dict()
def restore_trainable(model,state):
 (model.actor if isinstance(model,NControl) else model.adapter).load_state_dict(state,strict=True)
