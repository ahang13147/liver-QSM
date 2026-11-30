"""Original sigma convention; marginal-preserving SDE drift in descending sigma.

For x_sigma=(1-sigma)x_clean+sigma*epsilon, v=epsilon-x_clean,
score=-(x+(1-sigma)*v)/sigma. With h>0, g^2=2*eta^2*sigma:
mu=x-h*v-eta^2*h*(x+(1-sigma)*v), variance=2*eta^2*sigma*h.
Finite Euler steps approximate the continuous SDE; equality is not claimed for
an imperfect model. Paired noise has rho<1 and a full-rank joint likelihood.
"""
import math
import torch
from qrl_common import plan

def schedule(steps):return torch.linspace(999,0,steps+1).round().long().tolist()
def paired_normal(shape,rng,device,rho):
 assert shape[0]==2 and -1<rho<1
 z=torch.randn(shape,device=device,generator=rng);return torch.stack([z[0],rho*z[0]+math.sqrt(1-rho*rho)*z[1]])
def transition(x,v,sigma,h,eta):
 assert sigma>0 and h>0 and eta>0
 return x-h*v-eta*eta*h*(x+(1-sigma)*v),2*eta*eta*sigma*h
def quadratic_pair(x,rho):
 assert x.shape[0]==2
 a,b=x.double().unbind(0);return ((a*a+b*b-2*rho*a*b)/(1-rho*rho)).sum()
def pair_log_ratio(value,new_mean,old_mean,variance,rho):
 # Joint log likelihood ratio, SUM over voxels; never mean log-prob masquerading as a ratio.
 return -.5*(quadratic_pair(value.double()-new_mean.double(),rho)-quadratic_pair(value.double()-old_mean.double(),rho))/variance
def pair_kl(new_mean,old_mean,variance,rho):return .5*quadratic_pair(new_mean.double()-old_mean.double(),rho)/variance
def sample(model,context,rng,stochastic=False,steps=None,record=False,reference_penalty=False):
 cfg=plan()['flow'];steps=steps or cfg['training_steps'];ts=schedule(steps);shape=context['phi'].shape
 z=torch.randn((1,*shape[1:]),device=context['phi'].device,generator=rng);x=z.expand(shape).clone();trajectory=[];reference_kls=[]
 for t,next_t in zip(ts,ts[1:]):
  sigma=(t+1)/1000.;h=(t-next_t)/1000.;v,base=model.velocity(x,context,t)
  if stochastic:
   mean,var=transition(x,v,sigma,h,cfg['sde_eta']);epsilon=paired_normal(shape,rng,x.device,cfg['paired_noise_correlation']);nxt=mean+math.sqrt(var)*epsilon
   if reference_penalty:
    reference,_=transition(x,base,sigma,h,cfg['sde_eta']);reference_kls.append(pair_kl(mean,reference,var,cfg['paired_noise_correlation']))
   if record:
    # CPU trajectory storage keeps 3-D rollouts off the GPU between policy updates.
    trajectory.append(dict(x=x.detach().cpu(),next=nxt.detach().cpu(),old_mean=mean.detach().cpu(),base_velocity=base.detach().cpu(),t=t,sigma=sigma,h=h,variance=var))
  else:nxt=x-h*v
  x=nxt
 if reference_penalty:return x*context['scale'],torch.stack(reference_kls).mean()
 return x*context['scale'],trajectory

def cfm_loss(model,sample,context,rng):
 assert sample['truth'] is not None
 truth=sample['truth']/context['scale'];t=int(torch.randint(0,1000,(1,),device=truth.device,generator=rng));sigma=(t+1)/1000.
 eps=torch.randn(truth.shape,device=truth.device,generator=rng);x=(1-sigma)*truth+sigma*eps;v,_=model.velocity(x,context,t)
 # The original flow objective includes the entire patch, including air.
 return (v-(eps-truth)).square().mean()
