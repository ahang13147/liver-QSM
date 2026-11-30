import copy, math
import torch
from qrl_common import plan
from qrl_models import NControl,trainable_state,restore_trainable
from qrl_flow import transition,pair_log_ratio,pair_kl

def advantages(rewards):
 r=torch.as_tensor(rewards,dtype=torch.float64);sd=r.std(unbiased=False)
 return (r-r.mean())/sd.clamp_min(1e-8),float(sd)

def objectives(model,trajectories,adv,context=None):
 cfg=plan()['optimization'];surrogates=[];old_kls=[];ref_kls=[];ratios=[]
 dev=next(model.trainable()).device
 for group,traj in enumerate(trajectories):
  for row in traj:
   if isinstance(model,NControl):
    obs=row['obs'].to(dev);action=row['action'].to(dev);old=row['old_mean'].to(dev);mu=model.actor(obs);var=model.std**2
    logratio=-.5*((action-mu).double().square()-(action-old).double().square()).sum()/var
    kl=.5*(mu-old).double().square().sum()/var;ref=.5*mu.double().square().sum()/var
   else:
    x=row['x'].to(dev);base=row['base_velocity'].to(dev);nxt=row['next'].to(dev);old=row['old_mean'].to(dev)
    v,_=model.velocity(x,context,row['t'],base_velocity=base);mu,var=transition(x,v,row['sigma'],row['h'],plan()['flow']['sde_eta'])
    reference,_=transition(x,base,row['sigma'],row['h'],plan()['flow']['sde_eta']);rho=plan()['flow']['paired_noise_correlation']
    logratio=pair_log_ratio(nxt,mu,old,var,rho);kl=pair_kl(mu,old,var,rho);ref=pair_kl(mu,reference,var,rho)
   ratio=torch.exp(logratio.clamp(-30,30));a=adv[group].to(dev)
   surrogates.append(-torch.minimum(ratio*a,ratio.clamp(1-cfg['clip'],1+cfg['clip'])*a));old_kls.append(kl);ref_kls.append(ref);ratios.append(ratio)
 loss=torch.stack(surrogates).mean()+cfg['reference_kl_weight']*torch.stack(ref_kls).mean()
 return loss,dict(kl=torch.stack(old_kls).mean(),max_kl=torch.stack(old_kls).max(),reference_kl=torch.stack(ref_kls).mean(),ratio_mean=torch.stack(ratios).mean(),clip_fraction=torch.stack([(r-1).abs()>cfg['clip'] for r in ratios]).double().mean())

def trust_step(model,opt,closure,measure):
 """Rollback model AND optimizer on nonfinite/excessive joint KL updates."""
 cfg=plan()['optimization'];before=copy.deepcopy(trainable_state(model));oldopt=copy.deepcopy(opt.state_dict());starting_lr=opt.param_groups[0]['lr']
 for attempt in range(cfg['rollback_attempts']):
  restore_trainable(model,before);opt.load_state_dict(oldopt)
  for g in opt.param_groups:g['lr']=starting_lr*(.5**attempt)
  opt.zero_grad(set_to_none=True);value=closure()
  if not torch.isfinite(value):raise FloatingPointError('Nonfinite policy loss')
  value.backward();norm=torch.nn.utils.clip_grad_norm_(list(model.trainable()),cfg['grad_clip']);assert torch.isfinite(norm)
  opt.step()
  with torch.no_grad():stats=measure()
  if torch.isfinite(stats['max_kl']) and float(stats['max_kl'])<=cfg['max_joint_kl']:
   return dict(accepted=True,attempt=attempt,loss=float(value.detach()),gradient_norm=float(norm),**{k:float(v) for k,v in stats.items()})
 restore_trainable(model,before);opt.load_state_dict(oldopt)
 for g in opt.param_groups:g['lr']=starting_lr*.5**cfg['rollback_attempts']
 return dict(accepted=False,attempt=cfg['rollback_attempts'],reason='joint_KL_limit',**{k:float(v) for k,v in stats.items()})
