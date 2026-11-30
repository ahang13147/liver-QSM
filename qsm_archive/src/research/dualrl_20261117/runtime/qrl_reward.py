"""Training-only losses. No benchmark label is read by this module."""
import torch
from qrl_common import plan
from qrl_physics import forward,masked_mean,refzero

def reward_loss(pred,sample):
 p=plan()['reward'];m=sample['mask'];ref=sample['reference'];sp=sample['spacing'];b0=sample['b0']
 pred=refzero(pred,ref,m);delta=refzero(sample['delta'],ref,m);diff=pred[1:2]-pred[:1]
 scale=sample['delta'].abs().max().detach().clamp_min(p['normalization_floor_ppm'])
 terms={}
 for name in ['core','shell','far']:
  roi=sample[name];terms['delta_'+name]=masked_mean((diff-delta).square(),roi)/(scale*scale)
 # Equal region weights prevent a tiny core being diluted by the body size.
 loss=p['delta']*(terms['delta_core']+.5*terms['delta_shell']+.5*terms['delta_far'])
 truth=sample.get('truth')
 if truth is not None:
  gt=refzero(truth,ref,m);den=masked_mean(gt.square(),m.expand_as(gt)).detach().clamp_min(.03**2)
  terms['absolute']=masked_mean((pred-gt).square(),m.expand_as(gt))/den
  # A differentiable edge loss; official HFEN is only used for evaluation.
  edge=pred.new_zeros(())
  for axis in [-3,-2,-1]:
   a=pred.diff(dim=axis);t=gt.diff(dim=axis);roi=m.narrow(axis,0,m.shape[axis]-1)*m.narrow(axis,1,m.shape[axis]-1)
   edge=edge+masked_mean((a-t).square(),roi.expand_as(a))/den
  terms['edge']=edge/3;loss=loss+p['absolute']*terms['absolute']+p['edge']*terms['edge']
 # Compare the response fields, not the unknown absolute susceptibility of a real crop.
 # Same cropped operator on both terms avoids claiming unknown external sources are zero.
 error=forward(diff-delta,sp,b0)
 terms['physics']=masked_mean(error.square(),sample['interior'])/(scale*scale)
 loss=loss+p['physics']*terms['physics']
 if not torch.isfinite(loss):raise FloatingPointError('Nonfinite reward')
 return loss,{k:float(v.detach()) for k,v in terms.items()}
