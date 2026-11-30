from common_ar import *
import torch
from loss_nf import loss_parts as old_parts,output_values
from ri_data import refzero
from loss_ni import real_backward

def parts(p,q,code,teacher_response=None):
 base=old_parts(p,q)['base']
 target=(p[1:2]-p[0:1]).detach() if code=='T01' else teacher_response
 if code=='T00':target=(p[1:2]-p[0:1]).detach()
 assert target is not None and not target.requires_grad
 response=p[3:4]-p[2:3];err=refzero(response-target,q['reference'],q['mask']);loss=p.new_zeros(())
 for weight,region in zip([.5,.25,.25],q['regions']):loss+=weight*(err.square()*region).sum()/region.sum().clamp_min(1)/.01
 return base,loss

def replay_active(model,q,g):
 for i in range(4):
  if torch.count_nonzero(g[i]).item():model(q['images'][i:i+1],q['mask'],q['spacing'],q['b0']).backward(g[i:i+1])

def grad_list(model):return [torch.zeros_like(p) if p.grad is None else p.grad.detach().clone() for p in model.parameters()]

def merge(base,aux,project):
 dot=sum((b.double()*g.double()).sum() for b,g in zip(base,aux));nb=sum(b.double().square().sum() for b in base);na=sum(g.double().square().sum() for g in aux)
 factor=(dot/nb.clamp_min(1e-30)).clamp(max=0) if project else dot.new_zeros(())
 protected=[g-factor.to(g.dtype)*b for b,g in zip(base,aux)]
 after=sum((b.double()*g.double()).sum() for b,g in zip(base,protected))
 return [b+g for b,g in zip(base,protected)],dict(gradient_cosine=float(dot/(nb*na).sqrt().clamp_min(1e-30)),gradient_base_norm=float(nb.sqrt()),gradient_aux_norm=float(na.sqrt()),gradient_conflict=bool(dot<0),projection_applied=bool(project and dot<0),projection_factor=float(factor),post_projection_dot=float(after))

def step_gradients(model,teacher,q,views,amp,code):
 with torch.no_grad():
  target=None
  if code in ['T02','T03']:
   assert teacher is not None and all(not p.requires_grad for p in teacher.parameters())
   target=teacher(q['images'][1:2],q['mask'],q['spacing'],q['b0'])-teacher(q['images'][0:1],q['mask'],q['spacing'],q['b0'])
 values=output_values(model,q).detach().requires_grad_(True)
 base,response=parts(values,q,code,target);gb=torch.autograd.grad(base,values,retain_graph=True)[0].detach()
 weight=0. if code=='T00' else response_weight();gr=torch.autograd.grad(response*weight,values)[0].detach()
 assert not gr[:2].any() and torch.isfinite(gb).all() and torch.isfinite(gr).all()
 model.zero_grad(set_to_none=True);replay_active(model,q,gb)
 stats=real_backward(model,views,amp,'N2',{'fixed':plan()['losses']['real_delta_coefficient']})
 bg=grad_list(model);model.zero_grad(set_to_none=True);replay_active(model,q,gr);ag=grad_list(model)
 combined,diagnostics=merge(bg,ag,code=='T03')
 for p,g in zip(model.parameters(),combined):p.grad=g
 core=q['core']*q['mask'];den=(q['delta'].square()*core).sum()
 gain=lambda v:float((v*q['delta']*core).sum()/den.clamp_min(1e-20)) if float(den)>1e-20 else None
 stats.update(base=float(base.detach()),response=float(response.detach()),response_coefficient=weight,clean_increment_gain=gain(values[1:2].detach()-values[0:1].detach()),noisy_increment_gain=gain(values[3:4].detach()-values[2:3].detach()),**diagnostics)
 return stats
