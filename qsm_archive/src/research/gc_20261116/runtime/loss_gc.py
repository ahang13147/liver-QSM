from common_gc import *
import torch
from loss_ar import parts,replay_active,grad_list
from loss_nf import output_values
from loss_ni import real_backward

def normsq(g):return sum(x.double().square().sum() for x in g)
def components(model,teacher,q,views,amp):
 assert teacher is not None and all(not p.requires_grad for p in teacher.parameters())
 with torch.no_grad():target=teacher(q['images'][1:2],q['mask'],q['spacing'],q['b0'])-teacher(q['images'][0:1],q['mask'],q['spacing'],q['b0'])
 v=output_values(model,q).detach().requires_grad_(True);base,response=parts(v,q,'T02',target)
 gb=torch.autograd.grad(base,v,retain_graph=True)[0].detach();ga=torch.autograd.grad(response,v)[0].detach()
 assert not ga[:2].any() and torch.isfinite(gb).all() and torch.isfinite(ga).all()
 model.zero_grad(set_to_none=True);replay_active(model,q,gb);stats=real_backward(model,views,amp,'N2',{'fixed':plan()['losses']['real_delta_coefficient']});bg=grad_list(model)
 model.zero_grad(set_to_none=True);replay_active(model,q,ga);ag=grad_list(model)
 core=q['core']*q['mask'];den=(q['delta'].square()*core).sum()
 def gain(x):return float((x*q['delta']*core).sum()/den.clamp_min(1e-20)) if float(den)>1e-20 else None
 stats.update(base=float(base.detach()),response=float(response.detach()),clean_increment_gain=gain(v[1:2].detach()-v[0:1].detach()),noisy_increment_gain=gain(v[3:4].detach()-v[2:3].detach()))
 return bg,ag,stats

def merge(base,raw_aux,weight,project=False,cap=False,ratio=.1):
 aux=[x*weight for x in raw_aux];nb=normsq(base).sqrt();rawnorm=normsq(raw_aux).sqrt();na=normsq(aux).sqrt();dot=sum((b.double()*x.double()).sum() for b,x in zip(base,aux));cos=dot/(nb*na).clamp_min(1e-30)
 factor=(dot/nb.square().clamp_min(1e-30)).clamp(max=0) if project else dot.new_zeros(())
 projected=[x-factor.to(x.dtype)*b for b,x in zip(base,aux)];np=normsq(projected).sqrt()
 scale=(ratio*nb/np.clamp_min(1e-30)).clamp(max=1.) if cap else dot.new_ones(())
 final=[x*scale.to(x.dtype) for x in projected];nf=normsq(final).sqrt();after=sum((b.double()*x.double()).sum() for b,x in zip(base,final))
 if cap:assert nf<=ratio*nb+1e-6*nb.clamp_min(1e-12),(float(nf),float(nb))
 assert all(torch.isfinite(x).all() for x in final)
 stats=dict(gradient_base_norm=float(nb),gradient_aux_unweighted_norm=float(rawnorm),gradient_aux_weighted_norm=float(na),gradient_aux_projected_norm=float(np),gradient_aux_final_norm=float(nf),aux_base_ratio_before=float(na/nb.clamp_min(1e-30)),aux_base_ratio_final=float(nf/nb.clamp_min(1e-30)),gradient_cosine=float(cos),gradient_conflict=bool(dot<0),projection_applied=bool(project and dot<0),projection_factor=float(factor),cap_applied=bool(cap and scale<1),cap_scale=float(scale),post_control_dot=float(after),response_coefficient=float(weight))
 return [b+x for b,x in zip(base,final)],stats

def step_gradients(model,teacher,q,views,amp,code):
 bg,ag,stats=components(model,teacher,q,views,amp);cfg={'project':False,'cap':False} if code=='T00' else arm(code)
 combined,diag=merge(bg,ag,0. if code=='T00' else response_weight(),cfg['project'],cfg['cap'],plan()['losses']['auxiliary_norm_cap_ratio'])
 for p,g in zip(model.parameters(),combined):p.grad=g
 stats.update(diag);return stats
