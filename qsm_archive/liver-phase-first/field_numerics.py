"""Stable single-peak IDEAL refinement and the original LBV discrete PDE.

No spatial smoothing: independent complex W/F least squares, bounded frequency
updates, then zero-Dirichlet anisotropic seven-point Poisson inversion.
"""
import numpy as np
from scipy import ndimage,sparse
from scipy.sparse.linalg import cg

def refine_ideal(signal,te,fat_hz,initial,old=None,max_iter=120):
 s=np.asarray(signal,dtype=np.complex128);t=np.asarray(te,dtype=float)-te[0]
 basis=np.stack([np.ones(len(t)),np.exp(2j*np.pi*fat_hz*t)],axis=1)
 pinv=np.linalg.pinv(basis);proj=np.eye(len(t))-basis@pinv
 omega=2*np.pi*t;half_alias=.5/(te[1]-te[0]);lo=initial-half_alias;hi=initial+half_alias
 def evaluate(f,derivatives=False):
  y=s*np.exp(-1j*f[:,None]*omega);r=y@proj.T;cost=np.sum(np.abs(r)**2,axis=1)
  if not derivatives:return cost,y
  rp=(-1j*omega*y)@proj.T;rpp=(-(omega**2)*y)@proj.T
  grad=2*np.real(np.sum(np.conj(r)*rp,axis=1))
  gn=2*np.sum(np.abs(rp)**2,axis=1);curv=gn+2*np.real(np.sum(np.conj(r)*rpp,axis=1))
  return cost,grad,curv,gn
 f=np.array(initial,dtype=float,copy=True);initial_cost,_=evaluate(f)
 if old is not None:
  eligible=np.isfinite(old)&(old>=lo)&(old<=hi);candidate=np.where(eligible,old,f);cost,_=evaluate(candidate)
  use=eligible&(cost<initial_cost);f[use]=candidate[use]
 start_cost,_=evaluate(f);max_change=np.zeros(len(f));iterations=0
 for iterations in range(1,max_iter+1):
  cost,grad,curv,gn=evaluate(f,True);denom=np.where(curv>1e-14,curv,np.maximum(gn,1e-14))
  step=np.clip(-grad/denom,-20.,20.);accepted=np.zeros(len(f),bool);next_f=f.copy()
  for _ in range(18):
   candidate=np.clip(f+step,lo,hi);new_cost,_=evaluate(candidate)
   ok=(new_cost<=cost+1e-15*np.sum(np.abs(s)**2,axis=1))&~accepted
   next_f[ok]=candidate[ok];accepted|=ok
   if accepted.all():break
   step[~accepted]*=.5
  max_change=np.abs(next_f-f);f=next_f
  if np.max(max_change)<1e-5:break
 cost,y=evaluate(f);coefs=y@pinv.T;model=(coefs@basis.T)*np.exp(1j*f[:,None]*omega)
 assert np.isfinite(f).all() and np.isfinite(model).all()
 assert np.all(cost<=start_cost+1e-10*np.maximum(np.sum(np.abs(s)**2,axis=1),1))
 assert np.all((f>=lo-1e-10)&(f<=hi+1e-10))
 return {'field':f,'water':coefs[:,0],'fat':coefs[:,1],'model':model,'iterations':iterations,'last_update_Hz':max_change,'bound_hit':np.minimum(f-lo,hi-f)<1e-3,'cost':cost,'initial_cost':initial_cost}

def laplacian(a,vox):
 a=np.asarray(a,dtype=np.float64);out=np.zeros_like(a)
 for axis,h in enumerate(vox):
  sl=[slice(None)]*3;sl[axis]=slice(1,-1);plus=sl.copy();plus[axis]=slice(2,None);minus=sl.copy();minus[axis]=slice(None,-2)
  out[tuple(sl)]+=(a[tuple(plus)]+a[tuple(minus)]-2*a[tuple(sl)])/(h*h)
 return out

def lbv_system(field,mask,vox,peel):
 inside=ndimage.binary_erosion(mask,structure=ndimage.generate_binary_structure(3,1),iterations=peel+1,border_value=0)
 n=int(inside.sum());assert n>0
 indices=np.full(mask.shape,-1,np.int32);indices[inside]=np.arange(n,dtype=np.int32)
 rows=[np.arange(n,dtype=np.int32)];cols=[rows[0]];vals=[np.full(n,2*sum(1/np.asarray(vox)**2))]
 for axis,h in enumerate(vox):
  a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None)
  u=indices[tuple(a)];v=indices[tuple(b)];keep=(u>=0)&(v>=0);uu=u[keep];vv=v[keep]
  rows.extend([uu,vv]);cols.extend([vv,uu]);val=np.full(len(uu),-1/(h*h));vals.extend([val,val])
 A=sparse.coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr()
 rhs=-laplacian(field,vox)[inside]
 return A,rhs,inside

def solve_lbv(field,mask,vox,peel=1,progress=None):
 A,b,inside=lbv_system(field,mask,vox,peel);history=[];x=None;normb=float(np.linalg.norm(b))
 for tol in [1e-9,1e-11]:
  count=[0]
  def callback(v):
   count[0]+=1
   if progress and count[0]%100==0:progress({'peel':peel,'rtol':tol,'iterations':count[0]})
  previous=x
  x,code=cg(A,b,x0=x,rtol=tol,atol=0.,maxiter=6000,callback=callback)
  residual=A@x-b;relative=float(np.linalg.norm(residual)/max(normb,1e-30))
  rec={'rtol':tol,'iterations':count[0],'exit_code':int(code),'relative_Poisson_residual':relative,'absolute_residual_rms_Hz_per_mm2':float(np.sqrt(np.mean(residual**2)))}
  if previous is not None:
   delta=x-previous;rec.update(continuation_rms_Hz=float(np.sqrt(np.mean(delta**2))),continuation_p99_Hz=float(np.percentile(abs(delta),99)))
  history.append(rec)
  if progress:progress(rec)
  assert code==0 and relative<tol*1.1,'LBV Poisson solve did not converge'
 assert history[-1]['continuation_rms_Hz']<.001 and history[-1]['continuation_p99_Hz']<.01,'LBV solution stability check failed'
 local=np.zeros(field.shape,np.float64);local[inside]=x
 return local,inside,{'solver':'float64 conjugate gradients; same zero-Dirichlet 7-point LBV Poisson equation and MEDI peel+1 support','peel':peel,'effective_voxels':int(inside.sum()),'convergence':history}
