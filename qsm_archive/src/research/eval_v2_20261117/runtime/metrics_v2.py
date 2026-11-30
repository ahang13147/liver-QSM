import numpy as np
from scipy import ndimage as ndi
from common_v2 import plan
def physical_log(x,spacing):
 sigma=[plan()['log_sigma_mm']/float(s) for s in spacing];out=np.zeros(x.shape,'float32')
 for i in range(3):
  order=[0,0,0];order[i]=2;out+=ndi.gaussian_filter(x,sigma,order=order,mode='reflect',truncate=plan()['log_truncate'])/float(spacing[i])**2
 return out
def regions(data,label):
 m=data['mask'];interior=m&(ndi.distance_transform_edt(m,sampling=data['spacing'])>plan()['interior_margin_mm']);out=dict(body=m,interior=interior,reliable=interior&data['valid'])
 if label is not None and 'core' in label:
  out.update(core=label['core']&m,core_reliable=label['core']&m&data['valid'],shell=label['shell']&m,far=label['far']&m)
 return out
def scores(pred,truth,data,label=None):
 assert pred.shape==truth.shape==data['mask'].shape and np.isfinite(pred).all() and np.isfinite(truth).all()
 m=data['mask'];ref=data['reference']&m;assert ref.any();p=np.where(m,pred,0).astype('float32');g=np.where(m,truth,0).astype('float32');rr=regions(data,label);out=[]
 for referenced in [False,True]:
  a=(p-float(p[ref].mean()))*m if referenced else p;b=(g-float(g[ref].mean()))*m if referenced else g
  lp=physical_log(a,data['spacing']);lg=physical_log(b,data['spacing'])
  for name,roi in rr.items():
   count=int(roi.sum());row=dict(region=name,reference='fixed_reference' if referenced else 'none',voxels=count)
   if not count:
    row.update(mae_ppm=None,nrmse=None,hfen=None,rmse_ppm=None,bias_ppm=None,absolute_hfe_rms=None,gain=None,reason='empty_region');out.append(row);continue
   x=a[roi].astype('float64');y=b[roi].astype('float64');err=x-y;hf=lp[roi].astype('float64')-lg[roi];gn=float(np.linalg.norm(y));ln=float(np.linalg.norm(lg[roi].astype('float64')))
   row.update(mae_ppm=float(np.mean(abs(err))),nrmse=float(np.linalg.norm(err)/gn) if gn>1e-12 else None,hfen=float(np.linalg.norm(hf)/ln) if ln>1e-12 else None,rmse_ppm=float(np.sqrt(np.mean(err*err))),bias_ppm=float(err.mean()),absolute_hfe_rms=float(np.sqrt(np.mean(hf*hf))),gain=float(x@y/(y@y)) if gn>1e-12 else None,reason='zero_truth_norm' if gn<=1e-12 else None)
   out.append(row)
 return out
