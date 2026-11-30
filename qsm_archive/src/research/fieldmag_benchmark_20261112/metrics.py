"""Versioned metrics. No truth-based registration, fitted offsets or scales."""
import numpy as np
from scipy.ndimage import gaussian_laplace

def score(pred,gt,mask,reference=None):
 p=np.asarray(pred,dtype='float64');g=np.asarray(gt,dtype='float64');m=np.asarray(mask,dtype=bool)
 if p.shape!=g.shape or p.shape!=m.shape or not m.any():raise ValueError('Invalid shape or empty evaluation mask')
 if not np.isfinite(p).all() or not np.isfinite(g).all():raise ValueError('Nonfinite prediction or truth')
 p=np.where(m,p,0);g=np.where(m,g,0);e=p-g
 lp=gaussian_laplace(p,sigma=1.5,mode='reflect',truncate=3.)
 lg=gaussian_laplace(g,sigma=1.5,mode='reflect',truncate=3.)
 gn=float(np.linalg.norm(g[m]));ln=float(np.linalg.norm(lg[m]));en=float(np.linalg.norm(e[m]));hn=float(np.linalg.norm((lp-lg)[m]))
 r=dict(mae_ppm=float(np.mean(abs(e[m]))),rmse_ppm=float(np.sqrt(np.mean(e[m]**2))),bias_ppm=float(e[m].mean()),
 nrmse_percent=100*en/gn if gn>1e-12 else None,hfen_percent=100*hn/ln if ln>1e-12 else None,
 nrmse_undefined_reason=None if gn>1e-12 else 'zero_ground_truth_norm',
 hfen_undefined_reason=None if ln>1e-12 else 'zero_ground_truth_LoG_norm',
 absolute_hfe_rms=float(np.sqrt(np.mean((lp-lg)[m]**2))),voxels=int(m.sum()))
 if reference is not None:
  ref=np.asarray(reference,bool)&m
  if not ref.any():raise ValueError('Empty predefined reference')
  secondary=score(np.where(m,p-p[ref].mean(),0),np.where(m,g-g[ref].mean(),0),m)
  r['referenced']=secondary
 return r

def summarize(rows):
 result={};rng=np.random.default_rng(261112900)
 groups=sorted({r['category']+'/'+r['condition'] for r in rows})
 for group in groups:
  selected=[r for r in rows if r['category']+'/'+r['condition']==group];worlds=sorted({r['world'] for r in selected});out={}
  for metric in ['mae_ppm','nrmse_percent','hfen_percent','bias_ppm']:
   values=[np.mean([r[metric] for r in selected if r['world']==w and r[metric] is not None]) for w in worlds if any(r['world']==w and r[metric] is not None for r in selected)]
   if values:
    a=np.asarray(values);boot=a[rng.integers(0,len(a),(2000,len(a)))].mean(1)
    out[metric]=dict(mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else None,ci95=np.quantile(boot,[.025,.975]).tolist(),valid_worlds=len(a))
   else:out[metric]=dict(mean=None,reason='all_values_undefined',valid_worlds=0)
  out.update(cases=len(selected),source_worlds=len(worlds),independent_patients=0,template_caveat='phantom parameter variants share one original anatomy' if group.startswith('phantom') else None)
  result[group]=out
 return result
