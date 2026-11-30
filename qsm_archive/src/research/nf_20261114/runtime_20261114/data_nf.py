from common_nf import *
from ri_data import Synthetic,real_case,T
from data_bg import world_input,world_label
from physics import torch_forward
from noise_background import draw_background
from spectral_nf import draw_noise
from scipy import ndimage as ndi
import numpy as np,torch

class Quartets:
 def __init__(self):
  self.old=Synthetic();self.worlds=[w for w in read(BG/'geometry/manifest.json')['worlds'] if w['split']=='train']
  assert len(self.worlds)==96
 def geometry(self,row,rng,amplitude=None):
  r=real_case(row['source_case']);wi=world_input(row['world']);wl=world_label(row['world']);amp=row['amplitude_absolute_ppm']*float(rng.choice([-1,1])) if amplitude is None else amplitude
  return dict(truth=np.stack([wl['chi'],wl['chi']+amp*wl['unit']]),delta=amp*wl['unit'],core=wl['core'],mask=r['mask'],mag=r['magnitude'],ref=r['reference'],spacing=r['spacing'],b0=r['b0'],background=wi['background'],world=row['world'],source='geometry',amplitude_ppm=amp,patient=row['patient'])
 def old_world(self,rng):
  old=self.old;aug=rng.random()<.6;w=old.keys[int(rng.integers(len(old.keys)))];force=rng.random()<.2;null=old.nulls[int(rng.integers(len(old.nulls)))]
  if aug and force:w=null
  records=old.worlds[w];amps=sorted(a for a in records if a);amp=amps[int(rng.integers(len(amps)))];arrays=[]
  for a in [0,amp]:
   row=records[a];key=row['case']
   if key not in old.cache:
    from ri_common import R2
    assert sha(R2/row['file'])==row['sha256']
    with np.load(R2/row['file']) as f:old.cache[key]={k:f[k].copy() for k in f.files}
   arrays.append(old.cache[key])
  a,b=arrays
  return dict(truth=np.stack([a['chi'],b['chi']]),delta=b['delta'],core=b['core'],mask=a['mask'].astype(bool),mag=a['images'][1],ref=a.get('reference',None),spacing=a['spacing'],b0=a['b0'],background=None,world=w,source='old',amplitude_ppm=float(amp),patient=None)
 def make(self,rng,row=None,amplitude=None):
  if row is not None:d=self.geometry(row,rng,amplitude)
  elif rng.random()<.5:d=self.geometry(self.worlds[int(rng.integers(len(self.worlds)))],rng)
  else:d=self.old_world(rng)
  mask=d['mask'].astype(bool);truth=torch.as_tensor(d['truth'],device='cuda',dtype=torch.float32)[:,None];m=T(mask);clean=torch_forward(truth,d['spacing'],d['b0'])*m
  if rng.random()<.5:bg=torch.zeros_like(m)
  elif d['background'] is not None:bg=T(d['background'])
  else:bg=draw_background(m,d['spacing'],d['b0'],rng)
  noise,noise_meta=draw_noise(mask.shape,d['mag'],mask,rng);n=T(noise)
  fields=torch.cat([clean+bg,clean+bg+n]);mag=T(d['mag']).expand(4,-1,-1,-1,-1);images=torch.cat([fields,mag],1)
  support=np.abs(d['delta'])>0;core=d['core'].astype(bool)&mask;shell=(ndi.distance_transform_edt(~support,sampling=d['spacing'])<=5)&mask&~core;far=mask&~core&~shell
  ref=d['ref']
  if ref is None or np.count_nonzero(ref&mask)<1:ref=far if far.any() else mask
  meta={k:d[k] for k in ['world','source','amplitude_ppm','patient']};meta.update(noise_meta,background_rms_ppm=float(bg.square().sum().div(m.sum()).sqrt()),images_sha256=hashlib.sha256(images.detach().cpu().numpy().tobytes()).hexdigest())
  return dict(images=images,mask=m,truth=truth,delta=T(d['delta']),core=T(core),regions=[T(v) for v in [core,shell,far]],reference=T(ref),spacing=d['spacing'],b0=d['b0'],meta=meta)

def training_quartet(dataset,seed,step):return dataset.make(np.random.default_rng(seed*100000+step+2611140000))
