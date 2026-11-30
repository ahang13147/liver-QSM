from common_bg import *
import numpy as np,torch
from functools import lru_cache
from ri_data import real_case,T

@lru_cache(maxsize=2)
def world_input(world):
 row=next(r for r in read(ROOT/'geometry/manifest.json')['worlds'] if r['world']==world)
 p=ROOT/'geometry'/row['input'];assert sha(p)==row['input_sha256']
 with np.load(p) as d:return {k:d[k].copy() for k in d.files}
@lru_cache(maxsize=2)
def world_label(world):
 row=next(r for r in read(ROOT/'geometry/manifest.json')['worlds'] if r['world']==world)
 p=ROOT/'geometry'/row['label'];assert sha(p)==row['label_sha256']
 with np.load(p) as d:return {k:d[k].copy() for k in d.files}

def inputs(row):
 d=world_input(row['world']);r=real_case(row['source_case']);condition=row['condition'];amp=row['amplitude_ppm']
 field=d['field']+amp*d['delta_field']
 if condition in ['noise','both']:field=field+d['noise']
 if condition in ['background','both']:field=field+d['background']
 return dict(field=field.astype('float32'),magnitude=r['magnitude'],mask=r['mask'],spacing=r['spacing'],b0=r['b0'])
def labels(row):
 d=world_label(row['world']);amp=row['amplitude_ppm'];r=real_case(row['source_case'])
 return dict(chi=d['chi']+amp*d['unit'],delta=amp*d['unit'],core=d['core'],reference=r['reference'],control=d['far'])

class GeometrySynthetic:
 def __init__(self):
  self.worlds=[r for r in read(ROOT/'geometry/manifest.json')['worlds'] if r['split']=='train'];assert len(self.worlds)==96
 def pair(self,rng):
  row=self.worlds[int(rng.integers(len(self.worlds)))];condition=plan()['conditions'][int(rng.integers(4))];amp=row['amplitude_absolute_ppm']*int(rng.choice([-1,1]))
  records=[dict(world=row['world'],source_case=row['source_case'],condition=condition,amplitude_ppm=a) for a in [0,amp]]
  a,b=[inputs(r) for r in records];la,lb=[labels(r) for r in records]
  x=torch.as_tensor(np.stack([np.stack([r['field'],r['magnitude']]) for r in [a,b]]),device='cuda')
  mask=torch.as_tensor(np.stack([a['mask'],a['mask']])[:,None],device='cuda',dtype=torch.float32)
  y=torch.as_tensor(np.stack([la['chi'],lb['chi']])[:,None],device='cuda')
  return x,mask,y,T(lb['delta']),T(lb['core']),a['spacing'],a['b0']
