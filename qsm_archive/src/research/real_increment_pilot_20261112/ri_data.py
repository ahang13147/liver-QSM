from ri_common import *
import numpy as np,torch
from functools import lru_cache
from scipy import ndimage as ndi
from physics import torch_forward
from noise_background import corruption,draw_background,harmonic_basis

@lru_cache(maxsize=16)
def real_case(case):
 with np.load(ROOT/'real_inputs'/(case+'.npz')) as d:return {k:d[k].copy() for k in d.files}

@lru_cache(maxsize=8)
def intervention(case,index):
 with np.load(ROOT/'interventions'/case/(str(index)+'.npz')) as d:return {k:d[k].copy() for k in d.files}

def T(a):return torch.as_tensor(np.array(a,copy=True),device='cuda',dtype=torch.float32)[None,None]
def refzero(x,ref,mask):return (x-(x*ref).sum((-3,-2,-1),keepdim=True)/ref.sum((-3,-2,-1),keepdim=True).clamp_min(1))*mask
def qbasis(mask,spacing):
 h=(harmonic_basis(tuple(mask.shape[-3:]),spacing,mask.device)*mask[0,0]).reshape(9,-1)
 eig,v=torch.linalg.eigh(h@h.T);assert float(eig.min())>1e-6
 return (v*eig.rsqrt()[None,:])@v.T@h

def make_shape(body,reference,spacing,index,rng):
 safe=body&~ndi.binary_dilation(reference,iterations=2)
 distance=ndi.distance_transform_edt(safe,sampling=spacing)
 pool=np.argwhere(distance>max(6.,float(distance.max())*.45));assert len(pool)
 center=pool[int(rng.integers(len(pool)))];radius=float(rng.uniform(4,15));radius=min(radius,max(4.,float(distance[tuple(center)])*.85))
 radii=np.maximum(radius*rng.uniform(.75,1.25,3),np.asarray(spacing)*1.5)
 xyz=np.ogrid[tuple(slice(0,n) for n in body.shape)];c=[(v-float(k))*float(s) for v,k,s in zip(xyz,center,spacing)]
 kind=index%3
 if kind==0:rho=sum((v/r)**2 for v,r in zip(c,radii))
 elif kind==1:
  a=sum((v/r)**2 for v,r in zip(c,radii));b=((c[0]-radii[0]*.6)/radii[0])**2+((c[1]+radii[1]*.3)/radii[1])**2+(c[2]/(radii[2]*.75))**2;rho=np.minimum(a,b)
 else:
  rho=((c[0]-radii[0]*.4*np.sin(c[2]/max(radii[2],1)))/(radii[0]*.55))**2+(c[1]/(radii[1]*.55))**2+(c[2]/(radii[2]*1.7))**2
 unit=np.clip((1.-rho)*float(rng.choice([1.,3.,8.])),0,1).astype('float32')*safe
 assert unit.max()>.5
 unit/=unit.max();core=unit>=.5
 shell=(ndi.distance_transform_edt(unit==0,sampling=spacing)<=5)&body&~core
 far=body&~core&~shell;assert core.sum()>4 and shell.sum()>4 and far.sum()>4
 return unit,core,shell,far,dict(center_voxel=center.tolist(),radii_mm=radii.tolist(),family=['ellipsoid','lobulated','bent_tube'][kind])

def build_interventions():
 plan=read(ROOT/'plan_ri.json');manifest=read(ROOT/'real_manifest.json');records=[];start=time.time()
 for ci,row in enumerate(manifest['records']):
  key=row['candidate_key'];d=real_case(key);n=plan['train_shape_pool_per_patient'] if row['split']=='train' else plan['validation_shapes_per_patient']
  for index in range(n):
   path=ROOT/'interventions'/key/(str(index)+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
   rng=np.random.default_rng(261112700+ci*100+index)
   unit,core,shell,far,meta=make_shape(d['mask'],d['reference'],d['spacing'],index,rng)
   with torch.no_grad():df=torch_forward(T(unit),d['spacing'],d['b0'])[0,0].cpu().numpy()*d['mask']
   np.savez_compressed(path,unit=unit,delta_field_unit=df.astype('float32'),core=core,shell=shell,far=far)
   records.append(dict(case=key,index=index,split=row['split'],file=str(path.relative_to(ROOT)),sha256=sha(path),**meta))
  clear_kernels();print('INTERVENTIONS',key,n,round(time.time()-start,1),flush=True)
 write(ROOT/'intervention_manifest.json',dict(records=records,count=len(records),real_manifest_sha256=sha(ROOT/'real_manifest.json'),plan_sha256=sha(ROOT/'plan_ri.json'),generation='Full-volume pad2 FFT before observation mask; frozen v1 unchanged'))

class Synthetic:
 def __init__(self):
  m=read(R2/'augmentation_manifest.json');self.worlds={}
  for r in m['records']:self.worlds.setdefault(r['world'],{})[r['amplitude_ppm']]=r
  self.keys=sorted(self.worlds);self.nulls=[w for w in self.keys if self.worlds[w][0]['world_type']=='null'];self.cache={}
 def pair(self,rng):
  aug=rng.random()<.6;w=self.keys[int(rng.integers(len(self.keys)))];force=rng.random()<.2;null=self.nulls[int(rng.integers(len(self.nulls)))]
  if aug and force:w=null
  records=self.worlds[w];amps=sorted(a for a in records if a);amp=amps[int(rng.integers(len(amps)))];arrays=[]
  for a in [0,amp]:
   row=records[a];key=row['case']
   if key not in self.cache:
    assert sha(R2/row['file'])==row['sha256']
    with np.load(R2/row['file']) as f:self.cache[key]={k:f[k].copy() for k in f.files}
   arrays.append(self.cache[key])
  a,b=arrays;images=torch.tensor(np.stack([a['images'],b['images']]),device='cuda');mask=torch.tensor(np.stack([a['mask'],b['mask']])[:,None],device='cuda',dtype=torch.float32);truth=torch.tensor(np.stack([a['chi'],b['chi']])[:,None],device='cuda')
  if aug:
   clean=torch_forward(truth,a['spacing'],a['b0']);field,_=corruption(clean,images[:,1:2],mask,a['spacing'],a['b0'],rng,True);images[:,0:1]=field
  return images,mask,truth,T(b['delta']),T(b['core']),a['spacing'],a['b0']

def real_views(row,index,amp,rng):
 d=real_case(row['candidate_key']);inj=intervention(row['candidate_key'],index)
 f=T(d['field']);m=T(d['mask']);mag=T(d['magnitude']);delta=T(inj['unit'])*amp;df=T(inj['delta_field_unit'])*amp
 bg=draw_background(m,d['spacing'],d['b0'],rng)
 fields=torch.cat([f,f+df,f+bg,f+bg+df]);images=torch.cat([fields,mag.expand(4,-1,-1,-1,-1)],1)
 return images,m,delta,[T(inj[k]) for k in ['core','shell','far']],T(d['reference']),d['spacing'],d['b0']

if __name__=='__main__':setup();build_interventions()
