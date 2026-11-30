"""Separate train/validation sources, deterministic examples, no v1/v2 labels."""
import numpy as np
import torch
from scipy import ndimage as ndi
from functools import lru_cache
from qrl_common import ROOT,plan,read,write,sha,base,ev2
from qrl_physics import numpy_forward

def procedural(seed,n=64):
 rng=np.random.default_rng(seed);sp=np.array([1.5,1.5,2.5],dtype='float32');g=np.ogrid[:n,:n,:n]
 xyz=[(v-(n-1)/2)/n for v in g];mask=sum((v/r)**2 for v,r in zip(xyz,[.44,.41,.44]))<1
 chi=np.zeros((n,n,n),'float32');mag=np.full_like(chi,.2)
 for j in range(12):
  center=rng.uniform(-.27,.27,3);radius=rng.uniform(.05,.18,3);r=sum(((x-c)/s)**2 for x,c,s in zip(xyz,center,radius))
  if rng.random()<.5:r+=.4*np.sin(xyz[0]*27+j)*np.cos(xyz[2]*23-j)
  obj=np.clip((1-r)*3,0,1);chi+=rng.uniform(-.2,.3)*obj;mag+=rng.uniform(.05,.6)*obj
 ref=mask&(ndi.distance_transform_edt(mask)<3);chi=ndi.gaussian_filter(chi,.6)*mask;chi=(chi-chi[ref].mean())*mask
 if rng.random()<.5:mag=ndi.gaussian_filter(rng.normal(size=chi.shape),3);mag-=mag.min()
 mag=mag/max(float(np.percentile(mag[mask],99)),1e-6)*mask
 return dict(chi=chi.astype('float32'),magnitude=mag.astype('float32'),mask=mask,reference=ref,valid=mask,spacing=sp,b0=np.array([0.,0.,1.],dtype='float32'),position=np.zeros(6,'float32'))

def crop_real(d,rng,n=64):
 # Preserve voxel spacing; never resize the anatomy to force a 64-cube.
 shape=d['mask'].shape;pp=[(max(0,n-s)//2,max(0,n-s)-max(0,n-s)//2) for s in shape]
 arr={k:np.pad(d[k],pp,mode='constant') for k in ['field','magnitude','mask','reference','valid']}
 shape=arr['mask'].shape;pool=np.argwhere(arr['mask'])
 for _ in range(80):
  center=pool[rng.integers(len(pool))];start=np.clip(center-n//2,0,np.array(shape)-n);sl=tuple(slice(int(a),int(a)+n) for a in start)
  if arr['mask'][sl].mean()>.3 and arr['reference'][sl].sum()>10 and ndi.distance_transform_edt(arr['mask'][sl]).max()>5:break
 else:raise RuntimeError('No valid reference-containing training crop')
 result={k:v[sl].copy() for k,v in arr.items()};result.update(spacing=d['spacing'],b0=d['b0'])
 result['position']=np.array([*(start%48/48),*[float(a/max(1,s-n)) for a,s in zip(start,shape)]],dtype='float32')
 return result

def prepare():
 if (ROOT/'data_manifest.json').exists():
  manifest=read(ROOT/'data_manifest.json');assert manifest['plan_sha256']==sha(ROOT/'plan.json')
  for row in manifest['records']:assert sha(ROOT/row['file'])==row['sha256']
  return
 assert not (ROOT/'source_lock.json').exists(),'Frozen data manifest is missing; do not rebuild in place'
 p=plan();ri=base()/'fieldmag_real_increment_20261112';source=read(ri/'real_manifest.json')
 held={r['patient_key'] for r in read(ev2()/'patient_selection.json')['selected']}
 records=[];patients={s:set() for s in ['train','validation']}
 for row in source['records']:
  if row['split'] not in patients:continue
  split=row['split'];patient=row['patient_key'];assert patient not in held;patients[split].add(patient)
  src=ri/row['file'];assert sha(src)==row['sha256']
  with np.load(src,allow_pickle=False) as f:d={k:f[k].copy() for k in ['field','magnitude','mask','reference','valid','spacing','b0']}
  for j in range(4):
   crop=crop_real(d,np.random.default_rng(int(row['candidate_key'][:8],16)+j+p['data']['source_seed']),p['data']['patch'])
   target=ROOT/'training_data'/split/f"real_{row['candidate_key']}_{j}.npz";target.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(target,**crop)
   records.append(dict(file=str(target.relative_to(ROOT)),sha256=sha(target),split=split,patient=patient,kind='real',source_sha256=row['sha256']))
 assert len(patients['train'])==8 and len(patients['validation'])==4 and not patients['train']&patients['validation']
 for split,count,offset in [('train',p['data']['procedural_train'],0),('validation',p['data']['procedural_validation'],10000)]:
  for j in range(count):
   target=ROOT/'training_data'/split/f'procedural_{j:03d}.npz';target.parent.mkdir(parents=True,exist_ok=True)
   np.savez_compressed(target,**procedural(p['data']['source_seed']+offset+j,p['data']['patch']))
   records.append(dict(file=str(target.relative_to(ROOT)),sha256=sha(target),split=split,patient=f'{split}_procedural_{j}',kind='procedural'))
 write(ROOT/'data_manifest.json',dict(records=records,patients={k:sorted(v) for k,v in patients.items()},excluded_v2_patients=sorted(held),plan_sha256=sha(ROOT/'plan.json'),source_manifest_sha256=sha(ri/'real_manifest.json'),v2_selection_sha256=sha(ev2()/'patient_selection.json'),scope='64-cube native-spacing crops; pad3 intervention operator; original preprocessed LF; no raw-echo processing or clinical absolute truth'))

@lru_cache(maxsize=96)
def load_record(file,digest):
 path=ROOT/file;assert sha(path)==digest
 with np.load(path,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}

def make_sample(d,rng,kind='procedural',device='cpu'):
 p=plan()['data'];sp=d['spacing'];b=d['b0'];m=d['mask'].astype(bool);ref=d['reference'].astype(bool)&m
 safe=m&~ndi.binary_dilation(ref,iterations=1)
 margin=np.ones(m.shape,bool);margin[:3]=margin[-3:]=False;margin[:,:3]=margin[:,-3:]=False;margin[:,:,:3]=margin[:,:,-3:]=False;safe&=margin
 distance=ndi.distance_transform_edt(safe,sampling=sp);pool=np.argwhere(distance>max(4.,distance.max()*.6));assert len(pool)
 center=pool[rng.integers(len(pool))];radius=min(float(rng.choice(p['radii_mm'])),max(4.,float(distance[tuple(center)])*.85))
 grid=np.ogrid[tuple(slice(0,n) for n in m.shape)];xyz=[(g-c)*s for g,c,s in zip(grid,center,sp)];rho=sum((x/radius)**2 for x in xyz)
 shape_name=str(rng.choice(['ellipsoid','lobulated','bent_tube']))
 if shape_name=='lobulated':rho=np.minimum(rho,((xyz[0]-radius*.6)/(radius*.8))**2+(xyz[1]/radius)**2+(xyz[2]/radius)**2)
 if shape_name=='bent_tube':rho=((xyz[0]-.4*radius*np.sin(xyz[2]/radius))/(radius*.6))**2+(xyz[1]/(radius*.6))**2+(xyz[2]/radius)**2
 unit=np.clip((1-rho)*4,0,1).astype('float32')*safe;core=unit>=.5;assert core.any()
 shell=(ndi.distance_transform_edt(unit==0,sampling=sp)<=6)&m&~core;far=m&~core&~shell
 amp=0. if rng.random()<.05 else float(rng.choice(p['amplitudes_ppm']));delta=unit*amp
 mag=d['magnitude'].copy();truth=None
 if kind=='procedural':chi=d['chi'].copy()
 elif kind=='geometry':
  aligned=rng.random()<.5;v=ndi.gaussian_filter(mag,1.) if aligned else ndi.gaussian_filter(rng.normal(size=m.shape).astype('float32'),3.)
  labels=np.digitize(v,np.quantile(v[m],[.2,.4,.6,.8]));chi=np.array([-.12,-.04,.03,.12,.25],dtype='float32')[labels];chi=ndi.gaussian_filter(chi,.65)*m;chi=(chi-chi[ref].mean())*m
 if kind!='real':
  if rng.random()<.1:chi=np.zeros_like(chi)
  truth=np.stack([chi,chi+delta]);field=numpy_forward(chi,sp,b)*m
 else:field=d['field']*m
 df=numpy_forward(delta,sp,b)*m;fields=np.stack([field,field+df])
 noise_kind=str(rng.choice(['white','correlated','heteroscedastic']));rms=float(rng.choice(p['noise_rms_ppm']));independent=bool(rng.random()<.25)
 def noise():
  z=rng.normal(size=m.shape).astype('float32')
  if noise_kind=='correlated':z=.2*z+.8*ndi.gaussian_filter(z,1.2)
  if noise_kind=='heteroscedastic':z*=np.clip(1/np.sqrt(mag+.05),.5,4)
  z*=m;return z*(rms/max(float(np.sqrt(np.mean(z[m]**2))),1e-8))
 z=noise();fields+=np.stack([z,noise() if independent else z])
 bg_rms=float(rng.choice(p['background_rms_ppm']));x,y,z=[(g-(n-1)/2)*s for g,n,s in zip(grid,m.shape,sp)];bg=(rng.normal()*x+rng.normal()*y+rng.normal()*z+rng.normal()*(x*x-y*y)/100)*m
 bg=bg*bg_rms/max(float(np.sqrt(np.mean(bg[m]**2))),1e-8);fields+=bg[None]
 def T(a):return torch.as_tensor(np.array(a,copy=True),device=device,dtype=torch.float32)[None,None]
 result=dict(fields=torch.as_tensor(fields[:,None],device=device,dtype=torch.float32),mag=T(mag).expand(2,-1,-1,-1,-1),mask=T(m),reference=T(ref),delta=T(delta),core=T(core),shell=T(shell),far=T(far),interior=T(m&(ndi.distance_transform_edt(m,sampling=sp)>6)),spacing=sp,b0=b,position=torch.as_tensor(d['position'],device=device,dtype=torch.float32)[None].expand(2,-1),truth=None if truth is None else torch.as_tensor(truth[:,None],device=device,dtype=torch.float32),meta=dict(kind=kind,shape=shape_name,amplitude=amp,radius_mm=radius,noise_kind=noise_kind,noise_rms=rms,independent_noise=independent,background_rms=bg_rms))
 return result

class Dataset:
 def __init__(self,split='train',device='cuda'):
  self.split=split;self.device=device;m=read(ROOT/'data_manifest.json');assert m['plan_sha256']==sha(ROOT/'plan.json');self.rows=[r for r in m['records'] if r['split']==split]
 def get(self,seed,index,synthetic_only=False):
  rng=np.random.default_rng(seed*100000+index+2611179000);kind=('geometry' if index%2 else 'procedural') if synthetic_only else 'procedural' if index%4<2 else 'geometry' if index%4==2 else 'real'
  rows=[r for r in self.rows if r['kind']==('procedural' if kind=='procedural' else 'real')];row=rows[int(rng.integers(len(rows)))];d=load_record(row['file'],row['sha256'])
  sample=make_sample(d,rng,kind,self.device);sample['meta'].update(patient=row['patient'],source=row['file']);return sample

if __name__=='__main__':prepare()
