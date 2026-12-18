"""Training data in native resolution. Only train and validation rows are accepted."""
import numpy as np, nibabel as nib, torch, json, os, functools
from pathlib import Path
from functools import lru_cache
from scipy import ndimage as ndi
from torch.utils.data import Dataset,DataLoader
from geometry import orient,native_tkd,patch_index,grid,OFF
from models import *
N=18000
SEED=26121717
FIXSEED=26121781
VIEWS=('observed','half','repeated')

def prepare(manifest,cache,stage):
    manifest=Path(manifest).resolve()
    spec=json.loads(manifest.read_text(encoding='utf8'))
    cache.mkdir(parents=True,exist_ok=False)
    db=[]
    ids=set()
    sources={}
    for i,row in enumerate(spec):
        split=row['split']
        if split not in ('train','validation') or row['id'] in ids:raise ValueError('Invalid split or duplicate ID')
        ids.add(row['id'])
        if sources.setdefault(row.get('source_id',row['id']),split)!=split:raise ValueError('One source spans two splits')
        if stage!='C' and row.get('historical',False):continue
        ref=nib.load(manifest.parent/row['mask'])
        if len(ref.shape)!=3 or ref.shape[2]!=40 or ref.shape[0]!=ref.shape[1] or min(ref.shape[:2])<64:
            raise ValueError('Training expects square in-plane data with 40 axial slices')
        b=np.asarray(row['b0'],dtype=float)
        if b.shape!=(3,) or not np.isfinite(b).all() or abs(np.linalg.norm(b)-1)>.01:raise ValueError('Supply unit B0 in input axes')
        fw,_,v,u=orient(ref,nib.affines.voxel_sizes(ref.affine),b)
        def read(key):
            img=nib.load(manifest.parent/row[key])
            if img.shape!=ref.shape or not np.allclose(img.affine,ref.affine,rtol=0,atol=2.e-4):raise ValueError('Grid mismatch for '+key)
            x=fw(np.asarray(img.dataobj,dtype='f'))
            if not np.isfinite(x).all():raise ValueError('Non-finite '+key)
            return x
        mask=read('mask')>.5
        if not mask.any():raise ValueError('Empty support')
        field,tkd,scale=native_tkd(read('clean'),mask,v,u)
        base=cache/str(i)
        base.mkdir()
        for lab,val in [('target',read('chi')),('field',field),('tkd',tkd),('mask',mask)]:np.save(base/(lab+'.npy'),val)
        a=dict(id=str(base),num=i,resolution=int(mask.shape[0]),scale=scale,b=u.tolist(),vox=v.tolist(),split=split)
        if stage!='C':
            for view in VIEWS:
                if split=='validation'and view!='observed':continue
                np.save(base/(view+'.npy'),np.where(mask,read(view),0.).astype('f'))
            if stage=='FC18' and row.get('lesion'):
                lesion=read('lesion')>.5
                shell=ndi.binary_dilation(lesion,iterations=3)&~lesion&mask
                if not (lesion&mask).any() or not shell.any():raise ValueError('Missing lesion core or shell')
                np.save(base/'labels.npy',np.where(lesion&mask,1,2*shell).astype('u1'))
                a['region_sha']=True
        db.append(a)
    for split in ['train','validation']:
        g=[a for a in db if a['split']==split]
        if not g:raise ValueError('Missing '+split+' split')
        if stage=='FC18' and {bool(a.get('region_sha')) for a in g}!={True,False}:
            raise ValueError('FC18 needs positive and normal cases in both splits')
    return db

@lru_cache(160)
def files(k):
    return tuple(np.load(Path(k)/(s+'.npy'),mmap_mode='r')for s in ('target','field','tkd','mask'))

@lru_cache(100)
def labels(k,_):
    return np.load(Path(k)/'labels.npy',mmap_mode='r')

def patch(a,mask,rng):
    n=a['resolution'];off=OFF[int(rng.integers(4))]
    choices=patch_index(n,off)
    high=-1
    for l in rng.permutation(len(choices)):
        x,y,q=choices[l];idx=np.ix_(x,y);ok=mask[idx].sum()
        if ok>high:high=ok;best=(x,y,q)
        if ok>=.17*64*64*40:break
    assert high>20,a['id']
    return best

class Clean(torch.utils.data.Dataset):
    def __init__(self,db,tr,skip=0):
        self.tr=tr;self.skip=skip;self.rows=[x for x in db if x['split']==('train' if tr else 'validation')]
        assert self.rows
    def __len__(self):return 8*N-self.skip if self.tr else len(self.rows)
    def __getitem__(self,j):
        rng=np.random.default_rng([SEED,int(self.tr),self.skip+j])
        a=self.rows[rng.integers(len(self.rows)) if self.tr else j]
        parts=files(a['id']);x,y,pos=patch(a,parts[3],rng)
        idx=np.ix_(x,y);out=np.stack([f[idx] for f in parts]).astype('f')
        out[0]*=out[3]/a['scale']
        return out,pos,np.asarray(a['vox'],'f'),np.array(a['b'],'f')

@lru_cache(maxsize=180)
def candidates(k,h,n):
    a=labels(k,h)
    # Choose patches using the D48 lattice. Exclude repeated halo and downweight margins.
    r=(a==1).sum(2);s=(a==2).sum(2)
    pool=[]
    for offset in OFF:
        pads,_,starts=grid((n,n,40),offset)
        for j,st in enumerate(starts):
            xx,yy=st[0]-offset[0],st[1]-offset[1]
            v=np.s_[max(0,xx+6):min(n,xx+58),max(0,yy+6):min(n,yy+58)]
            count=int(min(r[v].sum(),s[v].sum()))
            if count>0:pool.append((offset,j,count))
    assert pool,k
    lo=min(60,max(x[2] for x in pool))
    return [r for r in pool if r[2]>=lo]

def sample(a,rng,train):
    k=a['id'];n=a['resolution']
    m=files(k)[3];positive='region_sha'in a
    if positive:
        cand=candidates(k,a['region_sha'],n)
        off,j,_=cand[int(rng.integers(len(cand)))] if train else max(cand,key=lambda q:q[2])
    else:
        off=OFF[int(rng.integers(len(OFF)))]
        choices=patch_index(n,off);high=-1
        for z in rng.permutation(len(choices)):
            xx,yy,_=choices[z];ok=m[np.ix_(xx,yy)].sum()
            if ok>high:j=int(z);high=ok
            if high>=.17*64*64*40:break
        assert high>20
    x,y,pos=patch_index(n,off)[j];u=np.ix_(x,y);vox=np.asarray(a['vox'],'f');b=np.asarray(a['b'],'f')
    _,_,starts=grid((n,n,40),off);i1,i2=starts[j]
    realx=np.arange(64)+i1-off[0];realy=np.arange(64)+i2-off[1]
    real=(realx[:,None]>=0)&(realx[:,None]<n)&(realy[None,:]>=0)&(realy[None,:]<n)
    lab,clean,_,_=files(k)
    roi=labels(k,a['region_sha'])[u] if positive else np.zeros((64,64,40),'u1')
    vn=int(rng.choice([0,0,1,2])) if train else 0
    obs=np.load(Path(k)/(VIEWS[vn]+'.npy'),mmap_mode='r')
    assert obs.shape==m.shape
    def full(a):return a[None,None].astype('f')
    # keep the same spatial grid and per-step random stream across both arms
    return dict(num=a['num'],view=vn,off=off,ab=positive,pos=pos.copy(),
          m=full(m),f=full(obs),clean=full(clean*np.float32(a['scale'])),v=vox,b=b,
          truth=full(lab[u]),valid=full(m[u]&real[:,:,None]),roi=roi[None,None],x=x.copy(),y=y.copy())

class FixedDS(Dataset):
    def __init__(self,rows,train,start,length):
        self.train=train;self.start=start;self.length=length
        self.all=[r for r in rows if r['split']==('train' if train else 'validation')]
        self.groups=[[r for r in self.all if ('region_sha'in r)==q]for q in (False,True)]
        assert all(self.groups)
    def __len__(self):return self.length-self.start if self.train else len(self.all)
    def __getitem__(self,i):
        step=self.start+i
        rng=np.random.default_rng([FIXSEED,int(self.train),step])
        if self.train:
            g=self.groups[int(step%2==0)]
            epoch,offset=divmod(step//2,len(g))
            row=g[np.random.default_rng([FIXSEED+51,step%2,epoch]).permutation(len(g))[offset]]
        else:row=self.all[step]
        d=sample(row,rng,self.train)
        d['seed']=FIXSEED+(0 if self.train else 5000000)+step*7
        return d


class RestoreDS(Dataset):
    def __init__(self,rows,tr,length,start=0):
        self.rows=[a for a in rows if a['split']==('train' if tr else 'validation')]
        self.tr=tr
        self.start=start
        self.length=length
    def __len__(self):
        return self.length-self.start if self.tr else len(self.rows)
    def __getitem__(self,i):
        rng=np.random.default_rng([SEED+74,int(self.tr),i+self.start])
        a=self.rows[rng.integers(len(self.rows)) if self.tr else i]
        k=a['id']
        view=VIEWS[rng.integers(3)] if self.tr else 'observed'
        f=np.load(Path(k)/(view+'.npy'))
        _,clean,_,m=files(k)
        return f[None,None],m[None,None].astype('f'),(clean*np.float32(a['scale']))[None,None],np.array([a['vox']],'f')
