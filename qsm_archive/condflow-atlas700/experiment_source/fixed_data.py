"""Paired sampling for frozen D48 and C. Labels are used for offline sampling and losses only."""
from fixed_index import EXP,INDEX
from a700_joint import *
from patches import grid,coords
import core4
from torch.utils.checkpoint import checkpoint
from a700_eval import setup,signature
from dataclasses import dataclass
from hashlib import sha256
from functools import lru_cache
FAMILY='QSM-ATLAS700-20261217'
FIXSEED=26121781
ARMS=('FD48','FC18')
INDEXHASH='d6214dc51855284f0c54f131769f73a989d4cde98107dd6d145974add1808d09'
PIN={'FD48':'5250adf1c77af7877dd38022c9d2ec259fc212351e09fa7c29f6d5d5b4af3f49',
     'FC18':'d4e9dc37276e10c05dffe79040359855cb89bd2f69c0d68f016730b48579b529',
     'R':'7a5fe15860d36787848edd48477af170cd66854d8c6972cd1ddafa450494ed22'}
def data_table():
    info=load(pin(EXP/'index.json',INDEXHASH))
    pin(HERE/'fixed_index.py',info['code']);pin(WORK/'clean_index.json',info['clean'])
    pin(WORK/'trainval_observations.json',info['data'])
    assert info['plan']==PHASH
    rows={r['id']:r for r in inputs() if r['cohort']=='ATLAS700'}
    assert len(rows)==630
    for r in info['items']:
        a=rows[r['case']];assert a['split']==r['split'] and a['split']in ('train','validation')
        if r['n']:a['region_sha']=r['sha']
    return list(rows.values())
@lru_cache(maxsize=180)
def labels(k,h):
    # read-only mmap, not scores or model inputs
    return np.load(pin(INDEX/(k+'.npy'),h),mmap_mode='r')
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
@lru_cache(maxsize=300)
def pos_for_v4(n,off):
    _,_,starts=core4.sampler.grid((n,n,40),off)
    _,base,_=core4.sampler.grid((n,n,40),(0,0))
    return [np.asarray(core4.sampler.coordinates(st,base,off),dtype='f') for st in starts]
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
    path=OBS/k/VIEWS[vn]/'phi_local_estimated.nii'
    im=nib.load(path)
    fw=c.orient(im,np.ones(3),np.array([0.,0.,1.]))[0]
    obs=fw(np.asarray(im.dataobj,dtype='f'))
    assert obs.shape==m.shape
    def full(a):return a[None,None].astype('f')
    # keep the same spatial grid and per-step random stream across both arms
    return dict(num=a['num'],view=vn,off=off,ab=positive,pos=pos.copy(),pos4=pos_for_v4(n,off)[j].copy(),
          m=full(m),f=full(obs),clean=full(clean*np.float32(a['scale'])),v=vox,b=b,
          truth=full(lab[u]),valid=full(m[u]&real[:,:,None]),roi=roi[None,None],x=x.copy(),y=y.copy())
class FixedDS(Dataset):
    def __init__(self,rows,train,start,length):
        self.train=train;self.start=start;self.length=length
        self.all=[r for r in rows if r['split']==('train' if train else 'validation')]
        self.groups=[[r for r in self.all if ('region_sha'in r)==q]for q in (False,True)]
        assert [len(a)for a in self.groups]==([400,160]if train else [50,20])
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
def batches(rows,train,start,total,workers=3):
    return DataLoader(FixedDS(rows,train,start,total),batch_size=None,shuffle=False,num_workers=workers,
        pin_memory=True,persistent_workers=workers>0,**(dict(prefetch_factor=2)if workers>0 else {}))
def verify_index():
    db=data_table()
    for part in ['train','validation']:
        ls=[a for a in db if a['split']==part and 'region_sha'in a]
        sizes=[max(x[2]for x in candidates(a['id'],a['region_sha'],a['resolution']))for a in ls]
        print(part,len(sizes),np.percentile(sizes,[0,10,50,90,100]),flush=True)
    print('index verified',time.asctime(),flush=True)
if __name__=='__main__':verify_index()
