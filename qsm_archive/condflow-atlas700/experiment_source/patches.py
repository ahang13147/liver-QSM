"""D48 protocol shared with the new sampler. All acquired z planes, no z reflection or interpolation."""
from network_res import *
from functools import lru_cache
import itertools
OFF=((0,0),(24,0),(0,24),(24,24))
def pads(n,shift):
    if n<64:
        raise ValueError('in-plane size must be >=64')
    return shift,(-(n+shift-64))%48
def grid(shape,off):
    xy=[pads(n,d) for n,d in zip(shape[:2],off)]
    dims=[n+l+r for n,(l,r) in zip(shape,xy)]
    assert shape[2]%8==0
    starts=list(itertools.product(*(range(0,n-63,48) for n in dims)))
    return xy+[(0,0)],dims+[shape[2]],starts
def coords(start,shape,off):
    p=[a-d for a,d in zip(start,off)]
    rel=[(v%48)/48 for v in p]
    absolute=[max(0.,min(1.,v/(n-64))) if n>64 else 0. for v,n in zip(p,shape)]
    return np.array([*rel,0.,*absolute,0.],dtype='f')
@lru_cache(maxsize=66)
def patch_index(n,off):
    pad,_,starts=grid((n,n,40),off)
    return [(np.clip(np.arange(x-off[0],x-off[0]+64),0,n-1),np.clip(np.arange(y-off[1],y-off[1]+64),0,n-1),coords((x,y),(n,n,40),off)) for x,y in starts]
@lru_cache(maxsize=90)
def components_for(name):
    src=CACHE/name
    return tuple(np.load(src/(f+'.npy'),mmap_mode='r',allow_pickle=False) for f in ('target','field','tkd','mask'))
class Stream(torch.utils.data.Dataset):
    def __init__(self,entries,train=True,offset=0):
        self.subset=[r for r in entries if r['split']==('train' if train else 'validation')]
        self.train=train;self.offset=offset
        if self.train:
            self.buckets=[[] for _ in range(5)]
            for info in self.subset:
                n=info['resolution']
                ix=0 if n==120 else (1 if n==240 and info['cohort']!='v4_historical500' else (2 if n==240 else (4 if info['source']=='dicom' else 3)))
                self.buckets[ix].append(info)
            assert list(map(len,self.buckets))==[88,296,450,199,16]
    def __len__(self):return NN*8-self.offset if self.train else len(self.subset)
    def __getitem__(self,i):
        j=i+self.offset
        rng=np.random.default_rng([SEED,0 if self.train else 1,j])
        if self.train:
            group=self.buckets[int(np.searchsorted([.16,.40,.60,.92],rng.random()))]
            a=group[int(rng.integers(len(group)))]
        else:a=self.subset[i]
        n=a['resolution'];off=OFF[int(rng.integers(4))]
        choices=patch_index(n,off)
        arrays=components_for(a['id'])
        best=-1;bestn=0
        for l in rng.permutation(len(choices)):
            x,y,pos=choices[l];idx=np.ix_(x,y)
            ok=int(arrays[3][idx].sum())
            if ok>best:best=ok;bestn=l
            if ok>=.17*64*64*40:break
        if best<20:raise ValueError(a['id'])
        x,y,pos=choices[bestn]; idx=np.ix_(x,y)
        parts=np.stack([ar[idx] for ar in arrays]).astype('f',copy=False)
        parts[0]*=parts[3]/a['scale']
        return torch.from_numpy(parts),torch.from_numpy(pos),torch.tensor(a['vox'],dtype=torch.float32),torch.tensor(a['b'],dtype=torch.float32)
