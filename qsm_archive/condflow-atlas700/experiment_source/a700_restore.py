"""Native field restoration and differentiable D48. All axes LAS, fields in ppm."""
from a700_clean import *
from network_res import components,weight_xy
from signal_forward import make_kernel
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
OBS=WORK/'observations'
VIEWS=('observed','half','repeated')
def zero(layer):
    nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias);return layer
def conv(a,b,k=3,stride=1):return nn.Conv3d(a,b,k,stride,k//2)
class Block(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.f=nn.Sequential(nn.GroupNorm(8,w),nn.SiLU(),conv(w,w),nn.GroupNorm(8,w),nn.SiLU(),conv(w,w))
    def forward(self,x):return x+self.f(x)
class Restore(nn.Module):
    def __init__(self):
        super().__init__()
        w=(32,64,128,256)
        self.enc=nn.ModuleList([nn.Sequential(conv(5 if not i else w[i-1],n,3,1 if i==0 else (2,2,1 if i<3 else 2)),Block(n),Block(n)) for i,n in enumerate(w)])
        self.dec=nn.ModuleList([nn.Sequential(conv(w[i+1]+w[i],w[i]),Block(w[i]),Block(w[i])) for i in (2,1,0)])
        self.out=zero(conv(32,1,1))
        self.native=nn.Sequential(conv(2,8),nn.SiLU(),conv(8,8,1),nn.SiLU(),zero(conv(8,1)))
    def forward(self,f,m,v):
        assert f.shape==m.shape and f.ndim==5
        # Fixed unit, no target or training-set scale at inference.
        native=torch.cat([f*m/.1,m],dim=1)
        small=F.adaptive_avg_pool3d(native,(64,64,40))
        vox=v[:,:,None,None,None].expand(-1,-1,*small.shape[-3:])/3.
        x=torch.cat((small,vox),1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            skips=[]
            for layer in self.enc:
                x=layer(x);skips.append(x)
            for layer,y in zip(self.dec,skips[-2::-1]):
                x=layer(torch.cat([F.interpolate(x,y.shape[-3:],mode='trilinear',align_corners=False),y],1))
            coarse=self.out(x);detail=self.native(native)
        err=F.interpolate(coarse.float(),f.shape[-3:],mode='trilinear',align_corners=False)+detail.float()
        return (f-.1*err)*m
def avg(x,m):
    axes=(-4,-3,-2,-1)
    return (x*m).sum(axes)/m.sum(axes).clamp_min(1.)
def rloss(pred,field,m):
    r=(pred-field)/.1
    l=avg(r.abs(),m).mean()
    g=0.
    for i in (2,3,4):
        n=m.size(i)-1
        g=g+avg(r.diff(dim=i).abs(),m.narrow(i,0,n)*m.narrow(i,1,n)).mean()/3.
    pool=F.avg_pool3d(torch.cat([r*m,m],1),(4,4,2))
    t=torch.arange(-2,3,device=r.device,dtype=torch.float32)
    k=torch.exp(-.5*t.square());k=k/k.sum()
    kg=(k[:,None,None]*k[None,:,None]*k[None,None,:]).view(1,1,5,5,5)
    num,den=F.conv3d(pool,kg.expand(2,1,5,5,5),padding=2,groups=2).chunk(2,1)
    low=avg((num/den.clamp_min(1.e-6)).abs(),pool[:,1:]).mean()
    return torch.stack((l+.5*g+.3*low,l*.1,g*.1,low*.1))
@functools.lru_cache(6)
def kernels(size,space,unit):
    vec=np.array(unit);vec/=np.linalg.norm(vec)
    return make_kernel(size,space,vec)
def dip(x,k,p,inv=False):
    # No circular convolution on a cropped field.
    y=F.pad(x,(*p[2],*p[1],*p[0]))
    h=k/(k.square()+.01) if inv else k
    y=torch.fft.irfftn(torch.fft.rfftn(y,dim=(-3,-2,-1))*h,s=y.shape[-3:],dim=(-3,-2,-1))
    return y[(...,)+tuple(slice(l,l+n) for (l,_),n in zip(p,x.shape[-3:]))]
def normalize(x,m):
    with torch.no_grad():
        mu=avg(x,m)[:,None,None,None,None]
        sd=3.28*avg((x-mu).square(),m).sqrt()
        scale=torch.where(sd>1.e-6,sd,torch.ones_like(sd))
    return scale[:,None,None,None,None]
def get_obs(a,j,rng,train):
    path=OBS/a['id']
    rec=load(path/'done.json'); assert rec['id']==a['num'] and rec['split']==a['split']
    ims=nib.load(path/'support.nii')
    fw,bw,_,_=c.orient(ims,np.ones(3),np.array([0.,0.,1.]))
    if j=='R':views=[VIEWS[rng.integers(3)] if train else VIEWS[0]]
    else:views=['observed',VIEWS[1+rng.integers(2)] if train else 'half']
    f=np.stack([fw(c.array(path/v/'phi_local_estimated.nii')) for v in views])[:,None]
    lab,clean,_,mask=files(a['id'])
    assert np.array_equal(fw(np.asanyarray(ims.dataobj)),mask)
    x,y,pos=patch(a,mask,rng)
    # Supervision tensors are not passed to Restore or used to scale the observations.
    return (f,mask[None,None].astype('f'),clean[None,None]*np.float32(a['scale']),
         lab[np.ix_(x,y)][None,None].astype('f'),np.array(a['vox'],'f'),np.array(a['b'],'f'),pos,x,y)
class Volumes(Dataset):
    def __init__(self,db,j,start=0,train=True,smoke=False):
        self.rows=[a for a in db if a['split']==('train' if train else 'validation') and a['cohort']=='ATLAS700']
        self.j=j;self.start=start;self.train=train;self.smoke=smoke
    def __len__(self):return (LIMIT[self.j]-self.start) if self.train else len(self.rows)
    def __getitem__(self,i):
        r=np.random.default_rng([SEED+74,int(self.train),i+self.start])
        a=self.rows[r.integers(len(self.rows)) if self.train and not self.smoke else i]
        return get_obs(a,self.j,r,self.train)
LIMIT={'R':30000,'J0':20000,'J1':20000}
def loader(db,j,start,tr,smoke=False):
    ds=Volumes(db,j,start,tr,smoke)
    k=0 if smoke else (3 if tr else 1)
    return DataLoader(ds,batch_size=None,num_workers=k,pin_memory=True,persistent_workers=k>0)
