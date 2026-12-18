"""Voxel axes and operators in native physical units."""
import numpy as np
import nibabel as nib
import itertools
from functools import lru_cache
from scipy import fft
def orient(ref,vox,b):
    ori=nib.orientations
    a=ori.io_orientation(ref.affine);t=ori.axcodes2ornt(tuple('LAS'))
    fw=ori.ornt_transform(a,t);bw=ori.ornt_transform(t,a)
    assert int(fw[2,0])==2
    perm=ori.inv_ornt_aff(fw,ref.shape[:3])[:3,:3].T
    return ((lambda x:np.ascontiguousarray(ori.apply_orientation(x,fw))),
        (lambda x:np.ascontiguousarray(ori.apply_orientation(x,bw))),abs(perm)@vox,perm@b)

def kernel(shape,vox,b):
    a,c,d=[fn(n,d=v).astype('f') for n,v,fn in zip(shape,vox,[fft.fftfreq,fft.fftfreq,fft.rfftfreq])]
    x,y,z=a[:,None,None],c[None,:,None],d[None,None,:]
    u=np.asarray(b,'f');u=u/np.linalg.norm(u)
    k=np.float32(1/3)-(u[0]*x+u[1]*y+u[2]*z)**2/np.maximum(x*x+y*y+z*z,np.float32(1.e-15))
    k[0,0,0]=0.
    return k

def native_tkd(field,m,vox,b):
    """Global LF only. No truth, additional acquisitions or reference anatomy."""
    assert field.shape==m.shape and np.all(np.isfinite(field[m]))
    scale=float(np.std(field[m],dtype='d'))*3.28
    if scale<=1.e-6:
        if np.any(field[m]):scale=max(float(np.max(np.abs(field[m]))),1.e-6)
        else:scale=1.
    f=np.where(m,field/scale,0.).astype('f')
    size=[fft.next_fast_len(n+2*int(np.ceil(w/v))) for n,v,w in zip(f.shape,vox,(30.,30.,48.))]
    pads=[((s-n)//2,(s-n+1)//2) for s,n in zip(size,f.shape)]
    k=kernel(size,vox,b)
    p=fft.rfftn(np.pad(f,pads),workers=1)
    p*=k/(k*k+np.float32(.01))
    q=fft.irfftn(p,s=size,workers=1,overwrite_x=True)
    g=np.ascontiguousarray(q[tuple(slice(l,l+n) for (l,_),n in zip(pads,f.shape))])
    return f,g,scale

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
