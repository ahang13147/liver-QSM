"""Spatial grid, matched-noise construction and original-v4 velocity integration."""
from itertools import product
import numpy as np
import torch

WINDOW = (64, 64, 64)
STRIDE = (48, 48, 48)
OFFSETS = ((0, 0), (24, 0), (0, 24), (24, 24))
ARMS = ('A_regular_equal','B_regular_center','C_shift_equal','D_shift_center')

def padding(n, off=0):
    if n < 64:
        if off:raise ValueError("Shift is only defined on in-plane dimensions >=64")
        return (64-n)//2,64-n-(64-n)//2
    return off, (-(n+off-64)) % 48

def grid(shape, offset):
    pads=tuple(padding(n,o) for n,o in zip(shape,(*offset,0)))
    size=tuple(n+l+r for n,(l,r) in zip(shape,pads))
    starts=list(product(*(range(0,n-63,48) for n in size)))
    return pads,size,starts

def taper():
    d=np.minimum(np.arange(64)+.5,63.5-np.arange(64))
    a=np.sin(.5*np.pi*np.minimum(d/16.,1.))**2
    return (a[:,None]*a[None,:]).astype('float32')

def reliability(shape,offset):
    pads,sz,starts=grid(shape,offset)
    strength=np.zeros(sz[:2],np.float32)
    w=taper()
    for x,y,_ in starts:
        area=strength[x:x+64,y:y+64]
        np.maximum(area,w,out=area)
    return strength[pads[0][0]:pads[0][0]+shape[0],pads[1][0]:pads[1][0]+shape[1],None]

def coordinates(st,base_shape,offset):
    p=(st[0]-offset[0],st[1]-offset[1],st[2])
    rel=[(v%48)/48 for v in p]
    absolute=[max(0.,min(1.,v/(n-64))) if n>64 else 0. for v,n in zip(p,base_shape)]
    return (*rel,*absolute)

def noise(base_shape,size,offset,seed,phase,device):
    # Draw the original padded noise in exactly the order used by the stock sampler.
    original=torch.randn(*base_shape,device=device)
    if offset==(0,0):return original
    halo=torch.Generator(device=device)
    halo.manual_seed(4790001+phase*100+seed)
    extended=torch.randn(base_shape[0]+48,base_shape[1]+48,base_shape[2],generator=halo,device=device)
    extended[24:24+base_shape[0],24:24+base_shape[1],:]=original
    x,y=24-offset[0],24-offset[1]
    return extended[x:x+size[0],y:y+size[1],:].contiguous()
