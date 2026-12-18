"""Native-volume C sampler. The caller supplies LAS arrays and B0 in voxel axes.
The 3-D TKD and FC18 correction both see the full acquired volume.
"""
import numpy as np

def depth_sampler(net,lf,mask,vox,b0,tkd,rollout,reliability,offsets):
    f,g,scale=tkd(lf,mask,vox,b0)
    n=f.shape[-1]
    if not np.any(f):
        return np.zeros_like(f)
    # Preserve every measured plane. The training sampler needs multiples of eight.
    L=min(64,((n+7)//8)*8)
    left=max(0,L-n)//2
    if n<L:
        pad=((0,0),(0,0),(left,L-n-left))
        f,g=[np.pad(x,pad,mode='edge') for x in (f,g)]
    count=1+int(np.ceil((f.shape[-1]-L)/40))
    starts=np.linspace(0,f.shape[-1]-L,count).round().astype(int)
    out=np.zeros(f.shape,np.float64)
    den=np.zeros(f.shape,np.float64)
    z=np.arange(L)+.5
    for k in starts:
        s=np.s_[:,:,k:k+L]
        w=np.ones(L,dtype=np.float64)
        if k>0:w*=np.sin(.5*np.pi*np.minimum(1.,z/20.))**2
        if k+L<f.shape[-1]:w*=np.sin(.5*np.pi*np.minimum(1.,(L-z)/20.))**2
        for seed,offset in enumerate(offsets):
            y=rollout(net,f[s],g[s],vox,offset,seed)
            weight=reliability(f[s].shape,offset)*w
            out[s]+=weight*y
            den[s]+=weight
    if den.min()<=0:raise RuntimeError("Uncovered output")
    out=out*(scale/den)
    return np.where(mask,out[:,:,left:left+n],0.).astype('f')
