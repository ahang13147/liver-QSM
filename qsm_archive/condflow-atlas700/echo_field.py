"""Multi-echo water/fat fit and physical RESHARP on the native array."""
from pathlib import Path
import argparse,time,math,json
import torch,nibabel as nib,numpy as np
from scipy import ndimage as ndi
from skimage.restoration import unwrap_phase

PI=math.pi
PEAKS=(-3.8,-3.4,-2.6,-1.94,-.39,.6)
WEIGHTS=(.087,.693,.128,.004,.039,.048)
class Profile:
    def __init__(self,te,cf,device='cuda',dt=None):
        self.device=device
        self.dt=float(dt or np.median(np.diff(te)))
        self.te=torch.as_tensor(te,device=device,dtype=torch.float32)
        self.t=(self.te-self.te[0])/self.dt
        self.hz=cf*1.e-6
        self.period=1./(self.hz*self.dt)
        phases=self.ten(PEAKS);mass=self.ten(WEIGHTS);mass/=mass.sum()
        self.fat=(torch.exp(2j*PI*self.hz*self.te[:,None]*phases)*mass).sum(-1)
        self.g=torch.arange(64,device=self.device)/64-.5
        self.r,self.z=[x.ravel() for x in torch.meshgrid(self.ten([22,90,240,520,850])*self.dt,self.ten([0.,.15,.37,.58,.80,1.]),indexing='ij')]
        b=torch.exp(-self.r[:,None]*self.t)*(1+self.z[:,None]*(self.fat-1))
        b=b/torch.linalg.vector_norm(b,dim=-1,keepdim=True)
        self.bmod=b.abs().T.contiguous()
        bank=b[:,None]*torch.exp(-2j*PI*self.g[:,None]*self.t).conj()
        self.bank=bank.reshape(-1,len(te)).conj().T.contiguous().resolve_conj()
    def ten(self,a):return torch.as_tensor(a,dtype=torch.float32,device=self.device)
    def start_weights(self,y,bad,reliable):
        if not reliable:return torch.ones_like(y.real)
        a=y.abs()
        return (~bad).float()*a.square()/(a.square()+(.055*a.amax(1,keepdim=True)).square()+1.e-20)
    @staticmethod
    def huber(w,y,yh):
        # Circular discrepancy is only used after a multi-peak fit. Do not penalize magnitude twice.
        d=(y/(y.abs()+1e-12)-yh/(yh.abs()+1e-12)).abs()
        return w*(.52/d.clamp_min(.52)).clamp_min(.15)
    def profile(self,y,w,p):
        f,r,z=p.unbind(-1)
        b=torch.exp((2j*PI*f-r)[...,None]*self.t)*(1+z[...,None]*(self.fat-1))
        if p.ndim==3:w=w[:,None,:];y=y[:,None,:]
        norm=b.abs().square().sum(-1).clamp_min(.001)
        q=(w*y*b.conj()).sum(-1);qm=q.abs()
        vm=((1-w)*y.abs()*b.abs()).sum(-1)
        a=(qm+vm)/norm
        direction=torch.where(qm>1.e-13,q/qm.clamp_min(1.e-14),torch.ones_like(q))
        yh=(a*direction)[...,None]*b
        loss=(w*(y-yh).abs().square()+(1-w)*(y.abs()-yh.abs()).square()).sum(-1)
        return loss,yh
    def grid(self,y,w,anchor=None,strength=None):
        n=len(y);ar=torch.arange(n,device=self.device)
        u=((y*w)@self.bank).abs().reshape(n,-1,len(self.g))
        v=((y.abs()*(1-w))@self.bmod)
        u.add_(v[:,:,None]);u.square_()
        vals,cr=u.max(1)
        if anchor is None:diff=self.g[None,:].expand(n,-1)
        else:
            diff=self.g[None,:]-anchor[:,None];diff-=diff.round()
            vals=vals-strength[:,None]*(diff/.22).square()
        i=vals.argmax(-1);j=cr[ar,i]
        af=diff[ar,i] if anchor is None else anchor+diff[ar,i]
        p=torch.stack((af,self.r[j],self.z[j]),-1)
        away=(self.g[None,:]-self.g[i][:,None]).abs()
        alt=vals.masked_fill((away<.105)|(away>.895),-1e10).amax(-1)
        return p,(vals[ar,i]-alt).clamp_min(0)
    def refine(self,y,w,p,anchor=None,strength=None,niter=5):
        # Bounded variable-projection coordinate steps with quadratic sub-grid refinement.
        steps=[.020,105*self.dt,.138]
        limits=[(-8.,8.),(0.,1200.*self.dt),(0.,1.)]
        ar=torch.arange(len(p),device=self.device)
        for i in range(niter):
            for ax in (0,2,1):
                dx=steps[ax]*(.61**i)
                # Evaluate the true nonuniform time samples, including the first phase time.
                pts=p[:,None,:].repeat(1,3,1)
                pts[:,0,ax]-=dx;pts[:,2,ax]+=dx
                # Slightly overstep amplitude/R boundaries to fit the local parabola, then project.
                cost,_=self.profile(y,w,pts)
                if anchor is not None and ax==0:cost+=strength[:,None]*((pts[...,0]-anchor[:,None])/.22)**2
                l,c,r=cost.unbind(-1);den=l+r-2*c
                step=torch.where(den>2.e-8,((l-r)/(2*den.clamp_min(1.e-8))).clamp(-1.,1.),cost.argmin(-1).float()-1.)
                p[:,ax]=(p[:,ax]+step*dx).clamp(*limits[ax])
        return p
    @torch.no_grad()
    def solve(self,y,bad,reliable,anchor=None,phaseprior=None,quick=False):
        scale=torch.linalg.vector_norm(y,dim=-1,keepdim=True).clamp_min(1e-12)
        y=y/scale;w0=self.start_weights(y,bad,reliable)
        w=w0 if phaseprior is None else phaseprior
        n=w.sum(1)
        # Same prior for all arms; only likelihood and the resulting local confidence differ.
        strength=.007+.10*((3.6-n).clamp(min=0.)/3.6)**2
        p,gap=self.grid(y,w,anchor,strength)
        p=self.refine(y,w,p,anchor,strength,2 if quick else 6)
        cost,pred=self.profile(y,w,p)
        if reliable:
            w=self.huber(w0,y,pred)
            if not quick:
                p=self.refine(y,w,p,anchor,strength,4)
                cost,pred=self.profile(y,w,p)
        nr=w.sum(1)
        conf=(nr/3.7).clamp(0,1)*(.25+.75*(gap/.055).clamp(0.,1.))/(1+(cost.sqrt()/.23)**2)
        if anchor is not None:
            # A single untrusted phase cannot specify frequency. Shrink under-identified fits smoothly.
            blend=((nr-1.)/1.5).clamp(0.,1.)
            p[:,0]=blend*p[:,0]+(1-blend)*anchor
            cost,pred=self.profile(y,w,p)
        return dict(p=p,conf=conf,gap=gap,cost=cost.clamp_min(0).sqrt(),pred=pred*scale,w=w)
    def synth_at(self,p,pred,te):
        # Map the analytic amplitudes back to arbitrary TE, relative to the first available echo.
        f,r,z=p.unbind(-1);dt=(te-self.te[0])/self.dt
        c=(torch.exp(2j*PI*self.hz*te*self.ten(PEAKS))*(self.ten(WEIGHTS)/sum(WEIGHTS))).sum()
        first=1+z*(self.fat[0]-1)
        return (pred[:,0]/first)*torch.exp((2j*PI*f-r)*dt)*(1+z*(c-1))
class Coherent(Profile):
    @torch.no_grad()
    def constrained(self,y,w,center,z0,q):
        yn=y/torch.linalg.vector_norm(y,dim=1,keepdim=True).clamp_min(1e-12)
        n=len(y);ar=torch.arange(n,device=self.device)
        # Unitless cost is SSE over total signal energy. Frequency is in cycles per median echo spacing.
        strength=.007+.31*(1.-q)**2
        alpha=.14*(1.-q)**2
        u=((yn*w)@self.bank).abs().reshape(n,-1,len(self.g))
        v=((yn.abs()*(1-w))@self.bmod)
        u.add_(v[:,:,None]);u.square_()
        u-=(alpha[:,None]*(self.z[None,:]-z0[:,None])**2)[:,:,None]
        vals,cr=u.max(1)
        diff=self.g[None,:]-center[:,None];diff-=diff.round()
        vals-=strength[:,None]*(diff/.22)**2
        i=vals.argmax(-1);j=cr[ar,i]
        p=torch.stack((center+diff[ar,i],self.r[j],self.z[j]),-1)
        for rep in range(7):
            for ax in (0,2,1):
                step=[.022,110*self.dt,.145][ax]*(.61**rep)
                low,high=[(-8.,8.),(0.,1200*self.dt),(0.,1.)][ax]
                pts=p[:,None,:].repeat(1,3,1)
                pts[:,0,ax]-=step;pts[:,2,ax]+=step
                cost,_=self.profile(yn,w,pts)
                if ax==0:cost+=strength[:,None]*((pts[...,0]-center[:,None])/.22)**2
                if ax==2:cost+=alpha[:,None]*(pts[...,2]-z0[:,None])**2
                l,c,r=cost.unbind(-1);den=l+r-2*c
                update=torch.where(den>2e-8,((l-r)/(2*den.clamp_min(1e-8))).clamp(-1.,1.),cost.argmin(-1).float()-1)
                p[:,ax]=(p[:,ax]+step*update).clamp(low,high)
        e,_=self.profile(yn,w,p)
        return p,e.sqrt()

def consensus(m,vox,f,z,q):
    # Iteratively reweighted local estimates. All distances in mm. Use high-confidence measurements to disambiguate nearby low-confidence fits.
    w=.012+q*q
    def smooth(v,wt,s):
        den=blur3(vecmap(m,wt),vox,s)[m]
        return blur3(vecmap(m,v*wt),vox,s)[m]/den.clip(1.e-12)
    fc=smooth(f,w,5.5);zc=smooth(z,w,5.5)
    for s in (4.,3.,2.35):
        wf=w/(1+((f-fc)/.130)**2)
        zc=smooth(z,wf/(1+((z-zc)/.32)**2),s)
        fc=smooth(f,wf,s)
    return fc,zc
def vecmap(m,v):
    a=np.zeros(m.shape+v.shape[1:],v.dtype);a[m]=v;return a

def blur3(a,vox,mm):
    return ndi.gaussian_filter(a,mm/vox,mode='constant',truncate=3.)

def spatial(freq,conf,m,vox,graph):
    if graph is None:
        # Integer cycles on the observed frequency, no oracle offsets.
        vol=vecmap(m,freq)
        un=unwrap_phase(np.ma.array((2*np.pi*vol).astype('d'),mask=~m),rng=1423)
        delta=np.rint(un.data[m]/(2*np.pi)-freq)
        delta-=np.rint(np.median(delta))
        f=freq+delta.astype('f')
    else:f=freq+np.rint(graph-freq)
    def local(w,a,s):
        den=blur3(vecmap(m,w),vox,s)[m]
        return blur3(vecmap(m,w*a),vox,s)[m]/np.maximum(den,1.e-7)
    w=conf**2+.025
    loc=local(w,f,3.4)
    # Gradient-preserving robust center, used to rank branches, not as the final field.
    f+=np.rint(loc-f)
    loc=local(w/(1+((f-loc)/.155)**2),f,2.5)
    if graph is not None:
        diff=graph-loc;diff-=np.rint(diff)
        loc+=.20*diff
    return loc.astype('f')

def gridpass(y,flags,bank,reliable,anchor=None,prior=None):
    sink={}
    keep=('p','conf','w','gap','cost')
    for j in range(0,len(y),16384):
        idx=slice(j,j+16384)
        def cv(a):return torch.as_tensor(a[idx],device=bank.device) if a is not None else None
        res=bank.solve(cv(y),cv(flags),reliable,cv(anchor),cv(prior),quick=anchor is None)
        for h in keep:sink.setdefault(h,[]).append(res[h].cpu().numpy())
    return {h:np.concatenate(v,axis=0) for h,v in sink.items()}
def flag_phase(ph):
    zero=ph< -3.1419
    fl=zero & (ndi.convolve(zero.astype('u1'),np.ones((3,3,1,1),'u1'),mode='constant')>=3)
    return fl
def physical_sphere_kernel(voxel_size_mm, radius_mm, subsamples=10):
    """Volume fractions of voxel cells inside a physical sphere, normalized.

    Symmetric midpoint quadrature renders partial cells. No forced two-voxel
    radius and no axis-dependent ellipsoid. Rendering remains a discretization
    of the mean-value operator; its moments and support are logged.
    """
    vox = np.asarray(voxel_size_mm, dtype=float)
    if not np.isfinite(radius_mm) or radius_mm <= 0 or subsamples < 2:
        raise ValueError("Positive sphere radius and subsamples >=2 required")
    if radius_mm < max(vox):
        raise ValueError("Radius must span at least one voxel center on every axis")
    half = np.ceil(radius_mm / vox + 0.5).astype(int)
    coords = [np.arange(-n, n + 1) * h for n, h in zip(half, vox)]
    xyz = np.stack(np.meshgrid(*coords, indexing="ij"), axis=-1)
    nearest = np.maximum(np.abs(xyz) - vox / 2, 0)
    furthest = np.abs(xyz) + vox / 2
    inside = np.sum(furthest**2, axis=-1) <= radius_mm**2
    maybe = np.sum(nearest**2, axis=-1) < radius_mm**2
    kernel = inside.astype(float)
    q = (np.arange(subsamples) + .5) / subsamples - .5
    sub = np.stack(np.meshgrid(q, q, q, indexing="ij"), axis=-1).reshape(-1, 3) * vox
    for index in np.argwhere(maybe & ~inside):
        key = tuple(index)
        kernel[key] = np.mean(np.sum((sub + xyz[key])**2, axis=-1) <= radius_mm**2)
    kernel = .5 * (kernel + kernel[::-1, ::-1, ::-1])
    kernel /= kernel.sum()
    support = kernel > 0
    moment = np.sum(kernel[..., None] * xyz**2, axis=(0, 1, 2))
    info = {"radius_mm": float(radius_mm), "subsamples_per_axis": int(subsamples),
            "kernel_shape": list(kernel.shape), "support_voxels": int(support.sum()),
            "center_weight": float(kernel[tuple(half)]),
            "second_moments_mm2": moment.tolist(),
            "second_moment_anisotropy_ratio": float(moment.max() / moment.min()),
            "support_center_max_distance_mm": float(np.sqrt(np.sum(xyz[support]**2, axis=-1)).max()),
            "erosion_rule": "all positive kernel footprint samples must be measured tissue",
            "discretization_caution": "Fractional-voxel rendering does not exactly annihilate every sampled harmonic function on an anisotropic grid"}
    return kernel, info
class RS:
    def __init__(self,mask,vox,radius=4.,reg=1.e-4):
        self.reg=reg
        ker,_=physical_sphere_kernel(vox,radius,10);self.shape=mask.shape
        # Integer support count erosion via exact-to-roundoff convolution.
        filt=np.zeros(mask.shape,dtype='f8')
        idx=np.ix_(*[(np.arange(n)-n//2)%m for n,m in zip(ker.shape,self.shape)])
        filt[idx]=(ker>0).astype('f8')
        import scipy.signal as sg
        pads=tuple((i//2,i//2) for i in ker.shape)
        arr=torch.as_tensor(np.pad(mask,pads),dtype=torch.float64,device='cpu');active=ker>0
        filt=np.zeros(tuple(arr.shape),'f8');filt[np.ix_(*[(np.arange(n)-n//2)%m for n,m in zip(ker.shape,arr.shape)])]=active
        val=torch.fft.irfftn(torch.fft.rfftn(arr)*torch.fft.rfftn(torch.as_tensor(filt,device='cpu')).real,s=arr.shape)
        valid=val[tuple(slice(a,a+n) for (a,_),n in zip(pads,mask.shape))]>active.sum()-.5
        self.valid=valid.cpu().numpy();assert not (self.valid&~mask).any() and self.valid.any()
        self.E=valid.double().contiguous()
        grid=np.zeros(self.shape,'f8');grid[idx]=ker
        self.C=1.-torch.fft.rfftn(torch.as_tensor(grid,device='cpu')).real.contiguous()
        self.C2=self.C.square()
    def conv(self,x,k):return torch.fft.irfftn(torch.fft.rfftn(x)*k,s=self.shape)
    @torch.inference_mode()
    def apply(self,y):
        start=time.monotonic()
        e=self.E;c=self.C;reg=self.reg
        y=torch.as_tensor(np.asarray(y,order='C'),device='cpu',dtype=torch.float64)
        rhs=e*self.conv(y,c);b=self.conv(rhs,c);bn=torch.linalg.vector_norm(b).clamp_min(1.e-16)
        assert bn.item()>1.e-13
        x=torch.zeros_like(rhs);r=rhs.clone();p=r.clone()
        rr=r.square().sum();rr0=rr.clone()
        for it in range(1,4001):
            ap=e*self.conv(p,self.C2)+reg*p
            alpha=rr/(p*ap).sum()
            x.add_(alpha*p)
            r.sub_(alpha*ap);rn=r.square().sum()
            if it%20==0 and (rn<rr0*1.e-12).item():
                res=self.conv(e*x,c)
                err=(self.conv(e*self.conv(res,c),c)+reg*res-b)
                rel=float(torch.linalg.vector_norm(err)/bn)
                if rel<=5.e-7:break
            p=r+p*(rn/rr);rr=rn
        else:raise RuntimeError('RESHARP failed true residual')
        z=(res*e).float().cpu().numpy()
        assert np.isfinite(z).all()
        return z,dict(iterations=it,normal_rel=rel,seconds=time.monotonic()-start)

def fit(y,flags,m,vox,te,hz,graph_hz=None,device='cpu'):
    if not (np.isfinite(y).all() and np.all(np.linalg.norm(y,axis=1)>0)):
        raise ValueError('Use a valid signal mask with finite nonzero multi-echo data')
    if not (len(te)>=4 and np.all(np.diff(te)>0) and hz>0):
        raise ValueError('Need at least four increasing TEs and positive center frequency')
    bank=Coherent(te,hz,device)
    graph=None if graph_hz is None else np.asarray(graph_hz,dtype='f')*bank.dt
    a=gridpass(y,flags,bank,True)
    anchor=spatial(a['p'][:,0].copy(),a['conf'],m,vox,graph)
    sol=gridpass(y,flags,bank,True,anchor,a['w'])
    f=sol['p'][:,0];z=sol['p'][:,2];w=sol['w']
    q=np.clip(sol['conf']/.70,0,1)*np.clip((w.sum(-1)-1.5)/2.25,0,1)
    fc,zc=consensus(m,vox,f,z,q)
    idx=np.flatnonzero(q<.95)
    out=f.copy();frac=z.copy()
    for j in range(0,len(idx),8192):
        sl=idx[j:j+8192]
        t=lambda a:torch.as_tensor(a[sl],device=device)
        pp,_=bank.constrained(t(y),t(w),t(fc),t(zc),t(q))
        p=pp.cpu().numpy();s=np.clip(.95-q[sl],0.,.6)/.6;blend=s*s*(3.-2.*s)
        out[sl]+=blend*(p[:,0]-f[sl])
        frac[sl]+=blend*(p[:,2]-z[sl])
    return vecmap(m,out*bank.period),frac

def resharp(field,m,vox):
    op=RS(m,vox)
    valid=op.valid & ndi.binary_erosion(m,iterations=2)
    if not valid.any():raise ValueError('No valid voxels after erosion')
    lf,meta=op.apply(field);lf[~valid]=0.
    return lf,valid,meta

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mask',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mag',type=Path)
    p.add_argument('--phase',type=Path)
    p.add_argument('--initial-hz',type=Path)
    p.add_argument('--total-ppm',type=Path)
    p.add_argument('--te-ms',nargs='+',type=float)
    p.add_argument('--frequency-hz',type=float)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--flag-floor',action='store_true',help='Flag clustered phase values below -3.1419 rad for affected DICOM conversions')
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    ref=nib.load(args.mask)
    def arr(path):
        a=nib.load(path)
        if a.shape[:3]!=ref.shape or not np.allclose(a.affine,ref.affine,rtol=0,atol=2.e-4):raise ValueError('Header mismatch')
        return np.asarray(a.dataobj,dtype='f')
    m=arr(args.mask)>.5;v=nib.affines.voxel_sizes(ref.affine)
    if m.ndim!=3 or not m.any():raise ValueError('Expected nonempty 3D mask')
    if args.total_ppm:
        field=arr(args.total_ppm)
        if field.shape!=m.shape or not np.isfinite(field[m]).all():raise ValueError('Invalid total field')
        field=np.where(m,field,0.)
    else:
        if not (args.te_ms and args.mag and args.phase and args.frequency_hz):
            p.error('Provide magnitude, radians, echo times and center frequency, or a total field in ppm')
        mag,ph=arr(args.mag),arr(args.phase)
        if mag.shape!=ph.shape or ph.shape!=m.shape+(len(args.te_ms),):raise ValueError('Echo/volume mismatch')
        flags=flag_phase(ph)[m] if args.flag_floor else np.zeros_like(ph[m],dtype=bool)
        graph=arr(args.initial_hz)[m] if args.initial_hz else None
        field,_=fit((mag[m]*np.exp(1j*ph[m])).astype('complex64'),flags,m,v,np.asarray(args.te_ms)*.001,args.frequency_hz,graph,args.device)
    lf,valid,info=resharp(field,m,v)
    args.out.mkdir(exist_ok=True,parents=True)
    for key,data in [('field',lf),('valid',valid.astype('u1')),('total',field)]:
        f=args.out/(key+'.nii')
        if f.exists():raise FileExistsError(f)
        im=nib.Nifti1Image(data,ref.affine,header=ref.header.copy())
        im.set_data_dtype(data.dtype);nib.save(im,f)
    print(json.dumps(info))
if __name__=='__main__':main()
