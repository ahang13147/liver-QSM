"""The C flow objective and FC18 differentiable sampling objective."""
import numpy as np,math,functools,torch
from scipy.fft import next_fast_len
from torch.utils.checkpoint import checkpoint
from models import *
from hashlib import sha256
def dip_kernel(shape,vox,b):
    dim=[-3,-2,-1];freq=[];u=b/b.norm(dim=1,keepdim=True).clamp(min=1.e-8)
    for j,n in enumerate(shape):
        spec=[1]*5;spec[dim[j]]=-1
        freq.append(torch.fft.fftfreq(n,device=vox.device).reshape(spec)/vox[:,j,None,None,None,None])
    k=sum(x.square() for x in freq)
    d=sum(x*u[:,j,None,None,None,None] for j,x in enumerate(freq))
    return (1./3-d.square()/k.clamp_min(1e-15))*(k!=0)

def masked(err,w):
    return (err*w).sum((1,2,3,4))/w.expand_as(err).sum((1,2,3,4)).clamp(min=1.e-6)

def components(pred,target,x,chi,m,sig,weight,vox,b):
    # FP32 throughout. Padding in the FFT of a tapered prediction error does not enlarge the label.
    dev=x.device;w=weight_xy(x.shape[2],dev); use=m*w
    main=masked((pred-target).abs(),(.025+.975*m)*(.10+.90*w))
    main=(main*weight.flatten()).mean()
    e=(x-sig*pred)-chi
    gate=(sig.flatten()<=.7).float()
    mean=lambda v:(v*gate).sum()/gate.sum().clamp(min=1.)
    loss0=mean(masked(e.abs(),use))
    grad=0.; edge=0.
    for j in range(3):
        axis=j+2
        wa=use.narrow(axis,0,use.shape[axis]-1)
        wb=use.narrow(axis,1,use.shape[axis]-1)
        wa=torch.minimum(wa,wb)
        delta=torch.diff(e,dim=axis).abs()
        importance=(1./vox[:,j]).clamp(.35,1.5)
        targetgrad=torch.diff(chi,dim=axis).abs()
        # Bounded soft edge emphasis only for the loss, never an input.
        hard=wa*targetgrad.clamp(max=1.)
        grad=grad+mean(masked(delta,wa)*importance)/3.
        edge=edge+mean(masked(delta,hard)*importance)/3.
    err=F.pad(e*use,(8,8,8,8,8,8))
    d=dip_kernel(err.shape[-3:],vox,b)
    spectrum=torch.fft.fftn(err,dim=(-3,-2,-1),norm='ortho')
    # With prediction equal to the target this is exactly zero. D applies to prediction error
    # with equal exterior on both sides. No whole-field target is compared to a periodic crop.
    field=torch.fft.ifftn(spectrum*d,dim=(-3,-2,-1),norm='ortho').real[:,:,8:-8,8:-8,8:-8]
    physics=mean(masked(field.abs(),use))
    cone=mean(masked(spectrum.abs(),(d.abs()<.05).float()))
    loss=main+.2*loss0+.5*grad+.25*edge+.3*physics+.10*cone
    return torch.stack([loss,main,loss0,grad,edge,physics,cone])

def flow_loss(model,batch,gen):
    block,pos,space,b=batch
    chi,field,tkd,mask=block.split(1,dim=1)
    noise=torch.randn(chi.shape,dtype=torch.float32,device=chi.device,generator=gen)
    t=torch.randint(0,1000,(len(chi),),device=chi.device,generator=gen)
    sig=(t.float()+1).view(-1,1,1,1,1)/1000
    x=(1-sig)*chi+sig*noise
    weight=2/(math.pi*(1.-2*sig+2*sig.square()))
    pred=model(torch.cat((x,field,tkd),1),t,pos,space)
    return components(pred,noise-chi,x,chi,mask,sig,weight,space,b)

def make_kernel(shape,spacing,b0):
    # Pad laterally by at least 30 mm, superior/inferior by 48 mm along slab axis.
    padded=[next_fast_len(n+2*int(np.ceil(mm/s))) for n,s,mm in zip(shape,spacing,(30,30,48))]
    pads=[((size-n)//2,(size-n+1)//2) for size,n in zip(padded,shape)]
    a,b,c=[fn(n,d=float(s),device='cuda') for fn,n,s in zip(
        (torch.fft.fftfreq,torch.fft.fftfreq,torch.fft.rfftfreq),padded,spacing)]
    x,y,z=a[:,None,None],b[None,:,None],c[None,None,:]
    k=1/3-(x*b0[0]+y*b0[1]+z*b0[2]).square()/(x*x+y*y+z*z).clamp_min(1e-15)
    k[0,0,0]=0.
    return k,pads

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

def digest(net):
    h=sha256()
    for k,v in sorted(net.state_dict().items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def move1(d):
    return {k:(v.cuda(non_blocking=True) if isinstance(v,torch.Tensor)and k not in ('b',)else v)for k,v in d.items()}

def prep(arm,f,m,d):
    # One D48 tile, aligned to the same native tissue and acquisition as the evaluation sampler.
    v=d['v'];b=d['b'].numpy();x=d['x'][:,None];y=d['y'][None,:]
    crop=lambda u:u[:,:,x,y,:]
    scale=normalize(f,m)
    q=f/scale
    assert arm=='FC18'
    k,p=kernels(tuple(q.shape[-3:]),tuple(d['vtuple']),tuple(b.tolist()))
    h=crop(q);tkd=crop(dip(q,k,p,True));pos=d['pos']
    return h,tkd,scale,pos[None],v[None]

TIMES=torch.linspace(999,0,11).round().long().tolist()
def sample_patch(arm,model,items,seed):
    h,tkd,scale,pos,v=items
    condition=torch.cat([h,tkd],1)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    def noise():
        r=torch.randn(1,1,64,64,64,device='cuda',generator=gen)
        return r[...,12:52].contiguous()
    def velocity(x,c,t):
        mi=torch.cat((x,c),1)
        return model(mi,t,pos,v)
    x=noise();i=0;back=False
    while i<10:
        now=(TIMES[i]+1)*.001;nxt=(TIMES[i+1]+1)*.001 if i<9 else 0.
        t=torch.full((1,),TIMES[i],device='cuda',dtype=torch.long)
        if torch.is_grad_enabled():
            vel=checkpoint(velocity,x,condition,t,use_reentrant=False,preserve_rng_state=False)
        else:vel=velocity(x,condition,t)
        x=x+(nxt-now)*vel;i+=1
        if i==5 and not back:
            s=(TIMES[i-2]+1)*.001
            x=(1.-s)*(x-nxt*vel)+s*noise()
            back=True;i-=2
    assert x.shape==(1,1,64,64,40)
    return x*scale

def meanw(x,w):return (x*w).sum()/w.sum().clamp_min(1.e-6)
def edge_terms(yp,truth,wt):
    g=0.;ed=0.
    for axis in (2,3,4):
        n=wt.shape[axis]-1
        m=wt.narrow(axis,0,n)*wt.narrow(axis,1,n)
        dt=truth.diff(dim=axis)
        dif=(yp.diff(dim=axis)-dt).abs()
        g=g+meanw(dif,m)/3
        ed=ed+meanw(dif,m*(dt.abs()/.04).clamp(max=1.))/3
    return g,ed
KEYS=['loss','field_mae','chi_mae','gradient','edge','contrast_mae','contrast_gt','contrast_pred',
    'lo_max','hi_max','correction_mae','gate','abnormal']
def front_loss(arm,rest,model,batch,verify=False):
    vs=tuple(batch['v'].tolist());d=move1(batch);d['vtuple']=vs
    m=d['m'];f=d['f']
    y,lo,hi,gate=rest(f,m,d['v'][None],True)
    items=prep(arm,y,m,d)
    pred=sample_patch(arm,model,items,d['seed'])
    # All targets first enter after sampling. No teacher forcing that would leak local contrast.
    r=rloss(y,d['clean'],m)
    w=d['valid']*weight_xy(64,'cuda')
    gt=d['truth']
    mae=meanw((pred-gt).abs(),w)
    grad,edge=edge_terms(pred,gt,w)
    inside=w*(d['roi']==1);shell=w*(d['roi']==2)
    def contrast(x):return meanw(x,inside)-meanw(x,shell)
    ca,ct=contrast(pred),contrast(gt)
    e=(ca-ct).abs()
    hi_pen=meanw(hi.abs(),m)
    loss=r[0]+(.25*mae+.25*grad+.25*edge+.6*e+.5*hi_pen)/.1
    stats=torch.stack((loss,r[1],mae,grad,edge,e,ct,ca,lo.abs().amax(),hi.abs().amax(),meanw((y-f).abs(),m),meanw(gate,m),mae.new_tensor(float(d['ab']))))
    if verify:
        assert d['ab'] and bool(inside.sum()>0) and bool(shell.sum()>0)
        assert bool((lo.abs()<=LOW+1e-6).all()) and bool((hi.abs()<=HIGH+1e-6).all())
        assert bool((y[m==0]==0).all())
        with torch.no_grad():
            assert not rest(torch.zeros_like(f),m,d['v'][None]).count_nonzero().item()
        assert model.training==False and all(p.requires_grad==False for p in model.parameters())
        assert pred.requires_grad and e.requires_grad
        p=tuple(rest.parameters())
        g0=torch.autograd.grad(e,p,retain_graph=True,allow_unused=False)
        g1=torch.stack([q.detach().square().sum()for q in g0]).sum().sqrt().item()
        assert g1>0 and math.isfinite(g1)
        print('contrast derivative norm',g1,'label',float(ct.detach()),'estimated',float(ca.detach()),flush=True)
    return loss,stats.detach()

def summarise(values):
    a=torch.stack(values).cpu().numpy()
    assert np.isfinite(a).all()
    s={k:float(x)for k,x in zip(KEYS,a.mean(0,dtype='d'))}
    idx=a[:,-1]>.5
    for key in ('contrast_mae','contrast_gt','contrast_pred'):
        s[key]=float(a[idx,KEYS.index(key)].mean()) if idx.any() else None
    for key in ('lo_max','hi_max'):s[key]=float(a[:,KEYS.index(key)].max())
    assert s['lo_max']<=LOW+1.e-6 and s['hi_max']<=HIGH+1.e-6
    s.update(n=len(a),labelled=int(idx.sum()))
    return s

def lr_scale(step):
    if step<=250:return step/250
    return .55+.45*math.cos(math.pi*(step-250)/(STEPS-250))

STEPS=12000
