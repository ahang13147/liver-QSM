"""End-to-end *input* gradient through fixed inverter. No x_t derived from the label."""
from fixed_data import *
LOW=.085
HIGH=.006
class Bounded(Restore):
    def __init__(self):
        super().__init__()
        self.gate=nn.Conv3d(3,1,1)
        nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,-1.)
    def forward(self,f,m,v,extra=False):
        f=f*m
        rms=((f.square().sum()/m.sum().clamp_min(1.)).sqrt()).detach()
        large=(1.35*rms).clamp(max=LOW);small=(.12*rms).clamp(max=HIGH)
        native=torch.cat([f/.1,m],1)
        a=F.adaptive_avg_pool3d(native,(64,64,40))
        x=torch.cat([a,v[:,:,None,None,None].expand(-1,-1,64,64,40)/3.],1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            skips=[]
            for block in self.enc:
                x=block(x);skips.append(x)
            for block,y in zip(self.dec,skips[-2::-1]):
                x=block(torch.cat([F.interpolate(x,size=y.shape[-3:],mode='trilinear',align_corners=False),y],1))
            lo=self.out(x).float()*.1
            err=self.native(native).float()*.1
        # Smooth the predicted low-frequency bias only. No averaging of the bypass field.
        lo=F.avg_pool3d(lo,(3,3,1),1,(1,1,0),count_include_pad=False)
        lo=F.interpolate(large*torch.tanh(lo/large.clamp_min(1.e-6)),size=f.shape[-3:],mode='trilinear',align_corners=False)*m
        local=F.avg_pool3d(native,(3,3,1),1,(1,1,0))
        rough=(native[:,0:1]-local[:,0:1]/local[:,1:2].clamp_min(1.e-5)).abs()*m
        w=self.gate(torch.cat([rough,(f/.1).abs(),m],1)).sigmoid()
        hi=small*torch.tanh(err/small.clamp_min(1.e-6))*w*m
        y=(f-lo-hi)*m
        if extra:return y,lo,hi,w
        return y
def empty_model():
    seedfix(FIXSEED)
    rest=Bounded()
    state=getweights(pin(source('R'),PIN['R']))
    missing=rest.load_state_dict({k.removeprefix('rest.'):v for k,v in state.items()},strict=False)
    assert set(missing.missing_keys)=={'gate.weight','gate.bias'} and not missing.unexpected_keys
    return rest.cuda()
def frozen(arm):
    assert arm in ARMS
    seedfix(FIXSEED)
    z,sig=setup('v4_orig' if arm=='FD48' else 'C_best',False)
    key='orig' if arm=='FD48' else 'flow'
    assert list(sig['weights'].values())==[PIN[arm]]
    if arm=='FC18':assert load(WORK/'runs/C/finished.json')['beststep']==18000
    z.eval().requires_grad_(False)
    assert not any(p.requires_grad for p in z.parameters())
    return z,key,sig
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
    if arm=='FD48':
        h=F.pad(crop(q),(12,12,0,0,0,0),mode='replicate')
        kernel=core4.inf._build_dipole_kernel((64,)*3,'cuda',b)
        tkd=core4.inf._tkd_window(h,kernel,1.,.1)
        pos=d['pos4']
    else:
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
        return r if arm=='FD48' else r[...,12:52].contiguous()
    def velocity(x,c,t):
        mi=torch.cat((x,c),1)
        if arm=='FD48':
            with torch.autocast('cuda',dtype=torch.bfloat16):
                return model(x=mi,timesteps=t,position_labels=pos).float()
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
    if arm=='FD48':x=x[...,12:52]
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
def objective(arm,rest,model,batch,verify=False):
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
