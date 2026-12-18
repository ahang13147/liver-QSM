"""Signed, field-only full-FOV restoration and matched paired ablation.
Joint physics: predict a tapered change in one patch with identical exterior.
D(chi_gt + delta) - phi_clean = D(delta) on the full padded acquisition grid.
"""
from a700_restore import *
import gc
LABELS=['loss','restore','mae_ppm','gradient_ppm','low_ppm','flow','full_physics','paired']
def expand_patch(e,a,b,shape):
    # Boundary indices are D48 replicas. Only keep a single true sample per voxel.
    cuts=[];pads=[]
    for x,n in [(a,shape[0]),(b,shape[1])]:
        x=x.numpy()
        start=int(np.sum(x==0))-1 if x[0]==0 else 0
        z=len(x)-(int(np.sum(x==n-1))-1 if x[-1]==n-1 else 0)
        assert np.all(np.diff(x[start:z])==1)
        cuts.append(slice(start,z));pads.append((int(x[start]),int(n-1-x[z-1])))
    return F.pad(e[:,:,cuts[0],cuts[1]],(0,0,*pads[1],*pads[0]))
def iterate(net,batch,j,rng,verify=False):
    obs,m,raw,truth,v,b,pos,x,y=batch
    kernel=(kernels(tuple(obs.shape[-3:]),tuple(v.tolist()),tuple(b.tolist())) if j!='R' or verify else None)
    device=lambda a:a.to('cuda',non_blocking=True)
    n=len(obs)
    m=device(m).expand(n,-1,-1,-1,-1);obs=device(obs)
    v=device(v).expand(n,-1);b=device(b).expand(n,-1)
    fixed=net['rest'](obs,m,v)
    r=rloss(fixed,device(raw),m)
    if verify:
        f0=obs[0,0].cpu().numpy();m0=m[0,0].cpu().numpy()>0
        _,true_tkd,s=c.native_tkd(f0,m0,v[0].cpu().numpy(),b[0].cpu().numpy())
        norm=normalize(obs,m)
        test=dip(obs/norm,*kernel,True)[0,0].detach().cpu().numpy()
        assert abs(norm.flatten()[0].item()-s)<1.e-5 and np.max(abs(test-true_tkd))<1.e-4
        print('CHECK TKD',f0.shape,'maxdiff',float(np.max(abs(test-true_tkd))),flush=True)
    if j=='R':
        return torch.cat([r[:1],r,r.new_zeros(3)])
    assert n==2
    scale=normalize(fixed,m)
    normed=fixed/scale
    tkd=dip(normed,*kernel,True)
    xx=device(x)[:,None];yy=device(y)[None,:]
    grab=lambda a:a[:,:,xx,yy,:]
    support=grab(m)
    chi=device(truth)*support/scale
    t=torch.randint(0,1000,(1,),device='cuda',generator=rng).expand(n)
    noise=torch.randn(chi[:1].shape,device='cuda',generator=rng).expand_as(chi)
    sig=(t.float()+1).view(-1,1,1,1,1)/1000
    xt=(1-sig)*chi+sig*noise
    weight=2/(math.pi*(1.-2*sig+2*sig.square()))
    pred=net['flow'](torch.cat([xt,grab(normed),grab(tkd)],1),t,device(pos).expand(n,-1),v)
    q=components(pred,noise-chi,xt,chi,support,sig,weight,v,b)
    clean=xt-sig*pred
    active=(sig.flatten()[0]<=.7).float()
    w=support*weight_xy(64,'cuda')
    paired=avg((clean[0:1]*scale[0:1]-clean[1:]*scale[1:]).abs(),w[:1]).mean()/.1*active
    delta=expand_patch((clean-chi)*scale*w,x,y,fixed.shape[2:])
    physics=avg(grab(dip(delta,*kernel)).abs(),w).mean()/.1*active
    total=q[0]+r[0]+.1*physics+(.1 if j=='J1' else 0.)*paired
    return torch.cat([total[None],r,torch.stack([q[0],physics,paired])])
def model(j):
    z=nn.ModuleDict({'rest':Restore()})
    if j!='R':z['flow']=Model('T00')
    return z
def source(j,w='best_ema.pt'):
    root=WORK/'runs'/j
    return pin(root/w,load(root/'finished.json')['weights'][w])
def getweights(f):
    return torch.load(f,map_location='cpu',weights_only=True)
def init(j,smoke):
    z=model(j);parent={}
    if not smoke and j!='R':
        for arm,key in [('C','flow'),('R','rest')]:
            p=source(arm);parent[arm]=sha(p)
            if arm=='C':z[key].load_state_dict(getweights(p))
            else:z[key].load_state_dict({k.removeprefix('rest.'):s for k,s in getweights(p).items()})
    return z.to('cuda'),parent
def optim(z,j):
    rates=[1.e-4] if j=='R' else [1.e-5,5.e-6]
    pg=[dict(params=[p for p in z[key].parameters() if p.requires_grad],lr=rate) for key,rate in zip(z,rates)]
    return torch.optim.AdamW(pg,betas=(.9,.95),weight_decay=1.e-4,fused=True),rates
@torch.no_grad()
def valid(z,data,j):
    gen=torch.Generator(device='cuda').manual_seed(SEED+199)
    q=torch.stack([iterate(z,b,j,gen) for b in data]).mean(0).cpu()
    assert torch.isfinite(q).all()
    # Same selection measure for J0 and J1, independent of the extra training term.
    return dict(zip(LABELS,q.tolist()))|dict(select=float(q[0]-(.1 if j=='J1' else 0.)*q[-1]))
def run(j,smoke=False):
    preflight();seedfix(SEED+24)
    db=inputs()
    if smoke:
        db=[next(a for a in db if a['id']==case(n)) for n in [5,2,24]]
        assert all(a['split']=='train' for a in db)
    z,parents=init(j,smoke);ema=copy.deepcopy(z).eval().requires_grad_(False)
    op,rates=optim(z,j);pars=list(z.parameters());ep=list(ema.parameters())
    gen=torch.Generator(device='cuda').manual_seed(SEED+25)
    loc=WORK/('smoke' if smoke else 'runs')/j;loc.mkdir(parents=True,exist_ok=True)
    ck=loc/'restart.pt';end=loc/'finished.json'
    total=LIMIT[j];count=3 if smoke else total
    entry=dict(uid=RUN+'-'+j,seed=SEED+24,steps=total,source=parents,plan=PHASH,
        scripts={k:sha(HERE/k) for k in ['a700_joint.py','a700_restore.py','a700_clean.py','signal_forward.py']},
        clean=sha(WORK/'clean_index.json'),observations=None if smoke else sha(WORK/'trainval_observations.json'),
        batch=1 if j=='R' else 2,lr=rates,optimizer='AdamW',validation='whole FOV field and fixed D48 patch',paired_weight=.1 if j=='J1' else 0.)
    if end.exists() and not smoke:
        for k,h in load(end)['weights'].items():pin(loc/k,h)
        return
    start=0;prior=0.;at=0;best=1.e30
    if ck.exists() and not smoke:
        s=getweights(ck);assert s['entry']==entry
        z.load_state_dict(s['online']);ema.load_state_dict(s['ema']);op.load_state_dict(s['optimizer']);gen.set_state(s['rng'])
        start,at,best,prior=[s[k] for k in ['step','beststep','best','elapsed']];del s
    write(loc/'config.json',entry)
    va=loader(db,j,0,False) if not smoke else None
    if va and not start:
        assert len(va)==70
        scores=valid(ema,va,j);write(loc/'zero.json',scores);print('VAL0',j,scores,time.asctime(),flush=True)
    tr=loader(db,j,start,True,smoke);it=iter(tr)
    z.train()
    first=lap=time.time();prev=start;buf=[]
    for i in range(start+1,count+1):
        for pg,rate in zip(op.param_groups,rates):pg['lr']=rate*lr(i,total)
        op.zero_grad(set_to_none=True)
        batch=next(it)
        q=iterate(z,batch,j,gen,smoke)
        q[0].backward();buf.append(q.detach())
        norm=nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
        if i==1:assert all(p.grad is not None for p in pars if p.requires_grad)
        if smoke:
            for key in z:
                assert float(sum(p.grad.abs().sum() for p in z[key].parameters() if p.grad is not None))>0
        op.step()
        with torch.no_grad():torch._foreach_lerp_(ep,pars,.001)
        if i in (1,5,10,25) or i%100==0 or i==count or smoke:
            v=torch.stack(buf).mean(0).tolist();assert np.isfinite(v).all()
            tm=time.time();speed=(tm-lap)/(i-prev)
            rec=dict(stage=j,step=i,steps=count,at=tm,seconds_step=speed,eta=tm+speed*(count-i),elapsed=tm-first+prior,update_norm=float(norm),peak_gib=torch.cuda.max_memory_allocated()/2**30,lr=op.param_groups[0]['lr'],**dict(zip(LABELS,v)))
            print(j,i,batch[0].shape[-3],round(v[0],5),'s/step',round(speed,3),'GiB',round(rec['peak_gib'],2),time.asctime(),flush=True)
            write(loc/'progress.json',rec);line(loc/'log.jsonl',rec)
            buf=[];prev=i;lap=time.time()
        if not smoke and i%1000==0:
            scores=valid(ema,va,j)
            if scores['select']<best:best=scores['select'];at=i;save_pt(loc/'best_ema.pt',ema.state_dict())
            elapsed=time.time()-first+prior
            line(loc/'valid.jsonl',dict(step=i,at=time.time(),beststep=at,**scores))
            save_pt(ck,dict(step=i,best=best,beststep=at,elapsed=elapsed,entry=entry,optimizer=op.state_dict(),ema=ema.state_dict(),online=z.state_dict(),rng=gen.get_state()))
            print('VAL',i,scores,time.asctime(),flush=True);lap=time.time()
    if smoke:return
    save_pt(loc/'final_ema.pt',ema.state_dict())
    write(end,dict(**entry,best=best,beststep=at,seconds=time.time()-first+prior,finished=time.time(),weights={k:sha(loc/k) for k in ['best_ema.pt','final_ema.pt','restart.pt']}))
    print('FINISHED',j,time.asctime(),flush=True)
if __name__=='__main__':
    with lease():
        for name in (['R','J0','J1'] if sys.argv[1]=='smoke' else [sys.argv[1]]):
            run(name,sys.argv[1]=='smoke');gc.collect();kernels.cache_clear();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
