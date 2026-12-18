"""Matched native-grid CondFlow fine-tunes on lab GPUs. Independent deterministic data and diffusion streams."""
from patches import *
import copy,traceback
def save_pt(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)
def line(p,obj):
    with p.open('a') as file:file.write(json.dumps(obj,allow_nan=False)+'\n')
def move(batch):return tuple(t.to('cuda',non_blocking=True) for t in batch)
FIELDS=['loss','velocity','x0','grad','edge','field','cone']
@torch.no_grad()
def test(net,validation):
    net.eval()
    rng=torch.Generator(device='cuda').manual_seed(SEED+1038)
    chunks=[]
    for batch in validation:
        x,p,s,b=move(batch)
        a=objective(net,(x,p,s,b),rng)
        chunks.append((a*len(x)))
    v=(torch.stack(chunks).sum(0)/len(validation.dataset)).cpu().tolist()
    assert np.isfinite(v).all()
    return dict(zip(FIELDS,v))
def rate(j):
    if j<=400:return (j/400)*2.e-5
    return 2.e-6+9.e-6*(1+math.cos(math.pi*(j-400)/(NN-400)))
def pre(tag):
    cache=ROOT/'cache_index.json'
    wait=time.time()
    while not cache.exists():
        if time.time()-wait>3600:raise TimeoutError('Waiting for prepared inputs')
        print('await prepared inputs',len(list(CACHE.glob('*/meta.json'))),time.asctime(),flush=True)
        time.sleep(10)
    datasets=load(cache);a,b=check_source()
    assert {q['id'] for q in datasets}=={q['case_id'] for q in a+b}
    assert len(datasets)==1148
    for n in ['T00','T01']:
        report=load(ROOT/'qa'/('smoke_fixed_'+n+'.json'))
        assert report['steps']==11 and report['grad']['net.skip_mod_64.mask_param']>0
        for f,h in report['code'].items():pin(ROOT/f,h)
    for row in datasets:
        assert row['prep']==sha(ROOT/'prepare_res.py') and row['helpers']==sha(ROOT/'common_res.py')
    return datasets,sha(cache)
def run(tag,datasets,cache_hash):
    assert tag in ['T00','T01'];seedfix()
    depth=int(os.environ['CUDA_VISIBLE_DEVICES'])
    out=ROOT/'runs'/(FAMILY+'-'+tag)
    out.mkdir(parents=True,exist_ok=True)
    ck=out/'restart.pt';done=out/'finished.json'
    if done.is_file():
        print('already complete',tag)
        for file,fp in load(done)['weights'].items():pin(out/file,fp)
        return
    start=time.time();model=Model(tag).cuda().train()
    ema=copy.deepcopy(model).requires_grad_(False).eval()
    ps=list(model.parameters());es=list(ema.parameters())
    groups=[dict(params=[w for w in model.net.parameters() if w.requires_grad],mult=1.)]
    if model.extra is not None:groups.append(dict(params=list(model.extra.parameters()),mult=4.))
    optimizer=torch.optim.AdamW(groups,lr=2.e-5,betas=(.9,.95),eps=1e-8,weight_decay=.0001,fused=True)
    rng=torch.Generator(device='cuda').manual_seed(SEED+1)
    entry=dict(run=FAMILY+'-'+tag,tag=tag,device=depth,gpu=torch.cuda.get_device_name(0),net=ORIG,
            params=sum(w.numel() for w in ps if w.requires_grad),seed=SEED,steps=NN,source=H0,cache_sha=cache_hash,
            hardware=[str(torch.__version__),str(torch.version.cuda),torch.cuda.get_device_capability(0)],
            shift=0,noise=0,batch=2,accum=4,precision='FP32 master, optimizer, labels, losses and EMA. BF16 model autocast.',
            code={k:sha(ROOT/k) for k in ['plan.json','train_res.py','prepare_res.py','common_res.py','patches.py','network_res.py']},
            held=[x['id'] for x in datasets if x['split']=='validation'])
    startat=0;best=1.e20;beststep=-1;prior=0.
    if ck.exists():
        old=torch.load(ck,map_location='cpu',weights_only=True)
        assert old['entry']==entry
        model.load_state_dict(old['online']);ema.load_state_dict(old['ema'])
        optimizer.load_state_dict(old['optimizer']);rng.set_state(old['noise'])
        startat=old['step'];best=old['best'];beststep=old['beststep'];prior=old['elapsed']
        print('resume',tag,startat,beststep,flush=True);del old
    else:
        assert not (out/'final_ema.pt').exists()
        write(out/'config.json',entry)
    tr=Stream(datasets,True,8*startat);va=Stream(datasets,False)
    assert len(va)==99
    loader=torch.utils.data.DataLoader(tr,batch_size=2,num_workers=4,pin_memory=True,shuffle=False,prefetch_factor=3,persistent_workers=True)
    vloader=torch.utils.data.DataLoader(va,batch_size=2,num_workers=2,pin_memory=True,shuffle=False,prefetch_factor=2,persistent_workers=True)
    print('BEGIN',tag,startat,len(loader),len(vloader),time.asctime(),flush=True)
    if startat==0:
        zero=test(ema,vloader);write(out/'zero.json',zero)
        print('VALIDATION_AT_INIT',tag,zero,time.asctime(),flush=True)
    it=iter(loader);lap=time.time();window=[];updates=startat;clipped=[]
    torch.cuda.reset_peak_memory_stats()
    for j in range(startat+1,NN+1):
        for group in optimizer.param_groups:group['lr']=rate(j)*group['mult']
        optimizer.zero_grad(set_to_none=True)
        for n in range(4):
            xs=move(next(it))
            if (j==1 or j%1000==0) and n==0:
                if j==1 and (out/'draws.jsonl').exists():
                    (out/'draws.jsonl').rename(out/('draws_before_step1_'+str(time.time_ns())+'.jsonl'))
                line(out/'draws.jsonl',dict(step=j,batch=hashlib.sha256(xs[0].cpu().numpy().tobytes()).hexdigest(),noise_state=hashlib.sha256(rng.get_state().cpu().numpy().tobytes()).hexdigest()))
            metrics=objective(model,xs,rng)
            (metrics[0]/4.).backward()
            window.append(metrics.detach())
        norm=torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
        optimizer.step();clipped.append(norm.detach())
        with torch.no_grad():torch._foreach_lerp_(es,ps,.001)
        if j==1:
            assert all(w.grad is not None for w in ps if w.requires_grad)
            assert all(u['exp_avg'].dtype==torch.float32 for u in optimizer.state.values())
            write(out/'gradients.json',{k:float(w.grad.norm()) if w.grad is not None else None for k,w in model.named_parameters()})
        if j in [1,5,10,25,50] or j%100==0:
            mean=torch.stack(window).mean(0).tolist()
            assert np.isfinite(mean).all()
            elapsed=time.time()-start+prior
            snap=dict(run=entry['run'],step=j,steps=NN,lr=rate(j),update_norm=float(torch.stack(clipped).mean()),
                **dict(zip(FIELDS,mean)),window_sec_per_step=(time.time()-lap)/(j-updates),elapsed=elapsed,
                eta_unix=time.time()+elapsed/j*(NN-j),at=time.time(),peak_gib=torch.cuda.max_memory_allocated()/2**30)
            line(out/'training.jsonl',snap);write(out/'progress.json',snap)
            print('TRAIN',tag,j,'loss %.6f lr %.3g s/step %.3f'%(mean[0],rate(j),snap['window_sec_per_step']),time.asctime(),flush=True)
            window=[];clipped=[];lap=time.time();updates=j
        if j%1000==0:
            val=test(ema,vloader)
            if val['loss']<best:
                best=val['loss'];beststep=j
                save_pt(out/'best_ema.pt',ema.state_dict())
                write(out/'best.json',dict(step=j,metrics=val,sha256=sha(out/'best_ema.pt')))
            line(out/'validation.jsonl',dict(step=j,at=time.time(),beststep=beststep,**val))
            save_pt(ck,dict(entry=entry,online=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),noise=rng.get_state(),step=j,best=best,beststep=beststep,elapsed=prior+time.time()-start))
            print('VALID',tag,j,beststep,val,time.asctime(),flush=True)
            lap=time.time()
    assert 0<beststep<=NN
    save_pt(out/'final_ema.pt',ema.state_dict())
    if beststep==NN:
        priorbest=torch.load(out/'best_ema.pt',map_location='cpu',weights_only=True)
        assert all(torch.equal(u.cpu(),priorbest[k]) for k,u in ema.state_dict().items())
    pin(PARENT,H0)
    receipt=dict(tag=tag,id=entry['run'],steps=NN,beststep=beststep,best=best,finished=time.time(),seconds=prior+time.time()-start,
        weights={k:sha(out/k) for k in ('best_ema.pt','final_ema.pt','restart.pt')},source=H0,code=entry['code'])
    write(done,receipt);print('TRAIN_FINISHED',tag,receipt,flush=True)
if __name__=='__main__':
    tag=sys.argv[1]
    if tag not in ('T00','T01'):raise ValueError(tag)
    ss,ch=pre(tag)
    with device_lock():run(tag,ss,ch)