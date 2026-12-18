"""Only Bounded is optimized. The full patient and simulation inference procedures are unchanged downstream."""
from fixed_model import *
from torch.optim import AdamW
STEPS=12000
CHECK=1000
LR=1.e-5
def body_sha():
    return {k:sha(HERE/k) for k in ('fixed_index.py','fixed_data.py','fixed_model.py','fixed_train.py','a700_clean.py','a700_cache.py','a700_joint.py','a700_restore.py','a700_eval.py','signal_forward.py','lease.py')}
def plan_sig(arm,sig):
    return dict(uid=FAMILY+'-'+arm,arm=arm,init=PIN['R'],source=PIN[arm],inputs=sig,code=body_sha(),seed=FIXSEED,
      index=INDEXHASH,trainval=sha(WORK/'trainval_observations.json'),mask=PHASH,lr=LR,optimizer='AdamW .9 .95 1e-4',
      draws='50% abnormal, 50% healthy. observed/half/repeated 2:1:1. Paired patch and noise streams',
      schedule='linear warmup 250 then cosine to 10%',trainable='rest only',ema=.995,steps=STEPS,check=CHECK,
      bounds=[LOW,HIGH],train_weights={'rloss':1.,'mae':.25,'grad':.25,'edge':.25,'contrast':.60,'hi_abs':.50},
      patch='full 10-step trajectory with 2-step re-travel; native tiling for formal evaluation',
      selection='fixed val70 patches, 0.50 abnormal contrast MAE + 0.20 signed edge MAE + 0.15 QSM MAE + 0.15 field MAE')
def validate_smoke():
    sm=[load(EXP/j/'smoke.json')for j in ARMS]
    assert sm[0]['init']==sm[1]['init'] and sm[0]['original']!=sm[1]['original']
    for s,arm in zip(sm,ARMS):
        for f,h in s['code'].items():pin(HERE/f,h)
        assert s['pin']==PIN[arm] and s['eval_s']>0
        assert all(r['norm']>0 for r in s['results']) and len(s['results'])==4
    return sm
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
@torch.no_grad()
def val(arm,net,z,loader):
    t=time.time();vs=[];samples=[]
    for b in loader:
        _,p=objective(arm,net,z,b)
        vs.append(p);samples.append(b['num'])
    stats=summarise(vs);assert (stats['n'],stats['labelled'])==(70,20) and len(set(samples))==70
    score=.5*stats['contrast_mae']+.20*stats['edge']+.15*stats['chi_mae']+.15*stats['field_mae']
    return dict(select=score,seconds=time.time()-t,**stats)
def lr_scale(step):
    if step<=250:return step/250
    return .55+.45*math.cos(math.pi*(step-250)/(STEPS-250))
def train(arm):
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert ARMS[int(gpu)]==arm and '5090' in torch.cuda.get_device_name()
    preflight();sm=validate_smoke()[int(gpu)]
    db=data_table()
    z,key,sig=frozen(arm);r=empty_model()
    cfg=plan_sig(arm,sig)
    assert sig==sm['signature'] and digest(r)==sm['init'] and digest(z)==sm['original']
    dest=EXP/arm
    complete=dest/'finished.json';ck=dest/'restart.pt'
    if complete.exists():
        record=load(complete);assert record['config']==cfg
        for f,h in record['weights'].items():pin(dest/f,h)
        return
    if (dest/'config.json').exists():assert cfg==load(dest/'config.json')
    else:write(dest/'config.json',cfg)
    ema=copy.deepcopy(r).eval().requires_grad_(False)
    ps=list(r.parameters());ep=list(ema.parameters())
    opt=AdamW(ps,lr=LR,betas=(.9,.95),weight_decay=1e-4,fused=True)
    optids={id(p)for group in opt.param_groups for p in group['params']}
    assert optids==set(map(id,r.parameters())) and not optids.intersection(map(id,z.parameters()))
    begin=at=0;best=1.e20;prior=0.
    if ck.exists():
        s=getweights(ck);assert s['config']==cfg
        begin,at,best,prior=[s[k]for k in ('step','beststep','best','elapsed')]
        r.load_state_dict(s['online']);ema.load_state_dict(s['ema']);opt.load_state_dict(s['optimizer']);del s
    write(dest/'freeze.json',dict(gpu=gpu,model=torch.cuda.get_device_name(),arm=arm,original=sm['original'],
        frozen_parameters=sum(p.numel()for p in z.parameters()),trainable=sum(p.numel()for p in ps),inverter_in_optimizer=False,
        init=sm['init'],step=begin,config_sha=sha(dest/'config.json'),pid=os.getpid(),start=time.time()))
    print('verified',arm,'frozen',PIN[arm],'restart',begin,time.asctime(),flush=True)
    r.train();first=time.time()
    va=batches(db,False,0,70,2)
    if not begin and not (dest/'zero.json').exists():
        score=val(arm,ema,z[key],va);write(dest/'zero.json',score);print('VAL start',score,flush=True)
    tr=batches(db,True,begin,STEPS)
    run=[];priorstep=begin;lap=time.time()
    for i,b in enumerate(tr,begin+1):
        for group in opt.param_groups:group['lr']=LR*lr_scale(i)
        opt.zero_grad(set_to_none=True)
        loss,stat=objective(arm,r,z[key],b)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
        if i==begin+1 or i%100==0:
            assert not z.training and all((not p.requires_grad)and p.grad is None for p in z.parameters())
            assert all(p.grad is not None for p in ps) and norm.item()>0.
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(ep,ps,.005)
        run.append(stat)
        if i in (1,5,10,25) or i%50==0:
            log=summarise(run);now=time.time();speed=(now-lap)/(i-priorstep)
            log.update(step=i,at=now,arm=arm,seconds_step=speed,case=b['num'],view=b['view'],noise=b['seed'],norm=norm.item(),
                lr=opt.param_groups[0]['lr'],elapsed=prior+now-first,steps=STEPS,peak_gib=torch.cuda.max_memory_allocated()/2**30)
            print(arm,i,'loss %.5f s/step %.3f'%(log['loss'],speed),b['num'],time.asctime(),flush=True)
            write(dest/'progress.json',log);line(dest/'train.jsonl',log)
            lap=time.time();priorstep=i;run=[]
        if i==5 or i%CHECK==0:
            assert digest(z)==sm['original']
            assert digest(r)!=sm['init']
            write(dest/'freeze_check.json',dict(step=i,same=True,hash=sm['original'],trainable_changed=True,at=time.time()))
        if i%CHECK==0:
            score=val(arm,ema,z[key],va)
            if score['select']<best:
                best=score['select'];at=i;save_pt(dest/'best_ema.pt',ema.state_dict())
            record=dict(step=i,at=time.time(),beststep=at,**score)
            line(dest/'valid.jsonl',record);write(dest/'latest_validation.json',record)
            print('VAL',i,record,flush=True);lap=time.time()
        if i%500==0:
            save_pt(ck,dict(config=cfg,online=r.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),step=i,
                best=best,beststep=at,elapsed=prior+time.time()-first))
            lap=time.time()
    assert at>0 and load(ck.parent/'progress.json')['step']==STEPS
    assert digest(z)==sm['original']
    save_pt(dest/'final_ema.pt',ema.state_dict())
    weights={k:sha(dest/k)for k in ('best_ema.pt','final_ema.pt','restart.pt')}
    write(complete,dict(config=cfg,step=STEPS,beststep=at,best=best,seconds=prior+time.time()-first,
        finished=time.time(),weights=weights,inverter_sha=sm['original']))
    print('TRAINED',arm,at,time.asctime(),flush=True)
if __name__=='__main__':
    with lease():train(sys.argv[1])
