"""Train C, the R initializer, or FC18 on explicitly split, paired simulation data."""
import argparse,copy,json,math,random,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from models import Model,Restore,Bounded
from data import prepare,Clean,FixedDS,RestoreDS,SEED,FIXSEED
from objectives import flow_loss,rloss,front_loss,digest,summarise,lr_scale

TOTAL={'C':18000,'R':30000,'FC18':12000}
PEAK={'C':2.e-5,'R':1.e-4,'FC18':1.e-5}
def digest_stream(f):
    h=hashlib.sha256()
    for chunk in iter(lambda:f.read(2**20),b''):
        h.update(chunk)
    return h.hexdigest()

def sha(path):
    with path.open('rb')as f:return digest_stream(f)
def save(path,obj):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)
def fix(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
def schedule(stage,step):
    if stage=='FC18':return lr_scale(step)
    return step/400 if step<=400 else .55+.45*math.cos(math.pi*(step-400)/(TOTAL[stage]-400))
def init(args):
    stage=args.stage
    fix({'C':SEED,'R':SEED+24,'FC18':FIXSEED}[stage])
    if stage=='C':
        return Model(args.v4).cuda(),None
    if stage=='R':return nn.ModuleDict({'rest':Restore()}).cuda(),None
    flow=Model()
    flow.load_state_dict(torch.load(args.c,map_location='cpu',weights_only=True),strict=True)
    flow.cuda().eval().requires_grad_(False)
    fix(FIXSEED)
    front=Bounded()
    prior=torch.load(args.r,map_location='cpu',weights_only=True)
    missing=front.load_state_dict({k.removeprefix('rest.'):v for k,v in prior.items()},strict=False)
    assert set(missing.missing_keys)=={'gate.weight','gate.bias'} and not missing.unexpected_keys
    return front.cuda(),flow
def make_loaders(stage,db,start,total,workers):
    def make(train):
        if stage=='C':ds=Clean(db,train,8*start if train else 0)
        elif stage=='R':ds=RestoreDS(db,train,total,start if train else 0)
        else:ds=FixedDS(db,train,start if train else 0,total)
        return DataLoader(ds,batch_size=2 if stage=='C' else None,num_workers=workers,
                          pin_memory=True,persistent_workers=workers>0,shuffle=False)
    return make(True),make(False)
def step(stage,net,flow,batch,gen):
    if stage=='FC18':return front_loss(stage,net,flow,batch)
    parts=tuple(t.cuda(non_blocking=True) for t in batch)
    if stage=='C':scores=flow_loss(net,parts,gen)
    else:
        obs,mask,target,vox=parts
        scores=rloss(net['rest'](obs,mask,vox),target,mask)
    return scores[0],scores.detach()
@torch.no_grad()
def valid(stage,ema,flow,loader):
    gen=torch.Generator(device='cuda').manual_seed(SEED+101)
    points=[]
    for b in loader:
        _,scores=step(stage,ema,flow,b,gen)
        points.extend([scores]*(len(b[0]) if stage=='C' else 1))
    if stage=='FC18':
        s=summarise(points)
        return dict(select=.5*s['contrast_mae']+.2*s['edge']+.15*s['chi_mae']+.15*s['field_mae'],**s)
    keys=['loss','velocity','x0','grad','edge','field','cone'] if stage=='C' else ['loss','field_mae','gradient','low']
    s=dict(zip(keys,torch.stack(points).mean(0).tolist()))
    return dict(select=s['loss'],**s)
def train(args):
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    stage=args.stage
    total=TOTAL[stage]
    steps=args.steps if args.steps is not None else total
    if not 1<=steps<=total:raise ValueError('Invalid step limit')
    path=out/'restart.pt'
    if not args.resume and any(out.iterdir()):raise FileExistsError('Pick an empty output folder or use --resume')
    sig=dict(stage=stage,manifest=sha(args.manifest),parent={k:sha(v)for k,v in vars(args).items() if k in ['c','v4','r'] and v})
    if args.resume:
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['config']!=sig:raise ValueError('Different training data, parent, or stage')
        db=json.loads((out/'index.json').read_text(encoding='utf8'))
    else:
        db=prepare(args.manifest,out/'cache',stage)
        (out/'index.json').write_text(json.dumps(db,indent=2),encoding='utf8')
    model,flow=init(args)
    baseline=digest(flow) if flow is not None else None
    ema=copy.deepcopy(model).requires_grad_(False).eval()
    pars=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(pars,lr=PEAK[stage],betas=(.9,.95),weight_decay=1.e-4,fused=True)
    gen=torch.Generator(device='cuda').manual_seed(SEED+1)
    start=0
    best=float('inf')
    beststep=0
    if args.resume:
        model.load_state_dict(state['online'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['optimizer'])
        gen.set_state(state['rng'])
        start,best,beststep=state['step'],state['best'],state['beststep']
        del state
    if steps<=start:raise ValueError('Step limit must exceed checkpoint step')
    loader,val=make_loaders(stage,db,start,steps,args.workers)
    if start==0 and not args.skip_initial_val:
        print('initial validation',valid(stage,ema,flow,val),flush=True)
    itr=iter(loader)
    params=list(model.parameters())
    averages=list(ema.parameters())
    model.train()
    for i in range(start+1,steps+1):
        for group in opt.param_groups:group['lr']=PEAK[stage]*schedule(stage,i)
        opt.zero_grad(set_to_none=True)
        accum=4 if stage=='C' else 1
        for _ in range(accum):
            loss,sc=step(stage,model,flow,next(itr),gen)
            (loss/accum).backward()
        norm=nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
        if i==start+1:
            assert all(p.grad is not None for p in pars)
            if flow is not None:assert all(p.grad is None and not p.requires_grad for p in flow.parameters())
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(averages,params,.005 if stage=='FC18' else .001)
        if i%50==0 or i==start+1:print(stage,i,float(sc[0]),'grad',norm.item(),flush=True)
        if i%1000==0 or i==steps:
            if flow is not None and digest(flow)!=baseline:raise RuntimeError('C changed')
            vs=valid(stage,ema,flow,val)
            if vs['select']<best:
                best,beststep=vs['select'],i
                save(out/'best_ema.pt',ema.state_dict())
            with (out/'valid.jsonl').open('a',encoding='utf8')as f:
                f.write(json.dumps(dict(step=i,beststep=beststep,**vs),allow_nan=False)+'\n')
            print('validation',i,beststep,vs,flush=True)
        if i%(500 if stage=='FC18' else 1000)==0 or i==steps:
            save(path,dict(config=sig,step=i,best=best,beststep=beststep,rng=gen.get_state(),
                           online=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict()))
    save(out/'final_ema.pt',ema.state_dict())
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=list(TOTAL))
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--v4',type=Path,help='Original v4 parent state dictionary for C training')
    p.add_argument('--c',type=Path,help='Frozen C state dictionary')
    p.add_argument('--r',type=Path,help='R pretraining state dictionary')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--steps',type=int,help='Optional early stop for smoke tests')
    p.add_argument('--skip-initial-val',dest='skip_initial_val',action='store_true')
    a=p.parse_args()
    if a.stage=='C' and not a.v4:p.error('C training needs --v4')
    if a.stage=='FC18' and not (a.c and a.r):p.error('FC18 training needs both --c and --r')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():p.error('CUDA with bfloat16 support required')
    train(a)
if __name__=='__main__':main()
