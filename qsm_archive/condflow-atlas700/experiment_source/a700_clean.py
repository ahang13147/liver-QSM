"""C: paired clean inversion. Original v4 parent, T00 architecture/loss. No estimated-field input in this stage."""
from a700_cache import *
from patches import Model,seedfix,torch,nn,patch_index,OFF,objective
from train_res import save_pt,line,move,FIELDS
from lease import lease
import copy,math,functools
RUN='QSM-ATLAS700-20261217'
SEED=26121717
N=18000
DST=WORK/'runs/C'
def preflight():
    pin(RES/'network_res.py','3bace1bee8699896b2b1f70733c4ea7ca76e8ca7718db059c51ca95d7e54f999')
    pin(RES/'patches.py','96f89079ce060512c3b7b2b484c3e097e88be95da101ca821dad3aa22d5a0e5b')
    pin(RES/'cache_index.json','7a57f25a4c440f7db45c41a9fc982174582e9f5c332301444df03869ec64a024')
    pin(c.PARENT,c.H0);pin(c.BM/'benchmark_manifest.json',c.V1);pin(PLAN,PHASH)
@functools.lru_cache(160)
def files(k):
    path=(c.CACHE if k.startswith('v4_') else CLEAN)/k
    return tuple(np.load(path/(s+'.npy'),mmap_mode='r') for s in ['target','field','tkd','mask'])
def patch(a,mask,rng):
    n=a['resolution'];off=OFF[int(rng.integers(4))]
    choices=patch_index(n,off)
    high=-1
    for l in rng.permutation(len(choices)):
        x,y,q=choices[l];idx=np.ix_(x,y);ok=mask[idx].sum()
        if ok>high:high=ok;best=(x,y,q)
        if ok>=.17*64*64*40:break
    assert high>20,a['id']
    return best
class Clean(torch.utils.data.Dataset):
    def __init__(self,db,tr,skip=0):
        self.tr=tr;self.skip=skip;self.rows=[x for x in db if x['split']==('train' if tr else 'validation')]
        assert self.rows
    def __len__(self):return 8*N-self.skip if self.tr else len(self.rows)
    def __getitem__(self,j):
        rng=np.random.default_rng([SEED,int(self.tr),self.skip+j])
        a=self.rows[rng.integers(len(self.rows)) if self.tr else j]
        parts=files(a['id']);x,y,pos=patch(a,parts[3],rng)
        idx=np.ix_(x,y);out=np.stack([f[idx] for f in parts]).astype('f')
        out[0]*=out[3]/a['scale']
        return out,pos,np.asarray(a['vox'],'f'),np.array(a['b'],'f')
@torch.no_grad()
def check(net,loader):
    net.eval();g=torch.Generator(device='cuda').manual_seed(SEED+101)
    a=sum(objective(net,move(b),g)*len(b[0]) for b in loader)/len(loader.dataset)
    assert torch.isfinite(a).all()
    return dict(zip(FIELDS,a.tolist()))
def lr(i,num):
    if i<=400:return i/400
    return .55+.45*math.cos(math.pi*(i-400)/(num-400))
def inputs():
    rows=load(WORK/'clean_index.json');item={x['id']:x for x in rows}
    assert len(item)==len(rows)==1130 and sum(x['split']=='train' for x in rows)==1010
    assert set(x['id'] for x in rows if x['cohort']=='ATLAS700')=={case(p['id']) for p in plan() if p['split']!='test'}
    for p in plan():
        if p['split']!='test':assert item[case(p['id'])]['split']==p['split']
    assert all(item[a['id']]['src']==a['src'] and item[a['id']]['split']==a['split'] for a in base())
    return rows
def run(smoke=False):
    preflight();seedfix(SEED)
    if smoke:
        db=[load(CLEAN/case(n)/'meta.json') for n in [5,2,24]]+base()[:20]
    else:db=inputs()
    net=Model('T00').cuda().train()
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    ps=list(net.parameters());ep=list(ema.parameters())
    op=torch.optim.AdamW([p for p in ps if p.requires_grad],lr=2.e-5,betas=(.9,.95),weight_decay=1.e-4,fused=True)
    g=torch.Generator(device='cuda').manual_seed(SEED+1)
    root=WORK/'smoke/C' if smoke else DST;root.mkdir(parents=True,exist_ok=True)
    ck=root/'restart.pt';end=root/'finished.json'
    entry=dict(uid=RUN+'-C',seed=SEED,steps=N,source=c.H0,script=sha(__file__),clean=sha(WORK/'clean_index.json') if not smoke else None,initial_lr=2.e-5,optimizer='AdamW',micro=2,accum=4,config='T00',validation='fixed patch per volume',plan=PHASH)
    if not smoke and end.is_file():
        for k,h in load(end)['weights'].items():pin(root/k,h)
        return
    start=0;best=1e30;at=0;prior=0.
    if ck.exists() and not smoke:
        s=torch.load(ck,map_location='cpu',weights_only=True);assert s['entry']==entry
        net.load_state_dict(s['online']);ema.load_state_dict(s['ema']);op.load_state_dict(s['optimizer']);g.set_state(s['rng'])
        start,at,best,prior=[s[k] for k in ['step','beststep','best','elapsed']];del s
    write(root/'config.json',entry)
    train=Clean(db,True,start*8)
    def loader(data,w):return torch.utils.data.DataLoader(data,batch_size=2,num_workers=w,pin_memory=True,persistent_workers=w>0)
    va=loader(Clean(db,False),2) if not smoke else None
    if va and not start:
        assert len(va.dataset)==120
        score=check(ema,va);write(root/'zero.json',score);print('VALID0',score,flush=True)
    it=iter(loader(train,4 if not smoke else 0))
    count=4 if smoke else N
    first=time.time();lap=first;prev=start;acc=[]
    for j in range(start+1,count+1):
        for group in op.param_groups:group['lr']=2.e-5*lr(j,N)
        op.zero_grad(set_to_none=True)
        for k in range(4):
            q=objective(net,move(next(it)),g);(q[0]/4).backward()
            acc.append(q.detach())
        norm=nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
        if j==1:assert all(w.grad is not None for w in ps if w.requires_grad)
        op.step()
        with torch.no_grad():torch._foreach_lerp_(ep,ps,.001)
        if j in (1,5,10,25) or j%100==0 or j==count:
            q=torch.stack(acc).mean(0).tolist();assert np.isfinite(q).all()
            wall=time.time();speed=(wall-lap)/(j-prev)
            msg=dict(stage='C',step=j,steps=count,at=wall,seconds_step=speed,eta=wall+speed*(count-j),elapsed=wall-first+prior,update_norm=float(norm),peak_gib=torch.cuda.max_memory_allocated()/2**30,lr=op.param_groups[0]['lr'],**dict(zip(FIELDS,q)))
            print('C',j,round(q[0],5),'s/step',round(speed,3),time.asctime(),flush=True)
            write(root/'progress.json',msg);line(root/'log.jsonl',msg)
            acc=[];lap=time.time();prev=j
        if not smoke and j%1000==0:
            sc=check(ema,va)
            if sc['loss']<best:
                best=sc['loss'];at=j;save_pt(root/'best_ema.pt',ema.state_dict())
            elapsed=time.time()-first+prior
            line(root/'valid.jsonl',dict(step=j,at=time.time(),beststep=at,**sc))
            save_pt(ck,dict(step=j,best=best,beststep=at,elapsed=elapsed,entry=entry,optimizer=op.state_dict(),ema=ema.state_dict(),online=net.state_dict(),rng=g.get_state()))
            print('VAL',j,sc,flush=True);lap=time.time()
    if smoke:return
    save_pt(root/'final_ema.pt',ema.state_dict())
    pin(c.PARENT,c.H0)
    write(end,dict(**entry,best=best,beststep=at,seconds=time.time()-first+prior,finished=time.time(),weights={k:sha(root/k) for k in ['best_ema.pt','final_ema.pt','restart.pt']}))
    print('FINISHED C',time.asctime(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='train':
        while not (WORK/'clean_index.json').exists():time.sleep(10)
    with lease():run(sys.argv[1]=='smoke')