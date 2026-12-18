"""Native prediction paths only. No labels or scoring masks opened. Four shifts, 10 nominal steps."""
from patches import *
from network_res import *
sys.path.insert(0,str(BASE/'condflow_fitted700_20261206/code'))
import eval_d48_sampler as original
pin(Path(original.__file__),'debdce6062e59ed84f4e85158adacb9d17651455ee0b1229c1068f8edeb15236')
V1DIR=ROOT/'v1'
METHODS=['F00','M00','L00','X00','I00','T00','T01','B00','B01']
CASES=['Q','H','P','P6']
def runtime_hashes():
    return {f:sha(ROOT/f) for f in ['plan.json','common_res.py','network_res.py','patches.py','infer_res.py']}
def load_network(tag):
    assert tag in TAGS
    net=Model(tag)
    if tag=='I00':
        record=dict(tag=tag,step=0,checkpoint=H0)
    else:
        name='T'+tag[1:]
        out=ROOT/'runs'/(FAMILY+'-'+name)
        receipt=load(out/'finished.json')
        assert receipt['tag']==name and receipt['source']==H0 and receipt['steps']==NN
        for k,h in receipt['code'].items():pin(ROOT/k,h)
        f='best_ema.pt' if tag.startswith('B') else 'final_ema.pt'
        pin(out/f,receipt['weights'][f])
        net.load_state_dict(torch.load(out/f,weights_only=True,map_location='cpu'),strict=True)
        record=dict(tag=tag,step=receipt['beststep'] if f=='best_ema.pt' else NN,checkpoint=receipt['weights'][f])
    return net.cuda().eval(),dict(record,code=runtime_hashes(),parent=H0,offsets=OFF,seeds=list(range(4)),window='64x64xZ',kernel='physical_whole',spacing='native',uses_labels=False)
def rollout(net,field,tkd,vox,offset,seed,batch=2):
    device='cuda'
    pads1,shape,starts=grid(field.shape,offset)
    q=torch.as_tensor(np.pad(field,pads1,mode='edge'),device=device)
    t=torch.as_tensor(np.pad(tkd,pads1,mode='edge'),device=device)
    z=field.shape[-1];assert z%8==0 and z<=64
    # Crop only the noise, to match the old draws on all acquired slices.
    _,prev,_=original.grid(field.shape,(0,0));_,cur,_=original.grid(field.shape,offset)
    assert list(cur[:2])==shape[:2]
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    def draw(i):
        noise=original.noise(prev,cur,offset,seed,i,device)
        start=(64-z)//2
        return noise[:,:,start:start+z].contiguous()
    x=draw(0);slices=[];den=torch.zeros(shape,device=device)
    w=weight_xy(64,device)[0,0]
    for s in starts:
        sl=tuple(slice(i,i+64) for i in s)+(slice(None),)
        den[sl]+=w
        slices.append(sl)
    pos=torch.tensor(np.stack([coords(s,field.shape,offset) for s in starts]),device=device)
    vox=torch.as_tensor(vox,dtype=torch.float32,device=device).view(1,3)
    ts=torch.linspace(999,0,11).round().long().tolist()
    i=0;travelled=False
    while i<10:
        num=torch.zeros_like(x)
        for j in range(0,len(slices),batch):
            group=slices[j:j+batch]
            mi=torch.stack([torch.stack((x[sl],q[sl],t[sl])) for sl in group])
            ta=torch.full((len(group),),ts[i],dtype=torch.long,device=device)
            vel=net(mi,ta,pos[j:j+len(group)],vox.expand(len(group),-1))
            for idx,sl in enumerate(group):num[sl]+=w*vel[idx,0]
        velocity=num/den.clamp_min(1e-12)
        now=(ts[i]+1)*.001;nxt=(ts[i+1]+1)*.001 if i<9 else 0.
        x=x+(nxt-now)*velocity;i+=1
        if i==5 and not travelled:
            sback=(ts[i-2]+1)*.001
            x=(1-sback)*(x-nxt*velocity)+sback*draw(1)
            i-=2;travelled=True
    return x[tuple(slice(l,l+n) for n,(l,r) in zip(field.shape,pads1))].cpu().numpy()
@torch.inference_mode()
def predict(net,lf,m,vox,b,ref=None):
    assert m.shape==lf.shape and m.any() and np.isfinite(lf[m]).all()
    bl=time.perf_counter();mark={}
    if ref is not None:
        assert lf.shape==ref.shape[:3]
        fw,bw,vox,b=orient(ref,np.asarray(vox),np.asarray(b));lf=fw(lf);m=fw(m)
        mark['b0_las']=b.tolist()
    f,g,scale=native_tkd(lf,m,vox,b)
    mark.update(prior_seconds=time.perf_counter()-bl,scale=scale,vox=np.asarray(vox).tolist())
    out=np.zeros_like(f,dtype=np.float64)
    if np.any(f):
        den=np.zeros((*f.shape[:2],1),dtype=np.float64)
        for seed,offset in enumerate(OFF):
            y=rollout(net,f,g,vox,offset,seed)
            w=original.reliability(f.shape,offset)
            out+=y*w;den+=w
        assert den.min()>0
        out=out*(scale/den)
    out=np.where(m,out,0.).astype('f')
    if ref is not None:out=bw(out)
    assert np.isfinite(out).all()
    return out,dict(mark,seconds=time.perf_counter()-bl)
def saveimg(p,y,ref):
    assert y.shape==ref.shape[:3] and np.isfinite(y).all()
    img=nib.Nifti1Image(y.astype('f',copy=False),ref.affine)
    img.set_qform(ref.affine,code=1);img.set_sform(ref.affine,code=1)
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=p.parent) as scratch:
        t=Path(scratch)/p.name;nib.save(img,t)
        assert np.array_equal(array(t),y) and np.allclose(nib.load(t).affine,ref.affine,atol=.0002,rtol=0)
        os.replace(t,p)
def get_native(case,clinical=False):
    if clinical:
        d=OLD/'clinical'/case/'field';fp=d/'ECF11.nii.gz';mp=d/'mask.nii.gz'
        r=load(d/'ECF11.json');assert sha(fp)==r['local']
        assert sha(mp)==load(d/'ECF00.json')['mask']
        ref=nib.load(fp);vox=nib.affines.voxel_sizes(ref.affine)
        b=ref.affine[2,:3]/vox
    else:
        d=OLD/'attribution'/case;o=OLD/'echo'/case;fp=d/'local_known.nii.gz';mp=o/'field/mask.nii.gz'
        r=load(d/'input.json')
        pin(fp,r['fields']['local_known']['hash']);pin(mp,r['mask_hash'])
        for op in ['v4','MEDI','iLSQR80','xQSM']:
            z=load(d/(op+'.json'))
            assert z['mask']==r['mask_hash'] and z['sha_input']==r['fields']['local_known']['hash']
        ref=nib.load(fp);vox=nib.affines.voxel_sizes(ref.affine)
        b=np.asarray(load(o/'observation.json')['b'])
    m=array(mp)>.5;lf=array(fp)
    assert m.shape==lf.shape and np.allclose(nib.load(mp).affine,ref.affine,atol=.0002,rtol=0)
    return (lf,m,vox,b,ref),dict(case=case,lf_hash=sha(fp),mask_hash=sha(mp))
def attempt(p,net,receipt,feed):
    p.parent.mkdir(parents=True,exist_ok=True);marker=p.parent/(p.name.split('.')[0]+'.json')
    with (p.parent/(p.name+'.lock')).open('a') as h:
        fcntl.flock(h,fcntl.LOCK_EX)
        if marker.is_file():
            r=load(marker);assert r['checkpoint']==receipt['checkpoint'] and r['code']==receipt['code']
            pin(p,r['sha']);return False
        args,extra=feed()
        y,info=predict(net,*args)
        if p.suffix=='.npy':write_np(p,y)
        else:saveimg(p,y,args[-1])
        write(marker,{**receipt,**info,**extra,'sha':sha(p),'stamp':time.time()})
        print(receipt['tag'],p.name,'%.2fs'%info['seconds'],time.asctime(),flush=True)
        return True
def get_v1(r):
    p=pin(BM/r['input'],r['input_sha256'])
    with np.load(p,allow_pickle=False) as z:
        return (z['local_field_ppm'],z['mask'].astype(bool),z['spacing_mm'],z['b0']),dict(case=r['case'],input_sha=r['input_sha256'])
def cases():
    records=[r for r in load(pin(BM/'benchmark_manifest.json',V1))['cases'] if r['split']=='regression']
    assert len(records)==62
    return records
def eval_v1(tag):
    pin(BM/'metrics.py','b38be559037082839ada4e3c70a61e4d3d719497d1c58879f657a4ba5f9a676e')
    dest=V1DIR/tag
    for r in cases():
        n=r['case'];p=dest/'pred'/(n+'.npy')
        q=load(p.with_suffix('.json'));pin(p,q['sha']);assert q['input_sha']==r['input_sha256']
    done=dest/'score.json'
    if done.is_file():
        for f,h in load(done).items():pin(dest/'eval'/f,h)
        return
    subprocess.run([sys.executable,'-B','evaluate.py','--split','regression','--predictions',str(dest/'pred'),'--output',str(dest/'eval')],cwd=BM,check=True)
    out=dest/'eval'
    with (out/'per_case.csv').open() as f:assert len(list(csv.DictReader(f)))==62
    write(done,{name:sha(out/name) for name in ['metrics.json','per_case.csv','per_delta.csv']})
def simrows():
    a=load(OLD/'observations.json');assert len(a)==64
    assert {x['case_id'] for x in a}=={r['case_id'] for r in rows('test_new')+rows('test_stress')}
    return sorted(a,key=lambda r:(r['group']!='original_frozen49',r['size']!=480,r['case_id']))
def run(tag,mode,part=0,parts=1):
    assert mode in ['clinical','sim','v1']
    seedfix();net,receipt=load_network(tag)
    if mode=='v1':
        for r in cases()[part::parts]:attempt(V1DIR/tag/'pred'/(r['case']+'.npy'),net,receipt,lambda:get_v1(r))
    else:
        ids=CASES if mode=='clinical' else [r['case_id'] for r in simrows()]
        for k in ids[part::parts]:
            attempt(ROOT/mode/tag/(k+'.nii.gz'),net,receipt,lambda:get_native(k,mode=='clinical'))
    print('predicted',tag,mode,part,parts,time.asctime(),flush=True)
if __name__=='__main__':
    tag,mode=sys.argv[1:3];s=list(map(int,sys.argv[3:]))
    if mode=='evaluate':eval_v1(tag)
    else:
        with device_lock():run(tag,mode,*s)
        if mode=='v1' and not s:eval_v1(tag)
