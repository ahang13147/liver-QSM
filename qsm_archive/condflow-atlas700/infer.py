"""Reconstruct an unscaled local field (ppm). See README.md for data requirements."""
import argparse,time,hashlib
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
from models import Model,Bounded,weight_xy
from geometry import orient,grid,coords,native_tkd,OFF
import draw as original
from cf_volume import depth_sampler

C_SHA="d4e9dc37276e10c05dffe79040359855cb89bd2f69c0d68f016730b48579b529"
FRONT_SHA="d793731c9fca421ae82ad94ae63a9285ee7e9b8825ecf0e336d70ba6395e3504"
def digest_stream(f):
    h=hashlib.sha256()
    for chunk in iter(lambda:f.read(2**20),b''):
        h.update(chunk)
    return h.hexdigest()

def load(net,p,required):
    if required:
        with p.open("rb") as f:
            if digest_stream(f)!=required:
                raise ValueError(f"Unexpected release weights in {p}")
    net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
    return net.cuda().eval().requires_grad_(False)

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

@torch.inference_mode()
def restored(net,f,m,v,b,ref):
    if ref is not None:
        fw,bw,v,b=orient(ref,v,b);f=fw(f);m=fw(m)
    to=lambda x:torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32)
    g=net(to(f)[None,None],to(m)[None,None],to(v)[None])[0,0].cpu().numpy()
    assert g.shape==m.shape and np.isfinite(g).all() and not g[~m].any()
    return g if ref is None else bw(g)


@torch.inference_mode()
def run(flow,front,im,field,mask,b0):
    vox=nib.affines.voxel_sizes(im.affine)
    lf=restored(front,field,mask,vox,b0,im) if front is not None else field
    if field.shape[2]<=64 and field.shape[2]%8==0:
        return predict(flow,lf,mask,vox,b0,im)[0]
    fw,bw,v,b=orient(im,vox,b0)
    return bw(depth_sampler(flow,fw(lf),fw(mask),v,b,native_tkd,rollout,original.reliability,OFF))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--field',type=Path,required=True)
    p.add_argument('--mask',type=Path,required=True)
    p.add_argument('--c',type=Path,required=True)
    p.add_argument('--front',type=Path,help="FC18 front. Omit for C only.")
    p.add_argument('--only-front-pipeline',action='store_true',help='Write FC18 only (requires both weights)')
    p.add_argument('--b0',nargs=3,type=float,help='B0 direction in input array axes')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--custom-weights',action='store_true',help='Load your own compatible checkpoints without the release SHA check.')
    args=p.parse_args()
    if args.only_front_pipeline and not args.front:p.error('FC18 requires --front')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():p.error('A CUDA device supporting bfloat16 is required')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    im=nib.load(args.field);mi=nib.load(args.mask)
    if len(im.shape)!=3 or im.shape!=mi.shape or not np.allclose(im.affine,mi.affine,rtol=0,atol=2.e-4):
        p.error('Field and mask must have identical 3-D grids')
    vox=nib.affines.voxel_sizes(im.affine)
    if min(im.shape[:2])<64 or im.shape[2]<8 or nib.aff2axcodes(im.affine)[2] not in ('S','I'):
        p.error('Expected an axial volume with at least 64x64x8 voxels')
    if args.b0 is None and not (int(im.header['qform_code']) or int(im.header['sform_code'])):
        p.error('Unknown orientation. Supply --b0 in the original voxel axes.')
    b=np.asarray(args.b0,dtype=float) if args.b0 else im.affine[2,:3]/vox
    if not np.all(np.isfinite(b)) or np.linalg.norm(b)<1.e-6:p.error('Invalid B0 vector')
    m=np.asarray(mi.dataobj)>.5
    f=np.where(m,np.asarray(im.dataobj,dtype='f'),0.).astype('f')
    if not m.any() or not np.isfinite(f).all():p.error('Check field values and valid mask')
    args.out.mkdir(exist_ok=True,parents=True)
    flow=load(Model(),args.c,None if args.custom_weights else C_SHA)
    for arm in ['C','FC18']:
        if arm=='C' and args.only_front_pipeline:continue
        if arm=='FC18' and not args.front:continue
        dest=args.out/(arm+'.nii')
        if dest.exists():raise FileExistsError(dest)
        rest=load(Bounded(),args.front,None if args.custom_weights else FRONT_SHA) if arm=='FC18' else None
        start=time.perf_counter()
        y=run(flow,rest,im,f,m,b)
        if not np.isfinite(y).all() or y.shape!=m.shape or np.any(y[~m]):raise RuntimeError('Invalid output')
        o=nib.Nifti1Image(y,im.affine,header=im.header.copy())
        o.set_data_dtype(np.float32)
        o.header.set_xyzt_units('mm')
        o.header['descrip']=arm+' QSM ppm'
        o.header['cal_max']=.30
        o.header['cal_min']=-.30
        for form in ['qform','sform']:
            val,code=getattr(im,'get_'+form)(coded=True)
            getattr(o,'set_'+form)(val,int(code))
        nib.save(o,dest)
        print(arm,dest,im.shape,'seconds',round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main()
