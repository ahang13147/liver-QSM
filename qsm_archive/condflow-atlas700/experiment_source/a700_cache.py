"""New immutable clean CondFlow cache. Only original v4 historical cases plus the current ATLAS700."""
import sys,hashlib,time,os,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
RES=HERE.parent/'cf4_res_20261215';sys.path.insert(0,str(RES))
import common_res as c
from common_res import sha,pin,write,load,write_np,nib,np,ndi,fft
from concurrent.futures import ThreadPoolExecutor
sys.path.append(str(c.OLD))
from bfr_two_board import physical_sphere_kernel
WORK=HERE/'recover_01'
CLEAN=WORK/'clean'
PLAN=HERE/'plan.json'
PHASH='58c0b8e8d5eece598cf501b24a7a7b30ea50ee14a00a6fd313f4b445b8f2c9a0'
def plan():return load(pin(PLAN,PHASH))
def case(n):return f'sample_{n:06d}'
def validity(raw,v):
    ctr=physical_sphere_kernel(v,4.,10)[0]>0
    shape=tuple(fft.next_fast_len(n+k-1) for n,k in zip(raw.shape,ctr.shape))
    k=fft.rfftn(ctr.astype('f'),s=shape)
    y=fft.irfftn(fft.rfftn(raw.astype('f'),s=shape)*k,s=shape,overwrite_x=True)
    val=y[tuple(slice(b//2,b//2+n) for n,b in zip(raw.shape,ctr.shape))]
    assert float(np.max(np.abs(np.rint(val)-val)))<.125
    return ndi.binary_erosion(raw,iterations=2)&(val>ctr.sum()-.5)
def make(p):
    n=p['id'];k=case(n);d=HERE/'data'/k;o=CLEAN/k;info=o/'meta.json'
    assert p['split'] in ('train','validation')
    if info.is_file():
        a=load(info);assert a['cache_script']==sha(__file__);return a
    meta=load(d/'meta.json');assert all(meta[f]==v for f,v in p.items())
    ref=nib.load(d/'roi_mask.nii');vox=nib.affines.voxel_sizes(ref.affine);b=np.asarray(meta['b0_voxel'])
    fw,bw,v,u=c.orient(ref,vox,b)
    mask=np.asanyarray(ref.dataobj)>0;valid=fw(validity(mask,vox))
    field=fw(c.array(d/'phi_local_clean.nii'))
    lab=fw(c.array(d/'chi_gt.nii'))
    assert mask.sum()==meta['voxels'] and abs(lab.sum(dtype='d')/mask.sum())<1.e-7
    f,g,scale=c.native_tkd(field,valid,v,u)
    assert 0<scale<10 and np.isfinite(g).all() and valid.sum()>.2*mask.sum()
    assert np.max(abs(f[valid]*scale-field[valid]))<2.e-6
    files={}
    for name,x in [('field',f),('tkd',g),('mask',valid),('target',lab)]:
        path=o/(name+'.npy');write_np(path,x);files[name]=sha(path)
    row=dict(id=k,num=n,split=p['split'],resolution=p['matrix'],cohort='ATLAS700',source=p['source'],template=p['template'],
         severity=p['severity'],mask_voxels=int(valid.sum()),coverage=float(valid.sum()/mask.sum()),scale=scale,vox=v.tolist(),b=u.tolist(),
         shape=list(f.shape),src=meta['chi_sha256'],phi_hash=sha(d/'phi_local_clean.nii'),files=files,cache_script=sha(__file__))
    write(info,row)
    return row
def base():
    pin(c.PARENT,c.H0);pin(c.BM/'benchmark_manifest.json',c.V1)
    old=[q for q in load(RES/'cache_index.json') if q['cohort']=='v4_historical500']
    refs={a['case_id']:a for k in ['train_combined','validation_combined'] for a in c.rows(k) if a['cohort']=='v4_historical500'}
    assert len(old)==len(refs)==500 and sum(x['split']=='train' for x in old)==450
    for x in old:
        r=refs[x['id']]
        assert x['src']==r['truth_voxel_sha256'] and r['split']==x['split'] and x['cohort']==r['cohort']
        x['severity']=r['severity']
        for nm in x['files']:assert (c.CACHE/x['id']/(nm+'.npy')).exists()
    return old
def run():
    a=base();rows=[p for p in plan() if p['split']!='test'];assert len(rows)==630
    ids=[int(x) for x in sys.argv[1:]]
    if ids:rows=[p for p in rows if p['id'] in ids]
    items=[];t=time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for r in pool.map(make,rows):
            items.append(r)
            if len(items)%20==0 or len(items)==1:print(len(items),time.asctime(),round(time.time()-t,2),flush=True)
    if not ids:
        assert len({x['id'] for x in a+items})==1130
        write(WORK/'clean_index.json',items+a)
    print('DONE',len(items),len(a),flush=True)
if __name__=='__main__':run()
