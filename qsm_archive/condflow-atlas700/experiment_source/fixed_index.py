"""ATLAS700 frozen inverter experiment. Train/validation metadata only; no test label I/O."""
from a700_cache import *
from collections import Counter
from scipy import ndimage as nd
from threading import Lock
EXP=HERE/'fixed_inv_01'
INDEX=EXP/'roi_trainval'
def meta(a):
    k=a['id'];d=HERE/'data'/k; ref=nib.load(d/'lesion_mask.nii')
    fw=c.orient(ref,np.ones(3),np.array([0.,0.,1.]))[0]
    mask=np.load(pin(CLEAN/k/'mask.npy',a['files']['mask']),mmap_mode='r')
    obs=WORK/'observations'/k
    r=load(WORK/'checks'/(k+'.json'));assert r['split']==a['split'] and a['split']!='test'
    assert np.allclose(ref.affine,nib.load(obs/'support.nii').affine,atol=1e-5)
    x=fw(np.asarray(ref.dataobj)>0)
    assert mask.dtype==bool and mask.shape==x.shape
    out=dict(case=k,split=a['split'],lesion_sha=sha(d/'lesion_mask.nii'),n=0)
    if x.any():
        nr=int((x&mask).sum())
        shell=(nd.binary_dilation(x,iterations=3)&~x)&mask
        nout=int(shell.sum())
        assert nr>0 and nout>0,(k,nr,nout)
        target=INDEX/(k+'.npy')
        y=np.where(mask&x,1,shell.astype('u1')*2).astype('u1')
        write_np(target,y)
        out.update(n=nr,shell=nout,sha=sha(target))
    assert (out['n']==0)==(a['severity']=='normal'),k
    if a['split']=='train' and a['num']%5==0:
        f=fw(c.array(pin(obs/'observed/phi_local_estimated.nii',r['views'][0]['lf'])))[mask][::7]
        t=np.load(CLEAN/k/'field.npy',mmap_mode='r')[mask][::7]*a['scale']
        out['stats']=[np.std(f).item(),*np.percentile(abs(f-t),[50,75,90,95,99]).tolist()]
    return out
if __name__=='__main__':
    INDEX.mkdir(parents=True,exist_ok=True)
    assert not (EXP/'index.json').exists()
    rows=[r for r in load(WORK/'clean_index.json') if r['cohort']=='ATLAS700']
    assert len(rows)==630 and {(r['id'],r['split']) for r in rows}=={(case(a['id']),a['split'])for a in plan() if a['split']!='test'}
    with ThreadPoolExecutor(max_workers=4)as pool:
        records=[]
        for r in pool.map(meta,rows):
            records.append(r)
            if len(records)%100==0:print(len(records),time.asctime(),flush=True)
    counts=Counter((r['split'],r['n']>0)for r in records)
    print(counts)
    assert counts=={('train',False):400,('train',True):160,('validation',False):50,('validation',True):20}
    print(np.percentile([r['stats'] for r in records if 'stats'in r],[25,50,75],axis=0))
    write(EXP/'index.json',dict(code=sha(__file__),clean=sha(WORK/'clean_index.json'),data=sha(WORK/'trainval_observations.json'),plan=PHASH,items=records))
    print('DONE',sha(EXP/'index.json'),time.asctime())
