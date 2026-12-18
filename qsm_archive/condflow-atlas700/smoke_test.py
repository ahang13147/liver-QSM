"""Small data and layout checks. Optional CUDA integration test with the published weights."""
from pathlib import Path
import tempfile,json,argparse
import nibabel as nib
import numpy as np
import torch
import data, geometry, infer, objectives, train
from cf_volume import depth_sampler

def test_layout():
    for z in [40,45,60,64,85,120]:
        f=np.random.default_rng(71).normal(size=(64,72,z)).astype('f')
        mask=np.ones_like(f,bool);mask[:3]=0
        def echo(net,x,g,v,off,seed):
            assert x.shape[-1]<=64 and x.shape[-1]%8==0
            return x
        y=depth_sampler(None,f,mask,np.ones(3),np.array([0,0,1]),
                        geometry.native_tkd,echo,infer.original.reliability,geometry.OFF)
        assert np.allclose(y,f*mask,atol=1.e-6)
    print('Volume layout OK')

def fixture(root):
    db=[]
    for i in range(4):
        rng=np.random.default_rng(351+i)
        t=np.zeros((64,64,40),'f')
        x,y,z=np.indices(t.shape);m=((x-32)**2+(y-32)**2<26**2)&(z>2)&(z<37)
        r=((x-29)**2+(y-30)**2+(z-20)**2<7**2)&m
        t[m]=rng.normal(0,.04,m.sum())
        if i%2:t[r]+=.15
        t[m]-=t[m].mean()
        d=geometry.kernel(t.shape,[1,1,2.5],[0.,0.,1.])
        field=np.fft.irfftn(np.fft.rfftn(t)*d,s=t.shape,axes=(0,1,2)).astype('f')*m
        a=dict(id=str(i),split='train'if i<2 else'validation',b0=[0.,0.,1.])
        for k,v in [('chi',t),('mask',m.astype('u1')),('clean',field),('observed',field*1.1),('half',field*1.05),('repeated',field*.99),('lesion',r.astype('u1'))]:
            if k=='lesion'and not i%2:continue
            file=f'{i}-{k}.nii'
            nib.save(nib.Nifti1Image(v,np.diag([-1.,1.,2.5,1.])),root/file)
            a[k]=file
        db.append(a)
    path=root/'manifest.json'
    path.write_text(json.dumps(db,indent=2),encoding='utf8')
    return path

def check(root,weights):
    path=fixture(root)
    for stage in ['C','R','FC18']:
        rows=data.prepare(path,root/stage,stage)
        tr,val=train.make_loaders(stage,rows,0,2,0)
        items=[next(iter(tr)),next(iter(val))]
        if stage=='FC18':assert items[0]['ab'] and not items[1]['ab']
        print('Batch OK',stage)
    if not weights:return
    flow=infer.load(infer.Model(),weights/'C_18k.pt',infer.C_SHA)
    front=infer.load(infer.Bounded(),weights/'FC18_front_1k.pt',infer.FRONT_SHA)
    im=nib.load(root/'0-observed.nii',mmap=False)
    x=np.asarray(im.dataobj);m=np.asarray(nib.load(root/'0-mask.nii',mmap=False).dataobj)>0
    for model in [None,front]:
        y=infer.run(flow,model,im,x,m,np.array([0.,0.,1.]))
        assert np.isfinite(y).all() and y.shape==m.shape and not np.any(y[~m])
        print('Output range',float(y.min()),float(y.max()),flush=True)
    front.train().requires_grad_(True)
    loss,stats=objectives.front_loss('FC18',front,flow,items[0],verify=True)
    loss.backward()
    assert all(p.grad is None for p in flow.parameters())
    assert torch.isfinite(stats).all() and all(p.grad is not None for p in front.parameters())
    print('Frozen C and FC18 gradients OK')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path)
    args=p.parse_args()
    test_layout()
    with tempfile.TemporaryDirectory()as scratch:
        try:
            check(Path(scratch),args.weights)
        finally:
            data.files.cache_clear()
            data.labels.cache_clear()
            import gc
            gc.collect()
