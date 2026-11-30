"""Same frozen core slice and color limits as the SR comparison."""
from pathlib import Path
import gc, json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from frozen_model import ROOT,SR,ARMS,restore,cuda_context,sr
import validate_lr as val

@torch.inference_mode()
def main():
    cuda_context()
    out=ROOT/'results';out.mkdir(exist_ok=True)
    sys.path.insert(0,str(val.DUAL));sys.path.insert(0,str(val.V2))
    import common_v2
    m=val.manifest(val.V2/'dataset_manifest.json',val.V2_HASH)
    base=next(r for r in m if r['kind']=='real_base' and r['condition']=='original')
    row=next(r for r in m if r['source']==base['source'] and r['kind']=='real_delta' and r['condition']=='original' and np.isclose(r['amplitude_ppm'],.03))
    d=common_v2.inputs(base);label=common_v2.labels(row);center=np.array(row['center'],int)
    with np.load(val.V2/base['input']) as z:a,b=z['noise'],z['noise_independent']
    assert sr.digest(val.V2/row['injection_input'])==row['injection_input_sha256']
    with np.load(val.V2/row['injection_input']) as z:delta=z['delta_field']*.03
    ref=d['mask'] & d['reference'];space=d['spacing'];m=d['mask']
    half=np.ceil(50/np.array(space[:2])).astype(int)
    sl=tuple(slice(int(max(0,c-h)),int(min(n,c+h+1))) for c,h,n in zip(center[:2],half,m.shape[:2]))+(int(center[2]),)
    def crop(x):return np.ma.masked_where(~m[sl].T,(x-x[ref].mean())[sl].T)
    images=[[crop(np.zeros_like(delta)),crop(label['chi']),crop(label['chi'])]]
    fields=[d['field']+a,d['field']+b,(d['field']+a)+delta,(d['field']+b)+delta]
    provenance={}
    for name in ('N00','SR03',*ARMS):
        if name=='N00':network=sr.load_model('baseline').eval();provenance[name]=sr.PARENT_SHA
        elif name=='SR03':
            p=SR/'runs/learned/final.pt';network=sr.load_model('learned',p).eval();provenance[name]=sr.digest(p)
        else:
            p=ROOT/'runs'/name/'final.pt';network=restore(p);provenance[name]=sr.digest(p)
        def t(x):return torch.as_tensor(np.asarray(x).copy(),device='cuda',dtype=torch.float32)[None,None]
        mag,mask=t(d['magnitude']),t(m);pred=[network(t(x),mag,mask,space,d['b0'])[0,0].cpu().numpy() for x in fields]
        images.append([crop(pred[1]-pred[0]),crop(pred[2]-pred[0]),crop(pred[3]-pred[0])]);del pred,network;gc.collect()
    fig,axes=plt.subplots(len(images),3,figsize=(7.4,12),constrained_layout=True)
    for i,(name,imgs) in enumerate(zip(['Known change','N00','SR03',*ARMS],images)):
        for j,img in enumerate(imgs):
            ax=axes[i,j]; ax.set_xticks([]);ax.set_yticks([])
            im=ax.imshow(img,vmin=-.06,vmax=.06,cmap='RdBu_r',origin='lower',aspect=space[1]/space[0],interpolation='nearest')
            ax.contour(label['core'][sl].T.astype(float),[.5],colors='#444444',linewidths=.48)
            if j==0:ax.set_ylabel(name)
            if i==0:ax.set_title(['Zero change','Same noise','Cross noise'][j])
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.45,label='ppm')
    fig.savefig(out/'weak_increment_maps.png',dpi=145);plt.close(fig)
    val.write(out/'maps_provenance.json',dict(frozen_case=row['case'],native_slice=int(center[2]),range_ppm=[-.06,.06],reference='fixed',weights_sha256=provenance))
if __name__=='__main__':main()
