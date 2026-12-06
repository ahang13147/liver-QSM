"""Check whether texture gradients concentrate on the known patch-transition planes."""
import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np

def levels(n, width, overlap):
    positions=list(range(0,n-width+1,width-overlap))
    if positions[-1]!=n-width:
        positions.append(n-width)
    i=np.arange(n-1)+.5
    interface=np.zeros(i.shape,dtype=bool)
    for start,end_prev in zip(positions[1:], [p+width for p in positions[:-1]]):
        # "Interface" is the complete band blending adjacent patches.
        interface |= (i>=start)&(i<end_prev)
    return interface

def read(path):
    return np.asanyarray(nib.load(path).dataobj)

def probe(volume,mask,axis):
    a=np.moveaxis(volume,axis,0)
    m=np.moveaxis(mask,axis,0)
    width,overlap = [(72,16),(72,16),(8,2)][axis]
    band=levels(len(a),width,overlap)
    inside=np.percentile(np.nonzero(m)[0],[5,95])
    retain=(np.arange(len(band))>=inside[0])&(np.arange(len(band))<inside[1])
    size=[0,0]
    # Subsample adjacent-voxel gradients at a fixed stride in the plane.
    parts=[[],[]]
    for j in np.where(retain)[0]:
        plane_mask=m[j]&m[j+1]
        vals=np.abs(a[j]-a[j+1])[plane_mask]
        side=int(band[j])
        parts[side].append(vals[::4]);size[side]+=len(vals[::4])
    means=[np.mean(np.concatenate(v),dtype=np.float64) for v in parts]
    return dict(overlap_mean_abs_gradient=means[1],interior_mean_abs_gradient=means[0],
                gradient_ratio=float(means[1]/max(1.e-9,means[0])),n_overlap=size[1],n_interior=size[0])

def main():
    p=argparse.ArgumentParser()
    for name in ('dataset','prior','out'):
        p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args()
    import json
    cases=json.loads((a.dataset/'plan.json').read_bytes())
    rows=[]
    for sid in (4,6,9,13):
        item=next(r for r in cases if r['id']==sid)
        tag=f'sample_{sid:06d}'
        first=a.prior/tag; case=a.out/tag
        mask=(read(first/'components/common_eval_mask.nii')>0) & (read(a.dataset/'sources'/item['source_key']/'signal_support.nii.gz')>0)
        for group,path in [('real',first/'real_common/fit_residual.nii'),('v2_C',case/'C_empirical/fit_residual.nii'),('injected_rms',case/'empirical/relative_rms.nii')]:
            img=read(path)
            for axis in (0,1,2):
                rows.append(dict(id=sid,group=group,native_axis=axis,**probe(img,mask,axis)))
    folder=a.out/'metrics';folder.mkdir(exist_ok=True)
    with (folder/'overlap_gradients.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

if __name__=='__main__':
    main()
