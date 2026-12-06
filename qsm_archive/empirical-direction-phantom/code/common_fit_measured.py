"""Fit measured six-echo DICOM using the frozen simulation's water-fat frequency search."""
import argparse
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from signal_forward import FAT_PPM, FAT_WEIGHTS, atomic_json

def echo_basis(te_ms, cf):
    te = torch.as_tensor(te_ms, dtype=torch.float32, device="cuda") * .001
    hz_per_ppm = cf * 1.e-6
    peaks = torch.tensor(FAT_PPM, device="cuda")
    wt = torch.tensor(FAT_WEIGHTS, device="cuda")
    wt /= wt.sum()
    fb = (torch.exp(2j*np.pi*hz_per_ppm*te[:,None]*peaks)*wt).sum(1)
    base = torch.stack([torch.ones_like(fb),fb],dim=1)
    span = float(1/torch.diff(te).median())
    grid = torch.arange(64,device="cuda")*(span/64)-span/2
    relax = torch.tensor([25.,90.,220.],device="cuda")
    q = torch.linalg.qr(base[None]*torch.exp(-relax[:,None,None]*te[None,:,None]))[0]
    demod = torch.exp(-2j*np.pi*te[:,None]*grid)
    model=(q.permute(1,0,2).conj()[:,:,:,None]*demod[:,None,None,:]).reshape(len(te),-1).contiguous()
    return te, hz_per_ppm, span, grid, q, model

def fit(y, te, hz_per_ppm, span, grid, q, model):
    scores=(y@model).reshape(-1,len(q),2,len(grid)).abs().square().sum(2)
    best=scores.flatten(1).argmax(1)
    h,j=best//len(grid),best%len(grid)
    ar=torch.arange(len(y),device="cuda")
    left,mid,right=scores[ar,h,(j-1).clamp_min(0)],scores[ar,h,j],scores[ar,h,(j+1).clamp_max(len(grid)-1)]
    delta=((right-left)/(2*(2*mid-right-left).clamp_min(1e-12))).clamp(-.5,.5)
    delta[(j==0)|(j==len(grid)-1)]=0
    freq=grid[j]+delta*(span/len(grid))
    aligned=y*torch.exp(-2j*np.pi*freq[:,None]*te)
    frame=q[h]
    coef=torch.bmm(aligned[:,None],frame.conj())
    res=aligned-torch.bmm(coef,frame.transpose(1,2)).squeeze(1)
    relative=torch.linalg.vector_norm(res,dim=1)/torch.linalg.vector_norm(y,dim=1).clamp_min(1e-9)
    return (freq/hz_per_ppm).cpu().numpy(), relative.cpu().numpy()

@torch.inference_mode()
def run(ds, out, sid):
    tag=f"sample_{sid:06d}"
    info=json.loads((ds/"data"/tag/"record.json").read_bytes())
    folder=ds/"sources"/info["source_key"]
    dest=out/tag/"real_common"
    if (dest/"record.json").is_file():
        return
    dest.mkdir(exist_ok=True,parents=True)
    ref=nib.load(folder/"signal_support.nii.gz")
    geo=nib.load(ds/"data"/tag/"roi_mask.nii")
    assert ref.shape==geo.shape and np.allclose(ref.affine,geo.affine,rtol=0,atol=2e-4)
    idx=np.flatnonzero(np.asanyarray(ref.dataobj)>0)
    measured=np.load(folder/"measured.npy",mmap_mode="r")
    meta=json.loads((folder/"field_init_ready.json").read_bytes())
    te_ms=info["echo_times_ms"]
    cf=info["center_frequency_hz"]
    assert np.allclose(np.asarray(te_ms)*.001,meta["echo_times_s"]) and np.isclose(cf,meta["center_frequency_Hz"])
    assert measured.dtype.kind=="c" and measured.shape==(len(idx),len(te_ms))
    basis=echo_basis(te_ms,cf)
    phi,res=[np.zeros(ref.shape,dtype="float32",order="C") for _ in range(2)]
    for start in range(0,len(idx),16384):
        sl=slice(start,start+16384)
        y=torch.from_numpy(np.array(measured[sl],dtype=np.complex64)).to("cuda")
        estimates=fit(y,*basis)
        for arr,values in zip((phi,res),estimates):
            arr.ravel()[idx[sl]]=values
    for name,arr in (("phi_fitted",phi),("fit_residual",res)):
        assert np.isfinite(arr).all()
        header=ref.header.copy()
        header.set_data_dtype(np.float32)
        img=nib.Nifti1Image(arr,ref.affine,header=header)
        tmp=dest/(name+".tmp.nii")
        nib.save(img,tmp)
        os.replace(tmp,dest/(name+".nii"))
    atomic_json(dest/"record.json",dict(id=sid,source_key=info["source_key"],voxels=len(idx),echo_times_ms=te_ms,center_frequency_hz=cf,fit_search_width_hz=basis[2],field_unit="ppm",residual_unit="fraction",reference="native complex echoes; no post-fit recentering",source=str(folder/"measured.npy")))
    print(tag,"real common fit ready",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ids",nargs="+",type=int,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    for sid in args.ids:
        run(args.dataset,args.out,sid)
