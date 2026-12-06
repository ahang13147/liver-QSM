"""Construct clean DICOM-template susceptibility from segmented organ geometry alone."""
import csv
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(os.environ.get('QSM_DATASET', '.')).resolve()
CHIS = np.zeros(51, dtype=np.float32)
# TotalSegmentator total_mr numerical codes. Ppm relative to reference muscle.
for codes, val in [
    ([1],.13), ([2],.18), ([3,5],.15), ([4,13,20],.18), ([6,14,15],.17),
    ([7],.07), ([8,9,16,17],.08), ([18,19],-.05), ([21],.14), ([23,26,27],-.05),
    ([24,28,29],.42), ([25],.343), (list(range(30,40)),-.15),
]:
    CHIS[codes] = val
# Synthetic compartment-specific acquisition parameters, never read from magnitude.
FATS = np.full(51,.05,dtype=np.float32)
FATS[[1,2,3,5]] = [.025,.04,.04,.035]
FATS[[4,16,20,23,24,25,26,27,28,29]] = .01
FATS[[7,18,19]+list(range(30,40))]=.16
R2S = np.full(51,35.,dtype=np.float32)
R2S[[1,2,3,4,5,6,7,19,20,21,23,24,25]] = [36,28,28,14,42,30,33,55,25,31,25,29,28]

def fingerprint(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def volume(a,path,img):
    out = nib.Nifti1Image(a,img.affine)
    out.header.set_xyzt_units('mm')
    for kind in ('qform','sform'):
        x,code=getattr(img,'get_'+kind)(coded=True)
        getattr(out,'set_'+kind)(x,int(code))
    nib.save(out,path)

def make(row):
    key = row['source_key']
    prior = ROOT/'sources'/key
    lab_path = prior/'labels.nii.gz'
    ref = nib.load(prior/'magnitude.nii.gz') # geometry only
    assert ref.shape==(480,480,40)
    sp=nib.affines.voxel_sizes(ref.affine)
    assert np.allclose(sp,row['spacing_mm'],atol=1e-3)
    def read(path):
        other=nib.load(path);assert other.shape==ref.shape and np.allclose(ref.affine,other.affine,atol=2e-4)
        return np.asarray(other.dataobj)
    labels=read(lab_path).astype(np.uint8);assert labels.max()<=50
    body_path=prior/'body_mask.nii.gz'
    body=read(body_path)>0
    liver=labels==5
    archived=read(prior/'liver_mask.nii.gz')>0
    dice=float(2*np.count_nonzero(liver & archived)/(liver.sum()+archived.sum()))
    assert dice>.75 and liver.sum()>5000 and np.unique(labels[body]).size>=6
    lungs=body & np.isin(labels,[10,11])
    valid=body & ~lungs
    # Limit transitions to deterministic partial volumes at tissue interfaces.
    # Uniform interiors, including reference muscle, remain exactly constant.
    sigma=np.array([.65,.65,.75])/sp
    valid_f=valid.astype(np.float32)
    w=ndi.gaussian_filter(valid_f,sigma=sigma,mode='nearest')
    def mixture(lut):
        pv=ndi.gaussian_filter(lut[labels]*valid_f,sigma=sigma,mode='nearest')
        return np.divide(pv,w,out=np.zeros_like(pv),where=valid)
    arrays=dict(chi_gt=mixture(CHIS),fat_fraction=mixture(FATS),r2star=mixture(R2S),
        roi_mask=valid.astype('u1'),body_mask=body.astype('u1'),lung_mask=lungs.astype('u1'),
        gas_mask=np.zeros(ref.shape,'u1'))
    interior=ndi.binary_erosion(liver&valid,structure=np.ones((3,3,3),bool),iterations=4)
    assert interior.sum()>100 and np.max(np.abs(arrays['chi_gt'][interior]-.15))<3e-6
    acq=json.loads((prior/'acquisition.json').read_text())
    sid=row['id']; dest=ROOT/'truth_sources'/f'sample_{sid:06d}';tmp=dest.with_name('.'+dest.name+'.dicom')
    if not dest.exists():
        tmp.mkdir(parents=True,exist_ok=True)
        for name,a in arrays.items():
            assert np.isfinite(a).all()
            p=tmp/(name+'.nii');volume(a,p,ref)
            check=nib.load(p)
            assert np.array_equal(check.affine,ref.affine) and np.array_equal(np.asarray(check.dataobj),a)
        rec=dict(id=sid,source=row['source'],source_key=key,split=row['split'],severity=row['severity'],phenotype=row['phenotype'],
                 echo_times_ms=acq['echo_times_ms'],center_frequency_hz=acq['center_frequency_Hz'],
                 B0_T=acq['B0_T'],shape=list(ref.shape),spacing_mm=sp.tolist(),slice_thickness_mm=5,
                 tissue_assignment='fixed normal constants, deterministic interface averaging only; no random function or intensity input',
                 reference='muscle, zero ppm',partial_volume_kernel_sigma_mm=[.65,.65,.75],
                 truth_label='synthetic susceptibility; donor provides segmentation geometry only',
                 bowel_gas='no segmented gas label; zero intracavity gas source in these geometry-only donors',
                 air_source='anatomical lung and exterior air provided separately to the acquisition simulator',
                 labeled_tissues=int(len(np.unique(labels[body]))),liver_dice=dice,
                 segmentation_sha256=fingerprint(lab_path),body_segmentation_sha256=fingerprint(body_path),
                 chi_sha256=fingerprint(tmp/'chi_gt.nii'),liver_core_voxels=int(interior.sum()),liver_core_max_deviation_ppm=float(np.max(abs(arrays['chi_gt'][interior]-.15))))
        (tmp/'meta.json').write_text(json.dumps(rec,indent=2,allow_nan=False));tmp.rename(dest)
    else:
        rec=json.loads((dest/'meta.json').read_text());assert rec['source_key']==key and fingerprint(dest/'chi_gt.nii')==rec['chi_sha256']
    return rec

def run():
    with (ROOT/'dicom_truth.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows=[r for r in json.loads((ROOT/'plan.json').read_text()) if r['source']=='dicom']
        assert len(set(r['source_key'] for r in rows))==len(rows)==13
        stats=[]
        for row in rows:
            r=make(row);stats.append(r);print(r['id'],r['liver_dice'],r['liver_core_max_deviation_ppm'],flush=True)
        (ROOT/'dicom_truth_audit.json').write_text(json.dumps(stats,indent=2,allow_nan=False))

if __name__=='__main__':run()
