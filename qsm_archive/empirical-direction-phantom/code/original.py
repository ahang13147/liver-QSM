"""Generate clean analytical susceptibility volumes on the Silva phantom's 23-tissue anatomy."""
import csv
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import h5py
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

ROOT=Path(os.environ.get('QSM_DATASET', '.')).resolve()
MODEL=Path(os.environ.get('QSM_ATLAS_MODELS', 'src/models')).resolve()
FOV=np.array([350.,350.,100.])
RANGES={'mild':(.055,.15),'moderate':(.20,.40),'severe':(.48,.95)}
STAGES=['mild','moderate','severe']

@lru_cache(maxsize=1)
def atlas():
    asset=MODEL/'common/tissue_masks.jld2'
    with h5py.File(asset) as f:
        # JLD2/HDF5 stores Julia spatial axes reversed. The actual Julia generator
        # then permutes Julia axes (2,1,3). These two operations give (1,2,0).
        lab=np.ascontiguousarray(f['tissue_masks'][...].transpose(1,2,0)).astype('u1')
    assert lab.shape==(192,192,80) and lab.max()==23
    source_csv=MODEL/'healthy_subject/chi_model.csv'
    with source_csv.open(encoding='utf-8-sig') as fp:
        table=list(csv.DictReader(fp)); levels=np.array([0]+[float(r['susc']) for r in table],np.float32)
    assert table[4]['tissue']=='Liver' and table[21]['tissue']=='Muscle'
    spacing=FOV/np.array(lab.shape)
    # The two principal superior, left/right air components are lung bases.
    groups,n=ndi.label(lab==23)
    sizes=np.bincount(groups.ravel())
    main=np.argsort(sizes[1:])[::-1][:2]+1
    centers=np.array(ndi.center_of_mass(lab==23,groups,main))
    assert np.all(centers[:,2]>65) and np.ptp(centers[:,0])>45
    lung=np.isin(groups,main)
    colon=(lab==12)
    lumen=ndi.distance_transform_edt(colon,sampling=spacing)>2.5
    gas=((lab==23)&~lung)|lumen
    body=lab>0
    roi=body & ~lung & ~gas
    liver=lab==5
    dist=ndi.distance_transform_edt(liver,sampling=spacing).astype('f4')
    return lab,levels,spacing,body,gas,lung,roi,dist,hashlib.sha256(asset.read_bytes()).hexdigest(),hashlib.sha256(source_csv.read_bytes()).hexdigest()

def anomalies(row,lab,distance,spacing,rng):
    liver=lab==5
    delta=np.zeros(lab.shape,'f4')
    grade=row['severity'];pattern=row['phenotype'];records=[]
    if grade=='normal':
        assert pattern=='normal'
        return delta,records,0.
    severity=STAGES.index(grade)
    low,high=RANGES[grade]
    peak=float(rng.uniform(low,high))
    if pattern=='diffuse':
        delta[liver]=peak
    else:
        assert pattern in ('speckled','tumor_like')
        spots=int(rng.integers([4,7,11][severity],[8,13,20][severity])) if pattern=='speckled' else 1
        for i in range(spots):
            if pattern=='speckled':
                radii=rng.uniform([2.7,3.1,3.5][severity],[4.3,5.4,6.5][severity],3)
            else:
                major=rng.uniform([8.,10.,13.][severity],[13.,17.,23.][severity])
                radii=major*rng.uniform(.69,1.,3)
            candidates=np.argwhere(distance[::2,::2,::2]>min(max(radii)+1.,float(distance.max())-1))*2
            center=candidates[int(rng.integers(len(candidates)))]
            ext=np.ceil((radii+1.5)/spacing).astype(int); lo=np.maximum(center-ext,0);hi=np.minimum(center+ext+1,lab.shape)
            sl=tuple(slice(a,b) for a,b in zip(lo,hi))
            axes=[(np.arange(a,b)-c)*sp/ra for a,b,c,sp,ra in zip(lo,hi,center,spacing,radii)]
            rr=np.sqrt(axes[0][:,None,None]**2+axes[1][None,:,None]**2+axes[2][None,None,:]**2)
            # A compact uniform core and smooth transition continuous in physical space.
            frac=np.clip((1-rr)/.28,0,1);frac=frac*frac*(3-2*frac)
            amp=peak if i==0 else rng.uniform(.85,1.)*peak
            delta[sl]=np.maximum(delta[sl],(frac*amp*liver[sl]).astype('f4'))
            records.append(dict(native_center_ijk=center.tolist(),native_radius_mm=radii.tolist(),peak_delta_ppm=float(amp)))
    return delta,records,peak

def smooth(a):
    return ndi.gaussian_filter(np.asarray(a,dtype=np.float32),(.52,.52,.45),mode='nearest')

def build(row,folder):
    lab,levels,native_sp,body,gas,lung,roi,distance,assetsha,csvsha=atlas()
    rng=np.random.default_rng(int(row['seed']))
    spacing=np.asarray(row['spacing_mm']);shape=tuple(np.rint(FOV/spacing).astype(int))
    theta=np.deg2rad(rng.uniform(-3,3));c,s=np.cos(theta),np.sin(theta)
    rotation=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    deformation=rotation@np.diag(rng.uniform([.968,.968,.981],[1.032,1.032,1.019]))
    shift=rng.uniform([-3,-3,-.6],[3,3,.6])
    matrix=np.diag(1/native_sp)@np.linalg.inv(deformation)@np.diag(spacing)
    offset=(np.array(lab.shape)-1)/2-matrix@((np.array(shape)-1)/2)-np.diag(1/native_sp)@np.linalg.inv(deformation)@shift
    def resample(a,order=1):
        return ndi.affine_transform(a,matrix,offset,output_shape=shape,order=order,prefilter=False,mode='constant',cval=0.)
    body_out=resample(body.astype('u1'),0)>0
    gas_out=resample(gas.astype('u1'),0)>0
    lung_out=resample(lung.astype('u1'),0)>0
    roi_out=body_out&~gas_out&~lung_out
    aff=np.diag([-spacing[0],spacing[1],spacing[2],1.]);aff[:3,3]=-aff[:3,:3]@((np.array(shape)-1)/2)
    def save(name,x):
        im=nib.Nifti1Image(x.astype('u1' if x.dtype==bool else 'f4',copy=False),aff)
        im.header.set_xyzt_units('mm');im.set_qform(aff,1);im.set_sform(aff,1)
        nib.save(im,folder/(name+'.nii'))
    for name,x in [('roi_mask',roi_out),('body_mask',body_out),('gas_mask',gas_out),('lung_mask',lung_out)]:save(name,x)
    # Bounded whole-organ variation, constant within homogeneous tissue interiors.
    levels=levels.copy()*rng.uniform(.90,1.10,len(levels))
    levels[5]=rng.uniform(.137,.163);levels[22]=0;levels[12]=.16;levels[23]=0
    delta,lesions,peak=anomalies(row,lab,distance,native_sp,rng)
    weight=resample(smooth(roi))
    def pv(native):
        soft=resample(smooth((native*roi).astype('f4')))
        return np.where(roi_out,soft/np.maximum(weight,1e-5),0).astype('f4')
    difference=pv(delta)
    clean=pv(levels[lab]);clean+=difference
    save('chi_gt',clean)
    r2_tab=np.array([0,32,38,34,33,42,40,15,34,32,36,33,31,42,42,120,63,42,39,35,39,36,36,0],dtype='f4')
    fat_tab=np.array([0,.015,.015,.045,.045,.04,.025,.015,.055,.065,.09,.06,.08,.01,.01,.06,.20,.05,.02,.90,.82,.06,.05,0],dtype='f4')
    save('r2star',pv(r2_tab[lab]+delta*115))
    save('fat_fraction',pv(fat_tab[lab]))
    disease=difference>max(.002,peak*.25)
    assert np.isfinite(clean).all() and not np.any(clean[~roi_out]) and roi_out.sum()>1000
    assert (disease.any())==(row['severity']!='normal')
    if peak:assert .50*peak<=float(difference.max())<=1.0001*peak
    save('lesion_mask',disease)
    # This is physical susceptibility change under the simulated pathology, not added measurement noise.
    if peak:save('pathology_delta_ppm',difference)
    schedule=[[2.941,5.941,8.941,11.941,14.941,17.941],[2.15,5.15,8.15,11.15,14.15,17.15],[1.422,3.616,5.810,8.004]]
    info={**row,'template_asset':'src/models/common/tissue_masks.jld2','template_sha256':assetsha,'healthy_csv_sha256':csvsha,'tissue_means_ppm':levels.tolist(),
          'geometry_shape':list(map(int,shape)),'echo_times_ms':schedule[row['id']%3],'center_frequency_hz':127751000.,'b0_voxel':[0.,0.,1.],
          'chi_reference':'muscle interior = 0 ppm','spatial_random_noise_or_texture_in_chi':False,
          'fov_mm':FOV.tolist(),'native_template_to_output_physical_linear':deformation.tolist(),'translation_mm':shift.tolist(),
          'synthetic_phenotype_not_diagnosis':True,'peak_delta_ppm_before_partial_volume':peak,
          'peak_delta_ppm_after_partial_volume':float(difference.max()),'lesion_volume_mm3':float(disease.sum()*np.prod(spacing)),
          'lesion_mask_threshold_ppm':max(.002,peak*.25),'ellipsoids':lesions,'gas_convention':'lung superior paired components of label 23; other label 23 and eroded colon lumen are cavity gas; gas excluded from tissue truth',
          'pathology_delta_file':'pathology_delta_ppm.nii' if peak else None}
    (folder/'meta.json').write_text(json.dumps(info,indent=2,allow_nan=False))

def make(row,folder):
    if (folder/'meta.json').exists():return
    tmp=folder.parent/(folder.name+'.building');tmp.mkdir(parents=True,exist_ok=True)
    build(row,tmp);tmp.rename(folder)

def worker(row):
    make(row, ROOT/'truth_sources'/f"sample_{row['id']:06d}")
    return row['id']

def main():
    plan=json.loads((ROOT/'plan.json').read_text())
    rows=[r for r in plan if r['source']=='original']
    if not rows:raise ValueError('Missing original cases')
    workers=int(os.getenv('ORIGINAL_WORKERS','5'))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i in pool.map(worker,rows,chunksize=1):print('READY',i,flush=True)
    # Detect extensions of a plan during generation.
    if len(rows)!=sum(r['source']=='original' for r in json.loads((ROOT/'plan.json').read_text())):return main()
    assert all((ROOT/'truth_sources'/f"sample_{r['id']:06d}"/'meta.json').is_file() for r in rows)
    ready=dict(count=len(rows),first=rows[0]['id'],last=rows[-1]['id'],severity=dict(Counter(r['severity'] for r in rows)),template_sha256=atlas()[-2])
    (ROOT/'original_truth_verified.json').write_text(json.dumps(ready,indent=2))
if __name__=='__main__':main()
