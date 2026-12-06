"""Evaluate measured and simulated residual amplitude and clustered texture with frozen support."""
import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from paired_interference_metrics import (
    add_residuals, measure_field, reader, shared_residual_samples, write_csv,
)

ARMS = {"real": ("prior", "real_common"), "baseline": ("old", ""),
        "v1_A": ("prior", "A_shim"), "v1_C": ("prior", "C_noise"), "v1_D": ("prior", "D_all"),
        "v2_A": ("new", "A_direction"), "B": ("prior", "B_sources"),
        "v2_C": ("new", "C_empirical"), "v2_D": ("new", "D_all")}

def bands(mask, axis):
    v = np.nonzero(mask)[axis]
    p10, p30, p70, p90 = np.percentile(v, [10, 30, 70, 90])
    idx = np.arange(mask.shape[axis])
    return (idx >= p10) & (idx <= p30), (idx >= p70) & (idx <= p90)

def si_difference(img, mask, band):
    # Pair median values across inferior and superior bands at identical axial xy.
    low, high = band
    if min(low.sum(), high.sum()) < 2:
        raise ValueError("Insufficient SI coverage")
    m = mask[::3,::3]
    field = img[::3,::3]
    affected = (m[..., low].sum(-1) >= 2) & (m[..., high].sum(-1) >= 2)
    valid = m[affected]
    value = np.where(valid, field[affected], np.nan)
    if len(value) < 100:
        raise ValueError("Insufficient paired superior-inferior lines")
    return float(np.median(np.nanmedian(value[:,high],1) - np.nanmedian(value[:,low],1)))

def directions(image, mask, xyz_bands):
    metrics = measure_field(image, mask, xyz_bands[0])
    ap = measure_field(image.swapaxes(0,1), mask.swapaxes(0,1), xyz_bands[1])
    return dict(**metrics, signed_ap_ppm=ap["signed_lr_ppm"],
                signed_si_ppm=si_difference(image, mask, xyz_bands[2]))

def component_statistics(high, spacing):
    lab, n = ndi.label(high, structure=np.ones((3,3), dtype=bool))
    x, y = np.where(high)
    if not len(x):
        return 0., 0.
    labels = lab[x,y]
    xx,yy = x*spacing[0],y*spacing[1]
    size = np.bincount(labels, minlength=n+1)[1:]
    areas = size*np.prod(spacing[:2])
    use = (areas >= 6)
    def avg(vals):
        return np.bincount(labels, weights=vals, minlength=n+1)[1:]/size
    vx = np.maximum(0,avg(xx*xx)-avg(xx)**2)+spacing[0]**2/12
    vy = np.maximum(0,avg(yy*yy)-avg(yy)**2)+spacing[1]**2/12
    cov = avg(xx*yy)-avg(xx)*avg(yy)
    disc = np.sqrt((vx-vy)**2+4*cov*cov)
    long = ((vx+vy+disc)/np.maximum(vx+vy-disc, 1.e-15)) >= 9
    return float(size[use].sum()/size.sum()), float(size[use & long].sum()/size.sum())

def pair_corr(arr, ok, lag, axis):
    a, m = (arr,ok) if axis == 0 else (arr.T,ok.T)
    keep = m[:-lag] & m[lag:]
    if keep.sum() < 64:
        raise ValueError("Insufficient paired voxels for spatial correlation")
    left, right = a[:-lag][keep].astype("f8"), a[lag:][keep].astype("f8")
    left -= left.mean()
    right -= right.mean()
    return float((left*right).sum()/np.sqrt((left*left).sum()*(right*right).sum()).clip(1.e-15))

def texture(residual, support, spacing, slab):
    """Same 20 central slices. Remove 6-mm local background before testing correlation/shape."""
    per = []
    for z in range(slab.start,slab.stop):
        mask = support[:,:,z]
        values = residual[:,:,z]
        core = ndi.distance_transform_edt(mask,sampling=spacing[:2]) > 2
        if core.sum() < 1024:
            raise ValueError("Small central-slice mask")
        sigma = 6/spacing[:2]
        norm = ndi.gaussian_filter(mask.astype("f4"),sigma=sigma, mode="constant")
        mean = ndi.gaussian_filter(np.where(mask,values,0),sigma=sigma, mode="constant") / np.maximum(norm,1.e-5)
        centered = values-mean
        high = (centered > np.percentile(centered[core],90)) & core
        organized, elongated = component_statistics(high, spacing)
        # Positional concentration uses un-detrended top-decile residuals.
        xx = np.nonzero(core)[0]
        cut = np.median(xx)
        raw_high = np.nonzero(core & (values > np.percentile(values[core],90)))[0]
        hemi = abs(float((raw_high > cut).mean())-float((xx > cut).mean()))
        row = {"cluster_area6_fraction": organized, "elongated_area6_fraction": elongated,
               "highres_right_share_excess_abs": hemi}
        for mm,key in [(1.5,"1p5"),(4,"4")]:
            xy = [pair_corr(centered,core,max(1,round(mm/spacing[k])),k) for k in range(2)]
            row["corr_"+key+"mm"] = np.mean(xy)
            row["xy_corr_diff_"+key+"mm"] = abs(xy[0]-xy[1])
        per.append(row)
    return {key:float(np.median([r[key] for r in per])) for key in per[0]}

def evaluate(ds, prior, exp, sid, key, target):
    tag=f"sample_{sid:06d}"
    old,first,new=ds/"data"/tag,prior/tag,exp/tag
    roots={"old":old,"prior":first,"new":new}
    ref=nib.load(old/"roi_mask.nii")
    read=reader(ref)
    tr=nib.orientations.ornt_transform(nib.orientations.io_orientation(ref.affine),
                                       nib.orientations.axcodes2ornt(("R","A","S")))
    ras=lambda arr:nib.orientations.apply_orientation(arr,tr)
    original_mask=(read(old/"roi_mask.nii")>0) & (read(ds/"sources"/key/"signal_support.nii.gz")>0)
    joint=original_mask & (read(first/"components/common_eval_mask.nii")>0)
    assert np.array_equal(joint, original_mask & (read(new/"components/common_eval_mask.nii")>0))
    liver=ndi.binary_erosion(read(ds/"sources"/key/"liver_mask.nii.gz")>0,iterations=3)
    oldhot = read(first/"components/noise_hotspot.nii") >= .5
    sampled=shared_residual_samples(joint,liver,oldhot,sid)
    roi=ras(joint)
    zmid=roi.shape[2]//2
    slab=slice(zmid-10,zmid+10)
    main=roi[:,:,slab]
    xyz_bands=[bands(main,i) for i in range(3)]
    spacing=nib.affines.voxel_sizes(nib.as_closest_canonical(ref).affine)
    overview={"id":sid,"z":zmid+1,"roi":roi[:,:,zmid],"original_roi":ras(original_mask)[:,:,zmid],
              "spacing":spacing,"liver":ras(liver)[:,:,zmid]}
    physical_direction=ras(read(new/"components/unilateral_field_ppm.nii"))
    ymid=round(float(np.median(np.where(roi[:,:,zmid])[1])))
    overview.update(direction_ax=physical_direction[:,:,zmid], direction_cor=physical_direction[:,ymid,:],
                    cor_roi=roi[:,ymid,:],cor_y=ymid+1)
    result=[]
    for group,(origin,arm) in ARMS.items():
        folder=roots[origin]/arm
        field=ras(read(folder/"phi_fitted.nii"))
        residual=read(folder/"fit_residual.nii")
        row=dict(id=sid,group=group,**directions(field[:,:,slab],main,xyz_bands))
        add_residuals(row,residual,sampled)
        residual=ras(residual)
        row.update(texture(residual,roi,spacing,slab))
        overview[group]=field[:,:,zmid].astype("f4")
        overview[group+"_res"]=residual[:,:,zmid].astype("f4")
        result.append(row)
        print(sid,group,round(row["body_median_residual"],3),round(row["corr_4mm"],3),flush=True)
    np.savez_compressed(target/f"case_{sid:06d}.npz",**overview)
    return result

def main():
    p=argparse.ArgumentParser()
    for arg in ("dataset","prior","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--ids",nargs="+",type=int,required=True)
    a=p.parse_args()
    metrics=a.out/"metrics";metrics.mkdir(parents=True,exist_ok=True)
    manifest={r["id"]:r for r in json.loads((a.dataset/"plan.json").read_text())}
    records=[]
    for sid in a.ids:
        rows=evaluate(a.dataset.resolve(),a.prior.resolve(),a.out.resolve(),sid,manifest[sid]["source_key"],metrics)
        write_csv(metrics/f"metrics_{sid:06d}.csv",rows)
        records.extend(rows)
    write_csv(metrics/"metrics.csv",records)
    med=[]
    for group in ARMS:
        members=[r for r in records if r["group"]==group]
        med.append(dict(group=group,n=len(members),**{k:float(np.median([r[k] for r in members]))
                    for k in members[0] if k not in ("group","id")}))
    write_csv(metrics/"group_medians.csv",med)

if __name__=="__main__":
    main()
