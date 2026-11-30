"""Reconstruct a liver-first total/local field from native multi-echo acquisitions.

The liver-only path uses raw echo measurements and the liver segmentation.
The separate body-control subcommand imports the reviewed acquisition-wide fields.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.io import loadmat, savemat
from skimage.restoration import unwrap_phase

from field_numerics import refine_ideal, solve_lbv

SOURCE = Path(__file__).resolve().parent


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def save(path, values, ref):
    image = nib.Nifti1Image(values, ref.affine)
    image.header.set_xyzt_units("mm")
    if values.ndim == 4:
        image.header.set_zooms((*ref.header.get_zooms()[:3], 1.0))
    temp = path.with_name("." + path.name)
    nib.save(image, temp)
    os.replace(temp, path)


def load_img(path, ref):
    img = nib.load(path)
    if img.shape[:3] != ref.shape[:3] or not np.allclose(img.affine, ref.affine, atol=2e-4, rtol=0):
        raise ValueError(f"Grid mismatch in {path.name}")
    return img


def describe(values):
    values = np.asarray(values)
    return dict(zip(("p01","p05","median","p95","p99"), np.percentile(values, [1,5,50,95,99]).tolist()))


def read_native(src, dst):
    ref = nib.load(dst / "magnitude.nii.gz")
    acq = json.loads((src / "acquisition.json").read_text())
    te = np.asarray(acq["echo_times_ms"]) / 1000
    hz = float(acq["center_frequency_Hz"])
    spacing = np.linalg.norm(ref.affine[:3, :3], axis=0)
    axes = ref.affine[:3, :3] / spacing
    if not np.allclose(axes.T @ axes, np.eye(3), atol=5e-4):
        raise ValueError("Non-orthogonal native axes")
    if not np.allclose(ref.affine, np.diag([-1,-1,1,1]) @ np.asarray(acq["affine_LPS"]), atol=0.0002):
        raise ValueError("Acquisition RAS orientation differs from first echo")
    geometry = {"case":dst.name,"shape":list(ref.shape),"voxel_size_mm":spacing.tolist(),
                "b0_dir_voxel":(axes.T @ [0,0,1]).tolist(),"b0_direction_assumption":"scanner B0 parallel to patient superior/inferior; global reversal leaves the dipole unchanged",
                "affine_ras":ref.affine.tolist(),"B0_T":float(acq["B0_T"]),"center_frequency_Hz":hz,
                "echo_times_s":te.tolist(),"phase_unit":"radians","field_unit":"ppm","phase_conversion":acq["phase_formula"],
                "phase_convention":"S=M exp(+i phase); f increases with increasing unwrapped phase vs seconds; absolute scanner sign not independently calibrated"}
    return ref, te, hz, spacing, geometry


def mask_echoes(src, dst, ref, liver, valid, te, center, spacing, work):
    # Work only on first/last occupied planes, with a zero halo for graph boundary conditions.
    xyz = np.where(liver)
    crop = tuple(slice(max(int(v.min())-3, 0), min(int(v.max())+4, n)) for v,n in zip(xyz, liver.shape))
    data = {}
    for name, out, key in [("phase_rad_4d.nii.gz","wrapped_phase_liver_rad.nii.gz","phase"),
                           ("mag_4d.nii.gz","magnitude_echoes_liver.nii.gz","mag")]:
        img = load_img(src/name, ref)
        arr = np.asarray(img.dataobj, dtype=np.float32)
        if arr.shape != (*liver.shape, len(te)):
            raise ValueError("Inconsistent number of echoes")
        if key == "phase" and np.nanmax(np.abs(arr[liver]))>np.pi + .05:
            raise ValueError("Phase exceeds the expected wrapped radians")
        if key == "mag" and not np.array_equal(arr[...,0], np.asarray(ref.dataobj)):
            raise ValueError("First echo differs from segmentation input")
        if not np.isfinite(arr[liver]).all():
            raise ValueError("Nonfinite echo inside liver")
        if key == "mag":
            valid &= (np.min(arr,axis=-1)>0)
        arr = np.where(liver[...,None], arr, np.float32(0))
        save(dst/out, arr, ref)
        data[key] = arr[crop].copy()
    # Pixels with an invalid echo still appear in the original masked 4D deliverables;
    # exclude them only in the estimator's effective ROI.
    roi = valid[crop].copy()
    for arr in data.values():
        arr[~roi] = 0
    savemat(work/"graph_input.mat", dict(**data, mask=roi.astype("uint8"), te_s=te, center_hz=center, voxel_mm=spacing))
    write_json(dst/"liver_phase_masked.json", {"stage":"raw wrapped phases and magnitudes masked before any fitting",
            "echo_times_s":te.tolist(),"n_anatomical_liver":int(liver.sum()),"n_measured":int(valid.sum()),
            "spatial_sampling":"native; no resampling","outside_mask_fill":0,"raw_phase_sha256":checksum(src/"phase_rad_4d.nii.gz"),
            "raw_magnitude_sha256":checksum(src/"mag_4d.nii.gz"),"liver_mask_sha256":checksum(dst/"segmentation/liver_mask.nii.gz")})
    return crop,roi,data


def masked_frequency_graph(data, roi, te):
    # Echo-pair weights are the native complex signal amplitude products.
    # Absolute fit near lost signal is subsequently quantified by the complex residual.
    alias = 1.0 / np.mean(np.diff(te))
    if np.max(np.abs(np.diff(te) - 1/alias)) > 5e-6:
        raise ValueError("Pair-phase initialization requires nearly equal echo spacing")
    signal = data["mag"] * np.exp(1j * data["phase"])
    pair = signal[..., 1:] * np.conj(signal[..., :-1])
    wrapped = np.angle(np.sum(pair, axis=-1))
    phase = unwrap_phase(np.ma.array(wrapped, mask=~roi), rng=20261130)
    initial = np.asarray(phase)[roi] * alias / (2*np.pi)
    # The common offset selected by a phase-unwrapping algorithm is arbitrary.
    turns = int(np.rint(np.median(initial)/alias))
    initial -= turns * alias
    if not np.isfinite(initial).all():
        raise ValueError("Nonfinite masked native frequency")
    return initial, {"method":"masked 3D reliability-sorting phase unwrap (scikit-image), native magnitude-product weighted adjacent-echo phase, deterministic seed",
                     "voxel_region":"liver only", "initial_common_periods_removed":turns}


def liver_first(src, dst, toolkit, unwrap_method):
    begin = time.monotonic()
    ref,te,hz,vox,geometry = read_native(src,dst)
    write_json(dst/"geometry.json",geometry)
    seg = load_img(dst/"segmentation/liver_mask.nii.gz",ref)
    liver = np.asarray(seg.dataobj)>0
    if liver.sum() < 1000:
        raise ValueError("Missing anatomical support")
    work = dst/"fit_work"
    work.mkdir(exist_ok=True)
    valid=liver.copy()
    crop,roi,data = mask_echoes(src,dst,ref,liver,valid,te,hz,vox,work)
    save(dst/"support_total_liver.nii.gz",valid.astype("uint8"),ref)
    print("raw liver phases prepared; cropped liver unwrap starting",unwrap_method,flush=True)
    if unwrap_method=="medi-spurs":
        env = dict(os.environ, QSM_MEDI_FUNCTIONS=str(toolkit), QSM_FIELD_WORK=str(work))
        with (work/"graph.log").open("w") as log:
            subprocess.run(["matlab","-nodesktop","-nosplash","-batch","liver_spurs_graph"],cwd=SOURCE,env=env,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        g=loadmat(work/"graph_result.mat")
        initial=g["initial_hz"][roi].astype(float)
        graph={"method":"MEDI SPURS","unwrap_iterations":int(g["unwrap_iters"].item()),"unfat_iterations":int(g["unfat_iters"].item())}
    else:
        initial,graph=masked_frequency_graph(data,roi,te)
    s=data["mag"][roi]*np.exp(1j*data["phase"][roi])
    alias=1/np.mean(np.diff(te))
    ef=(-3.5e-6*hz + .5*alias) % alias - .5*alias
    print("unwrap complete; liver-only water/fat branches", graph,flush=True)
    core = ndimage.distance_transform_edt(roi,sampling=vox)[roi] >= 4
    hits=np.flatnonzero(core)
    pilot=hits[np.linspace(0,len(hits)-1,min(15000,len(hits))).astype(int)]
    if len(pilot)<100:
        raise ValueError("Liver has insufficient 4-mm interior")
    shifts=[0.,ef,-ef]
    trials=[]
    for shift in shifts:
        fit=refine_ideal(s[pilot],te,-3.5e-6*hz,initial[pilot]+shift)
        residual=np.sqrt(fit["cost"]/np.maximum(np.sum(abs(s[pilot])**2,axis=1),1e-20))
        fraction=np.abs(fit["fat"])/np.maximum(abs(fit["water"])+abs(fit["fat"]),1e-20)
        trials.append(dict(shift_Hz=shift, median_residual=float(np.median(residual)), median_fat_amplitude_fraction=float(np.median(fraction))))
    # Restrict to water-dominant pilot solutions if compatible with the echoes.
    # Among equivalent residuals, retain the phase unwrap's branch.
    candidates=[i for i,q in enumerate(trials) if q["median_fat_amplitude_fraction"]<0.5] or list(range(3))
    lowest=min(trials[i]["median_residual"] for i in candidates)
    selected=next(i for i in candidates if trials[i]["median_residual"]<=lowest+.002)
    freq=np.zeros(len(s)); residual=np.zeros(len(s)); fat=np.zeros(len(s)); bound=np.zeros(len(s),bool)
    for i in range(0,len(s),24000):
        selection=slice(i,i+24000)
        fit=refine_ideal(s[selection],te,-3.5e-6*hz,initial[selection]+shifts[selected])
        freq[selection]=fit["field"]
        residual[selection]=np.sqrt(fit["cost"]/np.maximum(np.sum(abs(s[selection])**2,axis=1),1e-20))
        fat[selection]=abs(fit["fat"])/np.maximum(abs(fit["water"])+abs(fit["fat"]),1e-20)
        bound[selection]=fit["bound_hit"]
    def expand(values,mask=roi):
        local=np.zeros(mask.shape,np.float32);local[mask]=values
        whole=np.zeros(liver.shape,np.float32);whole[crop]=local
        return whole
    total=expand(freq/hz*1e6)
    save(dst/"total_field_liver_ppm.nii.gz",total,ref)
    save(dst/"liver_fit_relative_complex_residual.nii.gz",expand(residual),ref)
    save(dst/"liver_fit_fat_amplitude_fraction.nii.gz",expand(fat),ref)
    print("liver total field complete; LBV running",flush=True)
    local,internal,q=solve_lbv(total[crop].astype(float)*hz/1e6,roi,vox,peel=1)
    save(dst/"local_field_liver_only_ppm.nii.gz",expand(local[internal]*1e6/hz,internal),ref)
    save(dst/"support_liver_only.nii.gz",expand(np.ones(internal.sum()),internal).astype("uint8"),ref)
    points=ndimage.distance_transform_edt(np.pad(liver,1),sampling=vox)[1:-1,1:-1,1:-1]
    save(dst/"liver_core.nii.gz",((points>=4) & valid).astype("uint8"),ref)
    save(dst/"background_field_liver_ppm.nii.gz",expand(total[crop][internal]-local[internal]*1e6/hz,internal),ref)
    result={"case":dst.name,"status":"complete","elapsed_s":round(time.monotonic()-begin,1),
        "source":"liver-masked original multi-echo magnitude and wrapped phase before 3D unwrapping and fitting; no whole-abdomen field used",
        "tissue_voxels":int(liver.sum()),"fit_voxels":len(s),"effective_lbv_voxels":int(internal.sum()),
        "effective_liver_fraction":float(internal.sum()/liver.sum()),"frequency_period_Hz":float(1/np.diff(te).mean()),
        "fat_model":"single -3.5 ppm resonance with independent complex water and fat amplitudes; no R2* fit",
        "water_dominance_assumption":"if available choose median fat amplitude fraction below 0.5 in 4 mm core; residual near-ties favor initial unwrap branch",
        "pilot_branches":trials,"selected_branch":selected,"phase_unwrap":graph,"bound_hit":int(bound.sum()),"complex_relative_residual":describe(residual),
        "fat_amplitude_fraction_not_PDFF":describe(fat),"total_ppm":describe(freq*1e6/hz),
        "local_ppm":describe(local[internal]*1e6/hz),"LBV":q,"quality_flags":[]}
    if np.median(residual)>.25:result["quality_flags"].append("large fit residual")
    if np.median(fat)>=.5:result["quality_flags"].append("water/fat branch uncertain")
    write_json(dst/"liver_phase_fields_ready.json",result)
    print("liver-first fields ready",result["elapsed_s"],flush=True)


def body_control(src, fields, dst):
    ref,te,hz,vox,geometry=read_native(src,dst)
    inputs=dst/"fit_input"
    hashes=json.loads((inputs/"sha256.json").read_text())
    transfer=json.loads((fields/"transfer_manifest.json").read_text())
    for path,digest in [(inputs/k,v) for k,v in hashes.items()]+[(fields/k,v) for k,v in transfer.items()]:
        if checksum(path)!=digest: raise ValueError("Field archive checksum mismatch: "+path.name)
    total=load_img(inputs/"total_field_Hz.nii.gz",ref).get_fdata(dtype=np.float32)*np.float32(1e6/hz)
    m=np.asarray(load_img(src/"mask_B_air_candidate.nii.gz",ref).dataobj)>0
    local=load_img(fields/"local_field_lbv_ppm.nii.gz",ref).get_fdata(dtype=np.float32)
    valid=np.asarray(load_img(fields/"mask_lbv.nii.gz",ref).dataobj)>0
    liver=np.asarray(load_img(dst/"segmentation/liver_mask.nii.gz",ref).dataobj)>0
    inside=m & liver
    residual=np.asarray(load_img(inputs/"relative_complex_residual.nii.gz",ref).dataobj)
    if not np.array_equal(valid, ndimage.binary_erosion(m,iterations=2)):
        raise ValueError("Historical LBV support incompatible with expected boundary conditions")
    for name,arr in [("support_total",m.astype("uint8")),("support_local",valid.astype("uint8")),
                     ("total_field_ppm",total),("local_field_ppm",local),("background_field_body_ppm",(total-local)*valid)]:
        save(dst/(name+".nii.gz"),arr,ref)
    q=json.loads((fields/"SPURS_QC.json").read_text())
    write_json(dst/"fields_ready.json",{"case":dst.name,"stage":"historical body-support field reference",
        "source_fit_revision":q["processing_revision"],"archived_total_field_sha256":hashes["total_field_Hz.nii.gz"],
        "archived_local_field_sha256":transfer["local_field_lbv_ppm.nii.gz"],"complex_residual_in_liver":describe(residual[inside]),
        "fit_support_fraction_of_liver":float(inside.sum()/liver.sum()),"lbv_support_fraction_of_liver":float((valid & liver).sum()/liver.sum())})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("route",choices=["liver-first","body-control"])
    p.add_argument("--native-inputs",required=True,type=Path)
    p.add_argument("--case-dir",required=True,type=Path)
    p.add_argument("--toolkit",type=Path)
    p.add_argument("--unwrap",choices=["masked-reliability","medi-spurs"],default="masked-reliability")
    p.add_argument("--body-fields",type=Path)
    args=p.parse_args()
    if args.route=="liver-first":
        liver_first(args.native_inputs,args.case_dir,args.toolkit,args.unwrap)
    else:
        body_control(args.native_inputs,args.body_fields,args.case_dir)

