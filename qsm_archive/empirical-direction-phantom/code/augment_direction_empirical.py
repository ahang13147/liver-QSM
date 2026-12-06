"""Weaker patient-coordinate field gradients and cross-subject complex echo model errors."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from common_fit_measured import echo_basis, fit
from signal_forward import FAT_PPM, FAT_WEIGHTS, atomic_json, save_map

# Increasing-field direction in RAS physical coordinates; independent of measured target data.
DESIGN = {
    4: ("left_to_right", [1, 0, 0], .22, 1),
    6: ("right_to_left", [-1, 0, 0], .24, 3),
    9: ("superior_to_inferior", [0, 0, -1], .17, 8),
    13: ("oblique_right_anterior_superior", [1, .75, .65], .26, 7),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def direction_field(ref, mask, case):
    name, direction, dose, _ = DESIGN[case]
    unit = np.array(direction, dtype="float64")
    unit /= np.linalg.norm(unit)
    # The affine maps native voxel displacement to RAS millimetres, including slice angulation.
    native = unit @ ref.affine[:3, :3]
    axes = [np.arange(n, dtype=np.float32).reshape(tuple(n if j == i else 1 for j in range(3)))
            for i, n in enumerate(mask.shape)]
    coord_mm = sum(a * float(c) for a,c in zip(axes,native)).astype(np.float32)
    lo, hi = np.percentile(coord_mm[mask], [14, 86])
    span = float(hi - lo)
    if span < 10:
        raise ValueError("Insufficient physical field of view for this direction")
    t = (coord_mm - lo) / span
    f0, fmid, f1 = np.logaddexp(0, 6*(np.array([0, .5, 1])-.35))/6
    # Cap maximum local frequency slope at 0.003 ppm/mm, including the steep end of softplus.
    amplitude = min(dose, .003 * span * (f1-f0))
    shim = amplitude * (np.logaddexp(0, 6*(t-.35))/6-fmid)/(f1-f0)
    if not np.isfinite(shim).all():
        raise ValueError("Nonfinite field")
    measure = np.percentile(shim[mask], [14,86])
    assert np.isclose(measure[1]-measure[0], amplitude, atol=1e-4)
    rec = dict(direction=name, direction_ras_unit=unit.tolist(), dose_requested_ppm=dose,
               dose_p14_to_p86_ppm=float(amplitude), projection_span_mm=span,
               p14_to_p86_measured_ppm=float(measure[1]-measure[0]),
               max_derivative_ppm_per_mm=float(amplitude/(span*(f1-f0))),
               native_affine_columns_projected_mm=native.tolist())
    return shim.astype("float32"),rec


def gpu(values):
    return torch.as_tensor(np.ascontiguousarray(values,dtype="float32"),device="cuda")


def sim_acquire(field, mask, fat, r2, info, empirical=None):
    """Frozen noiseless/white-noise draw sequence plus unit-gain donor echo train on target carrier."""
    p = info["observation_parameters"]
    basis = echo_basis(info["echo_times_ms"], info["center_frequency_hz"])
    te, hz_per_ppm, span, _, _, _ = basis
    peaks = torch.tensor(FAT_PPM,device="cuda")
    weights = torch.tensor(FAT_WEIGHTS,device="cuda")
    weights /= weights.sum()
    fat_basis = (torch.exp(2j*np.pi*hz_per_ppm*te[:,None]*peaks)*weights).sum(1)
    nx,ny,nz = field.shape
    gx=torch.linspace(-1,1,nx,device="cuda")[:,None]
    gy=torch.linspace(-1,1,ny,device="cuda")[None,:]
    gain=1+p["gain_xy"][0]*gx+p["gain_xy"][1]*gy
    gen=torch.Generator(device="cuda").manual_seed(p["noise_seed"])
    phi, rel, rms = [torch.zeros_like(field) for _ in range(3)]
    for z in range(nz):
        valid=mask[:,:,z]
        f=fat[:,:,z,None]
        phasor=torch.exp(1j*(p["phase0_rad"]+2*np.pi*field[:,:,z,None]*hz_per_ppm*te))
        signal=gain[:,:,None]*torch.exp(-r2[:,:,z,None]*te)*((1-f)+f*fat_basis)*phasor*valid[:,:,None]
        if empirical is not None:
            d=torch.from_numpy(np.array(empirical[:,:,z,:],dtype=np.complex64,order="C")).to("cuda")
            d_rms=d.abs().square().mean(dim=-1).sqrt()
            if not torch.isfinite(d_rms).all():
                raise ValueError("Non-finite donor echo residual")
            rms[:,:,z]=d_rms*valid
            amp=signal.abs().square().mean(dim=-1,keepdim=True).sqrt()
            signal=signal+d*amp*phasor
        scale=(p["snr"]*np.sqrt(2))**-1
        eps=torch.randn(signal.shape,device="cuda",dtype=torch.complex64,generator=gen)
        signal=signal+eps*(scale*np.sqrt(2))
        obs=signal[valid].contiguous()
        if not len(obs):
            continue
        f_rows=[]; r_rows=[]
        for chunk in obs.split(32768):
            freq, residual=fit(chunk,*basis)
            f_rows.append(freq); r_rows.append(residual)
        phi[:,:,z][valid]=gpu(np.concatenate(f_rows))
        rel[:,:,z][valid]=gpu(np.concatenate(r_rows))
    return phi,rel,rms,span


@torch.inference_mode()
def run(ds, previous, out, sid, field_only):
    if ds==out or previous==out or ds in out.parents or previous in out.parents:
        raise ValueError("Use a separate pilot directory")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    tag=f"sample_{sid:06d}"
    src=ds/"data"/tag; old=previous/tag; dst=out/tag
    comp=dst/"components"; comp.mkdir(parents=True,exist_ok=True)
    info=read_json(src/"record.json")
    ref=nib.load(src/"chi_gt.nii")
    truth_sha=digest(src/"chi_gt.nii")
    previous_audit=read_json(old/"complete.json")
    assert truth_sha==previous_audit["chi_gt_sha256"]==read_json(ds/"truth_sources"/tag/"meta.json")["chi_sha256"]
    def read(path):
        im=nib.load(path)
        if ref.shape!=im.shape or not np.allclose(ref.affine,im.affine,rtol=0,atol=2e-4):
            raise ValueError(f"Geometry mismatch {path}")
        return np.asarray(im.dataobj)

    roi=read(src/"roi_mask.nii")>0
    known=read(src/"phi_total.nii")
    common=read(old/"components/common_eval_mask.nii")>0
    assert np.all(~common|roi)
    shim_np,direction=direction_field(ref,roi,sid)
    shim=gpu(shim_np)
    save_map(comp/"unilateral_field_ppm.nii",shim,ref)
    shutil.copyfile(old/"components/common_eval_mask.nii",comp/"common_eval_mask.nii")
    shutil.copyfile(old/"components/gas_mask.nii",comp/"gas_mask.nii")
    bdst=dst/"B_sources"; bdst.mkdir(exist_ok=True)
    for filename in ("phi_total.nii","phi_fitted.nii","fit_residual.nii","record.json"):
        if not (bdst/filename).exists() or (bdst/filename).stat().st_size!=(old/"B_sources"/filename).stat().st_size:
            shutil.copyfile(old/"B_sources"/filename,bdst/filename)
    btotal=gpu(read(bdst/"phi_total.nii"))
    record=dict(case=sid, frozen_truth_sha256=truth_sha, code_sha256=digest(Path(__file__)),
                direction=direction, source_intervention="verbatim previous B_sources",
                source_record=str(old/"B_sources/record.json"))
    atomic_json(comp/"record.json",record)
    base,mask,valid,fat,r2=gpu(known),gpu(roi).bool(),gpu(common).bool(),gpu(read(src/"fat_fraction.nii")),gpu(read(src/"r2star.nii"))
    def emit(arm,field,support,donor):
        fitted,res,rms,span=sim_acquire(field,support,fat,r2,info,donor)
        arm_dir=dst/arm
        arm_dir.mkdir(exist_ok=True)
        for name,value in [("phi_fitted",fitted),("fit_residual",res),("phi_total",field*support)]:
            save_map(arm_dir/(name+".nii"),value,ref)
        atomic_json(arm_dir/"record.json",dict(id=sid,arm=arm,field_unit="ppm",residual_unit="fraction",
                    chi_gt_source=str(src/"chi_gt.nii"),chi_gt_sha256=truth_sha,
                    frozen_noise_seed=info["observation_parameters"]["noise_seed"],fit_search_span_hz=span,
                    empirical_gain=(1.0 if donor is not None else 0.0)))
        print(tag,arm,flush=True)
        return rms
    replayfile=comp/"baseline_replay.json"
    a_ready=(dst/"A_direction/record.json").exists() and replayfile.exists() and read_json(replayfile).get("code_sha256")==record["code_sha256"]
    if not a_ready:
        f,r,_,_=sim_acquire(base,mask,fat,r2,info)
        replay={}
        for name,tensor in [("phi_fitted",f),("fit_residual",r)]:
            d=(tensor-gpu(read(src/(name+".nii")))).abs()[mask]
            replay[name]={"mean_abs":float(d.mean()),"max_abs":float(d.max()),"fraction_over_1e-4":float((d>1.e-4).float().mean())}
        if replay["phi_fitted"]["mean_abs"]>1.e-4 or replay["fit_residual"]["mean_abs"]>1.e-5:
            raise ValueError(f"Archived reconstruction did not replay: {replay}")
        replay.update(code_sha256=record["code_sha256"])
        del f,r
        atomic_json(replayfile,replay)
        emit("A_direction",base+shim,mask,None)
    if field_only:
        return
    donor_info=read_json(dst/"empirical/record.json")
    donor_id=DESIGN[sid][-1]
    if int(donor_info["donor_id"])!=donor_id or donor_id==sid:
        raise ValueError("Incorrect disjoint donor")
    assert np.allclose(np.asarray(donor_info["affine"]),ref.affine,rtol=0,atol=2e-4)
    assert np.allclose(donor_info["echo_times_ms"],info["echo_times_ms"],rtol=0,atol=.006)
    donor_path=dst/"empirical/echo_residual.npy"
    donor=np.load(donor_path,mmap_mode="r",allow_pickle=False)
    assert donor.shape==(*ref.shape,len(info["echo_times_ms"])) and donor.dtype==np.complex64
    rms=emit("C_empirical",base,mask,donor)
    save_map(comp/"empirical_relative_rms.nii",rms,ref)
    emit("D_all",btotal+shim,valid,donor)
    # Direct identities on the actual stored files, with physical effects separated from fit-induced changes.
    check_c=np.max(np.abs(read(dst/"C_empirical/phi_total.nii")[roi]-known[roi]))
    check_d=np.max(np.abs(read(dst/"D_all/phi_total.nii")[common].astype("float64")-
                             read(bdst/"phi_total.nii")[common]-shim_np[common]))
    if check_c>1e-6 or check_d>1e-5:
        raise ValueError(f"Physical field mismatch: {check_c}, {check_d}")
    record.update(donor_id=donor_id, donor_record_path="../empirical/record.json",
                  donor_sha256=digest(donor_path), injected_relative_rms_percentiles_p10_p50_p90=np.percentile(
                      rms.cpu().numpy()[roi],[10,50,90]).tolist(), empirical_gain=1.0)
    atomic_json(comp/"record.json",record)
    assert truth_sha==digest(src/"chi_gt.nii")
    atomic_json(dst/"complete.json",dict(id=sid,groups=["A_direction","B_sources","C_empirical","D_all"],
                truth_sha256=truth_sha, donor_id=donor_id, baseline_replay=read_json(replayfile),
                c_total_minus_baseline_max_ppm=float(check_c),d_minus_b_minus_direction_max_ppm=float(check_d)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("dataset","previous","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--id",required=True,type=int,choices=DESIGN)
    parser.add_argument("--field-only",action="store_true")
    a=parser.parse_args()
    run(a.dataset.resolve(),a.previous.resolve(),a.out.resolve(),a.id,a.field_only)
