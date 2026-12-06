"""Four paired acquisition perturbations of archived DICOM-geometry phantoms.

The exact archived fitter and random draws are reused. The Gaussian coil noise
profile varies in-plane and persists through the acquisition slab. Its RMS in
quadrature with the archived noise implements independent source variances;
coupling all arms via identical standardized draws reduces Monte Carlo variation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch

from signal_forward import acquisition, atomic_json, dipole, make_kernel, save_map


ARMS = {"A_shim": (1, 0, 0), "B_sources": (0, 1, 0),
        "C_noise": (0, 0, 1), "D_all": (1, 1, 1)}


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 21), b""):
            h.update(block)
    return h.hexdigest()


def component_maps(ref, labels, body, roi, archived_total, acquisition_record, case):
    rng = np.random.default_rng(630011 + case)
    spacing = nib.affines.voxel_sizes(ref.affine)
    codes = nib.aff2axcodes(ref.affine)
    lr = next(i for i, code in enumerate(codes) if code in ("L", "R"))
    ap = next(i for i, code in enumerate(codes) if code in ("A", "P"))
    assert set([ap, lr]) == {0, 1}
    shape = roi.shape
    summary = {"seed": 630011 + case, "axis_codes": list(codes)}
    # Select a source entirely within the segmented stomach. Bowel segments
    # are fallback locations in a slab with insufficient stomach coverage.
    for code, label in [(6, "stomach"), (15, "colon"), (13, "small_bowel"), (14, "duodenum")]:
        organ = (labels == code) & roi
        organ[:, :, :2] = False
        organ[:, :, -2:] = False
        if organ.sum() < 250:
            continue
        inside = np.argwhere(organ)
        lo = inside.min(axis=0)
        hi = inside.max(axis=0) + 1
        box = tuple(slice(i, j) for i, j in zip(lo, hi))
        interior = np.pad(organ[box], 1)
        dist = ndimage.distance_transform_edt(interior, sampling=spacing)[1:-1, 1:-1, 1:-1]
        central = np.argwhere(dist >= dist.max()*0.8)
        center = central[rng.integers(len(central))] + lo
        rad = np.array([rng.uniform(10, 17), rng.uniform(11, 20), rng.uniform(10, 17)])
        xyz = np.ogrid[tuple(slice(0, n) for n in shape)]
        ellipsoid = sum((((g - c)*s)/r)**2 for g,c,s,r in zip(xyz,center,spacing,rad)) <= 1
        cavity = ellipsoid & organ
        if cavity.sum() > 100:
            break
    else:
        raise ValueError("Insufficient GI anatomy to place a gas source")
    summary["cavity"] = dict(label=label, center_voxel=center.tolist(), nominal_radii_mm=rad.tolist(),
                             voxels=int(cavity.sum()), source_contrast_ppm=float(acquisition_record["observation_parameters"]["air_ppm"]))
    gt = lambda arr: torch.as_tensor(arr, device="cuda", dtype=torch.float32)
    k, pads = make_kernel(shape, spacing, acquisition_record["b0_voxel"])
    gas_field = dipole(gt(cavity)*summary["cavity"]["source_contrast_ppm"], k, pads, False)
    del k

    xyz = [torch.arange(n, device="cuda", dtype=torch.float32).reshape(
        tuple(n if j == i else 1 for j in range(3))) for i,n in enumerate(shape)]
    liver = np.nonzero((labels == 5) & roi)
    assert len(liver[0]) > 1000
    liver_center = np.array([np.median(axis) for axis in liver])
    # Near-water external sphere adjacent to a flank, relative to surrounding air.
    # Analytic homogeneous sphere field includes a source outside the acquired FOV.
    side = rng.choice([-1, 1])
    radius, gap = float(rng.uniform(22, 32)), float(rng.uniform(3, 10))
    external_center = liver_center.copy()
    external_center[ap] += rng.uniform(-15, 15)/spacing[ap]
    external_center[2] = rng.uniform(0.38, 0.62)*(shape[2]-1)
    block = [slice(None)]*3
    for j in (ap, 2):
        width = np.ceil(radius/spacing[j]) + 1
        block[j] = slice(max(0, int(np.floor(external_center[j]-width))),
                         min(shape[j], int(np.ceil(external_center[j]+width))+1))
    lateral_indices = np.nonzero(body[tuple(block)])[lr]
    boundary = lateral_indices.max() if side == 1 else lateral_indices.min()
    external_center[lr] = float(boundary) + side*(radius+gap)/spacing[lr]
    distance = [(g-float(c))*float(s) for g,c,s in zip(xyz,external_center,spacing)]
    r2 = sum(x.square() for x in distance).clamp_min(1e-6)
    axial = sum(x*float(b) for x,b in zip(distance,acquisition_record["b0_voxel"]))
    ext_contrast = -float(rng.uniform(8.0, 9.4))
    exterior = (ext_contrast*radius**3/3)*(3*axial.square()/r2-1)/r2.pow(1.5)
    sphere = r2 < radius**2
    assert not torch.any(sphere & torch.as_tensor(body, device="cuda")).item()
    exterior.masked_fill_(sphere, 0)
    summary["exterior"] = dict(material="near-water sphere relative to outside air", source_contrast_ppm=ext_contrast,
                               radius_mm=radius, center_voxel=external_center.tolist(), surface_gap_mm=gap,
                               sign_coordinate_axis=int(side))
    # Signed native-coordinate strip differences come from the synthetic baseline
    # alone. Choose polarity to reinforce its existing broad lateral trend.
    low, high = np.percentile(np.nonzero(roi)[lr], [14,86])
    indices = np.arange(shape[lr])
    def lateral_level(frac):
        strip = abs(indices - (low + frac*(high-low))) < .075*(high-low)
        shp = [1]*3
        shp[lr] = len(indices)
        return np.median(archived_total[roi & strip.reshape(shp)])
    direction = 1 if lateral_level(1) >= lateral_level(0) else -1
    active_side = int(rng.choice([-1,1]))
    position = (xyz[lr]-float(low))/float(high-low)
    if active_side < 0:
        position = 1-position
    # Smooth unilateral low-order profile over the imaged width, centered at
    # the midpoint. No clipping/organ boundary is applied to the physical field.
    def soft(x):
        return torch.nn.functional.softplus(6*(x-.35))/6
    amplitude = float(rng.uniform(.50, .75))
    s0,s1 = np.logaddexp(0., -2.1)/6, np.logaddexp(0., 3.9)/6
    mid = np.logaddexp(0., .9)/6
    shim = (direction*active_side*amplitude*(soft(position)-mid)/(s1-s0)).expand(shape)
    summary["shim"] = dict(added_signed_native_right_edge_minus_left_edge_ppm=direction*amplitude,
                           lateral_voxel_percentiles=[float(low),float(high)], active_native_axis_side=active_side,
                           polarity_basis="archived simulated total field only")
    # Center the in-plane receiver-noise footprint over liver. Its smooth support
    # extends into adjacent organs, consistent with a slab-wide sensitivity map.
    noise_center = liver_center[:2] + rng.uniform(-8, 8, 2)/spacing[:2]
    width = rng.uniform([38,43], [53,62])
    hotspot = torch.exp(-.5*sum(((xyz[i]-float(noise_center[i]))*float(spacing[i])/float(width[i])).square() for i in (0,1)))
    peak_rms = float(rng.uniform(.13, .18))
    summary["noise"] = dict(center_voxel_xy=noise_center.tolist(), sigma_mm_xy=width.tolist(),
                            peak_additional_complex_rms=peak_rms, baseline_complex_rms=1/acquisition_record["observation_parameters"]["snr"],
                            through_slab="constant along slice axis", convention="RMS relative to unit zero-TE proton signal")
    return shim, gas_field, exterior, hotspot, cavity, summary

@torch.inference_mode()
def run(root, destination, case):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tag = f"sample_{case:06d}"
    source = root/"data"/tag
    output = destination/tag
    if root == destination or root in destination.parents:
        raise ValueError("Use a pilot output folder outside the frozen dataset")
    record = json.loads((source/"record.json").read_bytes())
    if record["source"] != "dicom":
        raise ValueError("A paired DICOM-geometry phantom is required")
    key = record["source_key"]
    params = record["observation_parameters"]
    ref = nib.load(source/"chi_gt.nii")
    digest = fingerprint(source/"chi_gt.nii")
    expected = json.loads((root/"truth_sources"/tag/"meta.json").read_bytes())["chi_sha256"]
    assert digest == expected, "frozen QSM truth does not match its release hash"
    def read(file):
        im = nib.load(file)
        assert im.shape == ref.shape and np.allclose(im.affine, ref.affine, atol=2e-4, rtol=0), str(file)
        return np.asarray(im.dataobj)
    def frozen(name):
        return read(source/(name+".nii"))
    def gpu(x):
        return torch.as_tensor(np.asarray(x, dtype=np.float32), device="cuda")
    label_path = root/"sources"/key/"labels.nii.gz"
    body, roi = frozen("body_mask") > 0, frozen("roi_mask") > 0
    base_np = frozen("phi_total")
    shim, gas_field, exterior, hotspot, gas, components = component_maps(
        ref, read(label_path), body, roi, base_np, record, case)
    gt_mask, no_gas = gpu(roi).bool(), gpu(roi & ~gas).bool()
    base, fat, r2 = gpu(base_np), gpu(frozen("fat_fraction")), gpu(frozen("r2star"))
    out_comp = output/"components"
    out_comp.mkdir(parents=True, exist_ok=True)
    for name, m in [("common_eval_mask",no_gas), ("noise_hotspot",hotspot.expand(ref.shape)),
                    ("gas_mask",gpu(gas)), ("gas_field_ppm",gas_field), ("exterior_field_ppm",exterior),
                    ("unilateral_field_ppm",shim)]:
        save_map(out_comp/(name+".nii"), m, ref)
    components.update(case=case, source_key=key, chi_gt_source=str(source/"chi_gt.nii"), chi_gt_sha256=digest,
                      common_roi_voxels=int(no_gas.sum()), baseline_roi_voxels=int(gt_mask.sum()),
                      frozen_parameters=params, code_sha256=fingerprint(Path(__file__)))
    atomic_json(out_comp/"record.json", components)
    # Some published volumes are from a different device model. Check numerical
    # repeatability on the complete archived arrays on the current CUDA device.
    fitted, resid, _, _ = acquisition(base, gt_mask, fat, r2, record, params)
    replay = {}
    for name, result in [("phi_fitted", fitted),("fit_residual", resid)]:
        difference = (result-gpu(frozen(name))).abs()[gt_mask]
        replay[name] = {"max_abs": float(difference.max()), "mean_abs": float(difference.mean()),
                        "fraction_over_1e-4": float((difference > 1e-4).float().mean())}
    replay["chi_sha256"] = digest
    atomic_json(out_comp/"baseline_replay.json", replay)
    # Report any unusual disagreement rather than using a silently different
    # baseline for the intervention study.
    if replay["phi_fitted"]["mean_abs"] > 1e-4 or replay["fit_residual"]["mean_abs"] > 1e-5:
        raise ValueError(f"Baseline replay did not reproduce archived fields: {replay}")
    print(tag, "baseline replay", replay, flush=True)
    del fitted, resid
    b_field = gas_field + exterior
    local_params = dict(params)
    # acquisition broadcasts (nx, ny, 1) into each native complex echo plane.
    # Preserve random-number ordering at every voxel, even inside the new gas.
    local_sigma = torch.sqrt((1/params["snr"])**2 + (hotspot*components["noise"]["peak_additional_complex_rms"]).square())
    local_params["snr"] = local_sigma.reciprocal()
    for arm, (a,b,c) in ARMS.items():
        dst = output/arm
        dst.mkdir(parents=True, exist_ok=True)
        active = no_gas if b else gt_mask
        field = base
        if a:
            field = field + shim
        if b:
            field = field + b_field
        fitted, residual, _, span = acquisition(field, active, fat, r2, record, local_params if c else params)
        for name, arr in [("phi_total",field*active),("phi_fitted",fitted),("fit_residual",residual)]:
            save_map(dst/(name+".nii"), arr, ref)
        arm_record = dict(case=case, arm=arm, unilateral=bool(a), sources=bool(b), local_noise=bool(c),
                          chi_gt_source=str(source/"chi_gt.nii"), chi_gt_sha256=digest,
                          baseline_noise_seed=params["noise_seed"], echo_times_ms=record["echo_times_ms"],
                          center_frequency_hz=record["center_frequency_hz"], fit_search_width_hz=span,
                          roi_voxels=int(active.sum()), components="../components/record.json")
        atomic_json(dst/"record.json", arm_record)
        print(tag, arm, "done", flush=True)
        del fitted, residual
    assert fingerprint(source/"chi_gt.nii") == digest
    atomic_json(output/"complete.json", dict(case=case, arms=list(ARMS), chi_gt_sha256=digest, replay=replay))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--id", type=int, required=True)
    args = parser.parse_args()
    run(args.dataset.resolve(), args.out.resolve(), args.id)
