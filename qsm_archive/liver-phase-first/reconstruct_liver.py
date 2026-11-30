"""Reconstruct a field-prepared patient on its measured grid and preserve the full valid support."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

GATE_HASH = "9c6706e4b60f349cfcf30c65d10f234a39043baeb8602381a7d4bb7792aa30c0"
GATE_CODE = "f31b603c9d000dd288386444927e145dc5fbf9f378b0dae1932fe1a4929bdc98"
FLOW_CONFIG = "25a4bdcaced860f2905c6007c128b7c3e6a0ce93d5dba9e88a4a914216ecd642"
FLOW_HASH = "5250adf1c77af7877dd38022c9d2ec259fc212351e09fa7c29f6d5d5b4af3f49"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise RuntimeError(f"Unexpected file digest for {path.name}")


def atomic_json(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2, allow_nan=False))
    tmp.replace(path)


def save_volume(path, array, ref):
    header = ref.header.copy()
    header.set_data_dtype(array.dtype)
    img = nib.Nifti1Image(array, ref.affine, header)
    for key in ("qform", "sform"):
        matrix, code = getattr(ref, "get_" + key)(coded=True)
        getattr(img, "set_" + key)(matrix, int(code))
    tmp = path.with_name("." + path.name)
    nib.save(img, tmp)
    check = nib.load(tmp)
    if check.shape != ref.shape or not np.allclose(check.affine, ref.affine, atol=1e-5):
        raise ValueError("Saved NIfTI grid differs from input")
    tmp.replace(path)


def load_image(path, ref, dtype):
    image = nib.load(path)
    if image.shape != ref.shape or not np.allclose(image.affine, ref.affine, atol=.002, rtol=0):
        raise ValueError(f"Incorrect input grid: {path.name}")
    a = np.asarray(image.dataobj, dtype=dtype)
    if not np.isfinite(a).all():
        raise ValueError(f"Nonfinite values: {path.name}")
    return a


def predictor(method, gate_code, gate_weights, flow_root):
    if method == "GAB-ON":
        if gate_weights is None:
            raise ValueError("GAB-ON needs --gate-weights")
        verify(gate_weights, GATE_HASH)
        verify(gate_code / "gate_model.py", GATE_CODE)
        sys.path.insert(0, str(gate_code))
        from gate_model import load_inference
        return load_inference(gate_weights), GATE_HASH
    if flow_root is None:
        raise ValueError("CondFlow-v4 needs --flow-root")
    verify(flow_root / "config/model_cond_v3.json", FLOW_CONFIG)
    from flow_adapter import predict_flow
    return predict_flow(flow_root), FLOW_HASH


def run(study, alias, method, gate_code, gate_weights, flow_root):
    start = time.monotonic()
    case = study / "cases" / alias
    out = case / "qsm" / method
    out.mkdir(parents=True, exist_ok=True)
    field = case / "local_field_liver_only_ppm.nii.gz"
    mask_path = case / "support_liver_only.nii.gz"
    mag_path = case / "magnitude.nii.gz"
    geometry_path = case / "geometry.json"
    geometry = json.loads(geometry_path.read_text())
    ref = nib.load(field)
    if len(ref.shape) != 3:
        raise ValueError("Expected a 3D field")
    phi = load_image(field, ref, np.float32)
    mag = load_image(mag_path, ref, np.float32)
    mask = load_image(mask_path, ref, np.float32) > 0
    tissue = load_image(case / "segmentation/liver_mask.nii.gz", ref, np.float32) > 0
    if not mask.any() or not tissue.any() or np.any(mask & ~tissue):
        raise ValueError("Empty or inconsistent field support")
    native = nib.orientations.io_orientation(ref.affine)
    las = nib.orientations.axcodes2ornt(("L", "A", "S"))
    forward = nib.orientations.ornt_transform(native, las)
    backward = nib.orientations.ornt_transform(las, native)
    inv = nib.orientations.inv_ornt_aff(forward, ref.shape)
    affine = ref.affine @ inv
    spacing = nib.affines.voxel_sizes(affine)
    native_spacing = nib.affines.voxel_sizes(ref.affine)
    if not np.allclose(native_spacing, geometry["voxel_size_mm"], atol=.002, rtol=0):
        raise ValueError("Voxel sizes disagree with sidecar")
    b0_native = np.asarray(geometry["b0_dir_voxel"], float)
    if not np.isclose(np.linalg.norm(b0_native), 1, atol=.002):
        raise ValueError("Invalid B0 direction")
    b0 = inv[:3, :3].T @ b0_native
    p99 = float(np.percentile(mag[tissue], 99))
    if p99 <= 0:
        raise ValueError("Invalid magnitude normalization")
    apply = nib.orientations.apply_orientation
    mag = np.ascontiguousarray(apply(np.clip(mag / p99, 0, 2) * tissue, forward))
    phi = np.ascontiguousarray(apply(np.where(mask, phi, 0), forward))
    native_mask = mask
    mask = np.ascontiguousarray(apply(mask, forward))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    print(f"Starting {method} {alias} LAS={phi.shape} voxels_mm={spacing} b0={b0}", flush=True)
    predict, weight_hash = predictor(method, gate_code, gate_weights, flow_root)
    result = predict(phi, mag, mask, spacing, b0)
    result = np.ascontiguousarray(apply(result, backward), dtype=np.float32)
    if result.shape != ref.shape or not np.isfinite(result).all() or not np.any(result[native_mask]):
        raise ValueError("Empty, nonfinite or misaligned prediction")
    result[~native_mask] = 0
    output = out / "qsm_support_ppm.nii.gz"
    save_volume(output, result, ref)
    atomic_json(out / "complete.json", dict(case=alias, method=method, checkpoint_sha256=weight_hash,
        local_field_sha256=digest(field), support_sha256=digest(mask_path), magnitude_sha256=digest(mag_path),
        geometry_sha256=digest(geometry_path), output_sha256=digest(output), shape_native=list(ref.shape),
        spacing_las_mm=spacing.tolist(), b0_las=b0.tolist(), magnitude_p99=p99,
        calibration="raw prediction ppm, no per-liver centering",
        settings="original v4 baseline, 20 steps, four seeds 0..3, window 64, stride 48, index-grid TKD prior" if method=="CondFlow-v4" else "whole-volume GAB-ON, native-spacing dipole, final data-consistency stage",
        duration_seconds=round(time.monotonic()-start,2)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("alias")
    p.add_argument("method", choices=["CondFlow-v4", "GAB-ON"])
    p.add_argument("--gate-code", type=Path, default=Path(__file__).resolve().parents[1] / "src/research/tissue_noise_qsm_20261122/gate_ablation_20261122")
    p.add_argument("--gate-weights", type=Path)
    p.add_argument("--flow-root", type=Path)
    args = p.parse_args()
    run(args.study.resolve(), args.alias, args.method, args.gate_code, args.gate_weights, args.flow_root)
