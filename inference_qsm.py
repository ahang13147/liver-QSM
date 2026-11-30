"""
inference_qsm.py — Run trained QSM model on real fat-suppressed multi-echo data.
=================================================================================

Pipeline:
  1. Load raw multi-echo mag + phase .nii
  2. Signal fitting → [φ_fitted, W_fitted, R2*_fitted] (3 channels)
  3. Normalise using training statistics from checkpoint
  4. Sliding window inference with Gaussian blending
  5. Save χ map as .nii

Adapts to ANY echo count (Nte ≥ 2) and ANY volume size (padded to 16× multiple).

Usage:
  conda activate deepMRI
  python inference_qsm.py \
      --checkpoint ./checkpoints/qsm_final.pt \
      --input_mag  subj01_water_mag.nii \
      --input_phs  subj01_water_phs.nii \
      --tes 2.3,4.6,6.9,9.2,11.5 \
      --output subj01_chi_pred.nii
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F

from signal_fitting import fit_signal
from train_qsm import UNet3D, UNet3DV2
from train_qsm_v3 import ShallowResUNet


def pretty_stats(stats):
    """Round numeric stats for display while leaving lists/strings intact."""
    out = {}
    for k, v in stats.items():
        if isinstance(v, (int, float)):
            out[k] = round(v, 4)
        else:
            out[k] = v
    return out


def split_nifti_name(base_path, default_ext=".nii"):
    path = Path(base_path)
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7], ".nii.gz"
    return path.stem, path.suffix or default_ext


def companion_nifti_path(base_path, suffix, default_ext=".nii"):
    """Build a sidecar NIfTI path while preserving .nii/.nii.gz style."""
    path = Path(base_path)
    stem, ext = split_nifti_name(path, default_ext)
    return str(path.with_name(f"{stem}{suffix}{ext}"))


def make_body_mask(mag, threshold=0.0):
    """Create a body-outline mask from the first-echo magnitude."""
    mag0 = mag[..., 0] if mag.ndim == 4 else mag
    positive = mag0[np.isfinite(mag0) & (mag0 > 0)]
    if positive.size == 0:
        return np.ones(mag0.shape, dtype=bool), 0.0
    if threshold and threshold > 0:
        thr = float(threshold)
    else:
        p99 = float(np.percentile(positive, 99))
        p01 = float(np.percentile(positive, 1))
        # Keep the outer body contour. A high threshold tracks only bright
        # organs and creates holes in low-signal bowel/fat regions.
        thr = max(0.02 * p99, p01)

    mask = mag0 > thr
    if mask.mean() < 0.001 and not (threshold and threshold > 0):
        thr = float(np.percentile(positive, 1))
        mask = mag0 > thr

    try:
        from scipy import ndimage as ndi
    except ImportError:
        return mask.astype(bool), thr

    # Fill each axial slice first; abdominal signal voids are often open in 3D
    # but should still be inside the inference/body mask.
    filled = np.zeros_like(mask, dtype=bool)
    for z in range(mask.shape[2]):
        sl = ndi.binary_closing(mask[:, :, z], iterations=2)
        filled[:, :, z] = ndi.binary_fill_holes(sl)
    mask = ndi.binary_closing(filled, iterations=1)
    labels, n = ndi.label(mask)
    if n > 0:
        sizes = ndi.sum(mask, labels, range(1, n + 1))
        mask = labels == (int(np.argmax(sizes)) + 1)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_dilation(mask, iterations=1)
    return mask.astype(bool), thr


def low_order_design(shape, mask, order="linear"):
    coords = np.indices(shape, dtype=np.float32)
    xs = []
    for ax in range(3):
        c = coords[ax]
        vals = c[mask]
        span = max(float(vals.max() - vals.min()), 1.0)
        xs.append((c[mask] - float(vals.mean())) / span)
    x, y, z = xs
    cols = [np.ones_like(x), x, y, z]
    if order == "quadratic":
        cols.extend([x*x, y*y, z*z, x*y, x*z, y*z])
    return np.stack(cols, axis=1)


def correct_phi_background(phi, mask, mode="quadratic"):
    """Remove scanner phase offset / smooth low-order background from phi."""
    phi_corr = phi.copy()
    if mode == "none":
        return phi_corr, {"mode": mode}

    active = mask & np.isfinite(phi_corr)
    if active.sum() < 100:
        return phi_corr, {"mode": mode, "warning": "too_few_mask_voxels"}

    if mode == "median":
        offset = float(np.median(phi_corr[active]))
        phi_corr[active] -= offset
        return phi_corr, {"mode": mode, "offset": offset}

    if mode not in ("linear", "quadratic"):
        raise ValueError(f"Unknown phi correction mode: {mode}")

    median_offset = float(np.median(phi_corr[active]))
    phi_corr[active] -= median_offset

    A = low_order_design(phi.shape, active, mode)
    b = phi_corr[active].astype(np.float64)
    coef, *_ = np.linalg.lstsq(A.astype(np.float64), b, rcond=None)

    coords = np.indices(phi.shape, dtype=np.float32)
    vals = []
    for ax in range(3):
        c = coords[ax]
        mvals = c[active]
        span = max(float(mvals.max() - mvals.min()), 1.0)
        vals.append((c - float(mvals.mean())) / span)
    x, y, z = vals
    fields = [np.ones_like(phi_corr), x, y, z]
    if mode == "quadratic":
        fields.extend([x*x, y*y, z*z, x*y, x*z, y*z])
    bg = np.zeros_like(phi_corr, dtype=np.float32)
    for cc, ff in zip(coef.astype(np.float32), fields):
        bg += cc * ff
    phi_corr[active] -= bg[active]
    return phi_corr, {
        "mode": mode,
        "median_offset": median_offset,
        "coefficients": [float(c) for c in coef],
    }


def calibrate_magnitude(mag, mask, mode="percentile", percentile=99.0, target=1.0):
    """Put scanner-intensity magnitude onto the synthetic training scale."""
    info = {"mode": mode}
    if mode == "none":
        return mag, info
    if mode != "percentile":
        raise ValueError(f"Unknown magnitude calibration mode: {mode}")

    active = mask & np.isfinite(mag) & (mag > 0)
    if active.sum() < 100:
        info["warning"] = "too_few_positive_mask_voxels"
        return mag, info

    ref = float(np.percentile(mag[active], percentile))
    if not np.isfinite(ref) or ref <= 1e-8:
        info["warning"] = "invalid_percentile_reference"
        info["reference"] = ref
        return mag, info

    scale = float(target) / ref
    out = mag.astype(np.float32, copy=True) * scale
    info.update({
        "percentile": float(percentile),
        "reference": ref,
        "target": float(target),
        "scale": scale,
    })
    return out, info


# ===========================================================================
# Sliding window inference
# ===========================================================================

def gaussian_weight_3d(shape, sigma_factor=0.35):
    """3D Gaussian weight window for smooth patch blending."""
    H, W, D = shape
    zh = np.linspace(-1, 1, H)
    zw = np.linspace(-1, 1, W)
    zd = np.linspace(-1, 1, D)
    sigma = sigma_factor * 2.0
    gh = np.exp(-zh**2 / (2 * sigma**2))
    gw = np.exp(-zw**2 / (2 * sigma**2))
    gd = np.exp(-zd**2 / (2 * sigma**2))
    return (gh[:, None, None] * gw[None, :, None] * gd[None, None, :]).astype(np.float32)


def pad_to_multiple_3d(vol, multiple=16):
    """Pad spatial dims (H,W,D) to nearest multiple.  Input: (C, H, W, D)."""
    _, H, W, D = vol.shape
    pad_h = (multiple - H % multiple) % multiple
    pad_w = (multiple - W % multiple) % multiple
    pad_d = (multiple - D % multiple) % multiple
    ph0, ph1 = pad_h // 2, pad_h - pad_h // 2
    pw0, pw1 = pad_w // 2, pad_w - pad_w // 2
    pd0, pd1 = pad_d // 2, pad_d - pad_d // 2
    padding = [(0, 0), (ph0, ph1), (pw0, pw1), (pd0, pd1)]
    return np.pad(vol, padding, mode="constant"), (ph0, ph1, pw0, pw1, pd0, pd1)


def unpad_3d(vol, padding):
    """Reverse pad_to_multiple_3d.  Input: (H, W, D)."""
    ph0, ph1, pw0, pw1, pd0, pd1 = padding
    return vol[ph0:vol.shape[0]-ph1 if ph1>0 else None,
               pw0:vol.shape[1]-pw1 if pw1>0 else None,
               pd0:vol.shape[2]-pd1 if pd1>0 else None]


def sliding_window_inference(model, x, patch_size, norm_stats, overlap=0.5,
                              batch_size=8, device="cuda"):
    """
    Full-volume inference with overlapping patches and Gaussian blending.

    Args:
        model: UNet3D
        x: (Nx, Ny, Nz, 3) numpy array — pre-fitted + normalised input
        patch_size: (px, py, pz)
        norm_stats: dict with mean/std for output denormalisation
        overlap: patch overlap fraction
        batch_size: patches per forward pass
        device: torch device
    Returns:
        chi_pred: (Nx, Ny, Nz) numpy array
    """
    model.eval()
    Nx, Ny, Nz, _ = x.shape
    px, py, pz = patch_size

    # Clamp patch to volume
    px = min(px, Nx)
    py = min(py, Ny)
    pz = min(pz, Nz)
    patch_size_used = (px, py, pz)

    stride_x = max(1, int(px * (1 - overlap)))
    stride_y = max(1, int(py * (1 - overlap)))
    stride_z = max(1, int(pz * (1 - overlap)))

    output = np.zeros((Nx, Ny, Nz), dtype=np.float32)
    weight = np.zeros((Nx, Ny, Nz), dtype=np.float32)

    # Generate patch positions
    positions = []
    for sx in list(range(0, Nx - px, stride_x)) + ([] if Nx <= px else [Nx - px]):
        for sy in list(range(0, Ny - py, stride_y)) + ([] if Ny <= py else [Ny - py]):
            for sz in list(range(0, Nz - pz, stride_z)) + ([] if Nz <= pz else [Nz - pz]):
                if sx >= 0 and sy >= 0 and sz >= 0:
                    positions.append((sx, sy, sz))

    # Remove duplicates from edge alignment
    positions = list(set(positions))

    n_pos = len(positions)
    print(f"  Patches: {n_pos} ({px}x{py}x{pz}, "
          f"stride {stride_x}x{stride_y}x{stride_z})")

    # Process in batches
    buf_positions = []
    for i, (sx, sy, sz) in enumerate(positions):
        patch = x[sx:sx+px, sy:sy+py, sz:sz+pz, :]  # (H,W,D,3)
        patch = np.transpose(patch, (3, 0, 1, 2))[np.newaxis, ...]  # (1,3,H,W,D)
        buf_positions.append((sx, sy, sz, patch))

        if len(buf_positions) >= batch_size or i == n_pos - 1:
            batch_tensor = torch.from_numpy(
                np.concatenate([p[3] for p in buf_positions], axis=0)
            ).to(device)

            with torch.no_grad():
                pred = model(batch_tensor)
                pred = pred.squeeze(1).cpu().numpy()  # (B, H, W, D)

            for j, (sx, sy, sz, _) in enumerate(buf_positions):
                # Denormalise output
                chi_p = pred[j]
                if norm_stats:
                    chi_mean = norm_stats.get("chi_mean", 0.0)
                    chi_std  = norm_stats.get("chi_std", 1.0)
                    chi_p = chi_p * chi_std + chi_mean

                w = gaussian_weight_3d(chi_p.shape)
                output[sx:sx+px, sy:sy+py, sz:sz+pz] += chi_p * w
                weight[sx:sx+px, sy:sy+py, sz:sz+pz] += w

            buf_positions = []

    weight[weight < 1e-10] = 1.0
    output /= weight
    return output


# ===========================================================================
# Guided filter — magnitude-guided edge sharpening
# ===========================================================================

def guided_filter_3d(guide, src, radius=3, eps=0.01):
    """
    Guided image filter (He et al. 2013), 3D.
    Transfers edge sharpness from `guide` (W_fitted) to `src` (chi_pred)
    while preserving χ values in homogeneous regions.

    Args:
        guide: (H,W,D) float32 — guidance image (magnitude)
        src:   (H,W,D) float32 — image to filter (χ)
        radius: box-filter radius in voxels
        eps:    regularisation (smaller = sharper, more edge transfer)
    Returns:
        q: (H,W,D) float32 — filtered χ
    """
    from scipy.ndimage import uniform_filter

    def box3d(x, r):
        return uniform_filter(x.astype(np.float64), size=2*r+1, mode='reflect')

    # Means
    mean_I  = box3d(guide, radius)
    mean_p  = box3d(src, radius)
    mean_Ip = box3d(guide * src, radius)
    cov_Ip  = mean_Ip - mean_I * mean_p  # covariance(I, p)

    mean_II = box3d(guide * guide, radius)
    var_I   = mean_II - mean_I * mean_I  # variance(I)

    # Linear coefficients
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    # Smooth coefficients
    mean_a = box3d(a, radius)
    mean_b = box3d(b, radius)

    # Output
    q = (mean_a * guide + mean_b).astype(np.float32)
    return q


def run_model_full_volume(model, x_padded, norm_stats, device):
    x_tensor = torch.from_numpy(x_padded[np.newaxis, ...]).to(device)
    with torch.no_grad():
        chi_padded = model(x_tensor).squeeze().cpu().numpy()
    chi_mean = norm_stats.get("chi_mean", 0.0)
    chi_std = norm_stats.get("chi_std", 1.0)
    return chi_padded * chi_std + chi_mean


# ===========================================================================
# Main
# ===========================================================================

def main():
    p = argparse.ArgumentParser(description="QSM inference with signal fitting")

    # Model
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Trained model (.pt)")
    # Input
    p.add_argument("--input_mag", type=str, required=True,
                   help="Multi-echo water magnitude .nii (Nx,Ny,Nz,Nte)")
    p.add_argument("--input_phs", type=str, required=True,
                   help="Multi-echo water phase .nii (Nx,Ny,Nz,Nte)")
    p.add_argument("--tes", type=str, default="2.3,4.6,6.9,9.2,11.5",
                   help="Comma-separated echo times in ms (e.g. 2.3,4.6,6.9,9.2,11.5)")
    # Output
    p.add_argument("--output", type=str, required=True,
                   help="Output chi map .nii")
    # Inference
    p.add_argument("--overlap", type=float, default=0.875)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--inference_mode", type=str, default="auto",
                   choices=["auto", "full", "sliding"],
                   help="Use full-volume inference, sliding-window inference, or auto fallback")
    p.add_argument("--patch_size", type=int, nargs=3, default=None,
                   help="Sliding-window patch size; default uses checkpoint training patch size")
    p.add_argument("--save_fitted", action="store_true",
                   help="Also save phi_fitted, W_fitted, R2*_fitted as .nii files")
    p.add_argument("--no_body_mask", action="store_true",
                   help="Disable magnitude-derived body masking")
    p.add_argument("--body_mask_threshold", type=float, default=0.0,
                   help="Magnitude threshold for body mask; 0 means auto")
    p.add_argument("--phi_correction", type=str, default="quadratic",
                   choices=["none", "median", "linear", "quadratic"],
                   help="Low-order correction applied to phi_fitted inside body mask")
    p.add_argument("--mag_calibration", type=str, default="percentile",
                   choices=["none", "percentile"],
                   help="Rescale fitted magnitude before checkpoint normalisation")
    p.add_argument("--mag_percentile", type=float, default=99.0,
                   help="Body-mask percentile used when --mag_calibration=percentile")
    p.add_argument("--mag_target", type=float, default=1.0,
                   help="Target value for the selected magnitude percentile")
    p.add_argument("--save_mask", dest="save_mask", action="store_true", default=True,
                   help="Save inferred body mask next to output")
    p.add_argument("--no_save_mask", dest="save_mask", action="store_false",
                   help="Do not save inferred body mask")
    p.add_argument("--sharpen", action="store_true",
                   help="Post-process with guided filter (W_fitted as guide)")
    p.add_argument("--sharpen_radius", type=int, default=3,
                   help="Guided filter window radius (voxels)")
    p.add_argument("--sharpen_eps", type=float, default=0.01,
                   help="Guided filter regularisation (smaller = sharper)")

    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Load checkpoint ---
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    ckpt_args = ckpt.get("args", {})
    norm_stats = ckpt.get("norm_stats", {})
    print(f"  Norm stats: {json.dumps(pretty_stats(norm_stats), indent=2)}")

    # --- Build model (auto-detect V1/V2/V3) ---
    state_dict = ckpt.get("model", ckpt)
    sd_keys = list(state_dict.keys())

    if "enc0.conv1.weight" in sd_keys:  # V3 (ShallowResUNet has enc0)
        bf = ckpt_args.get("base_features", 64)
        model = ShallowResUNet(3, 1, bf).to(device)
        print(f"Using ShallowResUNet V3 (depth=2, base_features={bf})")
    elif "decoders.0.up" in str(sd_keys):  # V2
        model = UNet3DV2(
            in_channels=3, out_channels=1,
            base_features=ckpt_args.get("base_features", 32),
            depth=ckpt_args.get("depth", 4)).to(device)
        print("Using V2 decoder (checkerboard-free)")
    else:
        model = UNet3D(
            in_channels=3, out_channels=1,
            base_features=ckpt_args.get("base_features", 32),
            depth=ckpt_args.get("depth", 4)).to(device)
        print("Using V1 decoder (legacy)")

    model_state = model.state_dict()
    for k, v in state_dict.items():
        if k in model_state and model_state[k].shape == v.shape:
            model_state[k].copy_(v)
    model.load_state_dict(model_state)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} params")

    # --- Parse echo times ---
    tes_ms = [float(x.strip()) for x in args.tes.split(",")]
    print(f"Echo times: {tes_ms} ms ({len(tes_ms)} echoes)")

    # --- Load raw multi-echo data ---
    print(f"Loading: {args.input_mag}")
    mag_nii = nib.load(args.input_mag)
    mag = np.asarray(mag_nii.dataobj, dtype=np.float32)

    print(f"Loading: {args.input_phs}")
    phs_nii = nib.load(args.input_phs)
    phs = np.asarray(phs_nii.dataobj, dtype=np.float32)

    # Handle 3D input (single echo reshape)
    if mag.ndim == 3:
        mag = mag[..., np.newaxis]
    if phs.ndim == 3:
        phs = phs[..., np.newaxis]

    Nx, Ny, Nz, Nte = mag.shape
    orig_shape = (Nx, Ny, Nz)
    print(f"Volume: {Nx}x{Ny}x{Nz}, echoes: {Nte}")

    # --- Step 1: Signal fitting ---
    print("Step 1: Signal fitting (phi, W, R2*)...")
    phi_fitted, mag_fitted, r2s_fitted = fit_signal(mag, phs, np.array(tes_ms))
    print(f"  phi_fitted range: [{phi_fitted.min():.3f}, {phi_fitted.max():.3f}]")
    print(f"  W_fitted  range: [{mag_fitted.min():.3f}, {mag_fitted.max():.3f}]")
    print(f"  R2*_fitted range: [{r2s_fitted.min():.1f}, {r2s_fitted.max():.1f}]")

    if args.no_body_mask:
        body_mask = np.ones(orig_shape, dtype=bool)
        mask_thr = 0.0
    else:
        body_mask, mask_thr = make_body_mask(mag, args.body_mask_threshold)
    print(f"  Body mask: threshold={mask_thr:.3f}, fraction={body_mask.mean():.3f}")

    phi_fitted, phi_info = correct_phi_background(
        phi_fitted, body_mask, mode=args.phi_correction)
    print(f"  Phi correction: {phi_info}")

    phi_fitted[~body_mask] = 0.0
    mag_fitted, mag_info = calibrate_magnitude(
        mag_fitted, body_mask, mode=args.mag_calibration,
        percentile=args.mag_percentile, target=args.mag_target)
    print(f"  Magnitude calibration: {mag_info}")
    mag_fitted[~body_mask] = 0.0
    r2s_fitted[~body_mask] = 0.0
    if body_mask.any():
        print(f"  Corrected phi range: [{phi_fitted[body_mask].min():.3f}, {phi_fitted[body_mask].max():.3f}]")
        print(f"  Calibrated W range: [{mag_fitted[body_mask].min():.3f}, {mag_fitted[body_mask].max():.3f}]")

    # --- Step 2: Normalise ---
    print("Step 2: Normalisation...")
    phi_n = (phi_fitted - norm_stats.get("phi_mean", 0.0)) / max(norm_stats.get("phi_std", 1.0), 1e-8)
    mag_n = (mag_fitted - norm_stats.get("mag_mean", 0.0)) / max(norm_stats.get("mag_std", 1.0), 1e-8)
    r2s_n = (r2s_fitted - norm_stats.get("r2s_mean", 0.0)) / max(norm_stats.get("r2s_std", 1.0), 1e-8)

    # Soft-clip to training range using tanh (smooth saturation, no hard edges)
    # Prevents the network from propagating step-edge artefacts from hard clipping
    phi_n = 3.0 * np.tanh(phi_n / 3.0)
    mag_n = 3.0 * np.tanh(mag_n / 3.0)
    r2s_n = 3.0 * np.tanh(r2s_n / 3.0)

    # --- Step 3: Pad to multiple of 16 ---
    x = np.stack([phi_n, mag_n, r2s_n], axis=0).astype(np.float32)  # (3, Nx, Ny, Nz)
    x_padded, padding = pad_to_multiple_3d(x, multiple=16)
    Px, Py, Pz = x_padded.shape[1:]
    print(f"Step 3: Padded to {Px}x{Py}x{Pz} (multiple of 16)")

    # --- Step 4: Inference ---
    patch_size = args.patch_size or ckpt_args.get("patch_size", [160, 160, 32])
    if args.inference_mode == "sliding":
        print("Step 4: Sliding-window inference...")
        chi_padded = sliding_window_inference(
            model, np.moveaxis(x_padded, 0, -1), tuple(patch_size), norm_stats,
            overlap=args.overlap, batch_size=args.batch_size, device=device)
    else:
        print("Step 4: Full-volume inference...")
        try:
            chi_padded = run_model_full_volume(model, x_padded, norm_stats, device)
        except RuntimeError as exc:
            if args.inference_mode != "auto" or "out of memory" not in str(exc).lower():
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print("  Full-volume inference ran out of memory; falling back to sliding-window inference.")
            chi_padded = sliding_window_inference(
                model, np.moveaxis(x_padded, 0, -1), tuple(patch_size), norm_stats,
                overlap=args.overlap, batch_size=args.batch_size, device=device)

    # --- Step 5: Unpad ---
    chi_pred = unpad_3d(chi_padded, padding)
    chi_pred = chi_pred[:Nx, :Ny, :Nz]
    chi_pred[~body_mask] = 0.0
    print(f"Step 5: Unpadded to {chi_pred.shape}")

    # --- Step 6: Optional guided filter sharpening ---
    if args.sharpen:
        print(f"Step 6: Guided filter (radius={args.sharpen_radius}, eps={args.sharpen_eps})...")
        # Use raw TE1 magnitude as guide: sharp edges, no fitting smoothing.
        guide = mag[..., 0]  # (Nx,Ny,Nz), first echo, pre-fitting
        chi_pred = guided_filter_3d(guide, chi_pred,
                                     radius=args.sharpen_radius,
                                     eps=args.sharpen_eps)
        chi_pred[~body_mask] = 0.0
        print(f"  After sharpen chi range: [{chi_pred.min():.4f}, {chi_pred.max():.4f}] ppm")

    # --- Save ---
    print(f"Saving chi map: {args.output}")
    out_nii = nib.Nifti1Image(chi_pred, affine=mag_nii.affine, header=mag_nii.header)
    nib.save(out_nii, args.output)
    print(f"  chi range: [{chi_pred.min():.4f}, {chi_pred.max():.4f}] ppm")

    # --- Optional: save fitted features ---
    if args.save_fitted:
        out_dir = str(Path(args.output).parent)
        input_stem, _ = split_nifti_name(args.input_mag)
        for name, arr in [("phi_fitted", phi_fitted), ("mag_fitted", mag_fitted),
                          ("r2s_fitted", r2s_fitted)]:
            p = os.path.join(out_dir, f"{input_stem}_{name}.nii")
            nib.save(nib.Nifti1Image(arr, affine=mag_nii.affine, header=mag_nii.header), p)
            print(f"  Saved: {p}")
    if args.save_mask:
        mask_path = companion_nifti_path(args.output, "_body_mask")
        nib.save(nib.Nifti1Image(body_mask.astype(np.float32), affine=mag_nii.affine, header=mag_nii.header), mask_path)
        print(f"  Saved: {mask_path}")

    print("Done.")


if __name__ == "__main__":
    main()
