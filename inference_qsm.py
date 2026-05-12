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
from train_qsm import UNet3D


# ===========================================================================
# Sliding window inference
# ===========================================================================

def gaussian_weight_3d(shape, sigma_factor=0.25):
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


def pad_to_multiple(vol, multiple=16):
    """Pad spatial dims to nearest multiple (for UNet downsampling compatibility)."""
    shape = np.array(vol.shape[:3])
    pad_total = (multiple - shape % multiple) % multiple
    pad_before = pad_total // 2
    pad_after = pad_total - pad_before
    padding = [(pb, pa) for pb, pa in zip(pad_before, pad_after)]
    if vol.ndim == 3:
        return np.pad(vol, padding, mode="constant"), padding
    elif vol.ndim == 4:
        return np.pad(vol, padding + [(0, 0)], mode="constant"), padding
    else:
        raise ValueError(f"Unexpected ndim: {vol.ndim}")


def unpad(vol, padding):
    """Reverse pad_to_multiple."""
    slices = tuple(slice(pb, -pa if pa > 0 else None) for pb, pa in padding)
    return vol[slices]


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
    print(f"  Patches: {n_pos} ({px}×{py}×{pz}, "
          f"stride {stride_x}×{stride_y}×{stride_z})")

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
                   help="Output χ map .nii")
    # Inference
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--save_fitted", action="store_true",
                   help="Also save φ_fitted, W_fitted, R2*_fitted as .nii files")

    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Load checkpoint ---
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    ckpt_args = ckpt.get("args", {})
    norm_stats = ckpt.get("norm_stats", {})
    print(f"  Norm stats: {json.dumps({k: round(v,4) for k,v in norm_stats.items()}, indent=2)}")

    # --- Build model ---
    model = UNet3D(
        in_channels=3,
        out_channels=1,
        base_features=ckpt_args.get("base_features", 32),
        depth=ckpt_args.get("depth", 4),
    ).to(device)
    state_dict = ckpt.get("model", ckpt)  # handles both full ckpt and inference ckpt
    model.load_state_dict(state_dict)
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
    print(f"Volume: {Nx}×{Ny}×{Nz}, echoes: {Nte}")

    # --- Step 1: Signal fitting ---
    print("Step 1: Signal fitting (φ, W, R2*)...")
    phi_fitted, mag_fitted, r2s_fitted = fit_signal(mag, phs, np.array(tes_ms))
    print(f"  φ_fitted  range: [{phi_fitted.min():.3f}, {phi_fitted.max():.3f}]")
    print(f"  W_fitted  range: [{mag_fitted.min():.3f}, {mag_fitted.max():.3f}]")
    print(f"  R2*_fitted range: [{r2s_fitted.min():.1f}, {r2s_fitted.max():.1f}]")

    # --- Step 2: Normalise ---
    print("Step 2: Normalisation...")
    phi_n = (phi_fitted - norm_stats.get("phi_mean", 0.0)) / max(norm_stats.get("phi_std", 1.0), 1e-8)
    mag_n = (mag_fitted - norm_stats.get("mag_mean", 0.0)) / max(norm_stats.get("mag_std", 1.0), 1e-8)
    r2s_n = (r2s_fitted - norm_stats.get("r2s_mean", 0.0)) / max(norm_stats.get("r2s_std", 1.0), 1e-8)

    # --- Step 3: Pad to multiple of 16 ---
    x = np.stack([phi_n, mag_n, r2s_n], axis=-1).astype(np.float32)  # (Nx,Ny,Nz,3)
    x_padded, padding = pad_to_multiple(x, multiple=16)
    Px, Py, Pz = x_padded.shape[:3]
    print(f"Step 3: Padded to {Px}×{Py}×{Pz} (multiple of 16)")

    # --- Step 4: Sliding window inference ---
    patch_size = ckpt_args.get("patch_size", [64, 64, 32])
    # Clamp to padded volume
    patch_size = [min(ps, vs) for ps, vs in zip(patch_size, [Px, Py, Pz])]
    print(f"Step 4: Inference (patch={patch_size})...")

    chi_padded = sliding_window_inference(
        model, x_padded, tuple(patch_size), norm_stats,
        overlap=args.overlap, batch_size=args.batch_size, device=device
    )

    # --- Step 5: Unpad ---
    chi_pred = unpad(chi_padded, padding)
    chi_pred = chi_pred[:Nx, :Ny, :Nz]
    print(f"Step 5: Unpadded to {chi_pred.shape}")

    # --- Save ---
    print(f"Saving χ map: {args.output}")
    out_nii = nib.Nifti1Image(chi_pred, affine=mag_nii.affine, header=mag_nii.header)
    nib.save(out_nii, args.output)
    print(f"  χ range: [{chi_pred.min():.4f}, {chi_pred.max():.4f}] ppm")

    # --- Optional: save fitted features ---
    if args.save_fitted:
        out_dir = str(Path(args.output).parent)
        for name, arr in [("phi_fitted", phi_fitted), ("mag_fitted", mag_fitted),
                          ("r2s_fitted", r2s_fitted)]:
            p = os.path.join(out_dir, f"{Path(args.input_mag).stem}_{name}.nii")
            nib.save(nib.Nifti1Image(arr, affine=mag_nii.affine), p)
            print(f"  Saved: {p}")

    print("Done.")


if __name__ == "__main__":
    main()
