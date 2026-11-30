"""Export the full native-grid TotalSegmentator liver label and its MRI quality controls."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def grid_and_data(img):
    data = np.asanyarray(img.dataobj)
    if data.ndim != 3 or not np.isfinite(data).all():
        raise ValueError("Expected a finite 3-D MRI on its native grid")
    if not np.isfinite(img.affine).all() or np.abs(np.linalg.det(img.affine[:3, :3])) < 1e-7:
        raise ValueError("Invalid spatial transform")
    return data


def make_overlay(magnitude, mask, out):
    # Slice in anatomical order even when native voxel axes are permuted/flipped.
    mag = nib.as_closest_canonical(magnitude)
    lab = nib.as_closest_canonical(mask)
    vox = nib.affines.voxel_sizes(mag.affine)
    data = np.asarray(mag.dataobj)
    labels = np.asarray(lab.dataobj, dtype=bool)
    x = np.percentile(data[data > 0], [1, 99.5])
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), constrained_layout=True)
    names = ("Sagittal", "Coronal", "Axial")
    for i, row in enumerate(axes):
        remaining = [k for k in range(3) if k != i]
        counts = labels.sum(axis=tuple(remaining), dtype=np.int64)
        centers = np.searchsorted(counts.cumsum(), counts.sum() * np.array([0.10, 0.50, 0.90]))
        for ax, z in zip(row, centers):
            a = np.take(data, z, axis=i).T
            m = np.take(labels, z, axis=i).T
            ax.imshow(a, cmap="gray", origin="lower", vmin=x[0], vmax=x[1],
                      aspect=vox[remaining[1]] / vox[remaining[0]])
            if m.any() and not m.all():
                ax.contour(m, levels=[0.5], colors=["#00DCAA"], linewidths=0.8)
            ax.set_title(f"{names[i]}  {z + 1}/{data.shape[i]}", fontsize=9)
            ax.axis("off")
    fig.savefig(out, dpi=145, facecolor="white")
    plt.close(fig)


def run(args):
    start = time.monotonic()
    mag = nib.load(args.magnitude)
    values = grid_and_data(mag)
    if np.max(values) <= 0 or np.any(values < 0):
        raise ValueError("Input must be nonnegative first-echo magnitude")
    mag_raw_sha = hashlib.sha256(np.ascontiguousarray(values, dtype="<f4").tobytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmpdir:
        tmp = Path(tmpdir)
        if args.archived_mask:
            proof = json.loads(args.archive_proof.read_text())
            if (proof["magnitude_float32_sha256"] != mag_raw_sha
                    or proof["liver_file_sha256"] != digest(args.archived_mask)
                    or not np.allclose(proof["magnitude_affine_ras"], mag.affine, atol=1e-4, rtol=0)):
                raise ValueError("Historical input, physical grid or output hash did not match")
            if (proof["task"] != "total_mr" or proof["modality"] != "MR"
                    or proof["fast"] or proof["fastest"] or proof["returncode"] != 0):
                raise ValueError("Invalid source run for full-resolution MRI liver label")
            mask_path = args.archived_mask
            source = "checksum-verified historical TotalSegmentator GPU output"
            run_report = proof
        else:
            import importlib.metadata as md

            from totalsegmentator.config import set_config_key
            from totalsegmentator.python_api import totalsegmentator

            set_config_key("send_usage_stats", False)
            result = tmp / "total_mr"
            totalsegmentator(input=args.magnitude, output=result, task="total_mr", device="gpu",
                             fast=False, fastest=False, nr_thr_resamp=2, nr_thr_saving=2,
                             roi_subset=None, quiet=False)
            mask_path = result / "liver.nii.gz"
            source = "new full-resolution TotalSegmentator GPU run"
            run_report = {"task": "total_mr", "fast": False, "fastest": False, "roi_subset": None,
                          "totalsegmentator_version": md.version("TotalSegmentator"),
                          "nnunetv2_version": md.version("nnunetv2")}
        mask = nib.load(mask_path)
        raw = grid_and_data(mask)
        if mask.shape != mag.shape or not np.allclose(mag.affine, mask.affine, atol=1e-4, rtol=0):
            raise ValueError("Liver label and magnitude must share the same native physical grid")
        if not np.all((raw == 0) | (raw == 1)) or not np.any(raw) or np.all(raw):
            raise ValueError("Liver segmentation must contain binary anatomy and background")
        liver = raw != 0
        labels, components = ndimage.label(liver, structure=np.ones((3, 3, 3)))
        component_sizes = np.bincount(labels[liver])
        occupied = np.argwhere(liver)
        lo, hi = occupied.min(0), occupied.max(0)
        voxel_ml = abs(np.linalg.det(mag.affine[:3, :3])) / 1000.
        faces = {}
        for axis in range(3):
            for side, index in (("min", 0), ("max", -1)):
                faces[f"axis{axis}_{side}"] = int(np.take(liver, index, axis=axis).sum())
        rec = {"source": source, "model": run_report, "magnitude_float32_sha256": mag_raw_sha,
               "liver_file_sha256": digest(mask_path), "shape": list(mag.shape),
               "affine_ras_mm": mag.affine.tolist(), "axis_codes": list(nib.aff2axcodes(mag.affine)),
               "voxel_mm": nib.affines.voxel_sizes(mag.affine).tolist(), "voxels": int(liver.sum()),
               "volume_ml_in_fov": float(liver.sum() * voxel_ml), "components_26": int(components),
               "largest_component_fraction": float(np.max(component_sizes) / liver.sum()),
               "bbox_native_inclusive": [lo.tolist(), hi.tolist()], "touch_face_voxels": faces,
               "mag_median_in_liver": float(np.median(values[liver])),
               "clinical_review": "unreviewed", "seconds": round(time.monotonic() - start, 1)}
        if args.compare:
            comparison = nib.load(args.compare)
            if comparison.shape != mask.shape or not np.allclose(comparison.affine, mask.affine, atol=1e-4, rtol=0):
                raise ValueError("Independent segmentation uses a different physical grid")
            other = np.asanyarray(comparison.dataobj) > 0
            rec["replication_dice"] = float(2 * (other & liver).sum() / (other.sum() + liver.sum()))
            rec["replication_symmetric_difference_voxels"] = int(np.sum(other ^ liver))
        make_overlay(mag, mask, tmp / "liver_overlay.png")
        shutil.copyfile(mask_path, tmp / "liver_mask.nii.gz")
        (tmp / "qc.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        for filename in ("liver_mask.nii.gz", "liver_overlay.png", "qc.json"):
            os.replace(tmp / filename, args.out / filename)
        print(json.dumps({k: rec[k] for k in ("source", "voxels", "volume_ml_in_fov", "touch_face_voxels")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--magnitude", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--archived-mask", type=Path)
    parser.add_argument("--archive-proof", type=Path, help="Historical full-res GPU run and its input/output hashes")
    parser.add_argument("--compare", type=Path, help="Independent segmentation for replication Dice")
    args = parser.parse_args()
    if bool(args.archived_mask) != bool(args.archive_proof):
        parser.error("--archived-mask and --archive-proof must be supplied together")
    run(args)

