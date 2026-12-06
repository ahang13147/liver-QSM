"""Compare fitted fields and echo residuals on identical spatial support and locations."""
import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion


VARIANTS = {
    "unilateral": "A_shim",
    "sources": "B_sources",
    "noise": "C_noise",
    "combined": "D_all",
}


def reader(reference):
    def read(path):
        image = nib.load(path)
        if image.shape != reference.shape or not np.allclose(
            image.affine, reference.affine, atol=2e-4, rtol=0
        ):
            raise ValueError(f"Native geometry mismatch for {path}")
        value = np.asanyarray(image.dataobj)
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite values in {path}")
        return value
    return read


def measure_field(field, support, bands):
    low_band, high_band = bands
    differences = []
    for z in range(support.shape[2]):
        for y in range(0, support.shape[1], 3):
            keep = support[:, y, z]
            left = field[:, y, z][low_band & keep]
            right = field[:, y, z][high_band & keep]
            if min(len(left), len(right)) >= 8:
                differences.append(float(np.median(right) - np.median(left)))
    if len(differences) < 100:
        raise ValueError("Too few matched left/right rows")
    signed = float(np.median(differences))
    values = field[support]
    p05, center, p95 = np.percentile(values, [5, 50, 95])
    return dict(
        abs_lr_ppm=abs(signed),
        signed_lr_ppm=signed,
        median_abs_row_lr_ppm=float(np.median(np.abs(differences))),
        robust_full_range_ppm=float(p95 - p05),
        median_field_ppm=float(center),
        n_lr_rows=len(differences),
    )


def shared_residual_samples(support, liver, hotspot, sid):
    generator = np.random.default_rng(8480 + sid)
    indices = np.flatnonzero(support)
    candidates = {"body": indices, "liver": indices[liver.flat[indices]]}
    if hotspot is not None:
        candidates["hotspot"] = indices[hotspot.flat[indices]]
    sampled = {}
    for label, values in candidates.items():
        if values.size == 0:
            raise ValueError(f"Empty {label} support")
        sampled[label] = np.sort(generator.choice(values, min(16384, len(values)), replace=False))
    return sampled


def add_residuals(output, residual, sampled):
    for name, indices in sampled.items():
        median, p90 = np.percentile(residual.flat[indices], [50, 90])
        output.update({
            f"{name}_median_residual": float(median),
            f"{name}_p90_residual": float(p90),
            f"{name}_n_sampled": len(indices),
        })


def compare_case(dataset, experiment, sid, key, reference_rows, out):
    tag = f"sample_{sid:06d}"
    original = dataset / "data" / tag
    case = experiment / tag
    real_archive = dataset / "sources" / key
    liver_path = dataset / "sources" / key / "liver_mask.nii.gz"
    ref = nib.load(original / "roi_mask.nii")
    read = reader(ref)
    orientation = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(ref.affine), nib.orientations.axcodes2ornt(("R", "A", "S"))
    )

    def ras(values):
        return nib.orientations.apply_orientation(values, orientation)

    old_roi = (read(original / "roi_mask.nii") > 0) & (read(real_archive / "signal_support.nii.gz") > 0)
    roi = old_roi & (read(case / "components/common_eval_mask.nii") > 0)
    liver = binary_erosion(read(liver_path) > 0, iterations=3)
    hotspot = read(case / "components/noise_hotspot.nii") >= 0.5
    samples = shared_residual_samples(roi, liver, hotspot, sid)
    old_samples = shared_residual_samples(old_roi, liver, None, sid)
    ras_roi = ras(roi)
    z_mid = ras_roi.shape[2] // 2
    central = slice(z_mid - 10, z_mid + 10)
    slab = ras_roi[:, :, central]
    x = np.where(slab)[0]
    p10, p30, p70, p90 = np.percentile(x, [10, 30, 70, 90])
    xi = np.arange(ras_roi.shape[0])
    bands = ((p10 <= xi) & (xi <= p30), (p70 <= xi) & (xi <= p90))
    spacing = nib.affines.voxel_sizes(nib.as_closest_canonical(ref).affine)
    frames = {
        "id": sid, "z": z_mid + 1, "roi": ras_roi[:, :, z_mid].copy(), "spacing_xy": spacing[:2],
        "display_original_roi": ras(old_roi)[:, :, z_mid].copy(),
        "field_slab_z1": [central.start + 1, central.stop],
        "hotspot": ras(hotspot)[:, :, z_mid].copy(),
        "liver_core": ras(liver)[:, :, z_mid].copy(),
    }
    sampled_counts = dict(central_support_n=int(slab.sum()), joint_support_n=int(roi.sum()),
                          hotspot_support_n=int(np.count_nonzero(roi & hotspot)))
    archive_path = real_archive / "total_body_ppm.nii.gz"
    archive_metrics = None
    if archive_path.is_file():
        archive_field = ras(read(archive_path))
        archive_metrics = measure_field(archive_field[:, :, central], slab, bands)
        frames["real_archive"] = archive_field[:, :, z_mid].astype("f4", copy=True)
    groups = {"real": case / "real_common", "baseline": original}
    groups.update({name: case / subfolder for name, subfolder in VARIANTS.items()})
    result = []
    for label, folder in groups.items():
        fitted = ras(read(folder / "phi_fitted.nii"))
        residual_native = read(folder / "fit_residual.nii")
        record = {"id": sid, "group": label, **sampled_counts}
        record.update(measure_field(fitted[:, :, central], slab, bands))
        add_residuals(record, residual_native, samples)
        record.update({
            "known_signed_lr_ppm": None, "known_abs_lr_ppm": None,
            "fitted_minus_known_lr_ppm": None, "fit_total_mae_ppm": None,
            "historical_real_signed_lr_ppm": None, "historical_real_abs_lr_ppm": None,
            "max_historical_residual_delta_check": None,
        })
        if label == "real":
            if archive_metrics is not None:
                record["historical_real_signed_lr_ppm"] = archive_metrics["signed_lr_ppm"]
                record["historical_real_abs_lr_ppm"] = archive_metrics["abs_lr_ppm"]
        else:
            total = ras(read(folder / "phi_total.nii"))
            known = measure_field(total[:, :, central], slab, bands)
            record["known_signed_lr_ppm"] = known["signed_lr_ppm"]
            record["known_abs_lr_ppm"] = known["abs_lr_ppm"]
            record["fitted_minus_known_lr_ppm"] = record["signed_lr_ppm"] - known["signed_lr_ppm"]
            record["fit_total_mae_ppm"] = float(np.mean(np.abs(fitted[ras_roi] - total[ras_roi])))
        if reference_rows and label in ("baseline", "real"):
            original_stats = {}
            add_residuals(original_stats, residual_native, old_samples)
            which = "measured" if label == "real" else "simulated"
            diff = [
                abs(original_stats[f"{region}_{qt}_residual"] -
                    float(reference_rows[sid][f"{region}_{which}_{qt}"]))
                for region in ("body", "liver") for qt in ("median", "p90")
            ]
            record["max_historical_residual_delta_check"] = max(diff)
            if max(diff) > 1.e-3:
                raise ValueError(f"{sid} {label} residual mismatch at historical sample positions: {diff}")
        frames[label] = fitted[:, :, z_mid].astype("f4", copy=True)
        frames[label + "_ref_ppm"] = record["median_field_ppm"]
        frames[label + "_residual"] = ras(residual_native)[:, :, z_mid].astype("f4", copy=True)
        result.append(record)
        print(sid, label, "LR", record["signed_lr_ppm"], "residual body/hotspot",
              record["body_median_residual"], record["hotspot_median_residual"], flush=True)
    path = out / f"case_{sid:06d}.npz"
    work = path.with_suffix(".npz.tmp")
    with work.open("wb") as f:
        np.savez_compressed(f, **frames)
    work.replace(path)
    return result


def write_csv(path, records):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--ids", nargs="+", type=int, required=True)
    parser.add_argument("--reference-dir", type=Path)
    args = parser.parse_args()
    dataset = args.dataset_root.resolve()
    experiment = args.experiment_root.resolve()
    out = experiment / "metrics"
    out.mkdir(exist_ok=True, parents=True)
    rows = {p["id"]: p for p in json.loads((dataset / "plan.json").read_bytes())}
    roots = [args.reference_dir] if args.reference_dir else [dataset / "interference_audit", experiment, experiment / "references"]
    prior = next((d / "matched_echo_residuals.csv" for d in roots if (d / "matched_echo_residuals.csv").is_file()), None)
    if prior:
        with prior.open(newline="") as handle:
            reference_rows = {int(r["id"]): r for r in csv.DictReader(handle)}
    else:
        if args.reference_dir:
            raise FileNotFoundError(args.reference_dir / "matched_echo_residuals.csv")
        print("Historical CSV unavailable. Skipping archival residual verification.", flush=True)
        reference_rows = {}
    records = []
    for sid in args.ids:
        row = rows[sid]
        if row["source"] != "dicom":
            raise ValueError("Direct real comparisons require a matched DICOM case")
        result = compare_case(dataset, experiment, sid, row["source_key"], reference_rows, out)
        write_csv(out / f"metrics_{sid:06d}.csv", result)
        records.extend(result)
    write_csv(out / "metrics.csv", records)


if __name__ == "__main__":
    main()
