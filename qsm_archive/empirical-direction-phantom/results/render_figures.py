"""Render matched figures solely from the bundled synthetic axial planes.

The extract subcommand accepts original paired experiment archives and writes
only the allowlisted synthetic arrays. Run without arguments to remake the PNGs.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np


HERE = Path(__file__).resolve().parent
PLANES = "phantom_009_axial.npz"
ARMS = {
    "baseline": "Original phantom",
    "v1_A": "A · Strong unilateral field",
    "B": "B · Gas and exterior source",
    "v1_C": "C · One-sided noise",
    "v1_D": "D · V1 combined",
    "v2_C": "C · Empirical texture",
    "v2_D": "D · V2 combined",
}
SUMMARY_COLUMNS = {
    "abs_lr_ppm": ("abs_lr_ppm", 1),
    "robust_full_range_ppm": ("field_p95_minus_p05_ppm", 1),
    "body_median_residual": ("body_residual_pct", 100),
    "liver_median_residual": ("liver_residual_pct", 100),
    "cluster_area6_fraction": ("clustered_high_residual_pct", 100),
    "elongated_area6_fraction": ("elongated_high_residual_pct", 100),
    "highres_right_share_excess_abs": ("right_share_absolute_excess_pct_points", 100),
    "corr_4mm": ("inplane_correlation_4mm", 1),
}
SUMMARY_ORDER = ("real", "baseline", "v1_A", "B", "v1_C", "v1_D", "v2_A", "v2_C", "v2_D")


def extract(metrics, output):
    with np.load(metrics / "case_000009.npz", allow_pickle=False) as src:
        assert int(src["id"]) == 9 and int(src["z"]) == 21
        arrays = {"spacing_mm": src["spacing"][:2], "slice_one_based": src["z"]}
        for name in ARMS:
            for suffix in ("", "_res"):
                array = src[name + suffix]
                if array.shape != (480, 480) or not np.isfinite(array).all():
                    raise ValueError(f"Invalid plane for {name}{suffix}")
                arrays[name + suffix] = array
        np.savez_compressed(output / PLANES, **arrays)

    with (metrics / "group_medians.csv").open(encoding="utf-8", newline="") as f:
        records = {row["group"]: row for row in csv.DictReader(f)}
    with (output / "group_medians.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "n_cases"] + [v[0] for v in SUMMARY_COLUMNS.values()])
        for group in SUMMARY_ORDER:
            record = records[group]
            assert int(record["n"]) == 4
            writer.writerow([group, record["n"]] + [
                format(float(record[key]) * factor, ".8g")
                for key, (_, factor) in SUMMARY_COLUMNS.items()
            ])


def render(data, order, title, filename):
    fig = plt.figure(figsize=(3 * len(order), 5.8))
    gs = fig.add_gridspec(3, len(order), height_ratios=[1, 1, .20], left=.029, right=.995, top=.865, bottom=.058, hspace=.04, wspace=.045)
    fig.suptitle(title, fontsize=17, weight="bold", y=.98)
    foreground = data["baseline_res"] > 0
    x, y = np.where(foreground)
    crop = tuple(slice(max(0, i.min()-6), min(n, i.max()+7))
                 for i, n in zip((x, y), foreground.shape))
    space = data["spacing_mm"]
    for row, (suffix, limits, cmap_name, rowname, multiplier) in enumerate([
        ("", (-1.5, 1.5), "gray", "Fitted total field", 1),
        ("_res", (0, 35), "magma", "Six-echo residual", 100),
    ]):
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad("#192631")
        for col, arm in enumerate(order):
            ax = fig.add_subplot(gs[row, col])
            support = data[arm + "_res"] > 0
            values = np.ma.masked_where(~support[crop], multiplier * data[arm + suffix][crop])
            ax.imshow(values.T, origin="lower", cmap=cmap, vmin=limits[0], vmax=limits[1],
                      aspect=space[1]/space[0], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if col == 0:
                ax.set_ylabel(rowname, fontsize=11)
            if row == 0:
                ax.set_title(ARMS[arm], fontsize=11, pad=6)
    footer = fig.add_subplot(gs[2, :])
    footer.set_axis_off()
    for left, limits, cmap, label, ticks in [
        (.15, (-1.5, 1.5), "gray", "Fitted total field (ppm)", [-1.5, 0, 1.5]),
        (.61, (0, 35), "magma", "Relative echo-model residual (%)", [0, 10, 20, 35]),
    ]:
        cb = fig.colorbar(ScalarMappable(norm=Normalize(*limits), cmap=cmap),
                          cax=footer.inset_axes([left,.80,.26,.15]), orientation="horizontal",
                          ticks=ticks, extend="both" if limits[0]<0 else "max")
        cb.ax.set_xlabel(label, fontsize=10, labelpad=1)
        cb.ax.tick_params(labelsize=9, length=2, pad=1)
    fig.savefig(filename, dpi=140, bbox_inches="tight", pad_inches=.14, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, metavar="ARCHIVED_METRICS_DIR",
                        help="Rebuild the public data subset before rendering")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.extract:
        extract(args.extract, args.output)
    with np.load(args.output / PLANES, allow_pickle=False) as data:
        render(data, ["baseline", "v1_A", "B", "v1_C", "v1_D"],
               "Previous pilot · Phantom 009 · Axial slice 21",
               args.output / "v1_previous_attempt.png")
        render(data, ["v1_C", "v2_C", "v1_D", "v2_D"],
               "Paired V1 and V2 augmentations · Phantom 009 · Axial slice 21",
               args.output / "v1_v2_same_window.png")


if __name__ == "__main__":
    main()
