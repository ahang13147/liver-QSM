"""Plot the four matched interference experiments against unaltered simulation and measured fields."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

GROUPS = ("real", "baseline", "unilateral", "sources", "noise", "combined")
LABELS = ("真实六回波", "原始仿真", "单侧场不均", "气腔与体外场源", "局部回波噪声", "三项叠加")
FIELD_LIMIT = 1.5
DIFF_LIMIT = 0.5
RESIDUAL_GROUPS = ("real", "baseline", "noise", "combined")
RESIDUAL_LIMIT_PCT = 35
BACKGROUND = "#15212c"


def chinese_font():
    for path in [Path("C:/Windows/Fonts/msyh.ttc"),
                 Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]:
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": "white",
                         "savefig.facecolor": "white", "font.size": 10})


def case_frames(path):
    with np.load(path, allow_pickle=False) as d:
        roi = np.array(d["roi"], dtype=bool)
        original_roi = np.array(d["display_original_roi"], dtype=bool)
        if original_roi.shape != roi.shape or (roi & ~original_roi).any():
            raise ValueError(f"Original display support must contain the common metric support in {path}")
        a, b = np.where(original_roi)
        box = (slice(max(0, a.min()-8), min(roi.shape[0], a.max()+9)),
               slice(max(0, b.min()-8), min(roi.shape[1], b.max()+9)))
        images = {}
        for group in GROUPS:
            arr = d[group]
            disp = roi if group in ("sources", "combined") else original_roi
            if arr.shape != roi.shape or not np.isfinite(arr[disp]).all():
                raise ValueError(f"Invalid values/geometry for {group} in {path}")
            images[group] = np.array(arr[box], dtype=float)
        residuals = {}
        for group in RESIDUAL_GROUPS:
            arr = d[f"{group}_residual"]
            if arr.shape != roi.shape or not np.isfinite(arr[roi]).all() or (arr[roi] < 0).any():
                raise ValueError(f"Invalid residuals for {group} in {path}")
            residuals[group] = np.array(arr[box], dtype=float)
        if d["hotspot"].shape != roi.shape:
            raise ValueError(f"Hotspot geometry mismatch in {path}")
        spacing = np.asarray(d["spacing_xy"], float)
        return {"id": int(path.stem.split("_")[-1]), "z": int(d["z"].item()),
                "roi": roi[box], "aspect": float(spacing[1]/spacing[0]), "images": images,
                "display_original_roi": original_roi[box],
                "residuals": residuals, "hotspot": d["hotspot"][box].astype(bool)}


def image_panel(ax, case, group, difference=False):
    image = case["images"][group]
    if difference:
        image = image-case["images"]["baseline"]
    cmap = plt.get_cmap("RdBu_r" if difference else "gray").copy()
    cmap.set_bad(BACKGROUND)
    limit = DIFF_LIMIT if difference else FIELD_LIMIT
    display_mask = case["roi"] if difference or group in ("sources", "combined") else case["display_original_roi"]
    ax.imshow(np.ma.masked_where(~display_mask.T, image.T), origin="lower",
              cmap=cmap, vmin=-limit, vmax=limit, aspect=case["aspect"], interpolation="nearest")
    ax.set_axis_off()


def colorbar(fig, rectangle, difference=False):
    lim = DIFF_LIMIT if difference else FIELD_LIMIT
    cax = fig.add_axes(rectangle)
    b = fig.colorbar(ScalarMappable(norm=Normalize(-lim, lim), cmap="RdBu_r" if difference else "gray"),
                     cax=cax, orientation="horizontal", extend="both", ticks=(-lim, 0, lim))
    b.outline.set_linewidth(.6)
    b.ax.tick_params(labelsize=9, pad=1, length=2)
    b.set_label("增强 − 原始仿真（ppm）" if difference else "拟合总场（ppm）", labelpad=2)


def overview(cases, folder, difference=False):
    groups = GROUPS[2:] if difference else GROUPS
    labels = LABELS[2:] if difference else LABELS
    width = 12.2 if difference else 16.2
    height = 2.35 + 1.86*len(cases)
    fig = plt.figure(figsize=(width, height))
    title = "四组增强分别改变了哪里的拟合场？" if difference else "实测、原始仿真与四组增强的拟合总场"
    description = (f"每幅图减去该例同层原始仿真  ·  共用 ±{DIFF_LIMIT:.2f} ppm 色标，红色为增加，蓝色为减少" if difference
                   else "窗位 0 ppm，窗宽 3 ppm  ·  人工气腔仅在场源组和叠加组中遮挡  ·  六组评分使用相同有效区")
    fig.text(.025, 1-.19/height, title, ha="left", va="top", fontsize=19, weight="bold")
    fig.text(.026, 1-.58/height, description, ha="left", va="top", fontsize=10.5, color="#354a5a")
    grid = fig.add_gridspec(len(cases),len(groups),left=.07,right=.992,top=1-1.18/height,
                            bottom=.82/height,hspace=.07,wspace=.025)
    for i, case in enumerate(cases):
        for j,(g,label) in enumerate(zip(groups,labels)):
            ax = fig.add_subplot(grid[i,j])
            image_panel(ax,case,g,difference)
            if i == 0:
                ax.set_title(label, fontsize=12, pad=4)
            if j == 0:
                box = grid[i,j].get_position(fig)
                fig.text(.039,(box.y0+box.y1)/2,f"{case['id']:03d} 号\n第 {case['z']} 层",
                         va="center",ha="center",fontsize=10)
    colorbar(fig,[.395,.52/height,.24,.10/height],difference)
    name = "paired_fitted_differences.png" if difference else "paired_fitted_same_window.png"
    fig.savefig(folder/name,dpi=160)
    plt.close(fig)


def residual_overview(cases, folder):
    height = 2.5 + 1.9 * len(cases)
    fig = plt.figure(figsize=(12.3, height))
    fig.text(.022, 1-.18/height, "局部回波噪声如何改变拟合残差？",
             va="top", fontsize=18, weight="bold")
    fig.text(.024, 1-.59/height, "各例固定同一切层，色标 0–35%  ·  白线标出局部噪声强度达到峰值一半的区域",
             va="top", fontsize=10.5, color="#354a5a")
    grid = fig.add_gridspec(len(cases), 4, left=.075, right=.99,
                            top=1-1.2/height, bottom=.92/height, hspace=.08, wspace=.035)
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(BACKGROUND)
    for i, case in enumerate(cases):
        for j, group in enumerate(RESIDUAL_GROUPS):
            ax = fig.add_subplot(grid[i, j])
            arr = 100*case["residuals"][group].T
            ax.imshow(np.ma.masked_where(~case["roi"].T, arr), origin="lower",
                      aspect=case["aspect"], interpolation="nearest", cmap=cmap,
                      vmin=0, vmax=RESIDUAL_LIMIT_PCT)
            hot = np.ma.masked_where(~case["roi"].T, case["hotspot"].T.astype(float))
            if group in ("noise", "combined") and hot.min() == 0 and hot.max() == 1:
                ax.contour(hot, levels=[.5], colors="#20242a", linewidths=1.5)
                ax.contour(hot, levels=[.5], colors="white", linewidths=.65)
            ax.set_axis_off()
            if i == 0:
                ax.set_title(LABELS[GROUPS.index(group)], fontsize=12, pad=4)
            if j == 0:
                box = grid[i, j].get_position(fig)
                fig.text(.040, (box.y0+box.y1)/2, f"{case['id']:03d} 号\n第 {case['z']} 层",
                         va="center", ha="center", fontsize=10)
    cax = fig.add_axes([.365, .62/height, .28, .095/height])
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0, RESIDUAL_LIMIT_PCT), cmap=cmap),
                       cax=cax, orientation="horizontal", extend="max", ticks=(0,10,20,30,35))
    bar.outline.set_linewidth(.6)
    bar.set_label("六回波归一化复数拟合残差（%）", labelpad=2)
    bar.ax.tick_params(length=2,pad=1)
    fig.savefig(folder/"paired_echo_residuals_same_window.png",dpi=160)
    plt.close(fig)


def detail(case, folder):
    fig = plt.figure(figsize=(11.5,7.2))
    fig.text(.028,.967,f"{case['id']:03d} 号  |  同层拟合总场",fontsize=18,va="top",weight="bold")
    fig.text(.029,.90,f"轴位第 {case['z']} 层  ·  窗位 0 ppm，窗宽 3 ppm  ·  人工气腔仅在场源组和叠加组中遮挡  ·  六组评分使用相同有效区",
             fontsize=10.5,color="#354a5a")
    grid=fig.add_gridspec(2,3,left=.025,right=.982,top=.821,bottom=.147,hspace=.26,wspace=.04)
    for cell,group,label in zip(grid,GROUPS,LABELS):
        ax=fig.add_subplot(cell)
        image_panel(ax,case,group)
        ax.set_title(label,fontsize=13,pad=4)
    colorbar(fig,[.38,.088,.26,.015])
    fig.savefig(folder/f"case_{case['id']:06d}_fitted.png",dpi=185)
    plt.close(fig)


def metrics_plot(records, ids, folder):
    fig, axes = plt.subplots(1,4,figsize=(15,5.2))
    fig.subplots_adjust(top=.76,bottom=.16,left=.105,right=.982,wspace=.19)
    fig.text(.032,.957,"左右场差与回波拟合残差",fontsize=18,weight="bold",va="top")
    fig.text(.032,.85,"圆点为各例的测量值，黑色短线为各病例的中位数；纵轴的组别与原图一致。",fontsize=10,color="#354a5a")
    colors = plt.get_cmap("Dark2")
    offsets = np.linspace(-.19,.19,len(ids)) if len(ids)>1 else [0]
    measures = [("abs_lr_ppm","左右拟合总场差（绝对值）","ppm",1),
                ("body_median_residual","身体有效区域拟合残差","%",100),
                ("liver_median_residual","肝内拟合残差","%",100),
                ("hotspot_median_residual","热点位置拟合残差","%",100)]
    for k,(ax,(key,title,unit,scale)) in enumerate(zip(axes,measures)):
        for idx,g in enumerate(GROUPS):
            values=[float(records[(i,g)][key])*scale for i in ids]
            for n,(y,val) in enumerate(zip(offsets,values)):
                ax.scatter(val,idx+y,color=colors(n%8),s=23,label=f"{ids[n]:03d} 号" if idx==0 and k==0 else None)
            ax.plot(np.median(values),idx,marker="|",color="#181e21",mew=2,ms=14,zorder=4)
        ax.invert_yaxis()
        ax.set_yticks(range(len(GROUPS)),LABELS if k==0 else [""]*len(GROUPS))
        ax.set_title(title,fontsize=11)
        ax.set_xlabel(unit)
        ax.set_xlim(left=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x",alpha=.25)
        ax.spines[["right","top","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    artists,labels=axes[0].get_legend_handles_labels()
    fig.legend(artists,labels,loc="lower center",ncol=min(len(ids),7),frameon=False,fontsize=9)
    fig.savefig(folder/"paired_interference_metrics.png",dpi=155)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment",type=Path,help="Experiment directory containing metrics/case_*.npz and metrics/metrics.csv.")
    args=p.parse_args()
    metric_dir=args.experiment/"metrics"
    folder=args.experiment/"figures"
    cases = [case_frames(f) for f in sorted(metric_dir.glob("case_*.npz"))]
    if not cases:
        raise FileNotFoundError(f"No frames in {metric_dir}")
    ids=[c["id"] for c in cases]
    with (metric_dir/"metrics.csv").open(encoding="utf-8-sig",newline="") as f:
        records={(int(r["id"]),r["group"]):r for r in csv.DictReader(f)}
    if set(records)!={(i,g) for i in ids for g in GROUPS}:
        raise ValueError("The cases/groups in the metric table must match the exported frames.")
    chinese_font()
    folder.mkdir(exist_ok=True)
    overview(cases,folder)
    overview(cases,folder,True)
    residual_overview(cases,folder)
    for case in cases:
        detail(case,folder)
    metrics_plot(records,ids,folder)
    print(folder)

if __name__=="__main__":
    main()
