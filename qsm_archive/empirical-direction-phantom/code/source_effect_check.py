"""Audit known-field additivity and the spatially local response to source perturbations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def volume_reader(reference):
    def read(file):
        im = nib.load(file)
        if im.shape != reference.shape or not np.allclose(im.affine, reference.affine, rtol=0, atol=2e-4):
            raise ValueError(f"Geometry mismatch at {file}")
        return np.asanyarray(im.dataobj)
    return read


def exterior_rim(gas, spacing, length=10.0):
    box = find_objects(gas.astype("u1"))[0]
    margin = np.ceil(length/spacing).astype(int) + 2
    box = tuple(slice(max(0,s.start-m),min(n,s.stop+m)) for s,m,n in zip(box,margin,gas.shape))
    dist = distance_transform_edt(~gas[box], sampling=spacing)
    rim = np.zeros_like(gas)
    rim[box] = (0 < dist) & (dist <= length)
    return rim


def statistics(change, mask):
    vv = change[mask]
    if not len(vv) or not np.isfinite(vv).all():
        raise ValueError("Empty or nonfinite source-effect support")
    p05,p50,p95 = np.percentile(vv, [5,50,95])
    a50,a95 = np.percentile(np.abs(vv), [50,95])
    return dict(n=int(len(vv)), signed_p05_ppm=float(p05), signed_median_ppm=float(p50),
                signed_p95_ppm=float(p95), abs_median_ppm=float(a50), abs_p95_ppm=float(a95),
                pct_abs_above_01ppm=float(100*np.mean(np.abs(vv)>.1)))


def check(dataset, out, sid, report):
    tag = f"sample_{sid:06d}"
    f,case = dataset/"data"/tag, out/tag
    base_record = json.loads((f/"record.json").read_bytes())
    extra = json.loads((case/"components/record.json").read_bytes())
    path = f/"chi_gt.nii"
    checks = dict(id=sid, chi_sha256=digest(path), cavity_organ=extra["cavity"]["label"])
    assert all(json.loads((case/arm/"record.json").read_bytes())["chi_gt_sha256"] == checks["chi_sha256"]
               for arm in ("A_shim","B_sources","C_noise","D_all"))
    assert extra["chi_gt_sha256"] == checks["chi_sha256"]
    ref = nib.load(path)
    read = volume_reader(ref)
    sp = nib.affines.voxel_sizes(ref.affine)
    real = dataset/"sources"/base_record["source_key"]
    prior_support = (read(real/"signal_support.nii.gz") > 0) & (read(f/"roi_mask.nii") > 0)
    support = prior_support & (read(case/"components/common_eval_mask.nii") > 0)
    gas = read(case/"components/gas_mask.nii") > 0
    assert gas.any() and not np.any(gas & support)
    rim = exterior_rim(gas, sp) & support
    def selected(folder):
        return read(folder/"phi_total.nii")[support].astype("f8")
    base = selected(f)
    # Evaluate exact saved arrays in double precision (saved volumes are float32).
    known_sources = selected(case/"B_sources")
    a = selected(case/"A_shim")
    checks.update(c_minus_base_known_max_abs_ppm=float(np.max(np.abs(selected(case/"C_noise")-base))),
                  d_minus_a_minus_b_plus_base_known_max_abs_ppm=float(np.max(np.abs(selected(case/"D_all")-a-known_sources+base))),
                  b_minus_base_minus_gas_minus_exterior_known_max_abs_ppm=float(np.max(np.abs(
                      known_sources-base-read(case/"components/gas_field_ppm.nii")[support]
                      -read(case/"components/exterior_field_ppm.nii")[support]))))
    assert max(v for k,v in checks.items() if k.endswith("max_abs_ppm")) < 1.e-5, checks
    baseline = read(f/"phi_fitted.nii")
    variant = read(case/"B_sources/phi_fitted.nii")
    change = variant-baseline
    region_rows = [dict(id=sid,region=name,**statistics(change,m)) for name,m in (("cavity_0_to_10mm",rim),("joint_body",support))]
    transform = nib.orientations.ornt_transform(nib.orientations.io_orientation(ref.affine), nib.orientations.axcodes2ornt(("R","A","S")))
    ras = lambda a: nib.orientations.apply_orientation(a,transform)
    rgas = ras(gas)
    area = rgas.sum(axis=(0,1))
    ties = np.where(area==area.max())[0]
    z = int(ties[len(ties)//2])
    xr, yr = np.nonzero(rgas[:,:,z])
    rspace = nib.affines.voxel_sizes(nib.as_closest_canonical(ref).affine)
    # Same 110 mm physical FOV around the synthetic gas center in all four matched panels.
    slices = []
    for indices,dx,n in zip((xr,yr),rspace[:2],rgas.shape[:2]):
        length = min(n, round(110/dx))
        origin = int(np.clip(round(np.mean(indices)-length/2),0,n-length))
        slices.append(slice(origin,origin+length))
    box = (*slices,z)
    realfit = read(case/"real_common/phi_fitted.nii")
    frames = {name:ras(x)[box] for name,x in (("real",realfit),("baseline",baseline),("sources",variant),
                                    ("delta",change),("gas",gas),("support",support),("prior_support",prior_support),("rim",rim))}
    frames.update(z_one_based=z+1, case=sid, spacing=rspace[:2], gas_pixels=int(area[z]))
    np.savez_compressed(report/f"gas_{sid:06d}.npz",**frames)
    checks.update(joint_n=int(support.sum()),rim_n=int(rim.sum()),z_one_based=z+1)
    return checks,region_rows


def plot(report, ids):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    for name in ["C:/Windows/Fonts/msyh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
        if Path(name).is_file():
            font_manager.fontManager.addfont(name)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=name).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(9.1, 1.95*len(ids)+1.9),facecolor="white")
    gs = fig.add_gridspec(len(ids),4,left=.11,right=.99,top=.888,bottom=.102,hspace=.065,wspace=.035)
    fig.text(.04,.976,"气腔周围的拟合场响应",fontsize=19,va="top")
    fig.text(.04,.935,"逐例选气腔面积最大的轴位层，局部视野 110 mm。黄色轮廓为仿真气腔，在各图中标记相同位置。",fontsize=9,va="top")
    names = ["真实六回波","原始仿真","气腔与体外场源","增强 − 原始"]
    for i,sid in enumerate(ids):
        with np.load(report/f"gas_{sid:06d}.npz",allow_pickle=False) as d:
            for j,key in enumerate(["real","baseline","sources","delta"]):
                ax=fig.add_subplot(gs[i,j])
                lim = .5 if j==3 else 1.5
                cmap=plt.get_cmap("RdBu_r" if j==3 else "gray").copy()
                cmap.set_bad("#21303b")
                aspect = d["spacing"][1]/d["spacing"][0]
                mask = d["prior_support"] if key in ("real","baseline") else d["support"]
                ax.imshow(np.ma.masked_where(~mask.T,d[key].T),origin="lower",interpolation="nearest",
                          aspect=aspect,cmap=cmap,vmin=-lim,vmax=lim)
                ax.contour(d["gas"].T,levels=[.5],colors="#ffcc39",linewidths=.72,origin=None)
                ax.set_axis_off()
                if i==0:ax.set_title(names[j],fontsize=11)
                if j==0:
                    p=gs[i,j].get_position(fig)
                    fig.text(.062,(p.y0+p.y1)/2,f"{sid:03d} 例\n第 {int(d['z_one_based'])} 层",ha="center",va="center",fontsize=10)
    for lo,title,limit,cmap in [(.17,"拟合总场（ppm）",1.5,"gray"),(.61,"拟合场差值（ppm）",.5,"RdBu_r")]:
        ax=fig.add_axes([lo,.065,.26,.012])
        bar=fig.colorbar(ScalarMappable(norm=Normalize(-limit,limit),cmap=cmap),cax=ax,orientation="horizontal",
                         extend="both",ticks=[-limit,0,limit])
        bar.ax.tick_params(labelsize=8)
        bar.set_label(title,fontsize=9)
    fig.savefig(report/"gas_source_zoom.png",dpi=160)
    plt.close(fig)


def write_csv(path,records):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ids",nargs="+",type=int,required=True)
    p.add_argument("--plot-only",action="store_true")
    args=p.parse_args()
    report=args.out/"gas_source_check"
    if args.plot_only:
        plot(report,args.ids)
    else:
        if args.dataset is None:
            p.error("--dataset is needed for numerical checks")
        report.mkdir(parents=True,exist_ok=True)
        checks=[];all_rows=[]
        for sid in args.ids:
            audit, rows=check(args.dataset,args.out,sid,report)
            checks.append(audit);all_rows.extend(rows)
            print(sid,audit,rows,flush=True)
        write_csv(report/"known_field_checks.csv",checks)
        write_csv(report/"source_fitted_change.csv",all_rows)
