"""
Drift-QSM 单步推理脚本（v5 原型）
==================================
与 inference_cond.py 的核心差异：**没有 ODE 采样循环**——
每个滑窗只做 1 次前向：mi = concat(z, phi[, tkd]) → x̂ 即为重建结果，
重叠平均合并整块体数据。240×240×64 体数据预计从 2~3 分钟降到十几秒。

z 的取值必须与训练一致：
- 训练用噪声（默认）：推理用固定种子的高斯噪声（--seed 控制，结果可复现）。
  多跑几个种子可得到后验样本，做不确定性评估（漂移模型是生成模型）。
- 训练用 --deterministic_z：推理加 --deterministic_z（全零）。

可选 --dc_project（v3 的 DDNM 式数据一致性投影）：对单步输出做一次
物理一致性投影（整块体数据频域，锥区不动），零训练成本的物理校准。
单步输出已经是干净 χ 估计，直接投影即可，无需 x0 反解。

用法：
  python inference_drift.py \
    --data_root <data_root> \
    --model_config config/model_cond_v3.json \
    --model_checkpoint output/drift_v5/best_model.pt \
    --output_dir output/drift_v5/test \
    --use_tkd_input --adaptive_norm \
    --window_size 64 64 64 --stride 32 32 32 --batch_windows 4
"""
import argparse
import os
import json
import numpy as np
import nibabel as nib
import torch
from tqdm import tqdm

from modules.config import load_model
from dataset_cond import scan_samples, _find_file, ADAPTIVE_RATIO
# 复用 v4 推理脚本的滑窗/投影/权重加载工具（同目录 import，单一事实源）
from inference_cond import (_pad_to, _unpad, _windows, _combined_coords,
                            _build_dipole_kernel, _tkd_window, _dc_projection,
                            load_weights)


@torch.no_grad()
def drift_sample(model, phi_norm, window_size, stride, device,
                 batch_windows=4, use_bf16=True, seed=42, deterministic_z=False,
                 use_tkd_input=False, tkd_thresh=0.1,
                 dc_project=0, dc_thresh=0.1, dc_relax=1.0,
                 b0_dir=(0.0, 0.0, 1.0), norm_scale=2.0):
    """对整块 phi 做单步漂移重建，返回 chi_norm（numpy，与 phi_norm 同 shape）。

    dc_project > 0 时对合并后的整块结果做 N 次数据一致性投影（φ = D·χ 频域，
    截断伪逆保护锥区）；dc_relax < 1 时部分投影（phi 含噪更稳）。
    """
    window_size = tuple(window_size)
    stride = tuple(stride)
    phi_pad, pads = _pad_to(phi_norm, window_size, stride)
    shape = phi_pad.shape
    starts = _windows(shape, window_size, stride)

    dipole_win = _build_dipole_kernel(window_size, device, b0_dir) if use_tkd_input else None

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    phi_t = torch.from_numpy(phi_pad).float().to(device)

    x_accum = torch.zeros(*shape, device=device)
    w_accum = torch.zeros(*shape, device=device)
    for j in tqdm(range(0, len(starts), batch_windows), desc="Drift 1-step", leave=False):
        chunk = starts[j:j + batch_windows]
        pb, eb = [], []
        for st in chunk:
            sl = tuple(slice(st[k], st[k] + window_size[k]) for k in range(3))
            pb.append(phi_t[sl])
            eb.append(_combined_coords(st, shape, window_size, stride))
        pb = torch.stack(pb, dim=0).unsqueeze(1)          # (B,1,D,H,W)
        if deterministic_z:
            zb = torch.zeros_like(pb)
        else:
            zb = torch.randn(pb.shape, generator=gen, device=device)
        mi = torch.cat([zb, pb], dim=1)                    # (B,2,D,H,W)
        if use_tkd_input:
            tb = _tkd_window(pb, dipole_win, norm_scale, tkd_thresh)
            mi = torch.cat([mi, tb], dim=1)                # (B,3,D,H,W)
        eb = torch.tensor(np.array(eb), dtype=torch.float32, device=device)
        t0 = torch.zeros(mi.shape[0], dtype=torch.long, device=device)
        if use_bf16 and device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x_hat = model(x=mi, timesteps=t0, position_labels=eb)
        else:
            x_hat = model(x=mi, timesteps=t0, position_labels=eb)
        x_hat = x_hat.float()
        for k, st in enumerate(chunk):
            sl = tuple(slice(st[kk], st[kk] + window_size[kk]) for kk in range(3))
            x_accum[sl] += x_hat[k, 0]
            w_accum[sl] += 1.0
    chi = x_accum / w_accum.clamp(min=1.0)

    # 可选：DDNM 式数据一致性投影（单步输出已是干净 χ 估计，直接投影）
    if dc_project > 0:
        dipole_full = _build_dipole_kernel(shape, device, b0_dir)
        for _ in range(dc_project):
            proj = _dc_projection(chi, phi_t, dipole_full, norm_scale, dc_thresh)
            if dc_relax < 1.0:
                proj = chi + dc_relax * (proj - chi)
            chi = proj

    return _unpad(chi.detach().cpu().numpy(), pads)


def run_subject(model, phi_path, args, device, chi_path=None, mask_path=None,
                out_dir=None, sid=""):
    """单样本完整流程：读 phi → 单步重建 → 反归一化 → 保存 nii 与指标（同 v4 口径）。"""
    phi = nib.load(phi_path).get_fdata().astype(np.float32)
    affine = nib.load(phi_path).affine
    if getattr(args, "adaptive_norm", False):
        msk = None
        if mask_path and os.path.exists(mask_path):
            msk = nib.load(mask_path).get_fdata() > 0.5
        s = float(np.std(phi[msk])) if (msk is not None and msk.any()) else float(np.std(phi))
        if not np.isfinite(s) or s < 1e-6:
            s = args.norm_phi
        s *= ADAPTIVE_RATIO
        phi_norm = phi / s
        norm_scale = 1.0
        denorm = s
    else:
        phi_norm = phi / args.norm_phi
        norm_scale = args.norm_chi / args.norm_phi
        denorm = args.norm_chi

    chi_norm = drift_sample(
        model, phi_norm, tuple(args.window_size), tuple(args.stride), device,
        batch_windows=args.batch_windows, use_bf16=not args.no_bf16,
        seed=args.seed, deterministic_z=args.deterministic_z,
        use_tkd_input=args.use_tkd_input, tkd_thresh=args.tkd_thresh,
        dc_project=args.dc_project, dc_thresh=args.dc_thresh, dc_relax=args.dc_relax,
        b0_dir=tuple(args.b0_dir), norm_scale=norm_scale)
    pred = chi_norm * denorm

    result = {"sid": sid, "pred_min": float(pred.min()), "pred_max": float(pred.max())}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        mask = None
        if mask_path and os.path.exists(mask_path):
            mask = (nib.load(mask_path).get_fdata() > 0.5).astype(np.float32)
        pred_s = pred * mask if mask is not None else pred
        nib.save(nib.Nifti1Image(pred_s.astype(np.float32), affine),
                 os.path.join(out_dir, f"pred_{sid}.nii"))
        if chi_path and os.path.exists(chi_path):
            gt = nib.load(chi_path).get_fdata().astype(np.float32)
            gt_s = gt * mask if mask is not None else gt
            err = np.abs(pred_s - gt_s)
            nib.save(nib.Nifti1Image(gt_s.astype(np.float32), affine),
                     os.path.join(out_dir, f"gt_{sid}.nii"))
            nib.save(nib.Nifti1Image(err.astype(np.float32), affine),
                     os.path.join(out_dir, f"error_{sid}.nii"))
            m = mask > 0.5 if mask is not None else np.ones_like(gt, bool)
            mae = float(np.mean(np.abs(pred - gt)[m]))
            rmse = float(np.sqrt(np.mean(((pred - gt)[m]) ** 2)))
            gtrms = float(np.sqrt(np.mean(gt[m] ** 2))) + 1e-8
            p99p = float(np.percentile(pred[m], 99)); p99g = float(np.percentile(gt[m], 99))
            result.update({"MAE": mae, "RMSE": rmse, "RMSE/gtRMS": rmse / gtrms,
                           "pred_p99": p99p, "gt_p99": p99g,
                           "peak_ratio": (p99p / p99g) if p99g != 0 else None})
            print(f"  {sid}: MAE={mae:.4f} RMSE/gtRMS={rmse/gtrms:.3f} "
                  f"peak_ratio={(p99p/p99g if p99g else float('nan')):.3f}")
        else:
            print(f"  {sid}: pred range [{pred.min():.3f}, {pred.max():.3f}] 已保存")
    return result


def main():
    p = argparse.ArgumentParser(description="Drift-QSM single-step inference (v5)")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--model_config", type=str, default="config/model_cond_v3.json")
    p.add_argument("--model_checkpoint", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--subject_ids", nargs="*", default=None)
    p.add_argument("--window_size", type=int, nargs=3, default=[64, 64, 64])
    p.add_argument("--stride", type=int, nargs=3, default=[32, 32, 32])
    p.add_argument("--batch_windows", type=int, default=4)
    p.add_argument("--no_bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42, help="z 噪声种子（多跑几种子可做不确定性评估）")
    p.add_argument("--deterministic_z", action="store_true",
                   help="z 用全零（必须与训练时的 --deterministic_z 一致）")
    p.add_argument("--use_tkd_input", action="store_true")
    p.add_argument("--tkd_thresh", type=float, default=0.1)
    p.add_argument("--dc_project", type=int, default=0,
                   help="对单步输出做 N 次数据一致性投影（0=关闭；建议 1~2）")
    p.add_argument("--dc_thresh", type=float, default=0.1)
    p.add_argument("--dc_relax", type=float, default=1.0)
    p.add_argument("--b0_dir", type=float, nargs=3, default=[0.0, 0.0, 1.0])
    p.add_argument("--norm_chi", type=float, default=2.0)
    p.add_argument("--norm_phi", type=float, default=1.0)
    p.add_argument("--adaptive_norm", action="store_true")
    p.add_argument("--chi_name", type=str, default="chi_gt")
    p.add_argument("--phi_name", type=str, default="phi_local")
    p.add_argument("--mask_name", type=str, default="roi_mask")
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.model_config)
    model = load_weights(model, args.model_checkpoint, device)

    pairs = scan_samples(args.data_root, chi_name=args.chi_name, phi_name=args.phi_name)
    print(f"共发现 {len(pairs)} 个样本")
    if args.subject_ids:
        sid_set = set(args.subject_ids)
        pairs = [pr for pr in pairs if os.path.basename(os.path.dirname(pr[0])) in sid_set]
        print(f"按 subject_ids 过滤后 {len(pairs)} 个")

    results = []
    for chi_p, phi_p in pairs:
        sid = os.path.basename(os.path.dirname(chi_p))
        folder = os.path.dirname(chi_p)
        mask_p = _find_file(folder, args.mask_name)
        print(f"\n=== {sid} ===")
        r = run_subject(model, phi_p, args, device,
                        chi_path=chi_p, mask_path=mask_p, out_dir=args.output_dir, sid=sid)
        results.append(r)
        torch.cuda.empty_cache()

    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump({"checkpoint": args.model_checkpoint, "mode": "drift_1step",
                   "deterministic_z": args.deterministic_z, "seed": args.seed,
                   "dc_project": args.dc_project,
                   "adaptive_norm": getattr(args, "adaptive_norm", False),
                   "results": results}, f, indent=2)
    with open(os.path.join(args.output_dir, "summary.txt"), "w") as f:
        f.write(f"Drift 1-step inference: {args.model_checkpoint}\n")
        for r in results:
            if "MAE" in r:
                f.write(f"{r['sid']}: MAE={r['MAE']:.4f} RMSE/gtRMS={r['RMSE/gtRMS']:.3f} "
                        f"peak_ratio={r.get('peak_ratio')}\n")
            else:
                f.write(f"{r['sid']}: pred [{r['pred_min']:.3f},{r['pred_max']:.3f}]\n")
    print(f"\n完成。输出在 {args.output_dir}")


if __name__ == "__main__":
    main()
