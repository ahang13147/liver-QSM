"""
Conditional Flow Matching QSM - 条件推理脚本
================================================
与 Flow-QSM 原 pipeline/run_test5 的关键区别：
1. **纯条件 ODE 采样**：每步模型输入 = concat(x_t, phi)，phi 作为条件贯穿所有步。
   **完全没有后验梯度步**（不算 dipole 逆变换 / 不做 autograd），因此：
   - 不再有非确定性 CUDA 崩溃（原方法的崩溃根源就是 autograd 穿偶极子 FFT）
   - 显存占用小（无需 FFT 计算图），可放心跑 20~50 步
2. 推理归一化与训练一致（phi/norm_phi 输入，输出 × norm_chi 还原）。
3. 滑动窗口（64³ patch），stride 可配，Hann 窗/简单平均合并 + 可选 TV/高斯后处理，消除边界伪影。
"""
import argparse
import os
import json
import numpy as np
import nibabel as nib
import torch
from tqdm import tqdm

from modules.config import load_model
from schedulers._utils import load_scheduler
from dataset_cond import scan_samples, _find_file


# ---------- 滑窗辅助 ----------
def _pad_to(image, window_size, stride):
    pads = []
    for d in range(3):
        s, w = image.shape[d], window_size[d]
        pre = post = 0
        if s < w:
            diff = w - s
            pre, post = diff // 2, diff - diff // 2
        cur = s + pre + post
        if (cur - w) % stride[d] != 0:
            post += stride[d] - (cur - w) % stride[d]
        pads.append((pre, post))
    return np.pad(image, pads, mode="edge"), pads


def _unpad(image, pads):
    slices = []
    for pre, post in pads:
        slices.append(slice(pre, image.shape[len(slices)] - post if post > 0 else image.shape[len(slices)]))
    return image[tuple(slices)]


def _windows(shape, window_size, stride):
    from itertools import product
    per = []
    for d in range(3):
        mx = shape[d] - window_size[d]
        per.append(list(range(0, mx + 1, stride[d])) or [0])
    return list(product(*per))


def _combined_coords(start, shape, window_size, stride):
    rel = tuple((start[i] % stride[i]) / stride[i] for i in range(3))
    absp = []
    for i in range(3):
        mp = shape[i] - window_size[i]
        absp.append(start[i] / mp if mp > 0 else 0.0)
    return (*rel, *absp)


def _make_hann_window(size):
    """3D Hann (余弦) 窗：中心权重=1，边缘权重→0。"""
    def hann_1d(n):
        return np.sin(np.pi * np.arange(n) / (n - 1)) ** 2 if n > 1 else np.ones(1)
    wx, wy, wz = [hann_1d(s) for s in size]
    w = wx[:, None, None] * wy[None, :, None] * wz[None, None, :]
    return torch.from_numpy(w.astype(np.float32))


# ---------- 权重加载 ----------
def load_weights(model, ckpt_path, device):
    if os.path.isdir(ckpt_path):
        cand = os.path.join(ckpt_path, "model.safetensors")
        if os.path.exists(cand):
            ckpt_path = cand
    if ckpt_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(ckpt_path)
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        sd = ckpt["module"] if isinstance(ckpt, dict) and "module" in ckpt else \
             (ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"  [weights] {ckpt_path}  missing={len(missing)} unexpected={len(unexpected)}")
    model.to(device).eval()
    return model


@torch.no_grad()
def cond_flow_sample(model, scheduler, phi_norm, num_steps, window_size, stride, device,
                     sigma_start=1.0, batch_windows=4, use_bf16=True, use_hann=True):
    """对整块 phi 做条件 flow ODE 采样，返回 chi_norm（与 phi_norm 同 shape 的 numpy）。"""
    window_size = tuple(window_size)
    stride = tuple(stride)
    phi_pad, pads = _pad_to(phi_norm, window_size, stride)
    shape = phi_pad.shape
    starts = _windows(shape, window_size, stride)

    # 预计算窗权重：Hann 或简单平均（uniform）
    if use_hann:
        blend_w = _make_hann_window(window_size).to(device)
    else:
        blend_w = torch.ones(window_size, dtype=torch.float32, device=device)

    # 时间步：从 t_start（噪声）到 0（干净）
    t_start = int(round(sigma_start * 1000)) - 1
    t_start = max(1, min(999, t_start))
    ts = torch.linspace(t_start, 0, num_steps + 1).round().long()

    x = torch.randn(*shape, device=device) * ((t_start + 1) / 1000.0)
    phi_t = torch.from_numpy(phi_pad).float().to(device)

    def sigma(t):
        return (t + 1) / 1000.0

    for i in tqdm(range(num_steps), desc="CFM sampling", leave=False):
        cur_t = int(ts[i].item())
        next_t = int(ts[i + 1].item())
        v_accum = torch.zeros(*shape, device=device)
        w_accum = torch.zeros(*shape, device=device)
        for j in range(0, len(starts), batch_windows):
            chunk = starts[j:j + batch_windows]
            xb, pb, eb = [], [], []
            for st in chunk:
                sl = tuple(slice(st[k], st[k] + window_size[k]) for k in range(3))
                xb.append(x[sl])
                pb.append(phi_t[sl])
                eb.append(_combined_coords(st, shape, window_size, stride))
            xb = torch.stack(xb, dim=0).unsqueeze(1)
            pb = torch.stack(pb, dim=0).unsqueeze(1)
            mi = torch.cat([xb, pb], dim=1)
            eb = torch.tensor(np.array(eb), dtype=torch.float32, device=device)
            tt = torch.full((xb.shape[0],), cur_t, dtype=torch.long, device=device)
            if use_bf16 and device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    v = model(x=mi, timesteps=tt, position_labels=eb)
            else:
                v = model(x=mi, timesteps=tt, position_labels=eb)
            v = v.float()
            for k, st in enumerate(chunk):
                sl = tuple(slice(st[kk], st[kk] + window_size[kk]) for kk in range(3))
                v_accum[sl] += v[k, 0] * blend_w
                w_accum[sl] += blend_w
        v_full = v_accum / w_accum.clamp(min=1e-8)
        dt = sigma(next_t) - sigma(cur_t)
        x = x + dt * v_full
    chi_norm = x.detach().cpu().numpy()
    return _unpad(chi_norm, pads)


def run_subject(model, scheduler, phi_path, args, device, chi_path=None, mask_path=None, out_dir=None, sid=""):
    phi = nib.load(phi_path).get_fdata().astype(np.float32)
    affine = nib.load(phi_path).affine
    phi_norm = phi / args.norm_phi
    chi_norm = cond_flow_sample(
        model, scheduler, phi_norm, args.num_inference_steps,
        window_size=tuple(args.window_size), stride=tuple(args.stride),
        device=device, sigma_start=args.sigma_start, batch_windows=args.batch_windows,
        use_bf16=not args.no_bf16, use_hann=not args.no_hann)
    pred = chi_norm * args.norm_chi

    if args.tv_weight > 0:
        from skimage.restoration import denoise_tv_chambolle
        pred = denoise_tv_chambolle(pred, weight=args.tv_weight)
    elif args.gaussian_sigma > 0:
        from scipy.ndimage import gaussian_filter
        pred = gaussian_filter(pred, sigma=args.gaussian_sigma)

    result = {"sid": sid, "pred_min": float(pred.min()), "pred_max": float(pred.max())}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        mask = None
        if mask_path and os.path.exists(mask_path):
            mask = (nib.load(mask_path).get_fdata() > 0.5).astype(np.float32)
        pred_s = pred * mask if mask is not None else pred
        nib.save(nib.Nifti1Image(pred_s.astype(np.float32), affine), os.path.join(out_dir, f"pred_{sid}.nii"))
        if chi_path and os.path.exists(chi_path):
            gt = nib.load(chi_path).get_fdata().astype(np.float32)
            gt_s = gt * mask if mask is not None else gt
            err = np.abs(pred_s - gt_s)
            nib.save(nib.Nifti1Image(gt_s.astype(np.float32), affine), os.path.join(out_dir, f"gt_{sid}.nii"))
            nib.save(nib.Nifti1Image(err.astype(np.float32), affine), os.path.join(out_dir, f"error_{sid}.nii"))
            m = mask > 0.5 if mask is not None else np.ones_like(gt, bool)
            mae = float(np.mean(np.abs(pred - gt)[m]))
            rmse = float(np.sqrt(np.mean(((pred - gt)[m]) ** 2)))
            gtrms = float(np.sqrt(np.mean(gt[m] ** 2))) + 1e-8
            p99p = float(np.percentile(pred[m], 99)); p99g = float(np.percentile(gt[m], 99))
            result.update({"gt_min": float(gt.min()), "gt_max": float(gt.max()),
                           "MAE": mae, "RMSE": rmse, "RMSE/gtRMS": rmse / gtrms,
                           "pred_p99": p99p, "gt_p99": p99g,
                           "peak_ratio": (p99p / p99g) if p99g != 0 else None})
            print(f"  {sid}: MAE={mae:.4f} RMSE/gtRMS={rmse/gtrms:.3f} peak_ratio={(p99p/p99g if p99g else float('nan')):.3f}")
        else:
            print(f"  {sid}: pred range [{pred.min():.3f}, {pred.max():.3f}] 已保存")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--model_config", type=str, default="config/model_cond.json")
    p.add_argument("--scheduler_config", type=str, default="config/flow_scheduler.json")
    p.add_argument("--model_checkpoint", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--subject_ids", nargs="*", default=None)
    p.add_argument("--num_inference_steps", type=int, default=20)
    p.add_argument("--sigma_start", type=float, default=1.0)
    p.add_argument("--window_size", type=int, nargs=3, default=[64, 64, 64])
    p.add_argument("--stride", type=int, nargs=3, default=[32, 32, 32])
    p.add_argument("--batch_windows", type=int, default=4)
    p.add_argument("--no_bf16", action="store_true")
    p.add_argument("--no_hann", action="store_true",
                   help="关闭 Hann 窗，改用简单平均合并。大 overlap（如 stride=16）时推荐")
    p.add_argument("--norm_chi", type=float, default=2.0)
    p.add_argument("--norm_phi", type=float, default=1.0)
    p.add_argument("--chi_name", type=str, default="chi_gt")
    p.add_argument("--phi_name", type=str, default="phi_local")
    p.add_argument("--mask_name", type=str, default="roi_mask")
    p.add_argument("--gaussian_sigma", type=float, default=0.0)
    p.add_argument("--tv_weight", type=float, default=0.0)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.model_config)
    model = load_weights(model, args.model_checkpoint, device)
    scheduler = load_scheduler(args.scheduler_config)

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
        r = run_subject(model, scheduler, phi_p, args, device,
                        chi_path=chi_p, mask_path=mask_p, out_dir=args.output_dir, sid=sid)
        results.append(r)
        torch.cuda.empty_cache()

    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump({"checkpoint": args.model_checkpoint, "steps": args.num_inference_steps,
                   "norm_chi": args.norm_chi, "norm_phi": args.norm_phi,
                   "sigma_start": args.sigma_start, "results": results}, f, indent=2)
    with open(os.path.join(args.output_dir, "summary.txt"), "w") as f:
        f.write(f"CFM inference: {args.model_checkpoint} steps={args.num_inference_steps}\n")
        for r in results:
            if "MAE" in r:
                f.write(f"{r['sid']}: MAE={r['MAE']:.4f} RMSE/gtRMS={r['RMSE/gtRMS']:.3f} peak_ratio={r.get('peak_ratio')}\n")
            else:
                f.write(f"{r['sid']}: pred [{r['pred_min']:.3f},{r['pred_max']:.3f}]\n")
    print(f"\n完成。输出在 {args.output_dir}")


if __name__ == "__main__":
    main()
