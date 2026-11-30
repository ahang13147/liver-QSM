"""
Conditional Flow Matching QSM - 条件推理脚本（v2）
====================================================
与 Flow-QSM 原 pipeline/run_test5 的关键区别：
1. **纯条件 ODE 采样**：每步模型输入 = concat(x_t, phi)，phi 作为条件贯穿所有步。
   **完全没有后验梯度步**（不算 dipole 逆变换 / 不做 autograd），因此：
   - 不再有非确定性 CUDA 崩溃（原方法的崩溃根源就是 autograd 穿偶极子 FFT）
   - 显存占用小（无需 FFT 计算图），可放心跑 20~50 步
2. 推理归一化与训练一致（phi/norm_phi 输入，输出 × norm_chi 还原）。
3. 滑动窗口（64³ patch），stride 可配，重叠平均合并，消除边界。

v2（Phase 2）新增：time-travel 重采样细化
------------------------------------------
思路来自 Diffusion-QSM（Zhang et al., IEEE TBME 2025，"timetravel and
resampling refinement"）：确定性欧拉采样会把每一步的模型误差累积到终点，
中途"回到过去"一次——用当前对 x0 的估计重新加噪到更早的 σ，再用**新鲜噪声**
重走这几步——给模型一次自我纠偏的机会，实测可修复累积误差、降低伪影。

实现（默认关闭，--time_travel N 开启，建议 1~2 次）：
  每走 num_steps/(N+1) 步后触发一次：
    x0_hat = x − σ_now·v_full            （用刚算出的速度估计干净图）
    x      = (1−σ_back)·x0_hat + σ_back·ε' （ε' 为重新采样的高斯噪声）
  然后从 σ_back 对应的时刻继续正常欧拉步进。

用法：
  python inference_cond.py \
    --data_root /qsm-workspace/qsm_phantom_linux/xqsm_training/dataset/data \
    --model_checkpoint output/cfm_v2/best_model.pt \
    --output_dir output/cfm_v2/test \
    --num_inference_steps 20 --time_travel 1 --travel_back 2 \
    --norm_chi 2.0 --norm_phi 1.0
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


# ---------- 滑窗辅助（自足实现，与 Flow-QSM 逻辑一致） ----------
def _pad_to(image, window_size, stride):
    """把体数据 pad 到"每个维度都满足 (size - window) % stride == 0"。

    这样滑窗可以恰好铺满整个体数据且不越界。pad 用 edge 模式（复制边缘值），
    比 zero-padding 更符合医学图像边界特性。返回 (padded, pads) 供 _unpad 还原。
    """
    pads = []
    for d in range(3):
        s, w = image.shape[d], window_size[d]
        pre = post = 0
        if s < w:
            # 尺寸不足一个 window：两侧对称补齐到 window 大小
            diff = w - s
            pre, post = diff // 2, diff - diff // 2
        cur = s + pre + post
        if (cur - w) % stride[d] != 0:
            # 末尾再补一段，让窗口起点序列恰好覆盖到边缘
            post += stride[d] - (cur - w) % stride[d]
        pads.append((pre, post))
    return np.pad(image, pads, mode="edge"), pads


def _unpad(image, pads):
    """按 _pad_to 记录的 pads 把 pad 区域裁掉，还原原始尺寸。"""
    slices = []
    for pre, post in pads:
        slices.append(slice(pre, image.shape[len(slices)] - post if post > 0 else image.shape[len(slices)]))
    return image[tuple(slices)]


def _windows(shape, window_size, stride):
    """枚举全部滑窗起点（三维笛卡尔积）。配合 _pad_to 保证恰好铺满。"""
    from itertools import product
    per = []
    for d in range(3):
        mx = shape[d] - window_size[d]
        per.append(list(range(0, mx + 1, stride[d])) or [0])
    return list(product(*per))


def _combined_coords(start, shape, window_size, stride):
    """计算 window 的 6 维位置编码：3 维相对（stride 周期内相位）+ 3 维绝对（0~1 归一化位置）。

    与训练时 dataset_cond.NiiPairDataset._combined_coords 的定义必须一致，
    否则 UNet 收到的位置条件分布外（OOD），会明显降低重建质量。
    """
    rel = tuple((start[i] % stride[i]) / stride[i] for i in range(3))
    absp = []
    for i in range(3):
        mp = shape[i] - window_size[i]
        absp.append(start[i] / mp if mp > 0 else 0.0)
    return (*rel, *absp)


# ---------- 权重加载 ----------
def load_weights(model, ckpt_path, device):
    """加载训练权重，兼容三种格式：
    - 目录（内含 model.safetensors，accelerate save_state 的产物）
    - .safetensors 文件
    - 普通 .pt（支持 {"module": sd} / {"state_dict": sd} / 裸 state_dict 三种包装）
    strict=False：允许少量键不匹配（如 warm start 时的 conv_in），并打印数量便于核对。
    """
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
                     sigma_start=1.0, batch_windows=4, use_bf16=True,
                     time_travel=0, travel_back=2):
    """对整块 phi 做条件 flow ODE 采样，返回 chi_norm（与 phi_norm 同 shape 的 numpy）。

    use_bf16=True：模型前向走 bf16 autocast（与训练一致，显存约减半，且避开
    Windows/WDDM 下 fp32 大显存分配导致的非确定性进程崩溃）。

    v2 新增参数（默认关闭，行为与 v1 完全一致）：
    - time_travel : int，time-travel 重采样次数（Diffusion-QSM 式细化），0=关闭；
    - travel_back : int，每次回溯的步数。回溯会多走 travel_back 步，
      总耗时约增加 time_travel × travel_back / num_steps 比例。

    实现要点：
    - 整块体数据按 window_size/stride 切窗，每步先逐窗预测速度再重叠平均；
    - 时间表 t 从 t_start 线性降到 0，sigma(t) = (t+1)/1000，与训练 q_sample 一致；
    - 欧拉更新 x ← x + (σ_next − σ_cur)·v_full，最后一步 σ_next=0 恰好完全去噪；
    - time-travel 时以"当前 x0 估计 + 新鲜噪声"回到更早的 σ 重走，修正累积误差。
    """
    window_size = tuple(window_size)
    stride = tuple(stride)
    phi_pad, pads = _pad_to(phi_norm, window_size, stride)
    shape = phi_pad.shape
    starts = _windows(shape, window_size, stride)

    # 时间步：从 t_start（噪声）到 0（干净）
    # sigma(t) = (t+1)/1000  （与 scheduler.q_sample / 训练一致）
    t_start = int(round(sigma_start * 1000)) - 1
    t_start = max(1, min(999, t_start))
    ts = torch.linspace(t_start, 0, num_steps + 1).round().long()

    x = torch.randn(*shape, device=device) * ((t_start + 1) / 1000.0)  # 初始 = sigma_start * 噪声
    phi_t = torch.from_numpy(phi_pad).float().to(device)

    def sigma(t):
        return (t + 1) / 1000.0

    # time-travel 节奏：把 num_steps 均分成 time_travel+1 段，每段结束触发一次回溯
    travel_interval = max(1, num_steps // (time_travel + 1)) if time_travel > 0 else num_steps + 1
    travels_done = 0

    # 索引式主循环（time_travel 需要回退 i，故不用 for）
    i = 0
    pbar = tqdm(total=num_steps, desc="CFM sampling", leave=False)
    while i < num_steps:
        cur_t = int(ts[i].item())
        next_t = int(ts[i + 1].item())
        # 逐 window 预测速度 v，再合并
        v_accum = torch.zeros(*shape, device=device)
        w_accum = torch.zeros(*shape, device=device)
        for j in range(0, len(starts), batch_windows):
            # 每批 batch_windows 个窗并行前向，权衡速度与显存
            chunk = starts[j:j + batch_windows]
            xb, pb, eb = [], [], []
            for st in chunk:
                sl = tuple(slice(st[k], st[k] + window_size[k]) for k in range(3))
                xb.append(x[sl])
                pb.append(phi_t[sl])
                eb.append(_combined_coords(st, shape, window_size, stride))
            xb = torch.stack(xb, dim=0).unsqueeze(1)   # (B,1,D,H,W)
            pb = torch.stack(pb, dim=0).unsqueeze(1)   # (B,1,D,H,W)
            mi = torch.cat([xb, pb], dim=1)            # (B,2,D,H,W) ← 条件拼接，与训练一致
            eb = torch.tensor(np.array(eb), dtype=torch.float32, device=device)
            tt = torch.full((xb.shape[0],), cur_t, dtype=torch.long, device=device)
            if use_bf16 and device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    v = model(x=mi, timesteps=tt, position_labels=eb)  # (B,1,D,H,W)
            else:
                v = model(x=mi, timesteps=tt, position_labels=eb)
            v = v.float()
            for k, st in enumerate(chunk):
                sl = tuple(slice(st[kk], st[kk] + window_size[kk]) for kk in range(3))
                v_accum[sl] += v[k, 0]
                w_accum[sl] += 1.0
        v_full = v_accum / w_accum.clamp(min=1.0)  # 重叠区域取平均，消除窗边界
        dt = sigma(next_t) - sigma(cur_t)          # 负值，欧拉步长
        x = x + dt * v_full
        i += 1
        pbar.update(1)

        # ---- v2 Phase 2：time-travel 重采样（默认不触发） ----
        if (time_travel > 0 and travels_done < time_travel
                and i % travel_interval == 0 and i - travel_back > 0 and i < num_steps):
            sigma_now = sigma(int(ts[i].item()))            # 当前所处噪声水平
            back = i - travel_back
            sigma_back = sigma(int(ts[back].item()))        # 要回到的更早（更大）噪声水平
            x0_hat = x - sigma_now * v_full                 # 由 x = x0 + σ·v 反解干净图估计
            # 用新鲜噪声把 x0_hat 重新"扩散"到 σ_back：
            # x(σ) = (1−σ)·x0 + σ·ε 是流匹配的线性插值定义
            x = (1.0 - sigma_back) * x0_hat + sigma_back * torch.randn_like(x)
            i = back                                        # 从该时刻重新欧拉步进
            travels_done += 1
            pbar.update(-travel_back)                       # 进度条同步回退
            pbar.set_postfix(travel=f"{travels_done}/{time_travel}")
    pbar.close()
    chi_norm = x.detach().cpu().numpy()
    return _unpad(chi_norm, pads)


def run_subject(model, scheduler, phi_path, args, device, chi_path=None, mask_path=None, out_dir=None, sid=""):
    """对单个样本执行完整推理流程：读 phi → 条件采样 → 反归一化 → 保存 nii 与指标。

    若提供 chi_gt 与 roi_mask，则额外输出 gt / 误差图，并计算：
    - MAE、RMSE、RMSE/gtRMS（mask 内，整体精度）
    - p99 峰值比 peak_ratio = p99(pred)/p99(gt)：检验高磁化率尖峰是否被压平，
      条件生成的目标就是让它接近 1（无条件先验典型值只有 0.4~0.6）。
    """
    phi = nib.load(phi_path).get_fdata().astype(np.float32)
    affine = nib.load(phi_path).affine
    phi_norm = phi / args.norm_phi
    chi_norm = cond_flow_sample(
        model, scheduler, phi_norm, args.num_inference_steps,
        window_size=tuple(args.window_size), stride=tuple(args.stride),
        device=device, sigma_start=args.sigma_start, batch_windows=args.batch_windows,
        use_bf16=not args.no_bf16,
        time_travel=args.time_travel, travel_back=args.travel_back)
    pred = chi_norm * args.norm_chi  # 反归一化回物理尺度（ppm）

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
    p.add_argument("--subject_ids", nargs="*", default=None, help="只跑这些 sample 名（如 sample_000001）；默认全部")
    p.add_argument("--num_inference_steps", type=int, default=20)
    p.add_argument("--sigma_start", type=float, default=1.0, help="初始噪声 sigma（1.0=纯噪声起点）")
    p.add_argument("--window_size", type=int, nargs=3, default=[64, 64, 64])
    p.add_argument("--stride", type=int, nargs=3, default=[32, 32, 32])
    p.add_argument("--batch_windows", type=int, default=4, help="每批并行 window 数（显存够可调大加速；16GB 建议 4~8）")
    p.add_argument("--no_bf16", action="store_true", help="关闭 bf16 autocast（默认开，省显存且稳）")
    # v2 Phase 2：time-travel 重采样（Diffusion-QSM 式细化，默认关闭）
    p.add_argument("--time_travel", type=int, default=0,
                   help="time-travel 重采样次数（0=关闭，即 v1 行为；建议 1~2）")
    p.add_argument("--travel_back", type=int, default=2,
                   help="每次 time-travel 回溯的步数（默认 2；耗时按此比例增加）")
    p.add_argument("--norm_chi", type=float, default=2.0)
    p.add_argument("--norm_phi", type=float, default=1.0)
    p.add_argument("--chi_name", type=str, default="chi_gt")
    p.add_argument("--phi_name", type=str, default="phi_local")
    p.add_argument("--mask_name", type=str, default="roi_mask")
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
        torch.cuda.empty_cache()  # 每个样本之间主动释放显存碎片，长列表推理更稳

    # 结构化汇总（便于脚本二次分析）
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump({"checkpoint": args.model_checkpoint, "steps": args.num_inference_steps,
                   "norm_chi": args.norm_chi, "norm_phi": args.norm_phi,
                   "sigma_start": args.sigma_start,
                   "time_travel": args.time_travel, "travel_back": args.travel_back,
                   "results": results}, f, indent=2)
    # 文本汇总
    with open(os.path.join(args.output_dir, "summary.txt"), "w") as f:
        f.write(f"CFM inference: {args.model_checkpoint} steps={args.num_inference_steps} "
                f"time_travel={args.time_travel}x{args.travel_back}\n")
        for r in results:
            if "MAE" in r:
                f.write(f"{r['sid']}: MAE={r['MAE']:.4f} RMSE/gtRMS={r['RMSE/gtRMS']:.3f} peak_ratio={r.get('peak_ratio')}\n")
            else:
                f.write(f"{r['sid']}: pred [{r['pred_min']:.3f},{r['pred_max']:.3f}]\n")
    print(f"\n完成。输出在 {args.output_dir}")


if __name__ == "__main__":
    main()
