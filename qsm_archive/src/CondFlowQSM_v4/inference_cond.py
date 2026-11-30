"""
Conditional Flow Matching QSM - 条件推理脚本（v3）
====================================================
v3 新增（全部默认关闭，默认行为与 v2 逐比特一致）：

1. **TKD 物理先验输入通道**（--use_tkd_input，需配 config/model_cond_v3.json）：
   每个滑窗内用截断伪逆 D†=D/(D²+τ²) 现算 χ_tkd 拼为第 3 输入通道，
   与训练侧 build_model_input 完全一致。也可用于旧 v2 权重（missing 会提示
   conv_in 不匹配，仅供对照，不建议）。
2. **DDNM 式数据一致性投影**（--dc_project N，0=关闭，建议 1~3；--dc_thresh τ；--dc_relax λ）：
   每 N 个欧拉步后，先反解干净图估计 x0_hat = x − σ·v，再把它在频域向观测方程
   φ = D·χ 投影一次，最后把速度分量原样加回：
       x0_proj = x0_hat + λ·IFFT( (FFT(φ_n) − FFT(x0_hat·s)·D) · D† ) / s
       x       = x0_proj + σ·v
   截断伪逆保证锥区频率不被改动（D†≈0），只修正可观测频率分量；
   投影只作用在 x0 估计上、**不碰含噪的 x 本身**——直接投影 x_t 会把驱动噪声的
   可观测分量抹掉，采样轨迹瞬间 OOD（早期版本实测 MAE 0.06→0.34，已修复）。
   λ=--dc_relax 控制投影强度：phi 含噪时完全投影会把测量噪声一并写入，
   可取 0.3~0.7 部分投影。
   思路来自 DDNM（Wang et al., ICLR 2023）零样本扩散重建的投影步——
   生成先验负责"像真的"，投影负责"符合测量"。**零训练成本**：
   可直接作用于已训好的 v2.1.1 权重，是 v3 里唯一不用重训就能验证的特性。

==================== 以下为 v2 原始说明 ====================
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
from dataset_cond import scan_samples, _find_file, ADAPTIVE_RATIO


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


# ---------- v3：偶极子核 / TKD / 数据一致性投影 ----------
def _build_dipole_kernel(shape, device, b0_dir):
    """频域偶极子核 D(k) = 1/3 − (k·B0)²/|k|²，与 train_cond.build_dipole_kernel 同约定。

    b0_dir 按张量轴序 (D,H,W) 给出；k=0 置 0（QSM 均值不可恢复的标准约定）。
    推理侧独立实现一份，避免跨脚本 import 训练模块。
    """
    D, H, W = shape
    b0 = torch.tensor(b0_dir, dtype=torch.float32, device=device)
    b0 = b0 / b0.norm().clamp(min=1e-8)
    kz = torch.fft.fftfreq(D, device=device)
    ky = torch.fft.fftfreq(H, device=device)
    kx = torch.fft.fftfreq(W, device=device)
    KZ, KY, KX = torch.meshgrid(kz, ky, kx, indexing="ij")
    k2 = KX ** 2 + KY ** 2 + KZ ** 2
    k2_safe = k2.clone()
    k2_safe[k2_safe == 0] = 1.0
    kb = b0[0] * KZ + b0[1] * KY + b0[2] * KX
    d = 1.0 / 3.0 - kb ** 2 / k2_safe
    d[0, 0, 0] = 0.0
    return d  # (D,H,W)


def _tkd_window(phi_w, dipole_d, scale, tkd_thresh):
    """单个滑窗的 TKD 截断伪逆解（与训练侧 tkd_prior 同一公式）。

    phi_w: (B,1,D,H,W) 归一化局部场；返回同形状归一化 chi 先验。
    """
    d_inv = dipole_d / (dipole_d ** 2 + tkd_thresh ** 2)
    chi_tkd = torch.fft.ifftn(
        torch.fft.fftn(phi_w.float(), dim=(-3, -2, -1), norm="ortho") * d_inv,
        dim=(-3, -2, -1), norm="ortho").real
    return chi_tkd / scale


def _dc_projection(x0, phi_full, dipole_d_full, scale, dc_thresh):
    """DDNM 式数据一致性投影：把干净图估计 x0 向观测方程 φ = D·χ 的可观测子空间拉回。

    x0, phi_full: 整块 padded 体数据 (D,H,W)，均在归一化单位下（x0 是 chi_n 估计）。
    残差 r = FFT(φ_n) − FFT(χ·s)·D，修正 δχ = IFFT(r·D†)/s，D† = D/(D²+τ²)。
    锥区内 D†≈0 → 投影不碰病态频率，只校正物理上可观测的分量。
    注意：调用方必须传 x0 估计（x − σ·v），不能传含噪的 x_t（见 cond_flow_sample 注释）。
    """
    d_inv = dipole_d_full / (dipole_d_full ** 2 + dc_thresh ** 2)
    r = torch.fft.fftn(phi_full.float(), dim=(-3, -2, -1), norm="ortho") \
        - torch.fft.fftn(x0.float() * scale, dim=(-3, -2, -1), norm="ortho") * dipole_d_full
    delta = torch.fft.ifftn(r * d_inv, dim=(-3, -2, -1), norm="ortho").real / scale
    return x0 + delta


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
                     time_travel=0, travel_back=2,
                     use_tkd_input=False, tkd_thresh=0.1,
                     dc_project=0, dc_thresh=0.1, dc_relax=1.0, dc_sigma_max=1.0,
                     b0_dir=(0.0, 0.0, 1.0), norm_scale=2.0):
    """对整块 phi 做条件 flow ODE 采样，返回 chi_norm（与 phi_norm 同 shape 的 numpy）。

    use_bf16=True：模型前向走 bf16 autocast（与训练一致，显存约减半，且避开
    Windows/WDDM 下 fp32 大显存分配导致的非确定性进程崩溃）。

    v2 新增参数（默认关闭，行为与 v1 完全一致）：
    - time_travel : int，time-travel 重采样次数（Diffusion-QSM 式细化），0=关闭；
    - travel_back : int，每次回溯的步数。回溯会多走 travel_back 步，
      总耗时约增加 time_travel × travel_back / num_steps 比例。

    v3 新增参数（默认关闭，行为与 v2 完全一致）：
    - use_tkd_input : bool，每个滑窗现算 TKD 先验拼为第 3 输入通道
      （模型必须是 in_channels=3 的 v3 权重）；
    - tkd_thresh : float，TKD 截断伪逆阈值 τ（须与训练时一致）；
    - dc_project : int，每多少步做一次 DDNM 式数据一致性投影（0=关闭，建议 1~3）；
    - dc_thresh : float，投影的截断伪逆阈值（锥区频率不动）；
    - dc_relax : float，投影松弛系数（1.0=完全投影；phi 含噪时 0.3~0.7 更稳）；
    - dc_sigma_max : float，只在 σ ≤ 该值时才投影（1.0=全程；病态算子建议 0.2~0.3，
      即只做后期小幅物理校准，避免早期把截断伪逆的条纹注入模糊 x0）；
    - norm_scale : float，norm_chi/norm_phi，投影与 TKD 的单位换算系数。

    实现要点：
    - 整块体数据按 window_size/stride 切窗，每步先逐窗预测速度再重叠平均；
    - 时间表 t 从 t_start 线性降到 0，sigma(t) = (t+1)/1000，与训练 q_sample 一致；
    - 欧拉更新 x ← x + (σ_next − σ_cur)·v_full，最后一步 σ_next=0 恰好完全去噪；
    - time-travel 时以"当前 x0 估计 + 新鲜噪声"回到更早的 σ 重走，修正累积误差；
    - dc_project 在欧拉步之后投影（先让生成先验走，再向测量对齐），
      最后一步不投影，避免把残差噪声直接写进成品。
    """
    window_size = tuple(window_size)
    stride = tuple(stride)
    phi_pad, pads = _pad_to(phi_norm, window_size, stride)
    shape = phi_pad.shape
    starts = _windows(shape, window_size, stride)

    # v3：按需预计算偶极子核（窗口尺寸给 TKD；整块尺寸给 DC 投影）
    dipole_win = _build_dipole_kernel(window_size, device, b0_dir) if use_tkd_input else None
    dipole_full = _build_dipole_kernel(shape, device, b0_dir) if dc_project > 0 else None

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
            if use_tkd_input:
                # v3：第 3 通道 = 窗内 TKD 物理先验（与训练 build_model_input 同公式）
                tb = _tkd_window(pb, dipole_win, norm_scale, tkd_thresh)
                mi = torch.cat([mi, tb], dim=1)        # (B,3,D,H,W)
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

        # ---- v3：DDNM 式数据一致性投影（默认不触发；最后一步不投影） ----
        # 投影对象必须是干净图估计 x0_hat = x − σ·v，绝不是含噪的 x 本身
        # （直接投影 x_t 会抹掉驱动噪声的可观测分量 → OOD → 崩坏）。
        # 且偶极子反演是病态算子（不同于 DDNM 原文的良态算子）：
        # 早期 σ 大、x0_hat 模糊时投影会注入截断伪逆的条纹/噪声 → 必须加
        # dc_sigma_max 闸门，只在后期小 σ（x0 已接近成品）时做小幅物理校准。
        if (dc_project > 0 and i % dc_project == 0 and i < num_steps
                and sigma(next_t) <= dc_sigma_max):
            sigma_now = sigma(next_t)
            x0_hat = x - sigma_now * v_full                    # 反解干净图估计
            x0_proj = _dc_projection(x0_hat, phi_t, dipole_full, norm_scale, dc_thresh)
            if dc_relax < 1.0:                                 # 松弛：phi 含噪时部分投影更稳
                x0_proj = x0_hat + dc_relax * (x0_proj - x0_hat)
            x = x0_proj + sigma_now * v_full                   # 速度分量原样加回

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
    # v4：自适应归一化——尺度 = phi 在 roi_mask 内的 std（与训练侧同一公式），
    # chi/phi 同尺度相除（norm_scale=1），输出乘回该尺度还原 ppm。
    if getattr(args, "adaptive_norm", False):
        msk = None
        if mask_path and os.path.exists(mask_path):
            msk = nib.load(mask_path).get_fdata() > 0.5
        s = float(np.std(phi[msk])) if (msk is not None and msk.any()) \
            else float(np.std(phi))
        if not np.isfinite(s) or s < 1e-6:
            s = args.norm_phi
        s *= ADAPTIVE_RATIO  # 与训练侧 dataset_cond.ADAPTIVE_RATIO 同一常数
        phi_norm = phi / s
        norm_scale = 1.0
        denorm = s
    else:
        phi_norm = phi / args.norm_phi
        norm_scale = args.norm_chi / args.norm_phi
        denorm = args.norm_chi
    # v4.1：多种子采样平均——K 次 ODE 采样取均值逼近后验均值 E[chi|phi]，
    # 即 RMSE/MAE 等 L2 类指标的理论最优估计；K=1 时与原行为逐比特一致。
    K = max(1, int(getattr(args, "num_samples_avg", 1)))
    acc = None
    for k in range(K):
        if getattr(args, "seed", None) is not None:
            torch.manual_seed(args.seed + k)
        chi_k = cond_flow_sample(
            model, scheduler, phi_norm, args.num_inference_steps,
            window_size=tuple(args.window_size), stride=tuple(args.stride),
            device=device, sigma_start=args.sigma_start, batch_windows=args.batch_windows,
            use_bf16=not args.no_bf16,
            time_travel=args.time_travel, travel_back=args.travel_back,
            use_tkd_input=args.use_tkd_input, tkd_thresh=args.tkd_thresh,
            dc_project=args.dc_project, dc_thresh=args.dc_thresh, dc_relax=args.dc_relax,
            dc_sigma_max=args.dc_sigma_max,
            b0_dir=tuple(args.b0_dir), norm_scale=norm_scale)
        acc = chi_k if acc is None else acc + chi_k
    chi_norm = acc / K
    pred = chi_norm * denorm  # 反归一化回物理尺度（ppm）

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
    # v3：TKD 先验通道 + 数据一致性投影
    p.add_argument("--use_tkd_input", action="store_true",
                   help="窗内现算 TKD 先验拼为第 3 输入通道（需 v3 三通道权重与对应 model_config）")
    p.add_argument("--tkd_thresh", type=float, default=0.1,
                   help="TKD 截断伪逆阈值 τ（须与训练时一致，默认 0.1）")
    p.add_argument("--dc_project", type=int, default=0,
                   help="每 N 步做一次 DDNM 式数据一致性投影（0=关闭；建议 1~3，旧权重也可用）")
    p.add_argument("--dc_thresh", type=float, default=0.1,
                   help="DC 投影的截断伪逆阈值（默认 0.1；锥区频率不动）")
    p.add_argument("--dc_relax", type=float, default=1.0,
                   help="DC 投影松弛系数（1.0=完全投影；phi 含噪时建议 0.3~0.7 部分投影）")
    p.add_argument("--dc_sigma_max", type=float, default=1.0,
                   help="只在 σ ≤ 该值时投影（1.0=全程；偶极子是病态算子，建议 0.2~0.3 只做后期校准）")
    p.add_argument("--b0_dir", type=float, nargs=3, default=[0.0, 0.0, 1.0],
                   help="主磁场方向（默认 z 方向 [0,0,1]）")
    p.add_argument("--norm_chi", type=float, default=2.0)
    p.add_argument("--norm_phi", type=float, default=1.0)
    p.add_argument("--adaptive_norm", action="store_true",
                   help="v4：逐样本自适应归一化（尺度=phi 在 roi_mask 内 std ×3.28），"
                        "必须与训练时的设置一致")
    # v4.1：多种子平均
    p.add_argument("--num_samples_avg", type=int, default=1,
                   help="采样 K 个噪声种子取平均（逼近后验均值，降 RMSE；1=关闭）")
    p.add_argument("--seed", type=int, default=None,
                   help="采样噪声基准种子（第 k 次采样用 seed+k；不设则随机）")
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
                   "adaptive_norm": getattr(args, "adaptive_norm", False),
                   "sigma_start": args.sigma_start,
                   "time_travel": args.time_travel, "travel_back": args.travel_back,
                   "use_tkd_input": args.use_tkd_input, "tkd_thresh": args.tkd_thresh,
                   "dc_project": args.dc_project, "dc_thresh": args.dc_thresh,
                   "dc_relax": args.dc_relax, "dc_sigma_max": args.dc_sigma_max,
                   "results": results}, f, indent=2)
    # 文本汇总
    with open(os.path.join(args.output_dir, "summary.txt"), "w") as f:
        f.write(f"CFM inference: {args.model_checkpoint} steps={args.num_inference_steps} "
                f"time_travel={args.time_travel}x{args.travel_back} "
                f"tkd={args.use_tkd_input} dc_project={args.dc_project}\n")
        for r in results:
            if "MAE" in r:
                f.write(f"{r['sid']}: MAE={r['MAE']:.4f} RMSE/gtRMS={r['RMSE/gtRMS']:.3f} peak_ratio={r.get('peak_ratio')}\n")
            else:
                f.write(f"{r['sid']}: pred [{r['pred_min']:.3f},{r['pred_max']:.3f}]\n")
    print(f"\n完成。输出在 {args.output_dir}")


if __name__ == "__main__":
    main()
