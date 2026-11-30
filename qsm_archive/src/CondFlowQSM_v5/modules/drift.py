"""
反称漂移场（Anti-symmetric Drift Field）—— v5 核心新增模块
=============================================================
思想来自 "Generative Modeling via Drifting"（He Kaiming 团队，2026）：
把分布演化从推理阶段搬到训练阶段。单步生成网络 G 直接输出样本 x̂，
训练时用漂移场 V 把生成样本推向数据分布：

    V(x̂) = A(x̂) − R(x̂)

    A(x̂_i) = Σ_j α_ij · (y_j − x̂_i)      吸引力：拉向真实样本 {y_j}（本 batch 的 GT chi）
    R(x̂_i) = Σ_j β_ij · (z_j − x̂_i)      排斥力：推离其他生成样本 {z_j}（batch 内 + memory bank）

    α, β 由高斯核经 softmax 归一化得到（InfoNCE 式）：
    α_ij ∝ exp(−d(x̂_i, y_j) / τ)，d 为逐体素均方距离

当生成分布与数据分布重合时，吸引力与排斥力抵消（反称性），V=0，达到平衡。
训练目标是固定点形式：loss = ‖x̂ − sg(x̂ + V(x̂))‖₁，即把输出推向"漂移后的位置"，
目标端全程 stop-gradient。

针对 QSM 条件重建的适配（与原文无条件/类条件生成的差异）
----------------------------------------------------------
1. **配对条件**：数据是 (phi, chi) 配对，GT chi 是强正样本。可用 pair_boost
   给"配对那条 GT"的核 logit 加偏置（默认 1.0=不加，纯分布匹配）。
2. **高维 3D**：64³ = 26 万体素，距离会集中。距离在下采样（默认 16³）图上计算，
   漂移方向在全分辨率上施加；温度 τ 按 batch 内平均成对距离自适应
   （tau = temp_scale × mean(d)，detach），避免手调对数域尺度。
3. **memory bank 负样本**：医学 3D batch 小（1~2），batch 内负样本不够。
   维护一个 FIFO 队列存历史生成样本（detach，fp16 存全分辨率 + 下采样特征），
   作为排斥项的负样本池（MoCo 式）。**bank 未填满前不要用漂移损失**
   （纯吸引无平衡，论文消融显示会崩）——train_drift.py 里有 warmup 逻辑。
4. 距离/权重计算全程 no_grad + float32；漂移场只用于构造目标，不回传梯度。

显存估算：bank 256 条 × 64³ × fp16 ≈ 134MB（全分辨率）+ 可忽略的下采样特征。
"""
import torch
import torch.nn.functional as F


def _downsample(x, pool_size):
    """把 (B,1,D,H,W) 平均池化到 pool_size³，用于低维距离计算。"""
    if pool_size is None or x.shape[-1] == pool_size:
        return x
    return F.adaptive_avg_pool3d(x.float(), (pool_size, pool_size, pool_size))


def _pairwise_dist(a, b):
    """逐体素均方距离矩阵。a: (N,1,...), b: (M,1,...) → (N,M) float32。

    d(i,j) = mean_voxels (a_i − b_j)² 。用展开式 ‖a‖²+‖b‖²−2ab 避免广播大张量。
    """
    af = a.flatten(1).float()
    bf = b.flatten(1).float()
    n = af.shape[1]
    aa = (af ** 2).mean(dim=1, keepdim=True)          # (N,1)
    bb = (bf ** 2).mean(dim=1).unsqueeze(0)           # (1,M)
    ab = af @ bf.t() / n                              # (N,M)
    return (aa + bb - 2.0 * ab).clamp(min=0.0)


class DriftBank:
    """历史生成样本 FIFO 队列（排斥项的负样本池）。

    存两份：全分辨率图（fp16，构造漂移方向用）与下采样特征（fp16，算距离用）。
    全程 detach、无梯度；默认驻留 GPU，避免每步 host↔device 搬运。
    """

    def __init__(self, capacity=256, pool_size=16, device="cpu"):
        self.capacity = int(capacity)
        self.pool_size = pool_size
        self.device = device
        self.maps = None   # (K,1,D,H,W) fp16
        self.feats = None  # (K,1,p,p,p) fp16

    def __len__(self):
        return 0 if self.maps is None else self.maps.shape[0]

    @torch.no_grad()
    def push(self, x):
        """把当前 batch 的生成样本入队（x: (B,1,D,H,W)，任意 dtype），超出容量丢最旧。"""
        xm = x.detach().to(device=self.device, dtype=torch.float16)
        xf = _downsample(x.detach(), self.pool_size).to(device=self.device, dtype=torch.float16)
        if self.maps is None:
            self.maps, self.feats = xm, xf
        else:
            self.maps = torch.cat([self.maps, xm], dim=0)
            self.feats = torch.cat([self.feats, xf], dim=0)
        if self.maps.shape[0] > self.capacity:
            self.maps = self.maps[-self.capacity:]
            self.feats = self.feats[-self.capacity:]

    def get(self, device):
        """返回 (全分辨率图 float32, 下采样特征 float32)；空 bank 返回 (None, None)。"""
        if self.maps is None:
            return None, None
        return (self.maps.to(device=device, dtype=torch.float32),
                self.feats.to(device=device, dtype=torch.float32))


@torch.no_grad()
def compute_drift_field(x_gen, x_pos, bank_maps=None, bank_feats=None,
                        pool_size=16, temp_scale=1.0, repel_weight=1.0,
                        pair_boost=1.0):
    """计算反称漂移场 V 与漂移目标 target = x̂ + V（全部 no_grad，调用方自行 sg）。

    参数
    ----
    x_gen : (B,1,D,H,W) float32，当前 batch 的生成样本（应已 detach）。
    x_pos : (B,1,D,H,W) float32，配对 GT chi（正样本池 = 全 batch 的 GT）。
    bank_maps / bank_feats : DriftBank.get() 的输出；None 表示不用 bank
        （此时负样本只有 batch 内其他生成样本，B=1 时无排斥项——不要这么用）。
    pool_size : int，距离计算用的下采样边长（默认 16³）。
    temp_scale : float，温度缩放。τ = temp_scale × batch 内平均成对距离（自适应）。
    repel_weight : float，排斥项权重（1.0 = 标准反称场；<1 偏吸引，更保守）。
    pair_boost : float，>1 时给"配对 GT"的吸引 logit 加 ln(pair_boost)
        （配对重建任务里让配对的正样本权重更大；1.0=不加）。

    返回
    ----
    target : (B,1,D,H,W) float32，漂移目标 x̂ + V（调用方用它构造 sg 损失）。
    stats : dict，诊断量：tau、吸引/排斥方向平均幅度（逐体素 RMS）、
        正/负样本数。日志里盯这些量能第一时间发现温度失衡或 bank 空转。
    """
    B = x_gen.shape[0]
    device = x_gen.device

    xg_low = _downsample(x_gen, pool_size)   # (B,1,p,p,p)
    xp_low = _downsample(x_pos, pool_size)

    # ---- 吸引力：正样本 = 全 batch GT ----
    d_pos = _pairwise_dist(xg_low, xp_low)                       # (B,B)
    logits_pos = -d_pos
    if pair_boost != 1.0:
        eye = torch.eye(B, device=device) * torch.log(
            torch.tensor(float(pair_boost), device=device))
        logits_pos = logits_pos + eye                            # 配对 GT logit 加偏置

    # ---- 排斥力：负样本 = batch 内其他生成样本（除自身）+ bank ----
    neg_maps, neg_low = [], []
    if B > 1:
        neg_maps.append(x_gen)
        neg_low.append(xg_low)
    if bank_maps is not None:
        neg_maps.append(bank_maps)
        neg_low.append(bank_feats)
    neg_maps = torch.cat(neg_maps, dim=0)      # (N,1,D,H,W)
    neg_low = torch.cat(neg_low, dim=0)        # (N,1,p,p,p)
    d_neg = _pairwise_dist(xg_low, neg_low)    # (B,N)
    # 自身掩盖：batch 内前 B 个负样本的对角线是 x̂_i 自己（距离 0，方向无意义）
    if B > 1:
        self_mask = torch.zeros(B, neg_maps.shape[0], dtype=torch.bool, device=device)
        self_mask[:, :B].fill_diagonal_(True)
        d_neg = d_neg.masked_fill(self_mask, float("inf"))

    # ---- 自适应温度：τ = temp_scale × 全部有效成对距离的均值 ----
    all_d = torch.cat([d_pos.flatten(), d_neg[torch.isfinite(d_neg)]])
    tau = temp_scale * all_d.mean().clamp(min=1e-12)

    alpha = torch.softmax(logits_pos / tau, dim=1)               # (B,B) 吸引权重
    beta = torch.softmax(-d_neg / tau, dim=1)                    # (B,N) 排斥权重

    # ---- 全分辨率上施加漂移方向（权重来自低维距离）----
    # A = Σ α·y − x̂（Σα=1）；R = Σ β·z − x̂（Σβ=1，掩盖后 softmax 仍归一）
    y_flat = x_pos.flatten(1)                                    # (B,V)
    z_flat = neg_maps.flatten(1)                                 # (N,V)
    x_flat = x_gen.flatten(1)                                    # (B,V)
    attract = (alpha @ y_flat) - x_flat
    has_neg = bool(torch.isfinite(d_neg).any())                  # B=1 且 bank 空时无负样本
    if has_neg:
        repel = (beta @ z_flat) - x_flat
        repel_rms = repel.pow(2).mean().sqrt().item()
    else:
        # 防御路径：无负样本时退化为纯吸引（train_drift 的 warmup 保证正常不走这里）
        repel = torch.zeros_like(attract)
        repel_rms = 0.0
    V = attract - repel_weight * repel
    target = x_gen + V.view_as(x_gen)

    stats = {
        "tau": tau.item(),
        "attract_rms": attract.pow(2).mean().sqrt().item(),
        "repel_rms": repel_rms,
        "drift_rms": V.pow(2).mean().sqrt().item(),
        "n_pos": int(B),
        "n_neg": int(neg_maps.shape[0] - (1 if B <= 1 else 0)) if has_neg else 0,
    }
    return target, stats
