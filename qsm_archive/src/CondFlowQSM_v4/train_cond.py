"""
Conditional Flow Matching QSM - 条件训练脚本（v4）
====================================================
v4 在 v3 基础上新增 3 个训练侧特性（借鉴 xQSM，全部默认关闭，默认行为与 v2.1.1
逐比特一致）：
1. **逐样本自适应归一化**（--adaptive_norm）：尺度 = phi 在 roi_mask 内的 std，
   chi/phi 同除一个尺度（归一化单位下 phi = D·chi 严格成立，物理/TKD 损失的
   单位换算 scale 自动变为 1）。让 500 个尺度漂移的体模对网络"看起来一样"，
   推理时用同一公式从 phi 现算尺度并乘回，无需先验统计量。
2. **条件通道噪声增广**（--cond_noise_std，建议 0.05，仅训练集）：
   phi patch 加高斯扰动，防止过拟合到无噪声完美仿真场（xQSM 的 noise_std）。
3. **z 边缘损失降权**（--z_margin，40 层薄块建议 4）：主损失按逐 z 层权重
   做加权平均，边缘 N 层线性斜坡降权，抑制薄块截断污染区（xQSM 的 z_margin）。

==================== 以下为 v3 原始说明 ====================
v3 在 v2.1.1 基础上新增 4 个训练侧特性（全部默认关闭，默认行为与 v2.1.1 逐比特一致）：

1. **TKD 物理先验输入通道**（--use_tkd_input，需配合 config/model_cond_v3.json）：
   把偶极子反演的截断伪逆解 χ_tkd = IFFT(FFT(φ_n)·D†)/s 作为第 3 输入通道
   （D† = D/(D²+τ²)，τ=--tkd_thresh）。网络不再需要自己"猜"反演算子，
   只需在物理先验基础上学习残差修正。锥区定量分析（compare_errors/）显示
   v2.1.1 后误差主战场在低频结构而非锥区条纹，TKD 通道正面对攻结构误差。
   文献依据：DeepQSM 偶极子反演输入、双域 QSM 重建、NSIDL 以 Dᵀφ 初始化。
   注意：in_channels 2→3，conv_in 无法从 v2 权重 warm start（其余层可以）。
2. **EMA 权重**（--ema_decay，建议 0.999，0=关闭）：
   维护参数的影子指数滑动平均，验证与 best_model.pt 均用 EMA 权重。
   生成模型标准实践（ADM/EDM/iQL 等），显著平滑验证曲线、提升最终质量。
   显存代价约 +212MB（53M 参数 float32 影子）。
3. **σ 感知附加损失**（--aux_sigma_max，默认 1.0=不过滤，建议 0.5~0.7）：
   edge/cone/physics 三个附加损失都作用在 x0 估计上，而大 σ（高噪声）步的
   x0 估计几乎纯噪声，此时惩罚"结构/物理一致性"是在拟合噪声。
   本开关让附加损失只在 σ_t ≤ 阈值的样本上生效（逐样本掩码，masked mean）。
4. **cosine 学习率**：无需改代码，--lr_scheduler cosine 即可（train.sh 已默认）。

==================== 以下为 v2.1 原始说明 ====================
与 Flow-QSM 原 train.py 的关键区别：
1. **条件输入**：模型输入 = concat(x_t, phi)（in_channels=2），phi_local 作为条件
   全程参与训练 → 模型直接学 p(chi | phi)，不再依赖推理时的后验梯度。
2. **target = noise - chi**（标准 flow matching 速度场；weighting 只乘 loss，不乘 target）。
3. **L1 损失**（默认）：抗均值回归、更锐利；可选 l2 / charbonnier。
4. 保留已修复的工程实践：确定性评估（固定种子）、validation 在 sync_gradients 内、
   milestone + best checkpoint、断点续训、bf16 混合精度、grad clip。

v2（Phase 2，文献驱动）
-----------------------
5. **多尺度输入层**（可选，config 里 use_multiscale_stem=true 开启）：
   1/3/7/15 核并行卷积替换单 3×3×3 conv_in，参考 CFM 低场 MRI（arXiv 2510.12408）。
   大核分支让第一层就获得近似全局的偶极子上下文（偶极子是全局算子）。
6. **Sobel 边缘损失**（可选，--edge_loss_weight 开启，建议 0.1~0.5）：
   对"由速度反解的 x0"与 chi 真值分别求 3D Sobel 梯度幅度，惩罚其 L1 差异。

v2.1（腹部 QSM 定制，原创设计）
-------------------------------
针对腹部 QSM 的特殊物理（肠道气体/膈肌空气-组织界面 → 磁化率跳变大、
偶极子病态加剧、条纹伪影重），新增两个频域损失，均不改模型结构：

7. **锥区条纹抑制损失**（--cone_loss_weight，建议 0.1~0.3）：
   偶极子核 D(k) = 1/3 − (k·B0)²/|k|² 在魔角锥面附近为零，条纹伪影的能量
   就聚集在这个病态锥区。本损失对 (x0_pred − chi) 的 FFT 只在锥区内惩罚，
   显式告诉网络"锥区的频率不许编"，从源头抑制腹部条纹。
8. **偶极子前向一致性损失**（--physics_loss_weight，建议 0.05~0.2）：
   || FFT(x0_pred)·D(k)·(norm_chi/norm_phi) − FFT(phi) ||₁，
   要求生成的 chi 经正向偶极子变换后还原观测局部场。把 Flow-QSM 的物理一致性
   从"推理时易崩的后验梯度"变为"训练时稳定的 FFT 损失"。

默认所有新权重 = 0 → 与 v1 逐比特一致；只改损失不改结构，v1/v2 权重直接可用。

训练数据流（每个 batch）
-----------------------
  chi (B,1,D,H,W)  ── q_sample ──►  x_t = (1-σ)·chi + σ·noise
  phi (B,1,D,H,W)  ──────────────┐
                                  ▼
                    model_input = concat(x_t, phi)  → (B,2,D,H,W)
                                  ▼
                    pred = UNet(model_input, t, pos)  → 预测速度 v̂ (B,1,D,H,W)
                                  ▼
                    x0_pred = x_t − σ·v̂   （v2 起各附加损失都作用在 x0 上）
                                  ▼
                    loss = L1(pred, target) × cosmap(σ)   其中 target = noise − chi
                         + λ_edge    · |Sobel(x0_pred) − Sobel(chi)|          （v2）
                         + λ_cone    · ‖FFT(x0_pred−chi)‖₁（仅偶极子锥区）      （v2.1）
                         + λ_physics · ‖FFT(x0_pred)·D·s − FFT(phi)‖₁          （v2.1）

用法示例（服务器）：
  python train_cond.py \
    --data_root /qsm-workspace/qsm_phantom_linux/xqsm_training/dataset/data \
    --output_dir output/cfm_v2 \
    --model_config config/model_cond_v2.json \
    --mixed_precision bf16 --max_train_steps 30000 \
    --train_batch_size 1 --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 --lr_warmup_steps 500 --loss_type l1 \
    --edge_loss_weight 0.2 --cone_loss_weight 0.2 --physics_loss_weight 0.1
"""
import argparse
import logging
import os
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from transformers import get_scheduler as get_lr_scheduler

from dataset_cond import build_datasets
from modules.config import load_model
from schedulers._utils import load_scheduler
from schedulers.flow_matching_scheduler import extract

logger = get_logger(__name__)


def get_args():
    """解析命令行参数。按"数据 / 模型 / 训练超参 / 评估与保存"四组组织。"""
    p = argparse.ArgumentParser(description="Conditional Flow Matching QSM training (v2.1)")
    # 数据
    p.add_argument("--data_root", type=str, required=True,
                   help="包含 sample_*/chi_gt.nii + phi_local.nii 的数据目录")
    p.add_argument("--patch_size", type=int, nargs=3, default=[64, 64, 64])
    p.add_argument("--norm_chi", type=float, default=2.0, help="chi 归一化除数（推理时乘回来）")
    p.add_argument("--norm_phi", type=float, default=1.0, help="phi 归一化除数")
    p.add_argument("--eval_fraction", type=float, default=0.1)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--blank_threshold", type=float, default=0.05)
    p.add_argument("--dataloader_num_workers", type=int, default=0)
    # 模型 / 调度器
    p.add_argument("--model_config", type=str, default="config/model_cond.json",
                   help="v2 多尺度输入层用 config/model_cond_v2.json")
    p.add_argument("--scheduler_config", type=str, default="config/flow_scheduler.json")
    p.add_argument("--pretrained_checkpoint", type=str, default=None,
                   help="可选：从已有权重 warm start（conv_in 因结构不同会自动跳过并从头学）")
    # 训练超参
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--max_train_steps", type=int, default=30000)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--lr_scheduler", type=str, default="constant")
    p.add_argument("--lr_warmup_steps", type=int, default=500)
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "adam"])
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.95)
    p.add_argument("--adam_weight_decay", type=float, default=1e-4)
    p.add_argument("--adam_epsilon", type=float, default=1e-8)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--loss_type", type=str, default="l1", choices=["l1", "l2", "charbonnier"])
    p.add_argument("--charbonnier_eps", type=float, default=1e-3)
    p.add_argument("--use_weighting", action="store_true", default=True,
                   help="损失乘 cosmap(sigma) 权重（默认开）")
    p.add_argument("--no_weighting", dest="use_weighting", action="store_false")
    # v2 Phase 2：边缘损失
    p.add_argument("--edge_loss_weight", type=float, default=0.0,
                   help="Sobel 边缘损失权重 λ_edge（0=关闭，即 v1 行为；建议 0.1~0.5）")
    # v2.1 腹部 QSM 定制：频域损失
    p.add_argument("--cone_loss_weight", type=float, default=0.0,
                   help="偶极子锥区条纹抑制损失权重（0=关闭；腹部数据建议 0.1~0.3）")
    p.add_argument("--cone_thresh", type=float, default=0.05,
                   help="锥区判定阈值 |D(k)| < thresh（默认 0.05，越大锥区越宽）")
    p.add_argument("--physics_loss_weight", type=float, default=0.0,
                   help="偶极子前向一致性损失权重（0=关闭；建议 0.05~0.2，phi 含噪时取小值）")
    p.add_argument("--b0_dir", type=float, nargs=3, default=[0.0, 0.0, 1.0],
                   help="主磁场方向（默认 z 方向 [0,0,1]）")
    # v3：TKD 物理先验输入通道（需 in_channels=3 的配置，见 config/model_cond_v3.json）
    p.add_argument("--use_tkd_input", action="store_true",
                   help="把 TKD 截断伪逆解拼为第 3 输入通道（需 in_channels=3 的 model_config）")
    p.add_argument("--tkd_thresh", type=float, default=0.1,
                   help="TKD 截断伪逆阈值 τ：D† = D/(D²+τ²)（默认 0.1；越小越接近真逆但锥区噪声越大）")
    # v3：EMA 权重
    p.add_argument("--ema_decay", type=float, default=0.0,
                   help="EMA 衰减率（0=关闭，即 v2.1.1 行为；建议 0.999）")
    # v3：σ 感知附加损失
    p.add_argument("--aux_sigma_max", type=float, default=1.0,
                   help="附加损失（edge/cone/physics）只作用于 σ_t ≤ 该值的样本（1.0=不过滤；建议 0.5~0.7）")
    # v4：xQSM 借鉴三件套
    p.add_argument("--adaptive_norm", action="store_true",
                   help="逐样本自适应归一化：尺度=phi 在 roi_mask 内的 std，chi/phi 同除；"
                        "此时物理/TKD 损失的单位换算 scale 自动变为 1")
    p.add_argument("--cond_noise_std", type=float, default=0.0,
                   help="条件通道噪声增广：训练时 phi patch 加 N(0,std²) 扰动（仅训练集；建议 0.05）")
    p.add_argument("--z_margin", type=int, default=0,
                   help="z 边缘损失降权层数（0=关闭；40 层薄块建议 4，边缘损失权重线性斜坡）")
    # v4-charbonnier：x0 直接 L2 损失（低 σ 样本）
    p.add_argument("--x0_l2_weight", type=float, default=0.0,
                   help="x0 直接 L2 损失权重（0=关闭；建议 0.1~0.2，对齐 RMSE 指标）")
    p.add_argument("--x0_l2_sigma_max", type=float, default=0.3,
                   help="x0 L2 只作用于 σ_t ≤ 该值的样本（默认 0.3；高噪声步的 x0 估计不可靠）")
    # 评估与保存
    p.add_argument("--milestone_steps", type=int, default=2500)
    p.add_argument("--validation_steps", type=int, default=2500)
    p.add_argument("--eval_batches", type=int, default=50)
    p.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume_from_checkpoint", type=str, default=None)
    p.add_argument("--logging_dir", type=str, default="logs")
    return p.parse_args()


def compute_loss(model_pred, target, weighting, loss_type, charbonnier_eps, use_weighting,
                 voxel_w=None):
    """逐元素损失 → 乘 cosmap 权重 → 取均值。

    - l1          : |v̂ − v|，默认。对 QSM 高磁化率尖峰最不"均值回归"，重建更锐利；
    - l2          : (v̂ − v)²，更平滑但容易把尖峰学模糊；
    - charbonnier : sqrt((v̂−v)² + ε²)，可微的平滑 L1。
    注意统一在 float32 下计算（bf16 训练时损失数值更稳）。

    voxel_w（v4，可选）：(B, W) 或 (W,) 的逐 z 层降权向量（最后一维 W=Z），
    给出时做加权平均 Σ(elem·w)/Σ(w)（w 含 cosmap 权重与 voxel_w 的乘积）；
    为 None 时与 v2.1.1 逐比特一致。
    """
    diff = model_pred.float() - target.float()
    if loss_type == "l1":
        elem = diff.abs()
    elif loss_type == "l2":
        elem = diff ** 2
    else:  # charbonnier
        elem = torch.sqrt(diff ** 2 + charbonnier_eps ** 2)
    if voxel_w is None:
        if use_weighting and weighting is not None:
            elem = elem * weighting.float()
        return elem.mean()
    # v4：z 边缘降权 + cosmap 权重的联合加权平均
    zw = voxel_w.float()
    if zw.dim() == 1:
        zw = zw.view(1, -1)
    zw = zw.view(zw.shape[0], 1, 1, 1, zw.shape[1])  # (B,1,1,1,W)
    w = zw
    if use_weighting and weighting is not None:
        w = w * weighting.float()
    return (elem * w).sum() / w.expand_as(elem).sum().clamp(min=1e-12)


# ---------- v2 Phase 2：3D Sobel 边缘损失 ----------
def _sobel_kernels_3d(device):
    """构造 3D Sobel 三个方向的梯度核，返回 (3,1,3,3,3) float32。

    单个方向核 = 沿该方向的 [-1,0,+1] 差分 × 垂直两维的 [1,2,1] 平滑，
    是经典 Sobel 算子的三维推广。核是固定常数，不参与训练。
    """
    smooth = torch.tensor([1.0, 2.0, 1.0])
    diff = torch.tensor([-1.0, 0.0, 1.0])
    # kz[d,h,w]：沿 d 差分，h/w 平滑
    kz = diff.view(3, 1, 1) * smooth.view(1, 3, 1) * smooth.view(1, 1, 3)
    ky = smooth.view(3, 1, 1) * diff.view(1, 3, 1) * smooth.view(1, 1, 3)
    kx = smooth.view(3, 1, 1) * smooth.view(1, 3, 1) * diff.view(1, 1, 3)
    w = torch.stack([kz, ky, kx], dim=0).unsqueeze(1)  # (3,1,3,3,3)
    return w.to(device)


def edge_loss_3d(x0_pred, x0_target):
    """预测 x0 与真值 x0 的 Sobel 梯度幅度差（L1）。

    为什么作用在 x0 而不是速度 v 上：v = ε − x0 里混着随机噪声 ε，
    对 v 求梯度会被噪声主导；而 x0_pred = x_t − σ·v̂ 是对干净图的估计，
    它的边缘才是真正需要锐化的对象。全部在 float32 下计算。
    """
    w = _sobel_kernels_3d(x0_pred.device)
    grad_pred = F.conv3d(x0_pred.float(), w, padding=1)      # (B,3,D,H,W)
    grad_true = F.conv3d(x0_target.float(), w, padding=1)
    mag_pred = torch.sqrt((grad_pred ** 2).sum(dim=1, keepdim=True) + 1e-12)
    mag_true = torch.sqrt((grad_true ** 2).sum(dim=1, keepdim=True) + 1e-12)
    return (mag_pred - mag_true).abs().mean()


# ---------- v2.1 腹部 QSM 定制：偶极子频域工具 ----------
def build_dipole_kernel(shape, device, b0_dir):
    """生成 patch 尺寸的偶极子核 D(k) = 1/3 − (k·B0)²/|k|²。

    使用 torch.fft.fftfreq 网格（与 fftn 的输出排列一致，无需 shift）。
    k=0 处奇异，置 0（等价于去除体数据均值，QSM 的标准约定）。
    返回 (1,1,D,H,W) float32，训练全程只算一次，两个频域损失共用。

    轴向约定：b0_dir 按**张量轴序 (D,H,W)** 给出，与 _utils.calc_d2_matrix1
    完全一致——数据由 nibabel 按 (X,Y,Z) 载入后直接作为 (D,H,W)，
    因此 b0_dir=[0,0,1] 表示 B0 沿 Z（最后一轴 W），即轴位采集的常规方向。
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
    k2_safe[k2_safe == 0] = 1.0  # 防除零，k=0 的值稍后单独置 0
    # 注意：b0[i] 对应第 i 个张量轴（KZ↔轴0/D/X，KY↔轴1/H/Y，KX↔轴2/W/Z）
    kb = b0[0] * KZ + b0[1] * KY + b0[2] * KX
    d = 1.0 / 3.0 - kb ** 2 / k2_safe
    d[0, 0, 0] = 0.0  # 零频置 0（QSM 均值不可恢复的标准约定）
    return d.view(1, 1, D, H, W)


def cone_streak_loss(x0_pred, x0_target, dipole_d, cone_thresh):
    """锥区条纹抑制损失（v2.1 原创）：只在偶极子病态锥区惩罚频域误差。

    原理：D(k) ≈ 0 的魔角锥区是 QSM 逆问题的病态区，条纹伪影的能量聚集于此；
    腹部气体-组织界面的大磁化率跳变会把更多误差"挤"进锥区。
    图像域损失（L1/Sobel）对所有频率一视同仁，而本损失专盯锥区：
        loss = mean_{k∈锥区} |FFT(x0_pred − chi)(k)|
    按锥区体素数归一化，损失量级不随 cone_thresh 变化，便于调权重。
    """
    err = torch.fft.fftn((x0_pred - x0_target).float(), dim=(-3, -2, -1), norm="ortho")
    cone = (dipole_d.abs() < cone_thresh).float()  # 锥区掩膜（常数，可随核一起缓存）
    return (err.abs() * cone).sum() / cone.sum().clamp(min=1.0)


def dipole_forward_loss(x0_pred, phi_n, dipole_d, scale):
    """偶极子前向一致性损失（v2.1 原创）：生成的 chi 必须能"卷"回观测的 phi。

    物理方程：phi = D * chi（* 为卷积，频域即逐点相乘）。
    归一化单位下的关系：FFT(phi_n) = FFT(chi_n)·D·(norm_chi/norm_phi)，
    其中 scale = norm_chi / norm_phi 由调用方传入。
    本损失让训练自带物理一致性 —— 推理时不再需要任何后验梯度步。
    phi 含噪时权重宜小（它是弱约束，不是硬投影）。

    两个频域损失统一用 norm="ortho"（Parseval 归一）：
    未归一化 FFT 的幅值带 ~sqrt(N) 尺度，会让频域项的数值与梯度
    比图像域主损失大约 2 个数量级，权重再小也会淹没主损失。
    """
    pred_field = torch.fft.fftn(x0_pred.float() * scale, dim=(-3, -2, -1), norm="ortho") * dipole_d
    true_field = torch.fft.fftn(phi_n.float(), dim=(-3, -2, -1), norm="ortho")
    return (pred_field - true_field).abs().mean()


# ---------- v3：TKD 物理先验通道 ----------
def tkd_prior(phi_n, dipole_d, scale, tkd_thresh):
    """由归一化局部场 phi_n 计算 TKD 截断伪逆解，作为第 3 输入通道（v3）。

    物理关系（归一化单位）：FFT(phi_n) = FFT(chi_n)·D·scale，scale = norm_chi/norm_phi。
    直接逆 chi = IFFT(FFT(phi)/D) 在锥区（D≈0）会爆炸，故用截断伪逆：
        D† = D / (D² + τ²)，  chi_tkd = IFFT(FFT(phi_n)·D†) / scale
    τ=0 时 D†=1/D 退化为真逆；τ 越大越保守（锥区信息直接置零）。
    输出与 chi_n 同单位（归一化磁化率），可直接拼进模型输入通道。
    全程 float32 复数运算，最后取实部（虚部理论上 ~0）。
    """
    d_inv = dipole_d / (dipole_d ** 2 + tkd_thresh ** 2)
    chi_tkd = torch.fft.ifftn(
        torch.fft.fftn(phi_n.float(), dim=(-3, -2, -1), norm="ortho") * d_inv,
        dim=(-3, -2, -1), norm="ortho").real
    return chi_tkd / scale


def add_v2_losses(loss, pred, x_t, chi, phi, t, scheduler, dipole_d, args):
    """把 v2/v2.1 的附加损失按权重加进主损失。全部权重 = 0 时原样返回（v1 行为）。

    所有附加损失都作用在 x0_pred = x_t − σ·v̂ 上（理由见 edge_loss_3d 的注释）。
    返回 (total_loss, parts)：parts 是各附加分项的标量值（未乘权重），
    用于日志——频域项量级一旦失衡（应远小于主损失）可以立刻发现。
    """
    parts = {}
    need_x0 = (args.edge_loss_weight > 0 or args.cone_loss_weight > 0
               or args.physics_loss_weight > 0
               or getattr(args, "x0_l2_weight", 0.0) > 0)
    if not need_x0:
        return loss, parts
    # 由速度反解 x0：x0 = x_t − σ·v̂（v = ε − x0，x_t = x0 + σ·v）
    sigma_t = extract(scheduler.sigmas.to(chi.device), 999 - t, chi.shape).to(chi.dtype)
    x0_pred = x_t - sigma_t * pred

    # v4-charbonnier：x0 直接 L2 损失——σ ≤ x0_l2_sigma_max（默认 0.3）的样本专属，
    # 独立的更严掩码（低噪声步的 x0 估计才有意义，此时直接拉向真值 = 对最终输出
    # RMSE 最直接的杠杆）。
    x0w = getattr(args, "x0_l2_weight", 0.0)
    if x0w > 0:
        smax0 = getattr(args, "x0_l2_sigma_max", 0.3)
        keep0 = (sigma_t.float().flatten() <= smax0).nonzero(as_tuple=True)[0]
        if keep0.numel() > 0:
            d0 = x0_pred[keep0].float() - chi[keep0].float()
            l_x0 = (d0 ** 2).mean()
            loss = loss + x0w * l_x0
            parts["x0_l2"] = l_x0.detach().float().item()

    # v3：σ 感知过滤——只在 σ_t ≤ aux_sigma_max 的样本上算附加损失。
    # aux_sigma_max >= 1 时不过滤（σ ∈ (0,1]，与 v2.1.1 逐比特一致）。
    if getattr(args, "aux_sigma_max", 1.0) < 1.0:
        keep = (sigma_t.float().flatten() <= args.aux_sigma_max).nonzero(as_tuple=True)[0]
        if keep.numel() == 0:
            return loss, parts  # 本 batch 全是高噪声样本：跳过附加损失
        x0_pred, chi, phi = x0_pred[keep], chi[keep], phi[keep]
    if args.edge_loss_weight > 0:
        l_edge = edge_loss_3d(x0_pred, chi)
        loss = loss + args.edge_loss_weight * l_edge
        parts["edge"] = l_edge.detach().float().item()
    if args.cone_loss_weight > 0:
        l_cone = cone_streak_loss(x0_pred, chi, dipole_d, args.cone_thresh)
        loss = loss + args.cone_loss_weight * l_cone
        parts["cone"] = l_cone.detach().float().item()
    if args.physics_loss_weight > 0:
        scale = getattr(args, "phys_scale", args.norm_chi / args.norm_phi)
        l_phy = dipole_forward_loss(x0_pred, phi, dipole_d, scale)
        loss = loss + args.physics_loss_weight * l_phy
        parts["physics"] = l_phy.detach().float().item()
    return loss, parts


# ---------- v3：模型输入构造（训练 / 验证共用，保证一致） ----------
def build_model_input(x_t, phi, args, dipole_d, weight_dtype):
    """拼接模型输入通道。v1/v2：concat(x_t, phi)；v3 可选追加 TKD 先验通道。

    TKD 通道由 phi 现算（核是预计算的，FFT 代价相对一次前向可忽略），
    不需要改数据集。use_tkd_input=False 时与 v2.1.1 逐比特一致。
    """
    if getattr(args, "use_tkd_input", False):
        scale = getattr(args, "phys_scale", args.norm_chi / args.norm_phi)
        tkd = tkd_prior(phi, dipole_d, scale, args.tkd_thresh).to(weight_dtype)
        return torch.cat([x_t, phi, tkd], dim=1)
    return torch.cat([x_t, phi], dim=1)


# ---------- v3：EMA 权重 ----------
class EMA:
    """指数滑动平均影子权重（生成模型标准实践，参考 ADM/EDM）。

    每个 optimizer step 后：shadow ← decay·shadow + (1−decay)·param。
    验证与保存 best_model 时用影子权重（曲线平滑、终点质量更高），
    训练本身始终用在线权重。影子统一存 float32（bf16 训练下精度更稳），
    与模型同设备，53M 参数约占 212MB 显存。

    断点续训：影子随 milestone 一起存为 ema_state.pt，resume 时若存在则加载，
    否则从当前权重重新初始化（前 ~1/(1−decay) 步 EMA 未收敛，验证仅供参考）。
    """

    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            v = v.detach()
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.float(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    @torch.no_grad()
    def copy_to(self, model):
        """把影子权重写入模型（验证/保存前调用），返回原权重备份供 restore。"""
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(backup[k].dtype) for k, v in self.shadow.items()})
        return backup

    @torch.no_grad()
    def restore(self, model, backup):
        model.load_state_dict(backup)

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, sd):
        self.decay = sd["decay"]
        self.shadow = {k: v.float() for k, v in sd["shadow"].items()}


def evaluate(model, dataloader, scheduler, weight_dtype, device, loss_type, charbonnier_eps,
             use_weighting, max_batches, args=None, dipole_d=None):
    """确定性验证：固定生成器种子，采样固定 noise 与 t，让不同 step 的 val loss 可比。

    评估过程完全复刻训练前向（加噪 → 拼条件 → 预测 → 损失），只是不做反向传播。
    返回 eval 集上的平均损失（按样本数加权）。
    """
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(1234)  # 确定性评估
    total, count = 0.0, 0
    comp_totals = {}  # 各损失分项的样本数加权累计（用于日志诊断）
    with torch.no_grad():
        for step, batch in enumerate(dataloader):
            if step >= max_batches:
                break
            chi = batch["chi"].to(device=device, dtype=weight_dtype)
            phi = batch["phi"].to(device=device, dtype=weight_dtype)
            pos = batch["pos"].to(device=device, dtype=weight_dtype)
            zw = None
            if args is not None and getattr(args, "z_margin", 0) > 0:
                zw = batch["zw"].to(device=device).float()
            noise = torch.randn(chi.shape, generator=gen, device=device).to(weight_dtype)
            t = torch.randint(0, 1000, (chi.shape[0],), device=device, generator=gen).long()
            x_t, weighting = scheduler.q_sample(x_start=chi, noise=noise, t=t)
            model_input = build_model_input(x_t, phi, args, dipole_d, weight_dtype)  # v3：可选 TKD 通道
            pred = model(x=model_input, timesteps=t, position_labels=pos)
            target = noise - chi
            main_loss = compute_loss(pred, target, weighting, loss_type, charbonnier_eps, use_weighting,
                                     voxel_w=zw)
            loss = main_loss
            parts = {}
            if args is not None:
                loss, parts = add_v2_losses(main_loss, pred, x_t, chi, phi, t, scheduler, dipole_d, args)
            n = chi.shape[0]
            total += loss.item() * n
            comp_totals["main"] = comp_totals.get("main", 0.0) + main_loss.detach().float().item() * n
            for k, v in parts.items():
                comp_totals[k] = comp_totals.get(k, 0.0) + v * n
            count += n
    model.train()
    avg_parts = {k: v / max(count, 1) for k, v in comp_totals.items()}
    return total / max(count, 1), avg_parts


def main(args):
    # v4：自适应归一化时 chi/phi 同除逐样本尺度，物理/TKD 损失的单位换算 scale 变为 1
    args.phys_scale = 1.0 if getattr(args, "adaptive_norm", False) else args.norm_chi / args.norm_phi
    # ---------- 0. 随机种子与 Accelerate 环境（梯度累积 / bf16 / 分布式） ----------
    set_seed(args.seed)
    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        project_config=ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False)],
    )
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
                        datefmt="%m/%d/%Y %H:%M:%S", level=logging.INFO)
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    # 混合精度权重 dtype：bf16 训练时模型权重用 bf16（A100/4090 上稳定且快）
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # ---------- 1. 模型 + 调度器 ----------
    model = load_model(args.model_config)
    scheduler = load_scheduler(args.scheduler_config)

    if args.pretrained_checkpoint:
        # warm start：非 strict 加载；无条件模型的 conv_in 是 1 通道、
        # 条件模型是 2 通道（v2 多尺度版结构也不同），该层会出现在 missing 里
        # 被自动跳过并从头学习，属预期行为。
        ckpt = torch.load(args.pretrained_checkpoint, map_location="cpu", weights_only=False)
        sd = ckpt["module"] if isinstance(ckpt, dict) and "module" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(sd, strict=False)
        logger.info(f"Pretrained warm start: missing={len(missing)} (应包含 conv_in), unexpected={len(unexpected)}")
        logger.info(f"  missing e.g. {missing[:5]}")

    model.to(accelerator.device, dtype=weight_dtype)

    # ---------- 1b. 预计算偶极子核（v2.1 频域损失 / v3 TKD 通道共用，全程只算一次） ----------
    dipole_d = None
    if args.cone_loss_weight > 0 or args.physics_loss_weight > 0 or args.use_tkd_input:
        dipole_d = build_dipole_kernel(tuple(args.patch_size), accelerator.device, args.b0_dir)
        cone_frac = (dipole_d.abs() < args.cone_thresh).float().mean().item()
        logger.info(f"  dipole kernel built: patch={tuple(args.patch_size)} B0={args.b0_dir} "
                    f"锥区占比={cone_frac:.1%}")

    # ---------- 2. 优化器 ----------
    opt_cls = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = opt_cls(model.parameters(), lr=args.learning_rate,
                        betas=(args.adam_beta1, args.adam_beta2),
                        eps=args.adam_epsilon, weight_decay=args.adam_weight_decay)

    # ---------- 3. 数据集与 DataLoader ----------
    train_set, eval_set, n_pairs = build_datasets(
        data_root=args.data_root, patch_size=tuple(args.patch_size),
        norm_chi=args.norm_chi, norm_phi=args.norm_phi,
        eval_fraction=args.eval_fraction, seed=args.split_seed,
        blank_threshold=args.blank_threshold, mode="random",
        adaptive_norm=args.adaptive_norm, cond_noise_std=args.cond_noise_std,
        z_margin=args.z_margin,
    )
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.train_batch_size, shuffle=True,
        num_workers=args.dataloader_num_workers, pin_memory=True)
    eval_loader = torch.utils.data.DataLoader(
        eval_set, batch_size=args.train_batch_size, shuffle=False,
        num_workers=args.dataloader_num_workers, pin_memory=True)

    # ---------- 4. 学习率调度 + Accelerate 包装 ----------
    lr_scheduler = get_lr_scheduler(
        args.lr_scheduler, optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes)
    model, optimizer, train_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_loader, lr_scheduler)

    # 由步数反推 epoch 数（dataloader 会按需循环多轮）
    num_update_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_per_epoch)

    # ---------- 4b. v3：EMA 影子权重（decay=0 关闭） ----------
    ema = None
    if args.ema_decay > 0:
        ema = EMA(accelerator.unwrap_model(model), args.ema_decay)
        logger.info(f"  EMA enabled: decay={args.ema_decay}（验证与 best_model 用影子权重）")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_in = 3 if args.use_tkd_input else 2
    logger.info("***** Running conditional flow matching training (v4) *****")
    logger.info(f"  data_root = {args.data_root} (共 {n_pairs} 配对)")
    logger.info(f"  train = {len(train_set.pairs)}  eval = {len(eval_set.pairs)}")
    logger.info(f"  Num trainable params = {total_params}")
    logger.info(f"  in_channels = {n_in} (x_t + phi{' + tkd' if args.use_tkd_input else ''})  "
                f"loss = {args.loss_type}  weighting = {args.use_weighting}")
    logger.info(f"  edge={args.edge_loss_weight} cone={args.cone_loss_weight} physics={args.physics_loss_weight} (0=关闭)")
    logger.info(f"  aux_sigma_max={args.aux_sigma_max} ema={args.ema_decay} lr_scheduler={args.lr_scheduler}")
    logger.info(f"  norm_chi = {args.norm_chi}  norm_phi = {args.norm_phi}  "
                f"adaptive_norm={args.adaptive_norm} cond_noise_std={args.cond_noise_std} "
                f"z_margin={args.z_margin} x0_l2={args.x0_l2_weight}@{args.x0_l2_sigma_max}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")

    # ---------- 5. 断点续训 ----------
    global_step = 0
    best_val = float("inf")
    first_epoch = 0
    if args.resume_from_checkpoint:
        path = os.path.basename(args.resume_from_checkpoint.rstrip("/\\"))
        full = os.path.join(args.output_dir, path)
        if os.path.exists(full):
            accelerator.load_state(full)
            global_step = int(path.split("-")[1])
            first_epoch = global_step // num_update_per_epoch
            logger.info(f"Resumed from {full} (global_step={global_step})")
            # v3：EMA 影子随 checkpoint 恢复（不存在则从当前权重重新初始化）
            if ema is not None:
                ema_path = os.path.join(full, "ema_state.pt")
                if os.path.exists(ema_path):
                    ema.load_state_dict(torch.load(ema_path, map_location=accelerator.device))
                    logger.info(f"  EMA state resumed from {ema_path}")

    progress = tqdm(range(global_step, args.max_train_steps), initial=global_step,
                    total=args.max_train_steps, desc="Steps",
                    disable=not accelerator.is_local_main_process)

    # ---------- 6. 训练主循环 ----------
    model.train()
    for epoch in range(first_epoch, args.num_train_epochs):
        for step, batch in enumerate(train_loader):
            with accelerator.accumulate(model):
                # 取配对数据（均已按固定常数归一化）
                chi = batch["chi"].to(dtype=weight_dtype)
                phi = batch["phi"].to(dtype=weight_dtype)
                pos = batch["pos"].to(dtype=weight_dtype)
                # v4：z 边缘降权向量（z_margin=0 时不用，保持 v2.1.1 行为）
                zw = batch["zw"].float() if args.z_margin > 0 else None
                # 流匹配前向：随机采样噪声与时间步，构造 x_t
                noise = torch.randn_like(chi)
                t = torch.randint(0, 1000, (chi.shape[0],), device=chi.device).long()
                x_t, weighting = scheduler.q_sample(x_start=chi, noise=noise, t=t)
                # 条件输入：phi 拼到通道维（v3 可再拼 TKD 先验通道），模型全程看到局部场
                model_input = build_model_input(x_t, phi, args, dipole_d, weight_dtype)
                pred = model(x=model_input, timesteps=t, position_labels=pos)
                # 速度场真值 v = eps − x0
                target = noise - chi
                main_loss = compute_loss(pred, target, weighting, args.loss_type,
                                         args.charbonnier_eps, args.use_weighting,
                                         voxel_w=zw)
                # v2/v2.1：可选边缘损失 + 偶极子频域损失（默认全部关闭）
                loss, parts = add_v2_losses(main_loss, pred, x_t, chi, phi, t, scheduler, dipole_d, args)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                # v3：EMA 在每次真实参数更新后同步影子权重
                if ema is not None and accelerator.sync_gradients:
                    ema.update(accelerator.unwrap_model(model))

            logs = {"loss": round(loss.detach().item(), 4),
                    "main": round(main_loss.detach().float().item(), 4),
                    "lr": lr_scheduler.get_last_lr()[0]}
            # 附加分项（未乘权重）一并显示，量级失衡可立刻发现
            logs.update({k: round(v, 4) for k, v in parts.items()})
            progress.set_postfix(**logs)

            # 只有梯度累积完成、真正更新过参数后才计步 / 存 ckpt / 做验证
            if accelerator.sync_gradients:
                progress.update(1)
                global_step += 1
                if accelerator.is_main_process:
                    save_interval = args.milestone_steps
                    if global_step % save_interval == 0:
                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        # v3：EMA 影子随 milestone 一起保存，供断点续训恢复
                        if ema is not None:
                            torch.save(ema.state_dict(), os.path.join(save_path, "ema_state.pt"))
                        logger.info(f"Saved milestone checkpoint to {save_path}")

                    if global_step % args.validation_steps == 0 and global_step > 0:
                        # v3：验证与 best_model 用 EMA 影子权重（先换入、评完再换回在线权重）
                        ema_backup = None
                        if ema is not None:
                            ema_backup = ema.copy_to(accelerator.unwrap_model(model))
                        val, val_parts = evaluate(model, eval_loader, scheduler, weight_dtype,
                                                  accelerator.device, args.loss_type,
                                                  args.charbonnier_eps, args.use_weighting, args.eval_batches,
                                                  args=args, dipole_d=dipole_d)
                        if val < best_val:
                            best_val = val
                            best_path = os.path.join(args.output_dir, "best_model.pt")
                            torch.save(accelerator.unwrap_model(model).state_dict(), best_path)
                            logger.info(f"  -> New best! saved to {best_path}")
                        if ema is not None:
                            ema.restore(accelerator.unwrap_model(model), ema_backup)
                        parts_str = " | ".join(f"{k}={v:.4f}" for k, v in val_parts.items())
                        logger.info(f"Step {global_step} | Val {args.loss_type}: {val:.6f} | Best: {best_val:.6f}"
                                    + (f" | {parts_str}" if parts_str else ""))
            if global_step >= args.max_train_steps:
                break
        if global_step >= args.max_train_steps:
            break

    # 训练结束：最终也存一份 last_model
    if accelerator.is_main_process:
        torch.save(accelerator.unwrap_model(model).state_dict(),
                   os.path.join(args.output_dir, "last_model.pt"))
        logger.info(f"Training finished. best_val={best_val:.6f}")
    accelerator.end_training()


if __name__ == "__main__":
    main(get_args())
