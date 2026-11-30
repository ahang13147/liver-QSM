"""
Conditional Flow Matching QSM - 配对数据集（v4）
================================================
v4 新增（借鉴 xQSM，全部默认关闭、默认行为与 v2.1.1 逐比特一致）：
1. **逐样本自适应归一化**（adaptive_norm=True）：尺度 = phi 在 roi_mask 内的 std，
   chi 与 phi 同除该尺度（保持 phi = D·chi 在归一化单位下成立，物理/TKD 损失
   的 scale 变为 1）。推理时用同一公式现算尺度并乘回，无需任何统计量先验。
2. **条件通道噪声增广**（cond_noise_std>0，仅训练集）：phi patch 加高斯扰动，
   防止过拟合到无噪声完美场。
3. **z 边缘损失降权**（z_margin>0）：返回逐 patch 的 zw 向量（最后一维 W=Z），
   z 边缘 N 层线性斜坡降权，抑制薄块截断污染区的损失贡献。

与 Flow-QSM 原 NiiPatchDataset 的关键区别：
1. **配对读取**：每个样本同时返回 (chi_gt, phi_local)，模型以 phi 为条件。
2. **固定常数归一化**（默认 norm_chi=2.0, norm_phi=1.0），而非逐体素 [-1,1]：
   - 偶极子关系是线性的（phi = D*chi），统一除以常数后线性关系保持，
     chi = chi_n * norm_chi 在推理时可**精确反归一化**，无需知道 chi 的统计量。
   - 逐体素归一化会让推理时无法把 chi_n 映回物理尺度（没有 GT 的 p1/p99）。
3. 支持直接扫描 data_root/sample_* 目录，固定种子 9:1 划分 train/eval，
   无需预生成文件列表（服务器上即插即用）。

每个 sample_* 文件夹需包含：chi_gt.nii 和 phi_local.nii（.nii 或 .nii.gz 均可）。

返回的每个样本
--------------
  {
    "chi"   : (1, D, H, W) float32，归一化后的磁化率 patch（训练目标 x0）
    "phi"   : (1, D, H, W) float32，归一化后的局部场 patch（条件，同位置同尺寸）
    "pos"   : (6,) float32，patch 位置编码（3 相对相位 + 3 绝对坐标）
    "start" : (3,) int64，patch 在体数据中的起点（调试用）
    "zw"    : (W,) float32，z 边缘降权向量（z_margin=0 时全 1）
  }
"""
import os
import json
import glob
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset
from typing import Optional, Tuple


def _find_file(folder: str, stem: str) -> Optional[str]:
    """在 folder 下找 stem.nii 或 stem.nii.gz。"""
    for ext in (".nii", ".nii.gz"):
        p = os.path.join(folder, stem + ext)
        if os.path.exists(p):
            return p
    return None


def _clamp_reflect(idx, n):
    """Reflect idx 到 [0, n-1]（镜像填充，同 np.pad mode='reflect'）。"""
    idx = np.asarray(idx)
    idx = np.where(idx < 0, -idx - 1, idx)
    idx = np.where(idx >= n, 2 * n - 1 - idx, idx)
    return np.clip(idx, 0, n - 1)


# v4 自适应归一化的全局换算比：chi_std/phi_std 在该体模数据集上极稳定
# （450 池上实测 median=3.28，range 3.05~3.44）。尺度取 phi_std×3.28 后：
#   chi_n = chi/scale 的 std ≈ 1.0（±5%），phi_n = phi/scale 的 std ≈ 0.30，
# 既消除逐样本尺度漂移，又把流匹配的信噪比锚定在 std_data≈1 的最佳区间
# （EDM 推荐 0.5~1；若只用 phi_std，x0 std 会漂到 ~3.3，信噪比过高、
# 有效去噪区间被压缩，反而可能伤指标）。
ADAPTIVE_RATIO = 3.28


def scan_samples(data_root: str, chi_name: str = "chi_gt", phi_name: str = "phi_local"):
    """扫描 data_root 下所有 sample_* 文件夹，返回 [(chi_path, phi_path), ...]（按名排序）。"""
    folders = sorted(glob.glob(os.path.join(data_root, "sample_*")))
    pairs = []
    for f in folders:
        chi = _find_file(f, chi_name)
        phi = _find_file(f, phi_name)
        if chi is not None and phi is not None:
            pairs.append((chi, phi))
    return pairs


class NiiPairDataset(Dataset):
    """条件 flow matching 的配对 patch 数据集。

    返回 {"chi": (1,D,H,W), "phi": (1,D,H,W), "pos": (6,)}，
    chi / phi 均已按固定常数归一化（chi/norm_chi, phi/norm_phi），
    patch 尺寸 patch_size，z 不足时 reflect 填充。

    参数
    ----
    pairs : [(chi_path, phi_path), ...]
        scan_samples 的输出。
    patch_size : (int, int, int)
        训练 patch 尺寸，默认 64³。
    norm_chi / norm_phi : float
        固定归一化常数（推理必须保持一致，见模块 docstring）。
    blank_threshold : float
        空白过滤阈值：patch 内非零体素占比低于该值则重采（避免全背景 patch 浪费算力）。
        ≤0 表示不过滤。
    max_attempts : int
        随机采 patch 时最多重试次数。
    mode : str
        "random"：每次随机取 patch（训练默认，等效无限数据增强）；
        "grid" / "random_fixed_count"：预先枚举网格起点（确定性评估用）。
    stride : 可选，grid 模式的窗距，默认等于 patch_size（不重叠）。
    sample_overlap : 位置编码计算用的重叠量，需与原 Flow-QSM 一致。
    """

    def __init__(
        self,
        pairs: list,
        patch_size: Tuple[int, int, int] = (64, 64, 64),
        norm_chi: float = 2.0,
        norm_phi: float = 1.0,
        blank_threshold: float = 0.05,
        max_attempts: int = 100,
        mode: str = "random",
        stride: Optional[Tuple[int, int, int]] = None,
        sample_overlap: int = 0,
        adaptive_norm: bool = False,
        cond_noise_std: float = 0.0,
        z_margin: int = 0,
        mask_name: str = "roi_mask",
    ):
        super().__init__()
        self.pairs = pairs
        self.patch_size = tuple(patch_size)
        self.norm_chi = norm_chi
        self.norm_phi = norm_phi
        self.blank_threshold = blank_threshold
        self.max_attempts = max_attempts
        self.mode = mode
        self.sample_overlap = (sample_overlap,) * 3 if isinstance(sample_overlap, int) else tuple(sample_overlap)
        self._cache = {}  # path -> 原始（未归一化）np.ndarray；nii 只读一次
        self._padmeta = {}  # path -> (原始 shape, pads)，供 z 降权映射全局 z
        self.adaptive_norm = bool(adaptive_norm)
        self.cond_noise_std = float(cond_noise_std)
        self.z_margin = int(z_margin)
        self.mask_name = mask_name

        # v4：逐样本自适应尺度（chi/phi 同除一个尺度，归一化单位下 phi = D*chi
        # 严格成立，即物理/TKD 损失的单位换算 scale 变为 1）
        self.scales = None
        if self.adaptive_norm:
            self.scales = [self._estimate_scale(phi_p) for chi_p, phi_p in pairs]

        if mode in ("grid", "random_fixed_count"):
            # 网格模式：预先枚举所有有效 (样本, 起点) 组合并过滤空白
            self.stride = self._parse_stride(stride) if stride is not None else self.patch_size
            self.patch_meta = []
            for idx, (chi_p, phi_p) in enumerate(pairs):
                vol = self._load(chi_p)
                for start in self._grid_starts(vol.shape):
                    if blank_threshold <= 0 or np.mean(self._crop(vol, start) != 0) >= blank_threshold:
                        self.patch_meta.append((idx, start))
            self.num = len(self.patch_meta)
        else:
            # 随机模式：__len__ = 样本数，patch 位置在 __getitem__ 里现采
            self.num = len(pairs)

    # ---------- 归一化加载 ----------
    def _estimate_scale(self, phi_path: str) -> float:
        """v4 自适应尺度 = phi 在 roi_mask>0.5 内的 std（无/空掩膜退化为全图 std，
        再退化才回 norm_phi）。在原始体数据（未 padding）上估计。"""
        folder = os.path.dirname(phi_path)
        phi = nib.load(phi_path).get_fdata().astype(np.float32)
        mask_p = _find_file(folder, self.mask_name)
        vals = None
        if mask_p is not None:
            m = nib.load(mask_p).get_fdata() > 0.5
            if m.any():
                vals = phi[m]
        if vals is None:
            vals = phi.ravel()
        s = float(np.std(vals))
        if not np.isfinite(s) or s < 1e-6:
            s = self.norm_phi
        return s * ADAPTIVE_RATIO

    def _load(self, path: str) -> np.ndarray:
        """读 nii → 缓存**原始（未归一化）**体数据 → 不足 patch_size 的维度 reflect 补齐。

        v4 起归一化挪到 __getitem__ 裁 patch 时做（支持逐样本自适应尺度）；
        结果缓存到 self._cache，整个训练过程每个体数据只从磁盘读一次。
        """
        if path in self._cache:
            return self._cache[path]
        data = nib.load(path).get_fdata().astype(np.float32)
        orig_shape = data.shape
        # 填充到至少 patch_size（reflect），处理 z=40 < 64
        pads = []
        for i in range(3):
            if data.shape[i] < self.patch_size[i]:
                d = self.patch_size[i] - data.shape[i]
                pads.append((d // 2, d - d // 2))
            else:
                pads.append((0, 0))
        if any(p[0] > 0 or p[1] > 0 for p in pads):
            data = np.pad(data, pads, mode="reflect")
        self._cache[path] = data
        self._padmeta[path] = (orig_shape, pads)
        return data

    def __len__(self):
        return self.num

    def __getitem__(self, idx):
        if self.mode in ("grid", "random_fixed_count"):
            fidx, start = self.patch_meta[idx]
        else:
            # 随机模式：先随机挑一个非空白起点，保证 chi/phi 用同一位置
            fidx = idx
            chi_p, _ = self.pairs[fidx]
            vol = self._load(chi_p)
            start = self._random_valid_start(vol)
        chi_p, phi_p = self.pairs[fidx]
        chi_v = self._load(chi_p)
        phi_v = self._load(phi_p)
        # chi 与 phi 必须裁同一空间位置的 patch —— 这是"条件"成立的前提
        chi_patch = self._crop(chi_v, start)
        phi_patch = self._crop(phi_v, start)
        # 归一化：v4 自适应尺度（chi/phi 同尺度）或固定常数（v2.1.1 行为）
        if self.adaptive_norm:
            s = float(self.scales[fidx])
            chi_patch = chi_patch / s
            phi_patch = phi_patch / s
        else:
            chi_patch = chi_patch / self.norm_chi
            phi_patch = phi_patch / self.norm_phi
        # v4：条件通道噪声增广（xQSM 式；仅随机训练模式，eval 集由 build_datasets 关掉）
        if self.cond_noise_std > 0 and self.mode == "random":
            phi_patch = phi_patch + self.cond_noise_std * np.random.standard_normal(
                phi_patch.shape).astype(np.float32)
        # v4：z 边缘降权向量（沿最后一维 W=Z；patch z 覆盖整个 40 层 slab + reflect 补齐）
        zw = np.ones(self.patch_size[2], dtype=np.float32)
        if self.z_margin > 0:
            orig_shape, pads = self._padmeta[chi_p]
            Nz = orig_shape[2]
            pre = pads[2][0]
            j = _clamp_reflect(start[2] + np.arange(self.patch_size[2]) - pre, Nz)
            m = self.z_margin
            ramp = np.ones(Nz, dtype=np.float32)
            if m > 0:
                for z in range(Nz):
                    if z < m:
                        ramp[z] = z / m
                    elif z >= Nz - m:
                        ramp[z] = (Nz - 1 - z) / m
            zw = ramp[j]
        pos = self._combined_coords(start, chi_v.shape)
        return {
            "chi": torch.from_numpy(chi_patch).float().unsqueeze(0),
            "phi": torch.from_numpy(phi_patch).float().unsqueeze(0),
            "pos": torch.FloatTensor(pos),
            "start": torch.LongTensor(start),
            "zw": torch.from_numpy(zw),
        }

    # ---------- 采样辅助 ----------
    def _crop(self, vol, start):
        """从体数据中裁出 patch_size 大小的块（.copy() 防止后续原地修改污染缓存）。"""
        s = tuple(slice(start[i], start[i] + self.patch_size[i]) for i in range(3))
        return vol[s].copy()

    def _random_valid_start(self, vol):
        """随机采一个非空白 patch 起点，最多重试 max_attempts 次。"""
        for _ in range(self.max_attempts):
            start = tuple(
                np.random.randint(0, max(1, vol.shape[i] - self.patch_size[i])) for i in range(3)
            )
            if self.blank_threshold <= 0 or np.mean(self._crop(vol, start) != 0) >= self.blank_threshold:
                return start
        return start  # 兜底：重试用完就接受最后一个（极端小体数据时防死循环）

    def _grid_starts(self, shape):
        """网格模式：枚举每维 0, stride, 2*stride, ... 的全部起点组合。"""
        from itertools import product
        per = []
        for i in range(3):
            mx = max(0, shape[i] - self.patch_size[i])
            per.append(list(range(0, mx + 1, self.stride[i])) or [0])
        return list(product(*per))

    def _parse_stride(self, s):
        if isinstance(s, int):
            return (s,) * 3
        return tuple(s)

    def _combined_coords(self, start, shape):
        # 与原 Flow-QSM 相同的 6 维位置编码：3 相对 + 3 绝对
        # 相对相位：patch 起点在滑窗周期内的位置 ∈ [0,1)，让模型感知窗间重叠关系
        step = [max(1, self.patch_size[i] - self.sample_overlap[i]) for i in range(3)]
        rel = tuple((start[i] % step[i]) / step[i] for i in range(3))
        # 绝对坐标：patch 起点在整体数据中的归一化位置 ∈ [0,1]，提供全局空间先验
        absp = []
        for i in range(3):
            mp = shape[i] - self.patch_size[i]
            absp.append(start[i] / mp if mp > 0 else 0.0)
        return (*rel, *absp)


def build_datasets(
    data_root: str,
    patch_size=(64, 64, 64),
    norm_chi: float = 2.0,
    norm_phi: float = 1.0,
    eval_fraction: float = 0.1,
    seed: int = 42,
    blank_threshold: float = 0.05,
    mode: str = "random",
    stride=None,
    adaptive_norm: bool = False,
    cond_noise_std: float = 0.0,
    z_margin: int = 0,
    mask_name: str = "roi_mask",
):
    """扫描目录并做固定种子 train/eval 划分，返回 (train_set, eval_set, n_pairs)。

    划分用 np.random.RandomState(seed) 做排列，同一 seed 跨机器/跨次运行结果一致，
    保证 train 与 eval 永不串样、实验可复现。
    v4：cond_noise_std 只作用于训练集，eval 集始终无噪声（确定性验证）。
    """
    pairs = scan_samples(data_root)
    if len(pairs) == 0:
        raise RuntimeError(f"在 {data_root} 下没找到任何包含 chi_gt/phi_local 的 sample_* 文件夹")
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(pairs))
    n_eval = max(1, int(round(len(pairs) * eval_fraction)))
    eval_idx = set(idx[:n_eval].tolist())
    train_pairs = [p for i, p in enumerate(pairs) if i not in eval_idx]
    eval_pairs = [p for i, p in enumerate(pairs) if i in eval_idx]
    common = dict(patch_size=patch_size, norm_chi=norm_chi, norm_phi=norm_phi,
                  blank_threshold=blank_threshold, mode=mode, stride=stride,
                  adaptive_norm=adaptive_norm, z_margin=z_margin, mask_name=mask_name)
    train_set = NiiPairDataset(train_pairs, cond_noise_std=cond_noise_std, **common)
    eval_set = NiiPairDataset(eval_pairs, cond_noise_std=0.0, **common)
    return train_set, eval_set, len(pairs)
