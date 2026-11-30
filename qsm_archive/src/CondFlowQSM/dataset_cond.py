"""
Conditional Flow Matching QSM - 配对数据集
================================================
与 Flow-QSM 原 NiiPatchDataset 的关键区别：
1. **配对读取**：每个样本同时返回 (chi_gt, phi_local)，模型以 phi 为条件。
2. **固定常数归一化**（默认 norm_chi=2.0, norm_phi=1.0），而非逐体素 [-1,1]：
   - 偶极子关系是线性的（phi = D*chi），统一除以常数后线性关系保持，
     chi = chi_n * norm_chi 在推理时可**精确反归一化**，无需知道 chi 的统计量。
   - 逐体素归一化会让推理时无法把 chi_n 映回物理尺度（没有 GT 的 p1/p99）。
3. 支持直接扫描 data_root/sample_* 目录，固定种子 9:1 划分 train/eval，
   无需预生成文件列表（服务器上即插即用）。

每个 sample_* 文件夹需包含：chi_gt.nii 和 phi_local.nii（.nii 或 .nii.gz 均可）。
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
        self._cache = {}  # path -> normalized np.ndarray

        if mode in ("grid", "random_fixed_count"):
            self.stride = self._parse_stride(stride) if stride is not None else self.patch_size
            self.patch_meta = []
            for idx, (chi_p, phi_p) in enumerate(pairs):
                vol = self._load(chi_p, self.norm_chi)
                for start in self._grid_starts(vol.shape):
                    if blank_threshold <= 0 or np.mean(self._crop(vol, start) != 0) >= blank_threshold:
                        self.patch_meta.append((idx, start))
            self.num = len(self.patch_meta)
        else:
            self.num = len(pairs)

    # ---------- 归一化加载 ----------
    def _load(self, path: str, norm: float) -> np.ndarray:
        if path in self._cache:
            return self._cache[path]
        data = nib.load(path).get_fdata().astype(np.float32)
        data = data / norm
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
        return data

    def __len__(self):
        return self.num

    def __getitem__(self, idx):
        if self.mode in ("grid", "random_fixed_count"):
            fidx, start = self.patch_meta[idx]
        else:
            fidx = idx
            chi_p, _ = self.pairs[fidx]
            vol = self._load(chi_p, self.norm_chi)
            start = self._random_valid_start(vol)
        chi_p, phi_p = self.pairs[fidx]
        chi_v = self._load(chi_p, self.norm_chi)
        phi_v = self._load(phi_p, self.norm_phi)
        chi_patch = self._crop(chi_v, start)
        phi_patch = self._crop(phi_v, start)
        pos = self._combined_coords(start, chi_v.shape)
        return {
            "chi": torch.from_numpy(chi_patch).float().unsqueeze(0),
            "phi": torch.from_numpy(phi_patch).float().unsqueeze(0),
            "pos": torch.FloatTensor(pos),
            "start": torch.LongTensor(start),
        }

    # ---------- 采样辅助 ----------
    def _crop(self, vol, start):
        s = tuple(slice(start[i], start[i] + self.patch_size[i]) for i in range(3))
        return vol[s].copy()

    def _random_valid_start(self, vol):
        for _ in range(self.max_attempts):
            start = tuple(
                np.random.randint(0, max(1, vol.shape[i] - self.patch_size[i])) for i in range(3)
            )
            if self.blank_threshold <= 0 or np.mean(self._crop(vol, start) != 0) >= self.blank_threshold:
                return start
        return start

    def _grid_starts(self, shape):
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
        step = [max(1, self.patch_size[i] - self.sample_overlap[i]) for i in range(3)]
        rel = tuple((start[i] % step[i]) / step[i] for i in range(3))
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
):
    """扫描目录并做固定种子 train/eval 划分，返回 (train_set, eval_set, n_pairs)。"""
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
                  blank_threshold=blank_threshold, mode=mode, stride=stride)
    train_set = NiiPairDataset(train_pairs, **common)
    eval_set = NiiPairDataset(eval_pairs, **common)
    return train_set, eval_set, len(pairs)
