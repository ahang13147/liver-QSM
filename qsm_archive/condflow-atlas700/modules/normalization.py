"""
归一化层
========
- AdaGroupNorm：自适应 GroupNorm。把"时间步 + 位置"的联合 embedding 经线性层
  映射出逐通道的 (gamma, beta)，调制 GroupNorm 的输出：
      out = GroupNorm(x) * (1 + gamma(emb)) + beta(emb)
  这是扩散/流匹配模型把标量时间条件注入每个 ResBlock 的标准做法
  （FiLM-style conditioning）。本项目中 emb = time_embed(t) + pos_proj(pos)。
- SpatialNorm：空间条件归一化（arXiv 2209.09002，VAE 解码器常用）。
  本项目 UNet 未使用，保留以备后续扩展（如 VAE latent 版本）。
"""
import torch
import torch.nn.functional as F
from torch import nn
from typing import Optional


class AdaGroupNorm(nn.Module):
    """
    An adaptive group normalization module.

    Args:
        num_groups: GroupNorm 的分组数。
        embedding_dim: 条件 embedding（时间+位置）的维度。
        out_dim: 被归一化特征的通道数（gamma/beta 各出这么多维）。
        eps: GroupNorm 的数值稳定项。
        act_fn: embedding 进线性层前的激活（None 或 ReLU）。
    """

    def __init__(
        self,
        num_groups: int,
        embedding_dim: int,
        out_dim: int,
        eps: float = 1e-6,
        act_fn: Optional[str] = None,
    ):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps
        if act_fn is None:
            self.act = None
        else:
            self.act = nn.ReLU()
        # 一次线性同时产出 gamma 和 beta（维度 ×2），比两个独立线性略省
        self.linear = nn.Linear(embedding_dim, out_dim * 2)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if self.act:
            emb = self.act(emb)
        emb = self.linear(emb)
        gamma, beta = emb.chunk(2, dim=1)
        # 把 (B, C) 扩展成 (B, C, 1, 1, 1) 以广播到 3D 特征图
        gamma = gamma.view(*gamma.shape, 1, 1, 1)
        beta = beta.view(*beta.shape, 1, 1, 1)
        x = F.group_norm(x, self.num_groups, eps=self.eps)
        # 1 + gamma 的残差形式：emb=0 时退化为普通 GroupNorm，训练初期更稳
        x = x * (1 + gamma) + beta
        return x


class SpatialNorm(nn.Module):
    """
    Spatially conditioned normalization as defined in https://arxiv.org/abs/2209.09002.

    Args:
        f_channels (`int`):
            The number of channels for input to group normalization layer, and output of the spatial norm layer.
        zq_channels (`int`):
            The number of channels for the quantized vector as described in the paper.
    """

    def __init__(
        self,
        f_channels: int,
        zq_channels: int,
    ):
        super().__init__()
        self.norm_layer = nn.GroupNorm(
            num_channels=f_channels, num_groups=32, eps=1e-6, affine=True
        )
        self.conv_y = nn.Conv2d(
            zq_channels, f_channels, kernel_size=1, stride=1, padding=0
        )
        self.conv_b = nn.Conv2d(
            zq_channels, f_channels, kernel_size=1, stride=1, padding=0
        )

    def forward(self, f: torch.Tensor, zq: torch.Tensor) -> torch.Tensor:
        f_size = f.shape[-2:]
        zq = F.interpolate(zq, size=f_size, mode="nearest")
        norm_f = self.norm_layer(f)
        new_f = norm_f * self.conv_y(zq) + self.conv_b(zq)
        return new_f
