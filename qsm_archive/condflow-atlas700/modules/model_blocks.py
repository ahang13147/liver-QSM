"""
自定义特征调制模块（挂接在 UNet 解码路径上）
============================================

这两个模块是 Flow-QSM 在 MONAI 标准 UNet 之上加的"物理先验增强"：
- BackboneModulation：空间域门控。按特征均值生成 [0,1] 的空间注意力图，
  调制主干特征的前一半通道（x_t 分支），让网络按空间位置调节"该信多少噪声分支"。
- SpectralModulation：频域门控。学习一个 sigmoid 频谱掩膜乘到 skip connection
  的 FFT 上，可选择性抑制/保留特定频率成分 —— QSM 偶极子核在频域有奇异锥面，
  频域可学习掩膜有助于网络避开病态频率、稳定重建。

在 DiffusionModelUNet.forward 的解码段按通道数（64/128）分别实例化调用；
其他通道数的层级不做调制，直接透传。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft as fft


class BackboneModulation(nn.Module):
    """空间域门控：用通道均值的 3×3×3 卷积 + sigmoid 生成空间注意力 alpha ∈ (0,1)。

    只乘到特征的前 C//2 个通道上（对应拼接输入里的 x_t 分支），
    后一半通道（phi 条件分支）保持不变 —— 条件信息应当无损传递，
    需要"按需取用"的是噪声分支。
    """

    def __init__(self):
        super().__init__()
        self.spatial_conv = nn.Conv3d(1, 1, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_mean = x.mean(dim=1, keepdim=True)          # 通道维求均值 → (B,1,D,H,W) 空间显著性
        alpha = self.sigmoid(self.spatial_conv(x_mean))  # 卷出空间门控并压到 (0,1)
        C = x.shape[1]
        x_mod = x.clone()
        x_mod[:, :C//2] = x[:, :C//2] * alpha          # 仅调制前一半通道
        return x_mod


class SpectralModulation(nn.Module):
    """频域门控：学习一个可插值的频谱掩膜，乘到 skip connection 的 FFT 幅度/相位上。

    base_size 是掩膜参数的空间分辨率（比特征图小，省显存），前向时 trilinear
    插值到特征图实际尺寸。掩膜初值为 0 → sigmoid(0)=0.5，即训练初期等价于
    "全频带半透"，随后由数据驱动学习各频带的取舍。

    注意 FFT 在 float32 下计算（bf16 的 FFT 精度/支持都不好），算完再转回原 dtype。
    """

    def __init__(self, base_size=(32, 32, 32)):
        super().__init__()
        self.mask_param = nn.Parameter(torch.zeros(1, 1, *base_size))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, D, H, W = x.shape
        orig_dtype = x.dtype
        # fftshift：把零频移到中心，掩膜的中心即对应低频（结构）、边缘对应高频（细节）
        x_freq = fft.fftn(x.float(), dim=(-3, -2, -1))
        x_freq = fft.fftshift(x_freq, dim=(-3, -2, -1))
        M_l = F.interpolate(self.mask_param, size=(D, H, W), mode='trilinear', align_corners=False)
        M_l = self.sigmoid(M_l)                       # 掩膜压到 (0,1)
        if orig_dtype != torch.float32:
            M_l = M_l.to(torch.float32)
        x_freq = x_freq * M_l                          # 频域逐点调制
        x_freq = fft.ifftshift(x_freq, dim=(-3, -2, -1))
        x_hat = fft.ifftn(x_freq, dim=(-3, -2, -1)).real
        if orig_dtype != torch.float32:
            x_hat = x_hat.to(orig_dtype)
        return x_hat


class MultiScaleStem(nn.Module):
    """多尺度输入层（Phase 2，arXiv 2510.12408 的输入端设计思想）。

    用 1/3/7/15 四种卷积核并行提取输入特征再融合，替换原来的单个 3×3×3 conv_in：
      - 1³ 分支：逐体素点特征，保留最高频细节；
      - 3³ 分支：局部纹理（与 v1 感受野一致）；
      - 7³ 分支：中等上下文；
      - 15³ 分支：大尺度上下文 —— 对 QSM 尤其重要，因为偶极子卷积是**全局**算子，
        局部场某点的取值理论上受全图磁化率分布影响，大核分支让网络在第一层
        就能看到近似全局的偶极子背景，v1 只能靠深层小感受野逐步传递。

    实现：每个分支输出 out_channels//4 通道，concat 后用 1×1×1 卷积融合到
    out_channels，与 v1 的 conv_in 输出形状完全一致，因此可即插即用。

    初始化说明：fuse 层不做 zero-init —— 输入层是信息入口，零初始化会让
    首个 epoch 完全学不到东西；保持默认初始化即可。
    """

    def __init__(self, spatial_dims: int, in_channels: int, out_channels: int,
                 kernel_sizes=(1, 3, 7, 15)):
        super().__init__()
        branch_ch = max(1, out_channels // len(kernel_sizes))
        self.branches = nn.ModuleList([
            nn.Conv3d(in_channels, branch_ch, kernel_size=k, padding=k // 2)
            for k in kernel_sizes
        ])
        self.fuse = nn.Conv3d(branch_ch * len(kernel_sizes), out_channels, kernel_size=1)

    def forward(self, x):
        feats = torch.cat([b(x) for b in self.branches], dim=1)
        return self.fuse(feats)
