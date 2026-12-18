# Liver QSM Training Pipeline

[CondFlow ATLAS700 · C 和 FC18 训练与推理](qsm_archive/condflow-atlas700/) · [模型权重](https://github.com/ahang13147/liver-QSM/releases/tag/condflow-atlas700-v1.0)

这份文档对应当前 `batch_generate.jl`、`train_qsm_v3.py` 和 `inference_qsm.py` 的训练方案。目标是让 synthetic phantom 更接近你的真实腹部扫描：轴位显示时肝脏在左侧，脾脏在右侧，脊柱在下方，并且训练输入包含真实数据里会出现的 water+fat 信号混合。

## 这次主要修正

之前效果不稳定的核心原因不是网络本身先坏掉，而是训练分布和真实数据不一致：

1. 方向错了：旧版本用过双翻转/旋转类处理，容易把左右和前后弄反。真实数据在当前查看约定下是肝左、脾右、脊柱下；现在统一用 x/y 轴交换来匹配这个显示方向。
2. 场图计算顺序错位：以前更像是在 phantom 原始网格上算完再变换，容易让 `chi`、`phi`、mask 和最终 NIfTI 网格之间不完全一致。现在先做解剖变形、方向校正、重采样到真实网格，再按真实 voxel size 算 dipole field。
3. 训练输入太理想：真实数据仍然会有脂肪，不应该把脂肪抑制当作唯一情况。现在默认大部分样本是 water+fat，少量样本是 fat-suppressed 或 high-fat/low-SNR。
4. mask 和信号空洞混在一起：`chi_mask` 是物理/排除组织用的 mask，不能直接当所有正常样本的信号 ROI。现在分开保存 `body_mask`、`chi_mask` 和 `signal_mask/roi_mask`，正常样本尽量保留完整体部信号，异常高脂/低信噪样本才允许更多空洞。
5. 训练增强太激进：旧训练脚本可能各轴 50% 翻转，这会破坏左右解剖先验。现在不做左右翻转，上下和 z 方向翻转默认各 5%。

## 数据生成原则

运行入口：

```bash
julia --project=. batch_generate.jl
```

默认生成：

| 项目 | 当前策略 |
| --- | --- |
| 样本数 | `N_SAMPLES = 3000` |
| 输出矩阵 | `240 x 240 x 40` |
| voxel size | `1.4583334 x 1.4583334 x 2.5 mm` |
| 正常/异常 | 70% healthy，20% iron overload，10% pathological lobe |
| 信号类型 | 80% water+fat，10% fat-suppressed，10% high-fat/low-SNR |
| TE | 包含真实数据常用的 `5.20, 8.20, 11.20, 14.20 ms`，并混入其他多回波设置 |
| 输出格式 | 每个样本保存 `.nii.gz`，并写入 `index.csv` 与 `stats.json` |

每个样本输出：

```text
dataset/
  index.csv
  stats.json
  data/
    sample_000001/
      phi_fitted.nii.gz
      mag_fitted.nii.gz
      r2s_fitted.nii.gz
      chi_gt.nii.gz
      phi_local.nii.gz
      roi_mask.nii.gz
```

三通道训练输入是从 noisy multi-echo signal 拟合出来的，而不是直接使用干净 phantom 真值：

```text
[phi_fitted, mag_fitted, r2s_fitted] -> chi_gt
```

这样训练和推理看到的是同一种预处理分布。`phi_local.nii.gz` 用于 physics consistency loss，`roi_mask.nii.gz` 用于限制 loss 和统计区域。

## Water+Fat 模拟

`batch_generate.jl` 会加载 phantom 的 water/fat 模板，并按多峰脂肪频谱生成复数多回波信号：

```text
S(TE) = water * exp(-R2* TE) * exp(i phase)
      + fat   * exp(-R2* TE) * sum_k amp_k exp(i (phase + fat_freq_k TE))
      + complex noise
```

当前脂肪比例不是固定值，而是按 acquisition mode 随机：

| mode | 概率 | fat scale | 用途 |
| --- | ---: | ---: | --- |
| `water_fat` | 80% | 0.20 - 0.55 | 主体训练分布，模拟真实未完全抑脂数据 |
| `fat_suppressed` | 10% | 0.00 - 0.08 | 兼容较干净抑脂数据 |
| `high_fat` | 10% | 0.75 - 1.25 | 异常/低信噪/强脂肪边界鲁棒性 |

注意：`mag_fitted` 中出现少量信号洞是合理的，但大面积洞通常说明 mask 或脂肪相消太强。当前版本把正常样本的 ROI 改为 body mask，已经避免把物理排除组织误当作正常信号洞。

## 训练框架

推荐使用 `train_qsm_v3.py`，它比旧的深层 U-Net 更适合保留细小血管和边界：

```bash
conda activate deepMRI
python train_qsm_v3.py ^
  --data_root ./dataset ^
  --epochs 200 ^
  --batch_size 1 ^
  --patch_size 96 96 32 ^
  --patches_per_volume 8 ^
  --base_features 64 ^
  --num_workers 4 ^
  --use_amp ^
  --device cuda
```

如果显存够，可以把 `batch_size` 提到 2 或 4；如果显存不够，优先保留较大的 `patch_size`，降低 `batch_size`。

`train_qsm_v3.py` 的关键设计：

1. ShallowResUNet：只下采样到 1/4 分辨率，减少小血管和边界被 1/16 bottleneck 抹掉的问题。
2. Residual block：改善梯度流动，输出更锐利。
3. Fourier upsampling：减少转置卷积带来的棋盘格伪影。
4. Huber + physics + TV loss：既拟合 `chi_gt`，也约束 `D * chi_pred` 接近 `phi_local`。
5. orientation-safe augmentation：不做左右翻转；上下和 through-plane 翻转默认各 5%。
6. CUDA AMP：默认支持 GPU 混合精度加速。

旧的 `train_qsm.py` 仍保留，用于兼容已有 checkpoint 和 V1/V2 网络，但默认 voxel size 和翻转策略也已经对齐到当前数据。

## 推理改进

推理入口：

```bash
conda activate deepMRI
python inference_qsm.py ^
  --checkpoint ./checkpoints_v3/qsm_best.pt ^
  --input_mag ./mag.nii ^
  --input_phs ./ph.nii ^
  --tes 5.2,8.2,11.2,14.2 ^
  --output ./chi_pred.nii ^
  --save_fitted ^
  --sharpen
```

`inference_qsm.py` 现在会：

1. 对任意 echo 数的真实 mag/ph 数据做同样的 LS fitting，得到三通道输入。
2. 自动识别 V1、V2 或 V3 checkpoint。
3. 对输入做 smooth tanh soft clipping，减少超出训练分布时的硬边界。
4. 支持 full-volume inference，避免 patch 网格边界。
5. 可选 `--sharpen`，用第一回波 magnitude 做 guided filter，增强边缘但尽量保持均匀区数值。
6. `--save_fitted` 会保存 `*_phi_fitted.nii`、`*_mag_fitted.nii`、`*_r2s_fitted.nii`，方便检查真实输入是否和训练分布接近。

## 需要本地保留的大模板文件

`src/models/common/*.jld2` 是 phantom 的基础模板，单个文件几十 MB，不建议直接提交到普通 Git 仓库。本仓库会忽略这些文件。运行生成脚本前，请把原 phantom 项目里的下列文件放到 `src/models/common/`：

```text
fatexp.jld2
fatnorm.jld2
lobe.jld2
phszero.jld2
r2snorm.jld2
r2sreal.jld2
tissue_masks.jld2
wtrexp.jld2
wtrnorm.jld2
```

源码、组织参数 CSV 和训练/推理脚本可以提交；生成出的 `dataset/`、`checkpoints/`、`.nii/.nii.gz` 结果不要提交。

## 建议工作流

1. 清空旧数据集，避免新旧 `index.csv` 和样本格式混用。
2. 重新运行 `julia --project=. batch_generate.jl`。
3. 先抽查 20-50 个 `mag_fitted/phi_fitted/chi_gt/roi_mask`，确认方向和 mask 正常。
4. 用 `train_qsm_v3.py` 训练，观察 validation loss 和几例真实推理输出。
5. 用 `inference_qsm.py --save_fitted` 检查真实 fitting 通道，若真实 `mag_fitted/r2s_fitted` 与合成统计差异很大，再调整 `SIGNAL_MODE_WEIGHTS`、fat scale 或 TE 分布。

## Research archive

[Representative QSM experiments, frozen comparisons and reconstruction methods](RESEARCH.md)

[腹部 QSM 仿真数据增强、两轮对照图与可下载的 NIfTI 示例](qsm_archive/empirical-direction-phantom/)

## CondFlow R1 推理

[原网格重建与可选的真实体素间距偶极核](qsm_archive/condflow-r1/README.md)
