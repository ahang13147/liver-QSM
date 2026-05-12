# End-to-End QSM Training Pipeline (Scheme C — 3-Channel Input)

从多回波水信号（脂肪抑制 MRI）端到端预测磁化率图 (χ)。

**核心设计（Scheme C）:**
原始多回波复数信号经过最小二乘拟合浓缩为 3 个通道，再送入 U-Net。
无论原始数据有多少个回波，网络输入固定为 3 通道。

---

## 训练流程总览

```
┌────────────────────────────────────────────────────────────────────┐
│ 阶段 1: 合成数据生成 (Julia)                                       │
│                                                                    │
│ 组织模型参数随机化                                                  │
│     ↓                                                              │
│ QSMPhantom 正向仿真 → 多回波含噪复数信号                            │
│     ↓                                                              │
│ ★ LS 拟合 → [φ_fitted, W_fitted, R2*_fitted] (3 ch)               │
│     ↓                                                              │
│ 配对数据: 输入(3ch .nii) + 标签(chi_gt .nii) + aux                 │
├────────────────────────────────────────────────────────────────────┤
│ 阶段 2: 网络训练 (PyTorch, deepMRI)                                │
│                                                                    │
│ [φ_fitted, W_fitted, R2*_fitted] (3 ch)                           │
│     ↓                                                              │
│ 3D U-Net → χ_pred                                                  │
│     ↓                                                              │
│ L = λ₁||χ̂-χ_gt||₁ + λ₂||D*χ̂-φ_local||₂ + λ₃TV(χ̂)                  │
│                                                                    │
│ 可选: 域对抗适应 (Gradient Reversal) 在真实无标签数据上              │
├────────────────────────────────────────────────────────────────────┤
│ 阶段 3: 推理 (任意回波数, 任意体积尺寸)                              │
│                                                                    │
│ 原始多回波 mag+phs .nii                                            │
│     ↓                                                              │
│ signal_fitting.py (与 Julia 相同的 LS 拟合)                        │
│     ↓                                                              │
│ [φ_fitted, W_fitted, R2*_fitted] → 归一化                          │
│     ↓                                                              │
│ 滑动窗口 + 高斯融合 → χ_pred.nii                                   │
└────────────────────────────────────────────────────────────────────┘
```

---

## 为什么用 3 通道输入

旧方案直接把多回波 mag+phase 拼成 Nte×2 通道送入网络，导致:
- 不同回波数的数据无法用同一个模型
- 第一层参数量随回波数线性增长
- 网络需要从零学习相位随 TE 的线性关系（浪费容量）

新方案通过 LS 拟合将"多个回波"浓缩为物理上有意义的 3 个参数:
- **φ_fitted**: 总场图，从相位-TE 线性回归的斜率得到。包含背景场。
- **W_fitted**: TE=0 处的水信号幅度，从 log|S|-TE 回归的截距得到。
- **R2*_fitted**: 横向弛豫率，从 log|S|-TE 回归的斜率得到。

网络不再需要学习"怎么处理多回波"——它直接接受这三个物理参数，只需要学习两件事: 背景场移除 + 偶极子反演。而且拟合用的 LS 和 Julia/Python 两边完全相同，推理时网络看到的输入分布和训练时一致。

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `batch_generate.jl` | Julia 脚本，生成合成配对数据（含 LS 拟合） |
| `signal_fitting.py` | Python 模块，实现与 Julia 相同的 LS 拟合 |
| `train_qsm.py` | PyTorch 训练脚本（3 通道输入） |
| `inference_qsm.py` | PyTorch 推理脚本（任意回波数/体积） |
| `README_TRAINING.md` | 本文档 |

---

## 阶段 1: 生成合成数据集

```bash
julia --project=. -e 'include("batch_generate.jl")'
```

参数在 `batch_generate.jl` 顶部常量区修改:

| 参数 | 默认值 | 说明 |
|------|--------|------|
| N_SAMPLES | 5000 | 生成的配对样本数 |
| CHI_STD_FRAC | 0.30 | χ 值随机扰动幅度 |
| R2S_STD_FRAC | 0.30 | R2* 值随机扰动幅度 |
| RBW_RANGE | (100,600) | 接收带宽范围 (Hz/px) |
| SAVE_RAW_SIGNAL | false | 是否额外保存原始多回波 .nii（调试用，很占空间） |

生成的 `dataset/` 结构:
```
dataset/
├── index.csv          # 样本元数据
├── stats.json         # 归一化统计量（训练时使用）
└── data/
    ├── sample_000001/
    │   ├── phi_fitted.nii    # 输入 ch0: 总场图 (ppm)
    │   ├── mag_fitted.nii    # 输入 ch1: 水信号幅度 (a.u.)
    │   ├── r2s_fitted.nii    # 输入 ch2: R2* (s⁻¹)
    │   ├── chi_gt.nii        # 标签: 局部磁化率 (ppm)
    │   ├── phi_local.nii     # 辅助: 局部场图 (物理 loss)
    │   └── roi_mask.nii      # 辅助: ROI 掩膜
    └── ...
```

重要: 所有的 fittéd 特征都是在**含噪信号**上拟合得到的，不是 phantom 的 ground truth φ/R2*——这样才能保证训练和推理的输入分布一致。

---

## 阶段 2: 训练

```bash
conda activate deepMRI
python train_qsm.py --data_root ./dataset --epochs 200 --batch_size 4
```

关键参数:

| 参数 | 默认值 | 说明 |
|------|--------|------|
| --data_root | ./dataset | 合成数据根目录 |
| --epochs | 200 | 训练轮数 |
| --batch_size | 4 | 批大小 (3D patch 显存友好，12ch→3ch 后显存大幅降低) |
| --lr | 1e-4 | 初始学习率 |
| --lr_min | 1e-6 | 余弦退火最终学习率 |
| --patch_size | 64 64 32 | 3D patch 尺寸 |
| --lambda_l1 | 1.0 | L1 χ loss 权重 |
| --lambda_physics | 0.5 | 物理一致性 loss 权重 |
| --lambda_smooth | 0.02 | TV 平滑 loss 权重 |
| --grad_accum_steps | 1 | 梯度累积（显存不够时设 >1） |
| --use_ema | true | 指数移动平均权重（提升推理质量） |
| --depth | 4 | U-Net 深度 |
| --base_features | 32 | 基础特征图数 |

三部分 Loss:
1. **L1 Loss**: ||χ_pred − χ_gt||₁, 只在 mask 内计算
2. **Physics Consistency**: ||D * χ_pred − φ_local||₂, D 是偶极子核
3. **TV Smoothness**: 各向异性总变分，抑制噪声放大

**可选的域适应:**
```bash
python train_qsm.py --data_root ./dataset \
    --real_data_dir /path/to/real/unlabeled_data \
    --use_domain_adapt --lambda_domain 0.1 --epochs 300
```

真实数据目录格式:
```
real_data/
├── subj01_water_mag.nii  # 多回波幅度 (Nx,Ny,Nz,Nte)
├── subj01_water_phs.nii  # 多回波相位 (Nx,Ny,Nz,Nte)
├── ...
```

---

## 阶段 3: 推理

```bash
conda activate deepMRI
python inference_qsm.py \
    --checkpoint ./checkpoints/qsm_best.pt \
    --input_mag  subj01_water_mag.nii \
    --input_phs  subj01_water_phs.nii \
    --tes "2.3,4.6,6.9,9.2,11.5" \
    --output subj01_chi_pred.nii
```

| 参数 | 说明 |
|------|------|
| --checkpoint | 训练好的模型 .pt 文件 |
| --input_mag | 多回波水信号幅度 .nii |
| --input_phs | 多回波水信号相位 .nii |
| --tes | 逗号分隔的回波时间 (ms)，可任意数量 |
| --output | 输出的 χ 预测图 .nii |
| --overlap | 滑动窗口重叠比 (默认 0.5) |
| --save_fitted | 同时保存拟合后的 3 通道 .nii（便于检查） |

---

## 网络架构

```
Input: (B, 3, H, W, D)  ← [φ_fitted, W_fitted, R2*_fitted]
  │
  ├─ ConvBlock(32) ──────────────────────────────┐
  │   └─ MaxPool2 → ConvBlock(64) ───────────┐   │
  │       └─ MaxPool2 → ConvBlock(128) ───┐   │    │
  │           └─ MaxPool2 → ConvBlock(256)│   │    │
  │               └─ MaxPool2             │   │    │
  │                   │                   │   │    │
  │             Bottleneck(512)           │   │    │
  │                   │                   │   │    │
  │     ConvT ← Concat(skip) ←───────────┘   │    │
  │         ConvT ← Concat(skip) ←───────────┘    │
  │             ConvT ← Concat(skip) ←────────────┘
  │                 ConvT ← Concat(skip) ←────────┘
  │
  └─ Conv(1) → Output: (B, 1, H, W, D)  χ map
```

---

## 自定义训练数据的回波时间

如果你的真实数据回波时间和 phantom 的模拟不同:

1. 修改 `batch_generate.jl` 中的 `random_tes()` 函数，加入你的 TE 配置
2. 推理时通过 `--tes` 参数传入你的真实 TE

---

## 参考

Silva J, Milovic C, Lambert M, et al. Toward a realistic in silico abdominal phantom for QSM. Magn Reson Med. 2023. doi: 10.1002/mrm.29597
