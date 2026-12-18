# CondFlow-QSM · ATLAS700 · C 与 FC18

两条流程都从同一个三维局部场和有效掩膜出发，输出原生网格的磁化率图。C 直接反演，FC18 先修正局部场，再交给完全相同的 C。实验记录中偶见的 C18 指这里的 FC18。版本 `condflow-atlas700-v1.0`。

| 流程 | 使用的权重 | 训练方式 |
|---|---|---|
| C | [C_18k.pt](https://github.com/ahang13147/liver-QSM/releases/download/condflow-atlas700-v1.0/C_18k.pt) | 原版 CondFlow v4 初始化，在干净局部场上微调，采用第 18,000 步 EMA |
| FC18 | C_18k.pt 和 [FC18_front_1k.pt](https://github.com/ahang13147/liver-QSM/releases/download/condflow-atlas700-v1.0/FC18_front_1k.pt) | 冻结 C，训练有界场修正前端 12,000 步，验证集选定第 1,000 步 EMA |

## 下载与检查

从本目录运行。使用支持 BF16 的 NVIDIA GPU，推荐 Python 3.11。先安装适合机器驱动的 CUDA 版 PyTorch，再安装其余依赖。也可从 [Release](https://github.com/ahang13147/liver-QSM/releases/tag/condflow-atlas700-v1.0) 下载两份权重和 SHA256SUMS.txt，放入 `weights/`。

```bash
python -m pip install -r requirements.txt
gh release download condflow-atlas700-v1.0 --repo ahang13147/liver-QSM --dir weights
python smoke_test.py
python smoke_test.py --weights weights
```

第一项测试覆盖 40、45、60、64、85、120 层的拼接和三组训练数据读取。第二项还加载两份发布权重，在小型合成体积上运行 C、FC18 并检查修正前端的反向传播。默认推理核对下列 SHA-256，并严格加载参数。两个文件只含模型状态字典。

```text
d4e9dc37276e10c05dffe79040359855cb89bd2f69c0d68f016730b48579b529  C_18k.pt
d793731c9fca421ae82ad94ae63a9285ee7e9b8825ecf0e336d70ba6395e3504  FC18_front_1k.pt
```

## 从局部场推理

输入为同一网格的三维轴位 NIfTI。提供已去背景的局部场，单位 ppm，以及场图实际有效的二值掩膜。请勿把相位、Hz、未经去背景的总场或用显示窗截断的图像作为局部场。无需预先标准化，也无需输入幅度图或真值。

```bash
python infer.py --field fields/field.nii --mask fields/valid.nii --c weights/C_18k.pt --front weights/FC18_front_1k.pt --out outputs
```

- 同时输出 `outputs/C.nii` 和 `outputs/FC18.nii`。只运行 C 时省略 `--front`。只运行 FC18 时保留两个权重，加 `--only-front-pipeline`。输出目录中已有同名文件时会停止。
- 默认由 NIfTI 方向矩阵推导 B0，并在重排到 LAS 时同步变换向量。如缺少方向码，必须根据采集记录提供原数组坐标系中的方向，例如轴向采集且第三维与主磁场平行时用 `--b0 0 0 1`。
- 输出是有正负号的 float32 ppm。掩膜外为 0。头内的 ±0.30 ppm 仅供显示，文件未截幅。保留输入尺寸和几何。只在推理过程中重排轴，不对回波进行空间插值。
- 全体积先计算使用物理体素间距与 B0 的 TKD 先验。FC18 在此之前对整幅场做修正。流反演用 64 × 64 面内块、步长 48、四次错位采样与中心加权，采用 10 步积分，中途回退再走 2 步。层数不足 64 且非 8 的倍数时补齐后裁回，超过 64 层时分段重叠融合。训练切片深度为 40，其他深度的支持属于推理扩展。

## 可选的回波拟合和背景场去除

[echo_field.py](echo_field.py) 从已转换、同网格的多回波 NIfTI 开始。输入四维幅度和**弧度**相位，回波在最后一维。需要有效信号区掩膜，至少四个递增 TE，单位 ms，以及以 Hz 表示的中心频率。下面的 TE 和频率只是命令示例，使用时要换成实际采集值。

```bash
python echo_field.py --mag mag.nii --phase phase_rad.nii --mask signal.nii --te-ms 1.2 3.0 4.8 6.6 8.4 10.2 --frequency-hz 127740000 --initial-hz initial.nii --out fields
```

六峰脂肪谱拟合结合空间周期选择与低置信度体素的局部约束。可选的 `--initial-hz` 为同网格初始频率图。省略此项会改变周期选择的依据。只在确认转换产生相位底端聚集时用 `--flag-floor`。先核对相位符号、相位缩放和回波顺序。脂肪抑制采集可传入独立验证的单水模型总场。

```bash
python echo_field.py --mask signal.nii --total-ppm verified_total.nii --out fields
```

输出 `total.nii`、4 mm RESHARP 后的 `field.nii` 和 `valid.nii`。反演用后两者。边界会因球核有效域与掩膜收缩而减少。仓库不含 DICOM 转换、分割服务、第三方 V-SHARP 包或实验室数据。

## 训练和复核

[train.py](train.py) 是整理后的独立入口。[experiment_source](experiment_source/) 保存实验原始代码快照和校验值，方便核对运行参数。独立入口用明确的 NIfTI 清单替代实验室的数据索引、挂载目录和排队系统。原始训练数据和初始化用的 v4 权重需自行准备，推理只需 Release 内的文件。

1. C 使用原有 450 例加 ATLAS700 训练划分 560 例，验证 50 加 70 例。修复 v4 末级解码器的高分辨率门控。速度项加上 QSM、梯度、边缘、正向场和锥区约束。AdamW 峰值学习率 2e-5，微批量 2，梯度累积 4 次。
2. R 在 ATLAS700 训练和验证划分上学习由受扰局部场恢复干净局部场。峰值学习率 1e-4，训练 30,000 步。此步骤用于初始化 FC18 前端。
3. FC18 固定 C，仅优化场修正前端，峰值学习率 1e-5。低频和高频修正上限分别为 0.085 与 0.006 ppm。健康与异常样本平衡抽取。训练时保留通过冻结反演器回传到前端的梯度。验证选择分数由 50% 局部对比误差、20% 边缘误差、15% QSM MAE、15% 场 MAE 组成。

```bash
python train.py C --manifest data.json --v4 /path/to/best_model_30k.pt --out runs/C
python train.py R --manifest data.json --out runs/R
python train.py FC18 --manifest data.json --c runs/C/best_ema.pt --r runs/R/best_ema.pt --out runs/FC18
```

每个阶段写入 `best_ema.pt`、`final_ema.pt`、`restart.pt` 和 `valid.jsonl`。原命令追加 `--resume` 可续跑。使用自己训练的权重推理需显式加 `--custom-weights`。可用 `--steps 1 --workers 0 --skip-initial-val` 检查数据和优化器。原版 v4 父权重 SHA-256 为 `5250adf1c77af7877dd38022c9d2ec259fc212351e09fa7c29f6d5d5b4af3f49`。

### 数据清单

`data.json` 是数组。每一项描述一份体积，路径相对清单。下面是一条异常训练样本的示意记录。

```json
[
  {
    "id": "sim001",
    "source_id": "source001",
    "split": "train",
    "b0": [0, 0, 1],
    "mask": "sim001/effective.nii",
    "chi": "sim001/chi.nii",
    "clean": "sim001/local_clean.nii",
    "observed": "sim001/local_estimated.nii",
    "half": "sim001/local_half.nii",
    "repeated": "sim001/local_repeat.nii",
    "lesion": "sim001/region.nii"
  }
]
```

- 只含 `train`、`validation` 两个划分，同一来源放在同一划分。实际运行须提供训练和验证数据。训练体积为方形面内网格，边长至少 64，轴向 40 层，各图严格同网格。使用组织内逐体积去均值的 χ 与由同一 χ 得到的干净场，单位 ppm。
- C 需要 `mask, chi, clean`。历史样本注明 `"historical": true`，R 和 FC18 会跳过它们。新样本的受扰视图为实测流程去背景后的局部场、半强度和独立重复，R 预训练等概率抽取，FC18 训练按 2∶1∶1 取用，验证只读 observed。有效掩膜需事先求好。
- FC18 在两个划分中均须有健康和异常样本。健康样本省略 lesion，异常样本提供二值区域，独立入口向外扩展 3 个体素迭代步生成对照环。区域标签、干净场和真值只用于相应的训练监督，推理不加载真值。[smoke_test.py](smoke_test.py) 中的 fixture 可生成最小数据示例。

## 评估范围

[ATLAS700 留出 70 例](metrics/atlas70.csv) 和 [冻结测试分组汇总](metrics/frozen62_legacy3.csv) 均为历史实验汇总。下表两组在同一组含干扰、经背景去除得到的局部场上比较。MAE 单位为 ppm，另外两项为无量纲比值，表中是均值 ± 标准差。

| ATLAS700 留出组 | MAE | NRMSE | HFEN |
|---|---:|---:|---:|
| C | 0.0971 ± 0.0137 | 0.5905 ± 0.1663 | 0.5106 ± 0.1633 |
| FC18 | 0.0685 ± 0.0149 | 0.4698 ± 0.2182 | 0.4421 ± 0.1908 |

在独立的冻结自由形状干净场组，C 的 MAE 为 0.0798 ppm，FC18 为 0.0988 ppm。前端的收益依赖输入分布。真实人体和动物数据没有绝对磁化率真值，以上数值只用于仿真评估。代码和权重供研究复核。
