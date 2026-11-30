# 肝内相位优先的双模型 QSM 重建

这套流程从多回波 MRI 得到首回波幅度图，在原始采集网格上提取肝脏，先屏蔽肝外的逐回波实测相位和幅度，再估计肝内总场，使用 LBV 去除背景场。同一份局部场分别进入 GAB-ON 和原版 CondFlow v4。该分支发布可复用流程，目前没有病例评分或临床优越性结论。

## 输入及环境

使用 Python 3.11 或更高版本、NumPy、SciPy、NiBabel、scikit-image（支持 `unwrap_phase(..., rng=...)`）和 Matplotlib。分割需要 TotalSegmentator 的 MRI 权重和 GPU，两条反演路线需要 CUDA PyTorch；CondFlow 另需原始 v4 代码包及其相应依赖。可选的 SPURS 分支需要 MATLAB 和已获许可的 MEDI 函数。

每次重建提供匿名的病例代号。以下命令使用 Bash，在本分支的 `qsm_archive/liver-phase-first` 下执行。设置 `NATIVE` 为该病例的多回波输入目录，`STUDY` 为结果根目录，`ALIAS` 为本次运行的本地代号。输入目录中需要以下三项。

| 输入 | 内容 |
|---|---|
| `mag_4d.nii.gz` | 非负幅度，形状为 X × Y × Z × 回波，末轴与 TE 顺序一致。 |
| `phase_rad_4d.nii.gz` | 已转换为弧度的包裹相位，与幅度逐体素、逐回波对应。 |
| `acquisition.json` | 实测 `echo_times_ms`（毫秒数组）、`center_frequency_Hz`（Hz）、`B0_T`（T）、`affine_LPS`（4 × 4）和 `phase_formula`（原始相位转换记录）。 |

相位解缠初始化使用近似等间隔回波，间距容差为 5 微秒。流程通过 NIfTI 仿射与采集 LPS 仿射交叉校验方向，默认 B0 与受检者头脚轴平行。不同体位或相位符号约定应先用采集元数据和已知样品核实。

## 执行

先导出首回波幅度图。该图同时是分割输入和后续网格校验基准。

```bash
CASE="$STUDY/cases/$ALIAS"
mkdir -p "$CASE"
python -c 'import nibabel as n,sys; n.save(n.load(sys.argv[1]).slicer[...,0],sys.argv[2])' "$NATIVE/mag_4d.nii.gz" "$CASE/magnitude.nii.gz"
python segment_liver.py --magnitude "$CASE/magnitude.nii.gz" --out "$CASE/segmentation"
python prepare_fields.py liver-first --native-inputs "$NATIVE" --case-dir "$CASE" --unwrap masked-reliability
```

分割使用全分辨率的 `total_mr` 任务，提取肝脏标签，保存三平面的轮廓图。场拟合在有效肝体素中用复数水、脂振幅和单个 −3.5 ppm 脂峰估计频率，随后将频率折算为 ppm。模型没有拟合 R2*，输出脂肪振幅比例不可用作 PDFF。LBV 在各向异性体素网格上求解七点离散 Poisson 方程，边界侵蚀后的有效域单独保存。肝边缘覆盖率需与肝内残余背景一起评估。

```bash
python reconstruct_liver.py "$STUDY" "$ALIAS" GAB-ON --gate-weights "$GAB_WEIGHTS"
python reconstruct_liver.py "$STUDY" "$ALIAS" CondFlow-v4 --flow-root "$COND_FLOW_V4"
```

`GAB_WEIGHTS` 指向原 GAB-ON 检查点；该分支已经包含对应的门控与 S02 源文件。设置 `COND_FLOW_V4` 为获授权的原始完整 v4 包，其中应有 `config/model_cond_v3.json`、`inference_cond.py` 和 `output/cfm_v4/best_model_30k.pt`。适配器校验原始实现和权重的 SHA-256。两路共享局部场和有效肝 mask。GAB-ON 还使用首回波幅度和原始体素尺寸。CondFlow 沿用原方案的局部场与 TKD 先验、20 步、4 次固定随机种子、64³ 窗口和 stride 48。

## 输出及解释

| 文件 | 含义 |
|---|---|
| `segmentation/liver_mask.nii.gz` 与 `segmentation/liver_overlay.png` | 肝脏解剖范围和人工核对的轮廓图。 |
| `wrapped_phase_liver_rad.nii.gz`、`support_total_liver.nii.gz` | 逐回波肝内实测相位及拟合的有效体素。 |
| `total_field_liver_ppm.nii.gz`、`local_field_liver_only_ppm.nii.gz`、`support_liver_only.nii.gz` | 肝内总场、LBV 后的局部场及对应有效域。 |
| `liver_fit_relative_complex_residual.nii.gz` | 复数水脂拟合相对残差，用于识别模型拟合较差的区域。 |
| `qsm/GAB-ON/qsm_support_ppm.nii.gz`、`qsm/CondFlow-v4/qsm_support_ppm.nii.gz` | 以原始 NIfTI 网格保存的预测磁化率。两路均保留原始 ppm 输出，不逐肝减均值。 |

公开版本用独立生成的六回波复数体模执行了肝内屏蔽、解缠、水脂拟合和 LBV，并校验有效域、有限值与已知总场。该核验针对代码和单位；真实人体的绝对磁化率仍缺乏金标准。由于外部磁化率也会在肝内产生场，肝 mask 本身无法识别每个场源。LBV 的边界条件会影响肝缘；读片时应同时查看有效域和场拟合残差。

实验原件与可移植版本的源码 SHA-256 及入口适配见 [source-provenance.json](source-provenance.json)。
