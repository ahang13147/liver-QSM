# 腹部 QSM 仿真数据与六回波干扰增强

这里的真值是按组织磁化率设定生成的 `chi_gt`。13 位受试者提供分割几何，另外 487 个场景共享一份基础数字解剖。回波的场不均、空气源和测量误差均作用于观测过程。四例增强试验比较的是拟合总场与复回波残差，尚未验证其对 QSM 反演网络训练的收益。

## 1　冻结组织真值与观测数据

| 来源 | 数量 | 参数 |
|---|---:|---|
| DICOM 分割几何 | 13 | 每人一份，正常组织参数，480 × 480 × 40。幅度图提供空间几何，分割标签决定组织位置与轮廓。 |
| 原始数字模板 | 487 | 正常 244、轻度 146、中度 73、重度 24。异常包括弥漫变化、斑点和肿块样铁异常。 |
| 原模板组网格与划分 | 487 | 面内间距约 0.729、1.458、2.917 mm，分别有 170、244、73 例。层中心间距 2.5 mm。训练、验证、测试分别为 389、49、49 个场景，共享基础解剖。 |

确定性部分容积平均只处理组织边缘。标签内部的均匀组织保持均匀。原模板的铁异常落在磁化率真值里；空气扰动与测量噪声分别落在场模型和回波里。模型的基础数字解剖和磁化率参数来自 Silva 等人的腹部数字体模。脚本读取其 23 组织标签和磁化率表。模板和权重需按各自发布条款取得。[Silva 等，Magn Reson Med](https://doi.org/10.1002/mrm.29597)

`signal_forward.py` 对组织磁化率做偶极正演，生成局部场 `phi_local`。组织与体表、肺、适用的腔内空气源共同正演，再叠加平滑匀场偏差，得到已知总场 `phi_total`。据此生成含 R2* 衰减、六峰脂谱、接收增益和复数白噪声的多回波。拟合器用一个由回波间隔确定的频率周期、64 点频率网格和 25/90/220 s⁻¹ 三档 R2* 做等权复数变量投影，随后局部插值。频率混叠可保留在 `phi_fitted`。场和磁化率均以 ppm 表示，`fit_residual` 表示拟合误差的复回波 L2 范数除以观测回波的 L2 范数。层中心间距和采集层厚应分别报告。

## 2　同一真值上的两轮四组试验

每轮采用相同的四个目标和基线白噪声种子。新增空气腔内关闭组织信号，所有方法的定量评估用实测有效区、仿真有效区与新增气腔外区域的交集。每个目标的实测六回波也使用仿真同款拟合器。V1 和 V2 都重放原基线并校验同一磁化率文件的 SHA-256。

| 组 | V1 | V2 |
|---|---|---|
| A | 横向、沿原仿真趋势加强 0.50–0.75 ppm | 在患者 RAS 物理坐标中指定左向右、右向左、头向脚或向右前上的斜向场。限制最大梯度为 0.003 ppm/mm。 |
| B | 胃肠分割内植入气腔，在体外放置近水磁化率球体，分别计算增量场 | 原样复用 V1 的 B，固定局部磁场对照。 |
| C | 肝附近的平滑高斯噪声强度包络，沿层向恒定 | 从另一位受试者的六回波学习局部复数拟合失配，再作用到目标的仿真六回波。 |
| D | 叠加同一目标的 A、B、C | 叠加新版 A、原 B、新版 C；C 与 D 共用同一份重组残差。 |

四位供者与四位目标互不重叠。供者→目标配对为 001→004、003→006、008→009、007→013，TE 间隔均为 3 ms。004、006、009、013 实际增加的方向场 P86−P14 依次为 0.220、0.240、0.135、0.247 ppm。这里报告的是仿真加进来的场；组织区域内左右 fitted 场差另行测量。

V2 用同款水脂模型拟合供者的原始复回波，移除拟合模型、场载波和整体相位，按实测信号 RMS 归一化。每位供者抽取至多 180 个可靠组织内的三维残差块。每块有 72 × 72 × 8 个体素，约 52.5 × 52.5 × 20 mm。通过改变空间位置、翻转和共同相位旋转再组合，重叠区域平滑融合并保持局部 RMS。最后按目标生成信号的幅值和相位重新调制，叠加原基线白噪声，重新拟合。供者拟合残差含测量噪声、运动和水脂模型误差等可能贡献。残差形态与目标病人的组织边界不会逐处对应。

## 3　环境与数据接口

建议在 Linux 或 WSL2 的 Python 3.11+ 环境下安装下列依赖。六回波生成、拟合和经验增强使用兼容本机 GPU 的 CUDA 版 PyTorch。模板任务队列使用 Linux 文件锁。单纯查看已发布的 NIfTI 和 PNG 可直接使用 ITK-SNAP 或图像查看器。

```bash
python -m pip install -r requirements.txt
export QSM_DATASET="$PWD/work/frozen"
export QSM_ATLAS_MODELS="$PWD/atlas/src/models"
mkdir -p "$QSM_DATASET"
V1="$PWD/work/pilot_v1"
V2="$PWD/work/pilot_v2"
```

具有兼容影像数据的用户可以从头生成。仓库中的展示示例用于查看结果；重跑经验增强须提供独立的实测六回波。公版脚本只调整了输入路径、可选的历史对照字段及示例接口，试验参数、随机种子和主要计算保留。以下是本地输入布局。

```text
$QSM_ATLAS_MODELS/common/tissue_masks.jld2
$QSM_ATLAS_MODELS/healthy_subject/chi_model.csv
$QSM_DATASET/template_candidates.csv
$QSM_DATASET/sources/<source_key>/
    magnitude.nii.gz
    labels.nii.gz
    liver_mask.nii.gz
    body_mask.nii.gz
    acquisition.json
    signal_support.nii.gz
    measured.npy
    field_init_ready.json
```

- `template_candidates.csv` 含 `source_key,recon_rows` 两列。代码取 13 个 `recon_rows=480` 的唯一个体，按 key 排序分配 001–013。供者和目标须按受试者区分。若复跑历史编号，可用排序后相同的匿名替代键；编号控制种子和配对。
- `labels.nii.gz` 为 TotalSegmentator `total_mr` 的整数标签，`dicom_truth.py` 中有组织代码表。幅度、各掩膜和组织标签必须在相同的原生几何上。临床几何模板按原试验检查 480 × 480 × 40 网格。模板组可复用仓库外自行获得的器官标签。
- `acquisition.json` 需要 `echo_times_ms`、`center_frequency_Hz`、`B0_T`。`field_init_ready.json` 需要 `echo_times_s`、`center_frequency_Hz`。TE 单位不同，两处应给出同一序列。B0 方向使用形如 RAS 的 NIfTI 患者坐标约定，几何模板的计算按图像仿射将患者头脚方向投影至体素轴。
- `measured.npy` 形状为 `(有效体素数, 6)`，每行是六个复数回波。行序严格对应 `np.flatnonzero(signal_support > 0)` 的原生数组 C 顺序。实测复数相位应与采集和拟合的相位符号一致。可选提供 `total_body_ppm.nii.gz`，用于比较历史场图；正式实测对照始终来自六回波统一重拟合。
- 如已有冻结的 `plan.json`、`truth_sources/sample_XXXXXX` 和 `data/sample_XXXXXX`，可从下一节第二段开始。V1/V2 采用四个固定目标；换病例应同步调整 `empirical_noise_bank.py` 的 `PAIRS`、`augment_direction_empirical.py` 的 `DESIGN` 与评价 ID。

## 4　运行顺序

从本方法目录执行。首先生成 500 例计划、清洁组织真值和基础多回波观测。单 GPU 时只启动 0 号 worker 即可，它会处理整份计划。

```bash
python code/plan_build.py
python code/dicom_truth.py
python code/original.py
CUDA_VISIBLE_DEVICES=0 python code/signal_runner.py 0
```

随后运行两个版本。以下串行命令按依赖顺序执行，实际试验在两张 GPU 上按病例拆分。运行测量及绘图时应使用同一套源文件。

```bash
set -e
python code/common_fit_measured.py --dataset "$QSM_DATASET" --out "$V1" --ids 4 6 9 13
for id in 4 6 9 13; do
  python code/paired_interference_augment.py --dataset "$QSM_DATASET" --out "$V1" --id "$id"
done
python code/paired_interference_metrics.py --dataset-root "$QSM_DATASET" --experiment-root "$V1" --ids 4 6 9 13
python code/plot_paired_interference.py "$V1"
python code/source_effect_check.py --dataset "$QSM_DATASET" --out "$V1" --ids 4 6 9 13
python code/source_effect_check.py --plot-only --out "$V1" --ids 4 6 9 13

for pair in "1 4" "3 6" "8 9" "7 13"; do
  read -r donor target <<< "$pair"
  python code/empirical_noise_bank.py --dataset "$QSM_DATASET" --out "$V2" --donor "$donor" --target "$target"
  python code/augment_direction_empirical.py --dataset "$QSM_DATASET" --previous "$V1" --out "$V2" --id "$target"
done
python code/eval_empirical_direction.py --dataset "$QSM_DATASET" --prior "$V1" --out "$V2" --ids 4 6 9 13
python code/audit_texture_transitions.py --dataset "$QSM_DATASET" --prior "$V1" --out "$V2"
python code/plot_empirical_direction.py "$V2"
```

## 5　读图与适用范围

基线目录 `data/sample_XXXXXX/` 中 `chi_gt.nii` 为仿真组织磁化率，`phi_local.nii` 为组织局部场，`phi_total.nii` 为已知总场，`phi_fitted.nii` 为复回波拟合总场。增强输出的 A、B、C、D 子目录分别存放对应的 `phi_total.nii`、`phi_fitted.nii`、`fit_residual.nii`。残差体积保存范数比，作图和表格中可乘 100 表示百分数。

同窗口 fitted 采用 0 ppm 窗位、3 ppm 窗宽，残差固定 0–35%。左右场差在相同解剖位置配对，分组汇总使用四例的中位数；逐例表保留符号。形态指标取中央 20 层，在每层去除约 6 mm 慢变背景，再选正残差最高的 10%。其中连通面积至少 6 mm² 的像素计入连片比例，长短轴比同时至少 3 的计入细条带比例。旧版的宽平滑肝区噪声团只提高局部残差，难以重现这些形态。V2 改善了连片与条带的覆盖，不过长条的连续性、与解剖边界的对应及层向拼接还有差距。四个目标构成小规模方法对照；这里没有患者磁化率金标准，残差和形态不能转写为患者 QSM 误差。
