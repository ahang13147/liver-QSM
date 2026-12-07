# CondFlow R1 原网格偶极核选项

R1 提供两种 TKD 物理初值。默认的 `--kernel unit` 沿用蒸馏时的单位间距核。可选的 `--kernel physical` 从输入 NIfTI 的有效 affine 读取三个体素轴的中心间距，按实际频率坐标计算偶极核。它保留原始图像网格、中心加权拼接、stride 48、学生和一步残差修正。层向使用层中心间距；采集层厚描述另一种物理效应。

## 推理

使用已经配好 CUDA 环境及权重的 `condflow_first_version` 归档。以下命令从本目录运行。把路径换成本机归档和准备好的同空间局部场（ppm）与 mask。

```sh
python reconstruct_r1_kernel.py --bundle /path/to/condflow_first_version --field local_field.nii --mask body_mask.nii --orientation LAS --b0 0 0 1 --kernel physical --output r1_native_physical.nii
```

`--b0` 是原始输入体素轴下的主磁场单位向量，示例中的方向仅适用于相应采集。程序将方向和体素间距一起转换到模型轴序；`LAS` 只重排或翻转数组轴，输出仍沿用输入空间。已处于训练轴序的 phantom 使用 `--orientation native`。复现旧基线时省略 `--kernel` 或传入 `unit`，两次输出使用不同文件名。

## 2026-12-07 冻结权重对照

下表为 R1 最终输出对已知磁化率真值的逐体积均值。MAE 单位为 ppm；NRMSE、HFEN 以小数表示。

| 测试集 | 核 | MAE | NRMSE | HFEN |
|---|---|---:|---:|---:|
| 原始 3 例 | unit | 0.08316 | 0.20626 | 0.19884 |
| 原始 3 例 | physical | 0.09307 | 0.22987 | 0.22594 |
| 冻结 18 个体积 | unit | 0.18519 | 0.90802 | 0.75525 |
| 冻结 18 个体积 | physical | 0.18420 | 0.90180 | 0.74895 |

原网格临床对照中，一例的小亮区对比从 0.1645 升至 0.2035 ppm（D48 参考为 0.1952 ppm）；另一例的固定细边缘增益从 0.994 降至 0.828（D48 为 1）。临床读数反映与教师的一致性。保留真实间距核用于配对比较；原网格单位核继续作为默认。将复数回波面内降采样到训练网格是另一项独立对照，该操作在一例中明显降低了边缘增益。
