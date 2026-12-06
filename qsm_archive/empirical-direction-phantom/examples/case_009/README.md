# 009 号仿真示例

本例来自四例配对试验的新版 **D_all** 组。生成器使用腹部器官轮廓赋予组织磁化率，沿头到脚方向加入弱单侧场，并模拟胃气腔及体外场源。它从独立供者 008 的六回波拟合残差中采样局部纹理，重排后施加到目标复回波，再拟合得到总场。实际加入的方向增量在有效区沿该方向的第 14 至第 86 百分位之间为 **0.135 ppm**。

| 文件 | 内容 | 用法 |
|---|---|---|
| [phi_fitted.nii](phi_fitted.nii) | 带有场偏差和真实残差纹理的**仿真拟合总场**，ppm | 在 ITK-SNAP 中作为主图打开，显示范围设为 −1.5 到 +1.5 ppm |
| [phi_total.nii.gz](phi_total.nii.gz) | 生成六回波时使用的已知总场，ppm | 作为附加图像加载，查看拟合前后的场差 |
| [chi_gt.nii.gz](chi_gt.nii.gz) | 干净的磁化率真值，ppm | 作为附加图像加载并单独调节灰度范围；这是 QSM 重建的目标 |
| [roi_mask.nii.gz](roi_mask.nii.gz) | 仿真组织有效掩膜，1 为有效，新增气腔内为 0 | 作为分割加载，在共同组织范围比较 `phi_fitted` 和 `phi_total` |

四个体积共用 **480 × 480 × 40** 的原生网格，体素间距约 **0.729 × 0.729 × 2.500 mm**。导出时重建了无扩展的 NIfTI 头，并将四幅图的体积中心统一作为空间坐标原点，保留原来的体素次序、方向和相对配准。逐体素比较和 SHA-256 核对均已通过。原始 MRI、实测场图和患者 DICOM 标识未收入此示例。

[文件大小、数据类型、空间信息与 SHA-256 清单](manifest.json)


## 用示例核对拟合场误差

在本目录执行以下代码，掩膜内的 3,761,398 个体素给出平均绝对场拟合误差 **0.324503 ppm**。这里比较 `phi_fitted` 与生成回波时使用的 `phi_total`，指标描述回波拟合误差。涉及磁化率反演的误差需要另将重建 QSM 与 `chi_gt` 比较。

```python
import nibabel as nib
import numpy as np

fitted = nib.load("phi_fitted.nii").get_fdata(dtype=np.float32)
total = nib.load("phi_total.nii.gz").get_fdata(dtype=np.float32)
mask = np.asarray(nib.load("roi_mask.nii.gz").dataobj) > 0
print(mask.sum(), np.abs(fitted[mask] - total[mask]).mean(dtype=np.float64))
```
