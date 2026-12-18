# 肝脏 QSM 实验归档

[实验目录、算法、冻结评估和权重指纹](https://github.com/ahang13147/liver-QSM/tree/research/archive-20261130/qsm_archive) 汇集从条件流匹配、物理展开到组织和噪声分离的代表性路线。每组目录列出设计、基准模型、源码和已有的汇总结果。分支按归档顺序累积；科学上的父模型与对照以实验登记为准。

| 查找内容 | 入口 |
|---|---|
| 全腹部局部场反演与冻结反演器的有界场修正 | [CondFlow ATLAS700 · C 和 FC18 训练与推理](qsm_archive/condflow-atlas700/) · [模型权重](https://github.com/ahang13147/liver-QSM/releases/tag/condflow-atlas700-v1.0) |
| 原版 CondFlow v4、v2–v5、stride 48 对照 | [CondFlow 家族](https://github.com/ahang13147/liver-QSM/blob/research/condflow/qsm_archive/catalog/condflow.md) |
| 全部早期实验名、同名别名和父模型 | [103 个编号及其定义](https://github.com/ahang13147/liver-QSM/blob/research/archive-20261130/qsm_archive/catalog/historical-ids.json) |
| 冻结测试 v1、v2，含不同算法的分层结果 | [测试集与基线来源](https://github.com/ahang13147/liver-QSM/blob/research/benchmarks/qsm_archive/catalog/benchmarks.md) |
| 物理展开 E1、EC1-N 和双路线里的 N00 | [N00 上游](https://github.com/ahang13147/liver-QSM/blob/research/unrolled-n00/qsm_archive/catalog/unrolled-n00.md) · [N 与 Flow 控制器](https://github.com/ahang13147/liver-QSM/blob/research/dualrl/qsm_archive/catalog/dualrl.md) |
| 组织门控、物理初值、残差监督、随噪声强度调整的零注入约束 | [GAB](https://github.com/ahang13147/liver-QSM/blob/research/gab/qsm_archive/catalog/gab.md) · [PIA](https://github.com/ahang13147/liver-QSM/blob/research/pia/qsm_archive/catalog/pia.md) · [RPS](https://github.com/ahang13147/liver-QSM/blob/research/rps/qsm_archive/catalog/rps.md) · [GON](https://github.com/ahang13147/liver-QSM/blob/research/gon/qsm_archive/catalog/gon.md) |
| 真实形态 phantom 的生成、训练与推理几何修订 | [Phantom 修复分支](https://github.com/ahang13147/liver-QSM/tree/research/phantom-repairs) |
| 肝脏分割、逐回波相位肝内重新拟合、LBV、GAB-ON 与原版 CondFlow 双路反演 | [肝内相位优先工作流](https://github.com/ahang13147/liver-QSM/tree/research/liver-phase-first/qsm_archive/liver-phase-first) |
| 腹部仿真数据、两轮六回波增强与 NIfTI 示例 | [弱方向场与真实复残差增强](qsm_archive/empirical-direction-phantom/) |

临床数据的已知增量可以评估模型保留弱对比的能力；真实人体的绝对磁化率仍缺乏金标准。各模型在仿真真值上的绝对误差、已知增量的恢复程度和零注入换噪声后的假变化分别统计。患者级图像、病例列表及第三方重建软件请使用实验室获授权的数据与软件包。
