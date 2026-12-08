# CondFlow-QSM LP03 v1.0

本版本对应第一组干净局部场实验。沿用原版 CondFlow-QSM v4 的网络结构，以旧 500 例和新 700 例仿真数据从零训练。模型从干净局部场重建磁化率，物理一致性损失比较预测 QSM 经偶极前向计算所得的场与干净局部场。版本名中的 L 表示 local field，P03 表示物理一致性损失权重为 0.3。

## 权重

| 检查点 | 训练步数 | 保存方式 | 用途 |
| --- | ---: | --- | --- |
| [最佳验证权重](https://github.com/ahang13147/liver-QSM/releases/download/condflow-qsm-lp03-v1.0/CondFlow-QSM-LP03-v1.0-best-ema-step27500.pt) | 27,500 | 参数指数移动平均（EMA） | 复现按验证损失选出的模型 |
| [最终权重](https://github.com/ahang13147/liver-QSM/releases/download/condflow-qsm-lp03-v1.0/CondFlow-QSM-LP03-v1.0-final-online-step50000.pt) | 50,000 | 最后一次更新后的在线模型参数 | 复现训练终点并与最佳验证权重对照 |

两个文件均为 PyTorch 模型参数字典，每个 106,335,647 字节。可使用 `torch.load(path, map_location="cpu", weights_only=True)` 读取。[SHA-256 校验文件](https://github.com/ahang13147/liver-QSM/releases/download/condflow-qsm-lp03-v1.0/SHA256SUMS.txt)

## 训练设置

- 数据划分为 1,049 例训练、99 例验证、52 例冻结测试。验证每 2,500 步进行一次。
- 使用干净局部场和由其计算的 TKD 条件，训练块为 64 × 64 × 64。模型配置沿用 v4 代码包中的 [model_cond_v3.json](https://github.com/ahang13147/liver-QSM/blob/bcadb27337e76bf7671bc07964bfaa863936f966/qsm_archive/src/CondFlowQSM_v4/config/model_cond_v3.json)。
- 主损失使用加权 L1。物理一致性、边缘和锥区损失权重分别为 0.3、0.2 和 0.2。
- AdamW，学习率 1 × 10⁻⁴，预热 500 步后按余弦计划衰减。每批 2 个样本，梯度累积 4 次。使用 BF16，EMA 衰减系数为 0.999，随机种子为 42。
