# 训练源码快照

这些文件保留了实验使用的原始采样、损失、优化器、验证与推理实现，便于和实验记录核对。a700_clean.py 对应 C，a700_restore.py 和 a700_joint.py 的 R 分支对应场修正预训练，fixed_data.py、fixed_model.py 与 fixed_train.py 对应 FC18。原工程还依赖实验室专用的索引、挂载目录、显卡锁、其他历史分支和数据校验程序。独立使用请从上一级目录的 train.py、infer.py 启动。快照文件名用于追溯，在本目录直接运行会缺少内部依赖。
