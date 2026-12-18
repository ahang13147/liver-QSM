"""
模型配置动态加载器
==================
从 JSON 配置实例化模型，做到"改架构不改代码"：

  config/model_cond.json 示例：
  {
    "model_type": "modules.unet3d.DiffusionModelUNet",   ← 完整类路径
    "params": { "spatial_dims": 3, "in_channels": 2, ... } ← 构造参数
  }

工作流程：
1. 按 "model_type" 的点分路径动态 import 模块并取出类；
2. 用 inspect 读取该类 __init__ 的签名；
3. 配置里有的参数用配置值，没有的用签名里的默认值，必填缺失则报错；
4. 对 MONAI UNet 特有的序列型参数（num_channels 等）自动把 list 转 tuple。

这样新增/替换模型类时只需改 JSON，不需要动任何 Python 代码。
"""
import importlib
import inspect
import json
from typing import Any, Dict, List, Union


def load_model(config_path: str) -> Any:
    """按 JSON 配置实例化模型类并返回模型实例。"""
    with open(config_path, "r") as f:
        config = json.load(f)

    # 动态导入类
    class_path = config["model_type"].split(".")
    module_name = ".".join(class_path[:-1])
    class_name = class_path[-1]
    module = importlib.import_module(module_name)
    model_class = getattr(module, class_name)

    # 获取构造函数签名
    init_params = inspect.signature(model_class.__init__).parameters
    valid_params = {}

    # 自动处理参数
    for param_name, param_spec in init_params.items():
        if param_name == "self":
            continue

        # 从配置中获取参数值（优先使用配置，否则用默认值）
        param_value = config["params"].get(param_name, param_spec.default)

        # 处理默认值缺失的情况
        if param_value is inspect.Parameter.empty:
            raise ValueError(f"Required parameter '{param_name}' missing in config")

        # 自动将列表转换为元组（针对特定参数；JSON 没有 tuple，MONAI 又要求 tuple）
        if param_name in {"num_res_blocks", "num_channels", "attention_levels", "num_head_channels"}:
            if isinstance(param_value, list):
                param_value = tuple(param_value)

        valid_params[param_name] = param_value

    return model_class(**valid_params)
