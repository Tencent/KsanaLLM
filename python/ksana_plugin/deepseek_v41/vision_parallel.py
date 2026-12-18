# Copyright 2026 Tencent Inc. All rights reserved.
"""旧视觉并行导入路径兼容入口。"""
from .vision_backend import shard_vision

__all__ = ["shard_vision"]
