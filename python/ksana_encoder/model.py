# Copyright 2026 Tencent Inc. All rights reserved.
"""视觉模型的小接口、按路径加载和通用图片读取；导入不加载 GPU 依赖。"""
from __future__ import annotations

import base64
import hashlib
import importlib
import importlib.util
import io
import os
import stat
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Protocol
from urllib.request import urlopen

from .status import RET_RUNTIME_FAILED

_STDLIB_URLOPEN = urlopen

try:
    from utilize.logger import get_logger
    logger = get_logger("ksana_encoder")
except ImportError:  # package layout without the top-level `utilize` alias
    import logging
    logger = logging.getLogger("ksana_encoder")


class EncoderError(RuntimeError):
    def __init__(self, message: str, ret_code: int = RET_RUNTIME_FAILED):
        super().__init__(message)
        self.ret_code = ret_code


def processor_digest(raw_config: bytes) -> str:
    """按完整模型配置字节生成会话与缓存使用的 SHA256 身份。"""
    return 'sha256:' + hashlib.sha256(raw_config).hexdigest()


@dataclass(frozen=True)
class ImagePlan:
    """一张图片的不可变计划；wire 是模型私有元数据，不包含请求位置。"""
    tokens: int
    work: int
    content_hash: int
    wire: dict

    def __post_init__(self):
        object.__setattr__(self, 'wire', MappingProxyType(dict(self.wire)))


class VisionAdapter(Protocol):
    """CPU 模型适配契约；构造和规划不得初始化 CUDA。"""
    hidden_size: int
    image_token_id: int

    def plan(self, raw, *, digest=None) -> ImagePlan:
        ...

    def expand(self, tokens, plans, *, prefix_cache=False):
        ...

    def prepare(self, raw, plan, decode):
        ...

    def validate_parallel(self, parallel):
        ...

    def create_backend(self, *, local_rank=0, tensor_size=1, context_size=1):
        ...


class VisionBackend(Protocol):
    """GPU 后端返回逐图最终连续 BF16 span；非 leader 不写输出。"""
    last_timing: dict
    last_events: dict

    def encode(self, inputs, plans):
        ...

    def close(self):
        ...


_LOCK = threading.RLock()


def load_model_module(plugin_dir, name):
    """以目录身份加载模型包，避免 wheel 同名模块及模型间顶层导入冲突。"""
    path = Path(plugin_dir).resolve()
    package_name = '_ksana_encoder_model_' + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    with _LOCK:
        if package_name not in sys.modules:
            initializer = path / '__init__.py'
            spec = (importlib.util.spec_from_file_location(package_name, initializer) if initializer.is_file()
                    else importlib.machinery.ModuleSpec(package_name, loader=None, is_package=True))
            if not initializer.is_file():
                spec.submodule_search_locations = [str(path)]
            module = importlib.util.module_from_spec(spec)
            sys.modules[package_name] = module
            try:
                if spec.loader is not None:
                    spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(package_name, None)
                raise
        return importlib.import_module(package_name + '.' + name)


def load_adapter(model_dir, plugin_name='', plugin_dir=None):
    """按既有插件搜索顺序加载 CPU adapter；显式 Native 不静默回退旧路径。"""
    if plugin_dir is None:
        import json
        config = json.loads((Path(model_dir) / 'config.json').read_bytes())
        name = plugin_name or config.get('model_type', '')
        local = Path(model_dir) / 'ksana_plugin.py'
        plugin_dir = Path(model_dir) if local.is_file() else Path(__file__).resolve().parents[1] / 'ksana_plugin' / name
        if not (plugin_dir / 'ksana_plugin.py').is_file():
            for root in sys.path[1:]:
                if root.endswith('site-packages'):
                    candidate = Path(root) / 'ksana_llm' / 'ksana_plugin' / name
                    if (candidate / 'ksana_plugin.py').is_file():
                        plugin_dir = candidate
                        break
    plugin_dir = Path(plugin_dir)
    if not (plugin_dir / 'encoder_adapter.py').is_file():
        raise ValueError(f'Native Encoder adapter is unavailable: {plugin_dir}')
    return load_model_module(plugin_dir, 'encoder_adapter').EncoderAdapter(model_dir)


def load_image_bytes(record: Dict[str, Any], *, max_bytes=None) -> bytes:
    def checked(data):
        if max_bytes is not None and len(data) > max_bytes:
            raise ValueError('Image content exceeds caller_max_image_bytes')
        return data

    def decoded(data):
        # Reject oversized encoded inputs before allocating their decoded buffer.
        if max_bytes is not None and len(data) > 4 * ((max_bytes + 2) // 3):
            raise ValueError('Image content exceeds caller_max_image_bytes')
        return checked(base64.b64decode(data))

    data = record.get("data")
    if isinstance(data, bytes):
        return checked(data)
    if isinstance(data, str):
        return decoded(data)

    source = record.get("source")
    if isinstance(source, dict):
        if source.get("data") is not None:
            return decoded(source["data"])
        if source.get("url"):
            return load_image_bytes({"url": source["url"]}, max_bytes=max_bytes)

    url = record.get("url")
    if isinstance(url, dict):
        url = url.get("url")
    if isinstance(url, str) and url:
        if url.startswith("data:"):
            header, _, payload = url.partition(",")
            if ";base64" not in header:
                raise ValueError(f"Unsupported data URL encoding: {header}")
            return decoded(payload)
        if url.startswith(("http://", "https://")):
            via_proxy = bool(os.environ.get("KSANA_IMAGE_PROXY", "").strip())
            try:
                if via_proxy:
                    from utilize.image_proxy import image_proxy_urlopen
                    response = image_proxy_urlopen(url, timeout=30)
                elif urlopen is not _STDLIB_URLOPEN:
                    response = urlopen(url, timeout=30)
                else:
                    from utilize.image_proxy import direct_urlopen
                    response = direct_urlopen(url, timeout=30)
                with response:
                    data = response.read() if max_bytes is None else response.read(max_bytes + 1)
            except Exception as exc:
                # Never log the proxy URL itself: KSANA_IMAGE_PROXY may embed
                # credentials. The image URL is user-supplied and safe to log.
                logger.warning(
                    "image download failed (url=%s, via=%s): %s",
                    url, "KSANA_IMAGE_PROXY" if via_proxy else "direct", exc,
                )
                raise
            # Keep checked() outside the try so an oversized image is not logged as a
            # download failure and its ValueError keeps its original type.
            return checked(data)
        if url.startswith("file://"):
            url = url[7:]
        with Path(url).open('rb') as source:
            if max_bytes is None:
                return source.read()
            info = os.fstat(source.fileno())
            if stat.S_ISREG(info.st_mode):
                if info.st_size > max_bytes:
                    raise ValueError('Image content exceeds caller_max_image_bytes')
                data = source.read(info.st_size)
                extra = source.read(1)
                if extra:
                    # Concurrent growth still reads current bytes up to the cap.
                    data += extra + source.read(max_bytes - len(data))
                return checked(data)
            return checked(source.read(max_bytes + 1))

    raise ValueError(f"Cannot load image from record keys: {list(record.keys())}")


class RGBDecoder:
    """Decode compressed images into uint8 RGB using optional OpenCV support.

    返回 Pillow RGB 图像；缩放与归一化由模型负责。快速解码默认关闭。
    """

    def __init__(self, *, fast_decode=False):
        self.opencv = None
        if fast_decode:
            try:
                import cv2

                # Decoding workers are already bounded by the Encoder CPU pool.
                cv2.setNumThreads(1)
                self.opencv = cv2
            except ImportError:
                pass  # The optional dependency must not remove Pillow support.

    def decode(self, raw, metrics=None):
        import numpy as np
        from PIL import Image

        # Header is still parsed by Pillow: preserve format/dimensions, warnings,
        # and reject modes whose conversion differs (CMYK/palette/high bit depth).
        with Image.open(io.BytesIO(raw)) as source:
            if metrics is not None:
                metrics.update(source_format=source.format, source_mode=source.mode,
                               source_size=list(source.size))
            allowed = ((source.format == 'JPEG' and source.mode in ('RGB', 'L')) or
                       (source.format == 'PNG' and source.mode in ('RGB', 'L', 'RGBA')))
            if self.opencv is not None and allowed and not getattr(source, 'is_animated', False):
                try:
                    opencv = self.opencv
                    pixels = opencv.imdecode(np.frombuffer(raw, dtype=np.uint8), opencv.IMREAD_UNCHANGED)
                    if pixels is not None and pixels.dtype == np.uint8:
                        if pixels.ndim == 2:
                            pixels = opencv.cvtColor(pixels, opencv.COLOR_GRAY2RGB)
                        elif pixels.ndim == 3 and pixels.shape[2] in (3, 4):
                            pixels = opencv.cvtColor(pixels, opencv.COLOR_BGR2RGB if pixels.shape[2] == 3
                                                     else opencv.COLOR_BGRA2RGB)
                        if pixels.shape == (source.height, source.width, 3):
                            if metrics is not None:
                                metrics['decode_path'] = 'opencv'
                            return Image.fromarray(pixels)
                except opencv.error:
                    pass
            if metrics is not None:
                metrics['decode_path'] = 'pillow'
            return source.convert('RGB')


def decode_rgb(raw, *, fast=False, metrics=None):
    """解码为 RGB；快速路径失败或格式不支持时使用 Pillow。"""
    return RGBDecoder(fast_decode=fast).decode(raw, metrics)
