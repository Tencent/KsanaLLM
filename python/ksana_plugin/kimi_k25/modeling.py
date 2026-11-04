# pylint: disable=broad-except
# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Kimi K2.5 (KimiK25) vision tower + projector.

The tower itself is a self-contained port of the checkpoint's reference
implementation and lives in ``moonvit.py`` -- no ``transformers``, no import of
the checkpoint's Python. This module is the Ksana side: it reads the vision
config, loads the ``vision_tower.*`` / ``mm_projector.*`` weights from
safetensors, and wraps the tower in a worker that packs queued media into a
single varlen forward.
"""

import collections
import hashlib
import importlib.util
import json
import os
import sys
import threading
from concurrent.futures import Future

import torch
import torch.nn as nn


def _load_moonvit():
    """Load the sibling ``moonvit.py`` under a private module name.

    This file is itself loaded by ``ksana_plugin.py`` through
    ``spec_from_file_location``, not as part of a package, so a plain
    ``import moonvit`` would need the plugin directory on ``sys.path`` -- and
    that would let a checkpoint or another plugin shadow it.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    name = "_ksana_kimi_k25_moonvit_" + hashlib.sha256(here.encode()).hexdigest()[:12]
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(here, "moonvit.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


_moonvit = _load_moonvit()

# Snapshot of the backend discovery done by ``moonvit``; ``build_vision_model``
# reads these module globals so tests can force a backend without reloading.
_HAS_VIT_FA3 = _moonvit.has_fa3()
_VIT_FA3_PROVIDER = _moonvit.fa3_provider()


def _read_vision_config(model_path: str) -> dict:
    """Return the ``vision_config`` block of the checkpoint's ``config.json``."""
    config_path = os.path.join(model_path, "config.json")
    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    if "vision_config" not in config:
        raise KeyError(f"{config_path!r} has no 'vision_config' entry")
    return config["vision_config"]


def build_vision_model(
    model_path: str,
    precision: torch.dtype = torch.bfloat16,
    attn_implementation: str | None = None,
    require_memory_efficient_attention: bool = True,
):
    """Construct (uninitialized) MoonViT3d + PatchMergerMLP and return a
    :class:`KimiK25VisionModel` wrapper.

    ``None`` selects FA3 when a kernel is available and FA2 otherwise.
    Production initialization rejects the quadratic eager backend by default;
    tests and debugging can explicitly allow it.
    """
    if attn_implementation is None:
        attn_implementation = "flash_attention_3" if _HAS_VIT_FA3 else "flash_attention_2"
    if attn_implementation == "flash_attention_3" and not _HAS_VIT_FA3:
        raise RuntimeError(
            "MoonViT flash_attention_3 requested but no FA3 kernel is available "
            "(install sgl_kernel or flash_attn_3, and unset KLLM_DISABLE_SGL_ATTN)."
        )
    if require_memory_efficient_attention and attn_implementation == "eager":
        raise RuntimeError(
            "MoonViT eager attention is disabled because "
            "require_memory_efficient_attention=True."
        )

    raw_vision_config = _read_vision_config(model_path)
    vision_tower = _moonvit.MoonViT3dModel(
        _moonvit.VisionTowerConfig(raw_vision_config),
        attn_implementation=attn_implementation,
    )
    mm_projector = _moonvit.PatchMergerMLP(_moonvit.ProjectorConfig(raw_vision_config))

    model = KimiK25VisionModel(vision_tower, mm_projector)
    model.text_hidden_size = raw_vision_config["text_hidden_size"]
    if attn_implementation == "flash_attention_3":
        model.attention_backend = f"{attn_implementation} ({_VIT_FA3_PROVIDER})"
    else:
        model.attention_backend = attn_implementation
    print(
        "[I] Vision encoder: model=MoonViT3d, "
        f"runtime_attention={model.attention_backend}"
    )
    return model.to(dtype=precision)


class KimiK25VisionModel(nn.Module):
    """Thin wrapper around the MoonViT3d tower + projector."""

    def __init__(self, vision_tower, mm_projector):
        super().__init__()
        self.vision_tower = vision_tower
        self.mm_projector = mm_projector

    def forward(self, pixel_values: torch.Tensor, grid_thws: torch.Tensor):
        """Run the vision encoder + projector.

        Args:
            pixel_values: (L, C) patches tensor (all media concatenated).
            grid_thws: (N, 3) int tensor of (t, h, w) per media.

        Returns:
            A single (total_tokens, hidden) tensor with all media embeddings
            concatenated in ``grid_thws`` order. The plugin then splits it back
            per media via ``torch.split(embeds, num_tokens_list)``.
        """
        # ``tpool_patch_merger`` (inside the vision tower) returns a *list* of
        # per-media tensors, and ``PatchMergerMLP`` keeps that list. Concatenate
        # into one (total_tokens, hidden) tensor so the caller can ``torch.split``.
        feats = self.vision_tower(pixel_values, grid_thws)
        feats = self.mm_projector(feats)
        if isinstance(feats, (list, tuple)):
            feats = torch.cat([f.reshape(-1, f.shape[-1]) for f in feats], dim=0)
        return feats

    def load_weights(self, model_path: str, precision: torch.dtype = torch.bfloat16):
        """按名称读取视觉权重，转换为 precision，并严格校验模块的参数名及形状。"""
        from safetensors import safe_open
        from plugin_utils import get_weight_map

        prefixes = ("vision_tower.", "mm_projector.")
        shards = {shard for prefix in prefixes for shard in get_weight_map(model_path, prefix)}
        tensors = {}
        # 同一分片可能同时包含视觉和语言权重；只读取视觉 tensor，且每片只打开一次。
        for shard in sorted(shards):
            with safe_open(os.path.join(model_path, shard), framework="pt", device="cpu") as handle:
                for name in handle.keys():
                    if name.startswith(prefixes):
                        tensors[name] = handle.get_tensor(name).to(precision)

        vt_sd = {k[len("vision_tower."):]: v for k, v in tensors.items()
                 if k.startswith("vision_tower.")}
        proj_sd = {k[len("mm_projector."):]: v for k, v in tensors.items()
                   if k.startswith("mm_projector.")}

        if not vt_sd or not proj_sd:
            raise RuntimeError("Kimi-K2.5 checkpoint is missing vision_tower or mm_projector weights.")
        self.vision_tower.load_state_dict(vt_sd, strict=True)
        self.mm_projector.load_state_dict(proj_sd, strict=True)


# Packing only pays off while a forward is launch bound. On H20 one forward
# costs ~9 ms below ~1k patches (16 64-patch images pack 5.7x faster), while from
# ~1.5k patches (480p) time is linear in patches and packing saves <10%: larger
# batches would only make the first request wait for the others' compute.
VISION_BATCH_PATCHES = 4096


class VisionEncodeWorker:
    """Owns the vision model on one GPU thread and packs queued media into batches.

    Preprocessing threads submit single media items and wait on futures, so CPU
    work for later requests overlaps the current forward. When the GPU frees up,
    queued media run together as one varlen forward, up to ``max_batch_patches``.
    """

    def __init__(self, model, device, precision, max_batch_patches=VISION_BATCH_PATCHES):
        device = torch.device(device)
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self.model = model
        self.device = device
        self.precision = precision
        self.max_batch_patches = max_batch_patches
        self._pending = collections.deque()
        self._cond = threading.Condition()
        self._error = None
        threading.Thread(target=self._loop, name="kimi-k25-vision", daemon=True).start()

    def submit(self, pixel_values, grid_thw, out) -> Future:
        """Queue one media item; its embeddings are copied into ``out`` (CPU)."""
        future = Future()
        with self._cond:
            if self._error is not None:
                future.set_exception(RuntimeError(f"Kimi K2.5 vision worker stopped: {self._error!r}"))
                return future
            self._pending.append((pixel_values, grid_thw, out, future))
            self._cond.notify()
        return future

    def _take_batch(self):
        with self._cond:
            while not self._pending:
                self._cond.wait()
            batch = [self._pending.popleft()]
            patches = batch[0][0].shape[0]
            while self._pending and patches + self._pending[0][0].shape[0] <= self.max_batch_patches:
                patches += self._pending[0][0].shape[0]
                batch.append(self._pending.popleft())
        return batch

    def _loop(self):
        try:
            torch.cuda.set_device(self.device)
            with torch.cuda.stream(torch.cuda.Stream(self.device)):
                while True:
                    batch = self._take_batch()
                    # A failed packed forward (bad input, out of memory) is retried
                    # media by media, so only the offending request sees the error.
                    if not self._complete(batch) and len(batch) > 1:
                        for item in batch:
                            self._complete([item])
        except BaseException as exc:  # pylint: disable=broad-except
            # Never leave a request waiting on a worker that has gone away.
            print(f"[E] Kimi K2.5 vision worker stopped: {exc!r}")
            with self._cond:
                self._error = exc
                pending, self._pending = self._pending, collections.deque()
            for item in pending:
                item[3].set_exception(RuntimeError(f"Kimi K2.5 vision worker stopped: {exc!r}"))

    def _complete(self, items) -> bool:
        """Run ``items`` as one forward and resolve their futures."""
        try:
            self._run(items)
        except Exception as exc:  # pylint: disable=broad-except
            if len(items) == 1:
                items[0][3].set_exception(exc)
            return False
        for item in items:
            item[3].set_result(None)
        return True

    @torch.no_grad()
    def _run(self, items):
        total = sum(pixels.shape[0] for pixels, _, _, _ in items)
        pixel_values = torch.empty(
            (total, *items[0][0].shape[1:]), dtype=self.precision, device=self.device)
        offset = 0
        for pixels, _, _, _ in items:
            pixel_values[offset:offset + pixels.shape[0]].copy_(pixels, non_blocking=True)
            offset += pixels.shape[0]
        # MoonViT only reads grids through .tolist() and moves the cumulative
        # lengths itself; CPU grids save a device sync per read.
        grid_thws = torch.stack([grid for _, grid, _, _ in items]).cpu()
        with torch.autocast(device_type="cuda", dtype=self.precision):
            embeds = self.model(pixel_values, grid_thws)
        rows = sum(out.shape[0] for _, _, out, _ in items)
        if rows != embeds.shape[0]:
            raise RuntimeError(
                f"Vision embedding token count ({embeds.shape[0]}) does not match "
                f"the requested output rows ({rows}).")
        offset = 0
        for _, _, out, _ in items:
            out.copy_(embeds[offset:offset + out.shape[0]], non_blocking=True)
            offset += out.shape[0]
        torch.cuda.current_stream().synchronize()
