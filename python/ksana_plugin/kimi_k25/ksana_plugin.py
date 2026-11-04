# pylint: disable=broad-except
# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Kimi K2.5 (KimiK25) multimodal plugin for KsanaLLM.

The text / LLM part of Kimi K2.5 is a DeepSeek-V3-style MoE and is already
served by the C++ ``DeepSeekV3Model`` (routed via the ``kimi_k2`` substring).
This plugin only handles the *vision* side:

1. preprocess (CPU)  - tokenize with the official ``KimiK25Processor`` (which
   expands videos into chunk prompts and renders the ``<|media_*|>`` markers),
   then expand each single ``<|media_pad|>`` token into ``num_tokens`` copies
   so the C++ refit layer can overwrite the whole vision span.
2. encode (GPU)      - run the MoonViT3d vision tower + PatchMergerMLP, a
   self-contained port in ``moonvit.py`` (no import of the checkpoint's
   Python), to produce one embedding per vision token.
3. scatter           - write the per-media embeddings into
   ``ksana_python_input.input_refit_embedding`` (``pos`` + ``embedding_tensors``).

Kimi uses a *standard 1-D RoPE* (no MRoPE / DeepStack), so ``additional_tensors``
is left empty and the C++ model computes positions normally.
"""

import importlib.util
import hashlib
import copy
import os
import re
import sys
import tempfile
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate, islice
from typing import Dict, List, Optional
from urllib.parse import unquote, urlparse

import numpy as np
import torch
import yaml
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.path.pardir))
sys.path.append(parent_dir)
grandparent_dir = os.path.abspath(os.path.join(current_dir, os.path.pardir, os.path.pardir))
sys.path.append(grandparent_dir)
from plugin_utils import check_input, free_cache
from mm_prefix_cache import replace_image_spans  # noqa: E402

# Avoid importing another plugin's top-level ``modeling`` module.
_MODELING_NAME = "_ksana_kimi_k25_modeling_" + hashlib.sha256(
    os.path.realpath(current_dir).encode("utf-8")
).hexdigest()
_modeling_spec = importlib.util.spec_from_file_location(
    _MODELING_NAME, os.path.join(current_dir, "modeling.py")
)
_modeling_module = importlib.util.module_from_spec(_modeling_spec)
_modeling_spec.loader.exec_module(_modeling_module)
build_vision_model = _modeling_module.build_vision_model


MEDIA_CACHE_SCHEMA_VERSION = b"kimi-k25-media-cache-v1"
# Image cache keys hash the encoded file bytes (+ resize budget) instead of the
# ~20 MB of preprocessed bf16 patches: same determinism, milliseconds instead of
# tens of milliseconds, and no dependency on the pixel tensor layout.
FILE_CACHE_SCHEMA_VERSION = b"kimi-k25-media-cache-file-v1"

# Work handed to these pools releases the GIL (PIL/numpy/torch C loops), so the
# sizes buy real parallelism against the inference processes sharing this host.
RESIZE_STRIPS = 8
RESIZE_POOL_SIZE = 16
MEDIA_POOL_SIZE = 8

# Module-level so every loaded plugin instance shares them and threads are created
# on first use. Per-media work may block on the resize pool, so it gets its own
# pool; sharing one would let all its threads wait on queued strips.
_resize_pool = ThreadPoolExecutor(RESIZE_POOL_SIZE, thread_name_prefix="kimi-resize")
_media_pool = ThreadPoolExecutor(MEDIA_POOL_SIZE, thread_name_prefix="kimi-media")


def _offsets(counts: List[int]):
    """Start row of each media in a concatenated embedding buffer."""
    return islice(accumulate(counts, initial=0), len(counts))


# Below this many source pixels Pillow's single-threaded resize is a few ms and
# the strip copies cost more than the parallelism saves.
_PARALLEL_RESIZE_MIN_PIXELS = 1 << 20

# PIL modes whose OpenCV decode equals the checkpoint's ``convert("RGB")`` bit
# for bit; others (e.g. CMYK JPEG, 1-2 levels off in OpenCV) decode with PIL.
_CV_DECODE_MODES = frozenset({"RGB", "L", "RGBA", "LA", "P"})


def _resize_bicubic(image: Image.Image, size) -> np.ndarray:
    """``np.asarray(image.resize(size, BICUBIC))`` computed on several threads.

    Pillow filters horizontally into a uint8 intermediate and then vertically,
    each pass independent per row (resp. column), with coefficients that depend
    only on the full source/target extent along that axis. Resizing row strips
    and then column strips therefore reproduces ``Image.resize`` bit for bit;
    a 4K downscale drops from ~89 ms to ~30 ms on this host.
    """
    width, height = size
    if image.width * image.height < _PARALLEL_RESIZE_MIN_PIXELS:
        return np.array(image.resize(size, resample=Image.Resampling.BICUBIC))
    pixels = None
    if width != image.width:
        pixels = _resample_strips(image, (width, image.height), axis=0)
    if height != image.height:
        source = image if pixels is None else Image.fromarray(pixels)
        pixels = _resample_strips(source, size, axis=1)
    return np.array(image) if pixels is None else pixels


def _resample_strips(image: Image.Image, size, axis: int) -> np.ndarray:
    """One Pillow resampling pass over row (axis 0) or column (axis 1) strips."""
    extent = image.size[1 - axis]
    bounds = np.linspace(0, extent, min(RESIZE_STRIPS, extent) + 1).astype(int)

    def resample(index):
        start, stop = int(bounds[index]), int(bounds[index + 1])
        if axis == 0:
            box, strip_size = (0, start, image.width, stop), (size[0], stop - start)
        else:
            box, strip_size = (start, 0, stop, image.height), (stop - start, size[1])
        return np.asarray(image.crop(box).resize(strip_size, resample=Image.Resampling.BICUBIC))

    return np.concatenate(list(_resize_pool.map(resample, range(len(bounds) - 1))), axis=axis)


def _shim_special_token_policy():
    """Some checkpoints import ``SpecialTokenPolicy`` from ``mistral_common`` only
    for the (unused) fast-tokenizer path.  When the installed ``mistral_common``
    version no longer exposes that symbol, shim a stub so the slow path can load.

    """
    try:
        import mistral_common.tokens.tokenizers.base as _base  # noqa
    except Exception:  # noqa: BLE001
        return False
    if hasattr(_base, "SpecialTokenPolicy"):
        return True
    import enum

    class SpecialTokenPolicy(enum.Enum):  # noqa: N801
        IGNORE = "ignore"
        RAISE = "raise"
        KEEP = "keep"

    _base.SpecialTokenPolicy = SpecialTokenPolicy
    return True


def _load_kimi_processor(model_path: str):
    """Import the official ``KimiK25Processor`` from the model directory.

    ``kimi_k25_processor.py`` uses *relative* imports (``from .tokenization_kimi
    import ...``), so it must be loaded as a submodule of a synthetic package
    rooted at ``model_path``.  Importing it as a bare top-level module raises
    ``attempted relative import with no known parent package``.
    """
    model_path = os.path.realpath(model_path)
    file_path = os.path.join(model_path, "kimi_k25_processor.py")
    if not os.path.isfile(file_path):
        raise ImportError(f"kimi_k25_processor.py not found in {model_path!r}")
    pkg_name = "_kimi_k25_pkg_" + hashlib.sha256(model_path.encode("utf-8")).hexdigest()
    existing_modules = set(sys.modules)
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [model_path]  # makes ``from .x import y`` resolve here
        sys.modules[pkg_name] = pkg

    mod_name = f"{pkg_name}.kimi_k25_processor"
    if mod_name in sys.modules:
        return sys.modules[mod_name]

    def clean_failed_import():
        for name in list(sys.modules):
            if name not in existing_modules and (name == pkg_name or name.startswith(pkg_name + ".")):
                del sys.modules[name]

    try:
        try:
            return importlib.import_module(mod_name)
        except ImportError as exc:
            if "SpecialTokenPolicy" not in str(exc) or not _shim_special_token_policy():
                raise
            clean_failed_import()
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [model_path]
            sys.modules[pkg_name] = pkg
            return importlib.import_module(mod_name)
    except Exception:
        clean_failed_import()
        raise


class KsanaPlugin:
    """Kimi K2.5 vision plugin for KsanaLLM."""

    # postprocess is a no-op; the plugin manager skips its thread-pool round trip.
    requires_postprocess = False
    # preprocess runs on the caller's thread and encodes through one shared GPU
    # worker, so the manager's single plugin thread must not serialize requests.
    concurrent_preprocess = True
    # Set by init_plugin; without a worker (CPU, tests) encoding runs inline.
    vision_worker = None
    _added_token_split = None

    def __init__(self):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(self.device)

        self.mm_encoder = None
        self.multimodal_cache = None
        self.default_max_pixels = None
        self.enable_fast_image_processor = False
        self.cache_hits = 0
        self.cache_misses = 0
        self._cache_metrics_lock = threading.Lock()

        # media_placeholder token id (163605). Resolved from the tokenizer below.
        self.media_placeholder_token_id = 163605

    # ------------------------------------------------------------------ init
    def init_plugin(self, **kwargs):
        if "preprocess" in kwargs:
            if kwargs.get("encoder_url") is not None:
                raise NotImplementedError(
                    "Kimi K2.5 remote encoding is not implemented; remove encoder_url "
                    "from plugin_model configuration."
                )

            self.multimodal_cache = kwargs.get("multimodal_cache", None)
            self.model_path = kwargs["model_path"]
            with open(kwargs["config_file"], encoding="utf-8") as config_file:
                plugin_options = yaml.safe_load(config_file).get("model_spec", {}).get("plugin_model", {})
            self.require_memory_efficient_attention = plugin_options.get("require_memory_efficient_attention", True)
            self.default_max_pixels = plugin_options.get("max_pixels")
            self._positive_int("max_pixels", self.default_max_pixels)
            self.enable_fast_image_processor = plugin_options.get("enable_fast_image_processor", False)

            # bfloat16 matches the official checkpoint dtype.
            self.precision = torch.bfloat16

            # Load the tokenizer + image processor separately and then assemble a
            # KimiK25Processor by hand.  We deliberately avoid AutoProcessor.from_pretrained:
            # the model's custom tokenizer only ships a *slow* (tiktoken-based) class, and
            # AutoProcessor's default use_fast=True path tries to build a fast tokenizer
            # that imports mistral_common (SpecialTokenPolicy) and fails in this env.  Using
            # use_fast=False loads the slow TikTokenTokenizer, which is exactly the path the
            # engine itself falls back to (and that works for text inference).
            processor_module = _load_kimi_processor(self.model_path)
            self._media_utils = importlib.import_module(processor_module.__package__ + ".media_utils")
            kimi_k25_processor_cls = processor_module.KimiK25Processor

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, trust_remote_code=True, use_fast=False
            )
            self.image_processor = AutoImageProcessor.from_pretrained(
                self.model_path, trust_remote_code=True
            )
            self._install_max_pixels_support()
            self.processor = kimi_k25_processor_cls(
                image_processor=self.image_processor, tokenizer=self.tokenizer
            )
            self._setup_prompt_tokenizer()

            tid = self.tokenizer.convert_tokens_to_ids("<|media_pad|>")
            if isinstance(tid, int) and tid >= 0:
                self.media_placeholder_token_id = tid

            # Build + load the vision tower + projector (vendored in moonvit.py).
            self.mm_encoder = build_vision_model(
                self.model_path,
                precision=self.precision,
                require_memory_efficient_attention=(
                    self.require_memory_efficient_attention
                ),
            )
            self.mm_encoder.load_weights(self.model_path, precision=self.precision)
            self.mm_encoder = self.mm_encoder.to(device=self.device).eval()
            self.text_hidden_size = self.mm_encoder.text_hidden_size

            if self.device.type == "cuda":
                self.vision_worker = _modeling_module.VisionEncodeWorker(
                    self.mm_encoder, self.device, self.precision)
                self._warmup()

            free_cache()
            print("[I] Initializing the Kimi K2.5 vision plugin successfully!")
            return {"plugin_trt": False}

        if "postprocess" in kwargs:
            return

    def _warmup(self):
        """Absorb one-time costs before the first real request.

        The first served image used to spend ~1.4 s in the plugin (CUDA kernel
        loading, AutoProcessor template lookup, pinned allocations) against
        ~50 ms once warm. A 4K frame reaches the per-image patch limit, so it
        also sizes the cached pinned buffers and starts the resize threads.
        """
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, "warmup.jpg")
                Image.new("RGB", (3840, 2160), (64, 96, 128)).save(path, quality=90)
                messages = [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": path}},
                    {"type": "text", "text": "warmup"},
                ]}]
                # Empty options render like served requests: the template is
                # resolved through the cached AutoProcessor lookup (~1 s once).
                encode_input, _ = self.preprocess_before_encode(
                    messages=messages, chat_template_options={})
                self._encode_uncached(encode_input["pixel_values"], encode_input["grid_thws"])
        except Exception as exc:  # pylint: disable=broad-except
            print(f"[W] Kimi K2.5 vision warmup skipped: {exc}")

    # -------------------------------------------------------------- encoding
    def _encode_uncached(self, pixel_values: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        """Encode one concatenated batch and return CPU embeddings.

        With a GPU worker, media are queued individually so they can be packed
        with other requests' media, and every D2H copy goes straight into the
        caller's row range of one pinned result buffer.
        """
        worker = self.vision_worker
        if worker is None:
            device_pixels = pixel_values.to(device=self.device, dtype=self.precision)
            device_grids = grid_thws.to(self.device)
            with torch.no_grad(), torch.autocast(
                device_type=self.device.type,
                dtype=self.precision,
                enabled=self.device.type == "cuda",
            ):
                return self.mm_encoder(device_pixels, device_grids).cpu()

        patch_counts = [
            int(grid[0]) * int(grid[1]) * int(grid[2]) for grid in grid_thws.tolist()
        ]
        token_counts = [
            (int(grid[1]) // 2) * (int(grid[2]) // 2) for grid in grid_thws.tolist()
        ]
        embeds = torch.empty(
            (sum(token_counts), self.text_hidden_size),
            dtype=self.precision, device="cpu", pin_memory=True,
        )
        futures = [
            worker.submit(pixels, grid, embeds[start:start + count])
            for (pixels, grid), start, count in zip(
                zip(torch.split(pixel_values, patch_counts, dim=0), grid_thws),
                _offsets(token_counts), token_counts)
        ]
        for future in futures:
            future.result()
        return embeds

    def _record_cache_access(self, hits: int, misses: int) -> None:
        """保护并发计数和日志快照；锁外执行缓存查询和日志输出。"""
        with self._cache_metrics_lock:
            self.cache_hits += hits
            self.cache_misses += misses
            total_hits, total_misses = self.cache_hits, self.cache_misses
        print(
            "KIMI_MM_CACHE "
            f"hits={hits} misses={misses} total_hits={total_hits} "
            f"total_misses={total_misses} "
            f"bytes={self.multimodal_cache.size()}"
        )

    def _concatenate_media_embeds(
        self, media_embeds: List[torch.Tensor]
    ) -> torch.Tensor:
        """Concatenate CPU embeddings while preserving pinned output memory."""
        if len(media_embeds) == 1:
            embeds = media_embeds[0]
            if self.device.type == "cuda" and not embeds.is_pinned():
                return embeds.pin_memory()
            return embeds
        output_shape = (
            sum(embeds.shape[0] for embeds in media_embeds),
            *media_embeds[0].shape[1:],
        )
        output = torch.empty(
            output_shape,
            dtype=media_embeds[0].dtype,
            device="cpu",
            pin_memory=self.device.type == "cuda",
        )
        offset = 0
        for embeds in media_embeds:
            next_offset = offset + embeds.shape[0]
            output[offset:next_offset].copy_(embeds)
            offset = next_offset
        return output

    def encode(self, inputs: Dict) -> Dict:
        """Run the vision encoder. ``inputs`` carries ``pixel_values`` / ``grid_thws``."""
        if "pixel_values" not in inputs or "grid_thws" not in inputs:
            return {}
        pixel_values = inputs["pixel_values"]
        grid_thws = inputs["grid_thws"]
        cache_keys = inputs.get("media_cache_keys")
        if self.multimodal_cache is None or cache_keys is None:
            return {"embeds": self._encode_uncached(pixel_values, grid_thws)}
        patch_counts = [
            int(grid[0]) * int(grid[1]) * int(grid[2])
            for grid in grid_thws.tolist()
        ]
        if len(cache_keys) != len(patch_counts):
            raise RuntimeError(
                f"media cache key count ({len(cache_keys)}) does not match "
                f"media count ({len(patch_counts)})."
            )
        if sum(patch_counts) != pixel_values.shape[0]:
            raise RuntimeError(
                f"pixel patch count ({pixel_values.shape[0]}) does not match "
                f"grid patch count ({sum(patch_counts)})."
            )
        pixel_chunks = torch.split(pixel_values, patch_counts, dim=0)
        media_embeds = [None] * len(cache_keys)
        missing_indices = []
        for index, cache_key in enumerate(cache_keys):
            cached_result = self.multimodal_cache.get(cache_key)
            if cached_result is None:
                missing_indices.append(index)
            else:
                media_embeds[index] = cached_result["embeds"]
        if missing_indices:
            missing_pixels = torch.cat(
                [pixel_chunks[index] for index in missing_indices], dim=0
            )
            missing_grids = torch.stack(
                [grid_thws[index] for index in missing_indices], dim=0
            )
            missing_embeds = self._encode_uncached(missing_pixels, missing_grids)
            missing_token_counts = [
                (int(grid_thws[index][1]) // 2)
                * (int(grid_thws[index][2]) // 2)
                for index in missing_indices
            ]
            if missing_embeds.shape[0] != sum(missing_token_counts):
                raise RuntimeError(
                    f"Vision embedding token count ({missing_embeds.shape[0]}) "
                    f"does not match cache miss token count "
                    f"({sum(missing_token_counts)})."
                )
            split_embeds = torch.split(
                missing_embeds, missing_token_counts, dim=0
            )
            for index, embeds in zip(missing_indices, split_embeds):
                contiguous_embeds = embeds.contiguous()
                media_embeds[index] = contiguous_embeds
                self.multimodal_cache.put(
                    cache_keys[index], {"embeds": contiguous_embeds}
                )
        self._record_cache_access(
            hits=len(cache_keys) - len(missing_indices),
            misses=len(missing_indices),
        )
        return {"embeds": self._concatenate_media_embeds(media_embeds)}

    # ----------------------------------------------------------- preprocessing
    def _install_max_pixels_support(self) -> None:
        """Teach the official image processor to honor per-image max_pixels."""
        media_utils = self._media_utils
        original_get_resize_config = self.image_processor.get_resize_config

        def get_resize_config(image_processor, media_input):
            max_pixels = media_input.get("max_pixels")
            if media_input["type"] != "image" or max_pixels is None:
                return original_get_resize_config(media_input)
            width, height = media_utils.ensure_media_type(media_input)["image"].size
            return self._image_resize_config(width, height, max_pixels)

        self.image_processor.get_resize_config = types.MethodType(
            get_resize_config, self.image_processor
        )

    def _image_resize_config(self, width: int, height: int, max_pixels: Optional[int]) -> Dict:
        """The checkpoint's ``navit_resize_image`` call with an optional pixel budget."""
        media_config = self.image_processor.media_proc_cfg
        patch_size = media_config["patch_size"]
        patch_limit = media_config["in_patch_limit"]
        if max_pixels is not None:
            patch_limit = min(patch_limit, max(1, int(max_pixels) // (patch_size**2)))
        return self._media_utils.navit_resize_image(
            width,
            height,
            patch_size,
            media_config["merge_kernel_size"],
            patch_limit,
            media_config["patch_limit_on_one_side"],
            media_config["fixed_output_tokens"],
        )

    @staticmethod
    def _get_local_image_path(image: object) -> Optional[str]:
        """Return a local path for plain/file URLs, otherwise None."""
        if not isinstance(image, str):
            return None
        parsed_url = urlparse(image)
        if parsed_url.scheme == "file":
            return unquote(parsed_url.path)
        if parsed_url.scheme:
            return None
        return image

    @staticmethod
    def _decode_local_image_cv(image_path: str, encoded_bytes: Optional[np.ndarray] = None) -> np.ndarray:
        """Decode a local image to RGB uint8 with OpenCV."""
        import cv2

        with Image.open(image_path) as image:  # parses the header only
            if image.mode not in _CV_DECODE_MODES:
                return np.array(image.convert("RGB"))
        if encoded_bytes is None:
            encoded_bytes = np.fromfile(image_path, dtype=np.uint8)
        decoded_image = cv2.imdecode(encoded_bytes, cv2.IMREAD_UNCHANGED)
        if decoded_image is None or decoded_image.dtype != np.uint8:
            # Formats OpenCV cannot decode (e.g. GIF) use the checkpoint's PIL path,
            # as does high bit depth: OpenCV's uint16 scaling is not equivalent to it.
            with Image.open(image_path) as image:
                return np.array(image.convert("RGB"))
        if decoded_image.ndim == 2:
            return cv2.cvtColor(decoded_image, cv2.COLOR_GRAY2RGB)
        if decoded_image.shape[2] == 4:
            return cv2.cvtColor(decoded_image, cv2.COLOR_BGRA2RGB)
        return cv2.cvtColor(decoded_image, cv2.COLOR_BGR2RGB)

    def _can_use_fast_image_processor(self, medias: List[Dict]) -> bool:
        """Return whether all media can use the local-image fast path."""
        if not self.enable_fast_image_processor or not medias:
            return False
        return all(
            media.get("type") == "image"
            and self._get_local_image_path(media.get("image")) is not None
            for media in medias
        )

    def _build_file_cache_key(self, encoded_bytes: np.ndarray, media: Dict) -> int:
        """Build a stable uint64 key from an image file's bytes and resize budget."""
        hasher = hashlib.sha256(FILE_CACHE_SCHEMA_VERSION)
        hasher.update(os.path.realpath(self.model_path).encode("utf-8"))
        hasher.update(f"\0{media.get('max_pixels')}\0".encode("ascii"))
        hasher.update(encoded_bytes)
        return int.from_bytes(hasher.digest()[:8], byteorder="big", signed=False)

    def _load_local_image(self, media: Dict):
        """Decode, resize and patchify one image; returns (uint8 patches, grid, cache key)."""
        image_path = self._get_local_image_path(media["image"])
        if image_path is None:
            raise ValueError("Fast image processing requires a local image path.")
        encoded_bytes = np.fromfile(image_path, dtype=np.uint8)
        image = self._decode_local_image_cv(image_path, encoded_bytes)
        height, width = image.shape[:2]
        resize_config = self._image_resize_config(width, height, media.get("max_pixels"))
        new_size = (resize_config["new_width"], resize_config["new_height"])
        if new_size != (width, height):
            image = _resize_bicubic(Image.fromarray(image), new_size)
        pixels = torch.from_numpy(image)
        pad_width = resize_config["pad_width"]
        pad_height = resize_config["pad_height"]
        if pad_width or pad_height:
            pixels = torch.nn.functional.pad(
                pixels,
                (0, 0, 0, pad_width, 0, pad_height),
                mode="constant",
                value=0,
            )
        patch_size = self.image_processor.media_proc_cfg["patch_size"]
        height, width, channels = pixels.shape
        patches = pixels.reshape(
            height // patch_size, patch_size, width // patch_size, patch_size, channels
        ).permute(0, 2, 4, 1, 3).reshape(-1, channels, patch_size, patch_size)
        grid = [1, height // patch_size, width // patch_size]
        return patches, grid, self._build_file_cache_key(encoded_bytes, media)

    def _process_local_images_torch(self, medias: List[Dict]) -> Dict:
        """Decode local images with OpenCV and normalize/patchify with torch.

        A request's images load in parallel and stay uint8 through patchify; one
        elementwise pass (same per-pixel arithmetic as the checkpoint) then writes
        the bf16 values into the pinned buffer the vision worker copies from.
        """
        if len(medias) == 1:
            loaded = [self._load_local_image(medias[0])]
        else:
            loaded = list(_media_pool.map(self._load_local_image, medias))
        patches = torch.cat([item[0] for item in loaded]) if len(loaded) > 1 else loaded[0][0]
        media_config = self.image_processor.media_proc_cfg
        image_mean = torch.tensor(media_config["image_mean"], dtype=torch.float32)
        image_std_inv = torch.reciprocal(
            torch.tensor(media_config["image_std"], dtype=torch.float32)
        )
        pixel_values = torch.empty(
            patches.shape, dtype=self.precision, pin_memory=self.device.type == "cuda"
        )
        pixel_values.copy_(
            patches.to(torch.float32)
            .div_(255.0)
            .sub_(image_mean.view(1, -1, 1, 1))
            .mul_(image_std_inv.view(1, -1, 1, 1))
        )
        return {
            "pixel_values": pixel_values,
            "grid_thws": torch.tensor([item[1] for item in loaded], dtype=torch.int64),
            "media_cache_keys": [item[2] for item in loaded],
        }

    @staticmethod
    def _positive_int(name, value):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")

    @staticmethod
    def _validate_media_parameters(media):
        KsanaPlugin._positive_int("max_pixels", media.get("max_pixels"))
        # The retained checkpoint flow only consumes the image pixel budget.
        for name in ("min_pixels", "resized_height", "resized_width", "fps", "nframes", "min_frames", "max_frames"):
            if media.get(name) is not None:
                raise ValueError(f"Kimi K2.5 does not support explicit {name}.")

    @staticmethod
    def convert_openai_messages(
        messages: List[Dict],
        additional_params: Dict,
        default_max_pixels: Optional[int] = None,
    ) -> List[Dict]:
        """Normalize OpenAI ``image_url`` / ``video_url`` parts into the Kimi-native
        content-part format the chat template and media extractor expect.

        Both the official chat template and ``KimiK25Processor._extract_medias_from_messages``
        accept ``image``/``image_url`` and ``video``/``video_url``.  We normalize to a
        clean URL string so the media processor never sees a raw ``{"url": ...}`` dict.

        NOTE: the extractor reads ``content_part['image_url']`` for images (regardless
        of the ``type`` value), so we must keep the ``image_url`` key; renaming it to
        ``image`` would raise ``KeyError`` inside ``_extract_medias_from_messages``.
        """
        KsanaPlugin._positive_int("max_pixels", default_max_pixels)
        if additional_params is None:
            additional_params = {}
        if not isinstance(additional_params, dict):
            raise TypeError("additional_params must be an object or None.")
        KsanaPlugin._validate_media_parameters(additional_params)
        # Work on a request-local copy; failure must not corrupt the caller's messages.
        messages = copy.deepcopy(messages)
        for message in messages:
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for j, part in enumerate(content):
                if not isinstance(part, dict):
                    continue
                KsanaPlugin._validate_media_parameters(part)
                if "image_url" in part:
                    image_payload = part["image_url"]
                    url = (
                        image_payload["url"]
                        if isinstance(image_payload, dict)
                        else image_payload
                    )
                    content[j] = {"type": "image", "image_url": url}
                    if part.get("max_pixels") is not None:
                        content[j]["max_pixels"] = part["max_pixels"]
                    if additional_params.get("max_pixels") is not None:
                        content[j]["max_pixels"] = additional_params["max_pixels"]
                    KsanaPlugin._validate_media_parameters(content[j])
                    if default_max_pixels is not None:
                        requested_max_pixels = content[j].get("max_pixels")
                        content[j]["max_pixels"] = (
                            default_max_pixels
                            if requested_max_pixels is None
                            else min(requested_max_pixels, default_max_pixels)
                        )
                elif "video_url" in part:
                    if part.get("max_pixels") is not None or additional_params.get("max_pixels") is not None:
                        raise ValueError("Kimi K2.5 max_pixels is only supported for images.")
                    video_payload = part["video_url"]
                    url = video_payload["url"] if isinstance(video_payload, dict) else video_payload
                    # The extractor reads ``content_part['video_url']['url']`` regardless
                    # of the ``type`` value, so keep the ``video_url`` key.
                    content[j] = {"type": "video", "video_url": {"url": url}}
                    KsanaPlugin._validate_media_parameters(content[j])

        return messages

    @staticmethod
    def _extract_medias_from_messages(messages: List[Dict]) -> List[Dict]:
        """Extract media while preserving request-level image resize options."""
        medias = []
        for message in messages:
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                content_type = part.get("type")
                if content_type == "image":
                    image = part["image_url"]
                    local_image_path = KsanaPlugin._get_local_image_path(image)
                    if local_image_path is not None:
                        image = local_image_path
                    media = {"type": "image", "image": image}
                    if "max_pixels" in part:
                        media["max_pixels"] = part["max_pixels"]
                    medias.append(media)
                elif content_type == "video":
                    media = {
                        "type": "video",
                        "video": part["video_url"]["url"],
                        "first_frame_timestamp": 0.0,
                    }
                    medias.append(media)
        return medias

    def _build_media_cache_key(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> int:
        """Build a stable uint64 key for one preprocessed media item."""
        contiguous_pixels = pixel_values.detach().cpu().contiguous()
        contiguous_grid = grid_thw.detach().cpu().to(torch.int64).contiguous()
        hasher = hashlib.blake2b(digest_size=8)
        hasher.update(MEDIA_CACHE_SCHEMA_VERSION)
        hasher.update(os.path.realpath(self.model_path).encode("utf-8"))
        hasher.update(str(contiguous_pixels.dtype).encode("ascii"))
        hasher.update(
            torch.tensor(contiguous_pixels.shape, dtype=torch.int64).numpy().tobytes()
        )
        hasher.update(contiguous_pixels.view(torch.uint8).numpy().tobytes())
        hasher.update(contiguous_grid.numpy().tobytes())
        return int.from_bytes(hasher.digest(), byteorder="big", signed=False)

    def _split_video_chunks(self, media):
        """Apply request controls before decoding, using checkpoint video helpers."""
        vision_module = importlib.import_module(self.image_processor.__class__.__module__)
        if getattr(vision_module, "VideoReader", None) is None:
            raise ImportError("Kimi K2.5 video decoding requires the checkpoint's mecord VideoReader.")
        for name in ("get_video_meta", "resampling", "timestamp_as_str"):
            if not hasattr(vision_module, name):
                raise RuntimeError(f"Checkpoint video processor does not provide {name}.")
        if not callable(getattr(self.image_processor, "split_video_chunks", None)):
            raise RuntimeError("Checkpoint video processor does not provide split_video_chunks.")
        # Preserve the official default sampling/chunking flow. Explicit frame
        # controls are rejected during message normalization before any I/O.
        return self.image_processor.split_video_chunks(media["video"])

    def _preprocess_medias(self, medias, text):
        updated_medias = []
        video_prompts = []
        for media in medias:
            if media["type"] == "image":
                updated_medias.append(media)
            elif media["type"] == "video":
                chunks = self._split_video_chunks(media)
                updated_medias.extend(chunks)
                video_prompts.append("".join(chunk["prompt"] for chunk in chunks))
            else:
                raise ValueError(f"Unsupported Kimi media type: {media['type']}.")
        if text.count(self.processor.video_placeholder) != len(video_prompts):
            raise ValueError("Video placeholder count does not match the media inputs.")
        return updated_medias, self.processor.update_raw_text(text, video_prompts)

    @staticmethod
    def _truncate_media_inputs(input_tokens, vision_srt, num_tokens_list, encode_input, options):
        limit = options.get("truncate_prompt_tokens")
        cut = 0
        if limit is not None:
            KsanaPlugin._positive_int("truncate_prompt_tokens", limit)
            cut = max(0, len(input_tokens) - limit)
        for start, length in zip(vision_srt, num_tokens_list):
            if start < cut < start + length:
                raise ValueError("Prompt truncation would split a media span.")
        kept = [i for i, start in enumerate(vision_srt) if start >= cut]
        if encode_input and len(kept) != len(vision_srt):
            grids = encode_input["grid_thws"]
            patch_counts = [int(g[0]) * int(g[1]) * int(g[2]) for g in grids.tolist()]
            chunks = torch.split(encode_input["pixel_values"], patch_counts, dim=0)
            encode_input = ({
                "pixel_values": torch.cat([chunks[i] for i in kept], dim=0),
                "grid_thws": grids[kept],
                "media_cache_keys": [encode_input["media_cache_keys"][i] for i in kept],
            } if kept else {})
        return (input_tokens[cut:], [vision_srt[i] - cut for i in kept],
                [num_tokens_list[i] for i in kept], encode_input)

    def _prepare_inputs(self, messages, additional_params, chat_template_options=None):
        """Tokenize + preprocess, then expand each single ``<|media_pad|>`` into a run.

        Returns:
            (expanded_input_tokens, encode_input, context)
        """
        messages = KsanaPlugin.convert_openai_messages(
            messages,
            additional_params,
            self.default_max_pixels,
        )

        # Render through the same helper as the text API, then tokenize the final
        # video-expanded text ourselves: processor.__call__ ignores tokenizer kwargs.
        from openaiapi.transformers_utils.chat_utils import apply_hf_chat_template

        options = chat_template_options or {}
        template_kwargs = {
            "chat_template": (self.tokenizer.get_chat_template() if chat_template_options is None else None),
            "tools": None, "add_generation_prompt": True,
            **options.get("template_kwargs", {}),
        }
        if template_kwargs.pop("tokenize", False):
            raise ValueError("Kimi media templates must render text before tokenization.")
        template_kwargs.pop("trust_remote_code", None)
        text = apply_hf_chat_template(
            self.tokenizer, messages, tokenize=False,
            trust_remote_code=options.get("trust_remote_code", True), **template_kwargs,
        )
        if not isinstance(text, str):
            raise TypeError("Kimi chat template must produce a string.")
        medias = self._extract_medias_from_messages(messages)
        updated_medias, text = self._preprocess_medias(medias, text)
        input_ids = self._tokenize_prompt(text, options)
        if self._can_use_fast_image_processor(updated_medias):
            batch = self._process_local_images_torch(updated_medias)
        elif updated_medias:
            batch = self.image_processor.preprocess(updated_medias, return_tensors="pt")
        else:
            batch = {}

        has_media = (
            "grid_thws" in batch
            and batch["grid_thws"] is not None
            and len(batch["grid_thws"]) > 0
        )

        if has_media:
            grid_thws = batch["grid_thws"]  # (N, 3) tensor, one row per media item
            if grid_thws.ndim != 2 or grid_thws.shape[1] != 3 or len(grid_thws) != len(updated_medias):
                raise RuntimeError("Vision grids must have one (t, h, w) row per media input.")
            for t, h, w in grid_thws.tolist():
                if t <= 0 or h <= 0 or w <= 0 or h % 2 or w % 2:
                    raise RuntimeError("Vision grids must contain positive dimensions and full spatial merge groups.")
            # Per-media output token count after the vision tower's sd2_tpool merge
            # (temporal mean-pool -> 1, then 2x2 spatial merge): (h // 2) * (w // 2).
            num_tokens_list = [
                (int(g[1]) // 2) * (int(g[2]) // 2) for g in grid_thws.tolist()
            ]
            pixel_values = batch["pixel_values"].to(
                dtype=self.precision
            ).contiguous()
            if self.device.type == "cuda":
                pixel_values = pixel_values.pin_memory()
            patch_counts = [
                int(grid[0]) * int(grid[1]) * int(grid[2])
                for grid in grid_thws.tolist()
            ]
            # The fast path already derived one key per media from the encoded
            # file bytes; the checkpoint processor leaves only pixels to hash.
            media_cache_keys = batch.get("media_cache_keys") or [
                self._build_media_cache_key(pixels, grid)
                for pixels, grid in zip(torch.split(pixel_values, patch_counts, dim=0), grid_thws)
            ]
            expanded_tokens, vision_srt = self._expand_media_pads(
                input_ids, num_tokens_list
            )
            encode_input = {
                "pixel_values": pixel_values,
                "grid_thws": grid_thws,
                "media_cache_keys": media_cache_keys,
            }
        else:
            num_tokens_list = []
            expanded_tokens, vision_srt = self._expand_media_pads(input_ids, num_tokens_list)
            encode_input = {}

        if has_media:
            patch_size = self.image_processor.media_proc_cfg["patch_size"]
            for media, count in zip(updated_medias, patch_counts):
                if media.get("max_pixels") is not None and count * patch_size**2 > media["max_pixels"]:
                    raise ValueError("Image patch layout exceeds max_pixels after merge/padding.")
        expanded_tokens, vision_srt, num_tokens_list, encode_input = self._truncate_media_inputs(
            expanded_tokens, vision_srt, num_tokens_list, encode_input, options,
        )
        max_model_len = options.get("max_model_len")
        max_tokens = options.get("max_tokens")
        if not expanded_tokens:
            raise ValueError("Kimi prompt must contain at least one token.")
        if max_model_len is not None and len(expanded_tokens) + (max_tokens or 0) > max_model_len:
            raise ValueError("Expanded Kimi prompt and output budget exceed the model context length.")

        context = {
            "input_tokens": expanded_tokens,
            "vision_srt": vision_srt,
            "num_tokens_list": num_tokens_list,
            "media_cache_keys": encode_input.get("media_cache_keys", []) if encode_input else [],
        }
        return expanded_tokens, encode_input, context

    def _setup_prompt_tokenizer(self):
        """Enable a direct tiktoken path that reproduces the slow tokenizer call.

        For each token the HF wrapper maps, it rebuilds a sorted dict of every
        added token (~0.4 s per 65k tokens, all under the GIL). Its algorithm is
        only: split on added tokens, map those, run tiktoken ``encode`` on the
        rest, and round-trip ids through ``decoder``/``encoder``. Use the same
        split here once that round trip and the token flags are verified exact.
        """
        tokenizer = self.tokenizer
        try:
            added = dict(tokenizer.added_tokens_encoder)
            if (type(tokenizer).__name__ != "TikTokenTokenizer" or not added
                    or tokenizer.split_special_tokens
                    or tokenizer.build_inputs_with_special_tokens([0]) != [0]
                    or any(token.lstrip or token.rstrip or token.single_word
                           for token in tokenizer.added_tokens_decoder.values())
                    or any(added.get(text, tokenizer.encoder.get(text)) != index
                           for index, text in tokenizer.decoder.items())):
                return
            pattern = re.compile(
                "(" + "|".join(map(re.escape, sorted(added, key=len, reverse=True))) + ")")
            probe = "probe " + " x".join(added) + "".join(added) + " 测试\n\n end"
            self._added_token_split = (pattern, added)
            if self._tokenize_prompt(probe, {}) != tokenizer(probe)["input_ids"]:
                self._added_token_split = None
        except Exception as exc:  # pylint: disable=broad-except
            self._added_token_split = None
            print(f"[W] Kimi prompt tokenizer stays on the slow path: {exc}")

    def _tokenize_prompt(self, text: str, options: Dict) -> List[int]:
        """Token ids of the rendered prompt, as ``tokenizer(text)["input_ids"]``."""
        if self._added_token_split is not None:
            # build_inputs_with_special_tokens is the identity, so
            # add_special_tokens cannot change the result.
            pattern, added = self._added_token_split
            ids = []
            for index, piece in enumerate(pattern.split(text)):
                if index % 2:
                    ids.append(added[piece])
                elif piece:
                    ids.extend(self.tokenizer.encode(piece))
            return ids
        tokenizer_kwargs = {"return_tensors": "pt"}
        if "add_special_tokens" in options:
            tokenizer_kwargs["add_special_tokens"] = options["add_special_tokens"]
        return self.tokenizer(text, **tokenizer_kwargs)["input_ids"][0].tolist()

    def _expand_media_pads(self, input_ids: List[int], num_tokens_list: List[int]):
        """The chat template / processor leaves exactly ONE ``<|media_pad|>`` per media
        item, but the encoder produces ``num_tokens_list[i]`` embeddings.  Expand each
        pad token into a contiguous run so the C++ refit layer can overwrite the span.

        Returns:
            (expanded_tokens, vision_srt) where ``vision_srt[i]`` is the start index of
            run ``i`` in the expanded sequence.
        """
        pad_id = self.media_placeholder_token_id
        pad_count = input_ids.count(pad_id)
        media_count = len(num_tokens_list)
        if pad_count != media_count:
            raise RuntimeError(
                f"media_pad count ({pad_count}) != grid_thws count ({media_count}); "
                "cannot align vision refit spans."
            )
        # Splice at the pad positions instead of rebuilding per token: a 65k-token
        # prompt stays a few C-level list operations rather than a Python loop.
        expanded: List[int] = []
        vision_srt: List[int] = []
        cursor = 0
        for count in num_tokens_list:
            index = input_ids.index(pad_id, cursor)
            expanded.extend(input_ids[cursor:index])
            self._positive_int("media token count", count)
            vision_srt.append(len(expanded))
            expanded.extend([pad_id] * count)
            cursor = index + 1
        expanded.extend(input_ids[cursor:])
        return expanded, vision_srt

    def _scatter_embeds(self, encode_output, vision_srt, num_tokens_list):
        """Split the concatenated encoder output into one tensor per media span."""
        if not num_tokens_list:
            return []
        if not encode_output or "embeds" not in encode_output or encode_output["embeds"] is None:
            raise RuntimeError("Vision encoder returned no embeddings for media input.")
        embeds = encode_output["embeds"]
        if not isinstance(embeds, torch.Tensor) or embeds.ndim != 2 or embeds.device.type != "cpu":
            raise RuntimeError("Vision refit embeddings must be a rank-2 CPU tensor.")
        if embeds.dtype != self.precision or embeds.shape[1] != self.text_hidden_size:
            raise RuntimeError("Vision refit embedding dtype or hidden size does not match the text model.")
        if len(vision_srt) != len(num_tokens_list):
            raise RuntimeError("Vision refit positions and lengths are not aligned.")
        expected_tokens = sum(num_tokens_list)
        actual_tokens = embeds.shape[0]
        if actual_tokens != expected_tokens:
            raise RuntimeError(
                f"Vision embedding token count ({actual_tokens}) does not match "
                f"refit token count ({expected_tokens})."
            )
        per_media = torch.split(embeds, num_tokens_list, dim=0)
        return [t.contiguous() for t in per_media]

    @staticmethod
    def _write_to_ksana_input(
        ksana_python_input, input_tokens, vision_srt, embeds, additional_tensors
    ):
        ksana_python_input.input_tokens = input_tokens
        ksana_python_input.input_refit_embedding.pos = vision_srt
        ksana_python_input.input_refit_embedding.embedding_tensors = embeds
        # Empty for Kimi: standard 1-D RoPE, no MRoPE / DeepStack extra tensors.
        ksana_python_input.input_refit_embedding.additional_tensors = additional_tensors

    # ----------------------------------------------------- decoupled pipeline
    def preprocess(self, **kwargs):
        if not check_input(["ksana_python_input", "messages"], **kwargs):
            raise RuntimeError("Plugin preprocess wrong input.")

        encode_input, context = self.preprocess_before_encode(**kwargs)
        if context is None:
            return
        started = time.time()
        encode_output = self.encode(encode_input)
        timing = kwargs.get("plugin_timing_metrics")
        if timing is not None and encode_input:
            # Queue + forward + D2H: the local counterpart of the remote round trip.
            timing.encoder_time_ms = (time.time() - started) * 1000
        self.preprocess_after_encode(encode_output, context, **kwargs)

    def preprocess_before_encode(self, **kwargs):
        messages: Optional[List[Dict]] = kwargs["messages"]
        if messages is None:
            return {}, None
        additional_params = kwargs.get("additional_params", {})

        _expanded, encode_input, context = self._prepare_inputs(
            messages, additional_params, kwargs.get("chat_template_options"),
        )
        return encode_input, context

    def preprocess_after_encode(self, encode_output, context, **kwargs):
        if context is None:
            return

        ksana_python_input = kwargs["ksana_python_input"]
        input_tokens = context["input_tokens"]
        vision_srt = context["vision_srt"]
        num_tokens_list = context["num_tokens_list"]

        embeds = self._scatter_embeds(encode_output, vision_srt, num_tokens_list)
        # Every media span is a run of the same <|media_pad|> id, so prefix cache
        # would share KV between different images. Rewrite each span to an
        # out-of-vocab id derived from that media's preprocessed-pixel key; native
        # clamps it back before embedding lookup and refit overwrites those rows.
        if kwargs.get("enable_mm_prefix_cache"):
            input_tokens = replace_image_spans(
                input_tokens,
                [(start, start + count - 1) for start, count in zip(vision_srt, num_tokens_list)],
                context["media_cache_keys"],
            )

        self._write_to_ksana_input(
            ksana_python_input, input_tokens, vision_srt, embeds, []
        )

    # ------------------------------------------------------------ postprocess
    def postprocess(self, **kwargs):
        return
