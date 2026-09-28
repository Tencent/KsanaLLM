# pylint: disable=broad-except
# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""DeepSeek-V4.1 multimodal Torch plugin."""

import hashlib
import json
import os
import sys
from types import SimpleNamespace
from typing import Dict, List, Optional

import torch
from safetensors import safe_open

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
grandparent_dir = os.path.abspath(os.path.join(parent_dir, os.pardir))
for path in (current_dir, parent_dir, grandparent_dir):
    if path not in sys.path:
        sys.path.append(path)

from image_processing import (  # noqa: E402
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    image_token_types,
    load_image,
    load_image_bytes,
)
from mm_prefix_cache import (  # noqa: E402
    content_hash_from_bytes,
    maybe_replace_image_prefix,
)
from modeling import DeepSeekV41VisionEncoder  # noqa: E402
from plugin_utils import free_cache  # noqa: E402
from ksana_encoder.encoder_client import EncoderClient  # noqa: E402


TIMING_KEYS = (
    "encoder_send_time",
    "encoder_queue_time",
    "encoder_encode_time",
    "encoder_recv_time",
)


def _namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_namespace(item) for item in value]
    return value


def _checkpoint_files(model_path: str, suffix: str) -> List[str]:
    """Checkpoint files with `suffix`, skipping hidden entries.

    HuggingFace downloads leave hidden md5 sidecars next to every real shard
    (`.etag.model-00001-of-00048.safetensors`, ~38 bytes of quoted hex). They share the
    `.safetensors` suffix, so opening one as a safetensors blob makes the loader read the text
    as a header length and fail with "Error while deserializing header: header too large".
    """
    return sorted(
        name
        for name in os.listdir(model_path)
        if name.endswith(suffix) and not name.startswith(".")
    )


def _load_vision_state_dict(
    model_path: str, include_encoder: bool = True
) -> Dict[str, torch.Tensor]:
    wanted_prefixes = ("vision.", "aligner.") if include_encoder else ()
    wanted_names = {"image_start", "image_end", "image_newline"}
    state_dict = {}

    index_files = _checkpoint_files(model_path, ".index.json")
    if index_files:
        # Merge every index so sharded or split checkpoints resolve the same way.
        selected: Optional[Dict[str, str]] = {}
        for index_name in index_files:
            with open(
                os.path.join(model_path, index_name), "r", encoding="utf-8"
            ) as index_file:
                weight_map = json.load(index_file).get("weight_map", {})
            for name, filename in weight_map.items():
                if name.startswith(wanted_prefixes) or name in wanted_names:
                    selected[name] = filename
        files = sorted(set(selected.values()))
    else:
        selected = None
        files = _checkpoint_files(model_path, ".safetensors")

    if not files:
        raise RuntimeError(
            f"No checkpoint shards found in {model_path} for the DeepSeek-V4.1 vision weights"
        )

    for filename in files:
        with safe_open(
            os.path.join(model_path, filename), framework="pt", device="cpu"
        ) as checkpoint:
            for name in checkpoint.keys():
                if selected is not None and selected.get(name) != filename:
                    continue
                if name.startswith(wanted_prefixes) or name in wanted_names:
                    state_dict[name] = checkpoint.get_tensor(name)

    if not state_dict:
        raise RuntimeError(f"No DeepSeek-V4.1 vision weights found in {model_path}")

    required = set(wanted_names)
    if include_encoder:
        required.update(
            {
                "aligner.w1.weight",
                "aligner.w2.weight",
                "vision.patch_embed.proj.weight",
                "vision.norm.weight",
            }
        )
    missing = sorted(required - set(state_dict))
    if missing:
        raise RuntimeError(
            f"DeepSeek-V4.1 vision checkpoint in {model_path} is missing weights: {missing}"
        )
    return state_dict


class KsanaPlugin:
    """Runs DeepSeek-V4.1 image preprocessing and Torch vision encoding."""

    def __init__(self):
        self.device = torch.device("cuda:0")
        self.model_path = None
        self.config = None
        self.vision_config = None
        self.mm_encoder = None
        self.using_remote_encoder = False
        self.multimodal_cache = None
        self.precision = torch.bfloat16

    def init_plugin(self, **kwargs):
        if "preprocess" not in kwargs:
            return None

        self.model_path = kwargs["model_path"]
        with open(
            os.path.join(self.model_path, "config.json"), "r", encoding="utf-8"
        ) as config_file:
            raw_config = json.load(config_file)
        self.config = _namespace(raw_config)
        self.vision_config = self.config.vision_config
        self.image_token_id = int(self.config.image_token_id)
        self.text_hidden_size = int(self.config.text_config.hidden_size)

        encoder_url = kwargs.get("encoder_url")
        self.using_remote_encoder = encoder_url is not None
        self.multimodal_cache = kwargs.get("multimodal_cache")
        vision_state_dict = _load_vision_state_dict(
            self.model_path, include_encoder=not self.using_remote_encoder
        )
        self.image_start = vision_state_dict["image_start"].to(self.precision)
        self.image_end = vision_state_dict["image_end"].to(self.precision)
        self.image_newline = vision_state_dict["image_newline"].to(self.precision)
        if self.using_remote_encoder:
            timeout = 1000 * kwargs.get("encoder_timeout", 600)
            self.mm_encoder = EncoderClient(encoder_url=encoder_url, timeout=timeout)
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("DeepSeek-V4.1 vision encoder requires CUDA")
            torch.cuda.set_device(self.device)
            model = DeepSeekV41VisionEncoder(
                self.vision_config, self.text_hidden_size
            )
            missing, unexpected = model.load_state_dict(
                vision_state_dict, strict=False
            )
            if missing or unexpected:
                raise RuntimeError(
                    "DeepSeek-V4.1 vision weight mismatch: "
                    f"missing={missing}, unexpected={unexpected}"
                )
            self.mm_encoder = model.to(device=self.device).eval()
            free_cache()

        print("[I] DeepSeek-V4.1 Torch vision plugin initialized")
        return {"plugin_trt": False}

    @staticmethod
    def _cache_key(record: dict) -> int:
        digest = hashlib.blake2b(load_image_bytes(record), digest_size=8).digest()
        return int.from_bytes(digest, byteorder="little", signed=False)

    @torch.inference_mode()
    def _local_encode(self, patches: torch.Tensor, grid: torch.Tensor):
        n_h, n_w = (int(value) for value in grid.tolist())
        features = self.mm_encoder(
            patches.to(device=self.device, dtype=self.precision), n_h, n_w
        )
        return {"embeds": features.cpu().contiguous()}

    def _encode_one(self, inputs: Dict) -> Dict:
        cache_key = inputs.get("mm_item_key")
        use_cache = cache_key is not None and self.multimodal_cache is not None
        if use_cache:
            cached = self.multimodal_cache.get(cache_key)
            if cached is not None:
                return cached

        if self.using_remote_encoder:
            result = self.mm_encoder(
                {"patches": inputs["patches"], "grid": inputs["grid"]}
            )
        else:
            result = self._local_encode(inputs["patches"], inputs["grid"])
        if result is None or "embeds" not in result:
            raise RuntimeError("DeepSeek-V4.1 vision encoder returned no embeddings")
        if use_cache:
            self.multimodal_cache.put(cache_key, {"embeds": result["embeds"]})
        return result

    def encode(self, inputs: Dict, on_intermediate_ready=None) -> Dict:
        del on_intermediate_ready
        if "patches" in inputs:
            return self._encode_one(inputs)

        patches = inputs.get("image_patches", [])
        grids = inputs.get("image_grids")
        keys = inputs.get("mm_item_keys", [None] * len(patches))
        if grids is None or len(patches) != grids.shape[0]:
            raise ValueError("Image patches and grids have different lengths")

        outputs: List[torch.Tensor] = []
        timings = {}
        for index, image_patches in enumerate(patches):
            result = self._encode_one(
                {
                    "patches": image_patches,
                    "grid": grids[index],
                    "mm_item_key": keys[index],
                }
            )
            outputs.append(result["embeds"].cpu().contiguous())
            for key in TIMING_KEYS:
                if key in result:
                    timings[key] = timings.get(key, 0) + result[key]
        return {"image_embeds": outputs, **timings}

    def preprocess_before_encode(self, **kwargs):
        prompt_tokens = list(kwargs["ksana_python_input"].input_tokens)
        multimodal_data = kwargs.get("multimodal_data") or {}
        images = multimodal_data.get("images", [])
        if not images:
            return {}, None
        if not prompt_tokens:
            raise ValueError(
                "DeepSeek-V4.1 multimodal plugin received images without encoded prompt tokens"
            )
        placeholder_count = sum(
            token == self.image_token_id for token in prompt_tokens
        )
        if placeholder_count != len(images):
            raise ValueError(
                f"Found {placeholder_count} image placeholders but got {len(images)} images"
            )

        cache_enabled = bool(kwargs.get("enable_mm_prefix_cache"))
        expanded_tokens = []
        image_inputs = []
        image_iter = iter(images)
        for token in prompt_tokens:
            if token != self.image_token_id:
                expanded_tokens.append(token)
                continue
            record = next(image_iter)
            image_record = record
            content_hash = None
            if cache_enabled:
                # 哈希用 resize / ViT 之前的原始字节，后续解码复用同一份，避免 URL 再拉一次。
                raw = load_image_bytes(record)
                content_hash = content_hash_from_bytes(raw)
                image_record = {"data": raw}
            patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image(
                image_record, self.vision_config
            )
            types = image_token_types(n_llm_h, n_llm_w)
            image_inputs.append(
                {
                    "start": len(expanded_tokens),
                    "types": types,
                    "n_llm_h": n_llm_h,
                    "n_llm_w": n_llm_w,
                    "content_hash": content_hash,
                }
            )
            expanded_tokens.extend([self.image_token_id] * types.numel())
            image_inputs[-1]["patches"] = patches
            image_inputs[-1]["grid"] = [n_vit_h, n_vit_w]
            # 开 prefix cache 时原始字节已经读过，视觉 embedding cache 复用同一份。
            if cache_enabled:
                image_inputs[-1]["cache_key"] = self._cache_key({"data": raw})
            else:
                image_inputs[-1]["cache_key"] = self._cache_key(record)

        encode_input = {
            "image_patches": [item.pop("patches") for item in image_inputs],
            "image_grids": torch.tensor(
                [item.pop("grid") for item in image_inputs], dtype=torch.int64
            ),
            "mm_item_keys": [item.pop("cache_key") for item in image_inputs],
        }
        context = {"input_tokens": expanded_tokens, "images": image_inputs}
        return encode_input, context

    def preprocess_after_encode(self, encode_output, context, **kwargs):
        if context is None:
            return
        features = encode_output.get("image_embeds", [])
        images = context["images"]
        if len(features) != len(images):
            raise ValueError(
                f"Encoder returned {len(features)} images, expected {len(images)}"
            )

        spans = []
        positions = []
        image_start = self.image_start
        image_end = self.image_end
        image_newline = self.image_newline

        for index, (feature, metadata) in enumerate(zip(features, images)):
            types = metadata["types"]
            expected_features = metadata["n_llm_h"] * metadata["n_llm_w"]
            if feature.ndim != 2 or feature.shape != (
                expected_features,
                self.text_hidden_size,
            ):
                raise ValueError(
                    f"Image {index} feature shape {tuple(feature.shape)} does not match "
                    f"({expected_features}, {self.text_hidden_size})"
                )
            span = torch.empty(
                (types.numel(), self.text_hidden_size), dtype=self.precision
            )
            span[types == IMAGE_START] = image_start.to(self.precision)
            span[types == IMAGE] = feature.to(self.precision)
            span[types == IMAGE_NEW_LINE] = image_newline.to(self.precision)
            span[types == IMAGE_END] = image_end.to(self.precision)
            spans.append(span.contiguous())
            positions.append(metadata["start"])

        ksana_input = kwargs["ksana_python_input"]
        input_tokens = context["input_tokens"]
        if kwargs.get("enable_mm_prefix_cache"):
            starts = []
            ends = []
            hashes = []
            for metadata in images:
                token_count = int(metadata["types"].numel())
                start = metadata["start"]
                starts.append(start)
                ends.append(start + token_count - 1)
                hashes.append(metadata.get("content_hash"))
            # refit 仍按展开前记下的绝对起点覆盖视觉向量，这里只改匹配用的 token id。
            input_tokens = maybe_replace_image_prefix(
                True, input_tokens, starts, ends, self.image_token_id, hashes
            )
        ksana_input.input_tokens = input_tokens
        ksana_input.input_refit_embedding.pos = positions
        ksana_input.input_refit_embedding.embedding_tensors = spans
        ksana_input.input_refit_embedding.additional_tensors = []

    def preprocess(self, **kwargs):
        encode_input, context = self.preprocess_before_encode(**kwargs)
        if context is None:
            return
        output = self.encode(encode_input)
        self.preprocess_after_encode(output, context, **kwargs)

    def postprocess(self, **kwargs):
        del kwargs
        return None
