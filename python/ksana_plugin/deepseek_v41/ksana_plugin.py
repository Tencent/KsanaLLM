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
from typing import Dict, List

import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
grandparent_dir = os.path.abspath(os.path.join(parent_dir, os.pardir))
for path in (current_dir, parent_dir, grandparent_dir):
    if path not in sys.path:
        sys.path.append(path)

if not __package__:
    from ksana_encoder.model import load_model_module
    __package__ = load_model_module(current_dir, 'image_processing').__package__

from ksana_encoder.encoder_client import EncoderClient  # noqa: E402
from mm_prefix_cache import content_hash_from_bytes, maybe_replace_image_prefix  # noqa: E402
from plugin_utils import free_cache  # noqa: E402

from .image_processing import (IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START, image_token_types,  # noqa: E402
                               load_image, load_image_bytes)
from .modeling import _load_vision_state_dict, load_vision_encoder  # noqa: E402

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


class KsanaPlugin:
    """Runs DeepSeek-V4.1 image preprocessing and Torch vision encoding."""

    def __init__(self):
        self.device = torch.device("cuda:0")
        self.model_path = None
        self.config = None
        self.vision_config = None
        self.mm_encoder = None
        self.using_remote_encoder = False
        self.embedding_store = None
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
        self.embedding_store = kwargs.get("embedding_store")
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
            self.mm_encoder = load_vision_encoder(
                self.vision_config, self.text_hidden_size, self.device, vision_state_dict)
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

    def _encode_one(self, inputs: Dict, target=None) -> Dict:
        if self.using_remote_encoder:
            result = self.mm_encoder(
                {"patches": inputs["patches"], "grid": inputs["grid"]}
            )
        else:
            result = self._local_encode(inputs["patches"], inputs["grid"])
        if result is None or "embeds" not in result:
            raise RuntimeError("DeepSeek-V4.1 vision encoder returned no embeddings")
        if result.get("embedding_stage") != "final":
            ratio = self.vision_config.downsample_ratio
            height, width = ((int(value) + ratio - 1) // ratio for value in inputs["grid"].tolist())
            types = image_token_types(height, width)
            feature = result["embeds"]
            span = target if target is not None else torch.empty(
                (types.numel(), self.text_hidden_size), dtype=self.precision)
            span[types == IMAGE_START] = self.image_start
            span[types == IMAGE] = feature.to(self.precision)
            span[types == IMAGE_NEW_LINE] = self.image_newline
            span[types == IMAGE_END] = self.image_end
            result = dict(result, embeds=span, embedding_stage="final")
        elif target is not None:
            target.copy_(result["embeds"])
            result = dict(result, embeds=target)
        return result

    def encode(self, inputs: Dict, on_intermediate_ready=None) -> Dict:
        del on_intermediate_ready
        single = "patches" in inputs
        patches = [inputs["patches"]] if single else inputs.get("image_patches", [])
        grids = inputs["grid"].unsqueeze(0) if single else inputs.get("image_grids")
        keys = [inputs.get("mm_item_key")] if single else inputs.get("mm_item_keys", [None] * len(patches))
        if grids is None or len(patches) != grids.shape[0]:
            raise ValueError("Image patches and grids have different lengths")

        values = [None] * len(patches)
        missing = range(len(patches))
        if self.embedding_store is not None:
            ratio = self.vision_config.downsample_ratio
            shapes = []
            for grid in grids.tolist():
                height, width = ((int(value) + ratio - 1) // ratio for value in grid)
                shapes.append((image_token_types(height, width).numel(), self.text_hidden_size))
            values, missing = self.embedding_store.acquire(keys, shapes, dtype=self.precision)
        for index in missing:
            target = values[index]["embeds"] if values[index] is not None else None
            result = self._encode_one({"patches": patches[index], "grid": grids[index]}, target)
            if values[index] is None:
                values[index] = result
            else:
                values[index].update(result)
            if self.embedding_store is not None and keys[index] is not None:
                self.embedding_store.put(
                    keys[index],
                    {key: item for key, item in values[index].items() if key not in TIMING_KEYS},
                )
        if single:
            return values[0]

        outputs: List[torch.Tensor] = []
        timings = {}
        for result in values:
            outputs.append(result["embeds"].cpu().contiguous())
            for key in TIMING_KEYS:
                if key in result:
                    timings[key] = timings.get(key, 0) + result[key]
        return {"image_embeds": outputs, "embedding_stage": "final", **timings}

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
        for index, (span, metadata) in enumerate(zip(features, images)):
            if span.ndim != 2 or span.shape != (metadata["types"].numel(), self.text_hidden_size):
                raise ValueError(f"Image {index} final embedding shape does not match its token span")
            spans.append(span)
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
