# Copyright 2026 Tencent Inc. All rights reserved.
#
# ==============================================================================
"""Image content hash and out-of-vocab pad ids for multimodal prefix cache.

The hash is taken from the raw image bytes held before resize / ViT. Its OOV words
are written into the request token list so PrefixCacheManager can tell images
apart. Embedding lookup clamps these ids separately and must not see this module.
"""

import base64
import binascii
import hashlib
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
from urllib.error import URLError
from urllib.request import urlopen

from utilize.image_proxy import image_proxy_urlopen

# 起点取 2^30。加上最多 2^30-1 的哈希后正好是有符号 32 位最大值，词表只要小于这个起点就不会撞号。
MM_PAD_SHIFT_VALUE = 1 << 30
_MM_PAD_MOD = 1 << 30


class MmPrefixCacheError(RuntimeError):
    """Prefix-cache identity could not be built. The request must not be queued."""


def content_hash_from_bytes(data: bytes) -> int:
    """SHA-256 of raw media bytes, first 8 bytes as an unsigned big-endian int."""
    if not data:
        raise MmPrefixCacheError("media content is empty")
    digest = hashlib.sha256(data).digest()[:8]
    return int.from_bytes(digest, byteorder="big", signed=False)


def pad_values(content_hash: int, count: int) -> List[int]:
    """Repeat the three 30-bit words of SHA64 inside signed-int32 OOV ids.

    Reset the sequence at each image. Even hashes with equal low 30 bits remain
    distinct once a span contains three tokens, without producing negative ids.
    """
    if not 0 <= content_hash < (1 << 64):
        raise MmPrefixCacheError("content hash must be an unsigned 64-bit integer")
    if count < 0:
        raise MmPrefixCacheError("image token count must be non-negative")
    words = [MM_PAD_SHIFT_VALUE | ((content_hash >> shift) & (_MM_PAD_MOD - 1))
             for shift in (0, 30, 60)]
    return (words * ((count + 2) // 3))[:count]


def read_image_content_bytes(ele: dict) -> bytes:
    """Bytes of one image or video as the preprocess sees it, before resize or ViT."""
    media = ele.get("image")
    if media is None:
        media = ele.get("image_url")
    if media is None:
        media = ele.get("video")
    if media is None:
        media = ele.get("video_url")
    if isinstance(media, dict):
        media = media.get("url") or media.get("image") or media.get("video")
    if isinstance(media, bytes):
        return media
    if not isinstance(media, str) or not media:
        raise MmPrefixCacheError("media content is not raw bytes or a path/url")
    if media.startswith("data:"):
        try:
            payload = media.split(",", 1)[1]
            return base64.b64decode(payload, validate=False)
        except (IndexError, binascii.Error) as exc:
            raise MmPrefixCacheError("data-url media could not be decoded") from exc
    if media.startswith(("http://", "https://")):
        try:
            if ele.get("image") is not None or ele.get("image_url") is not None:
                response = image_proxy_urlopen(media, timeout=10, default_open=urlopen)
            else:
                response = urlopen(media, timeout=10)
            with response as resp:
                return resp.read()
        except (OSError, URLError) as exc:
            raise MmPrefixCacheError("media url could not be read") from exc
    path = media[7:] if media.startswith("file://") else media
    try:
        return Path(path).read_bytes()
    except OSError as exc:
        raise MmPrefixCacheError(f"media file could not be read: {path}") from exc


def hash_image_vision_infos(image_vision_infos: Sequence[dict]) -> List[int]:
    """One content hash per image or video, in vision-info order."""
    return [content_hash_from_bytes(read_image_content_bytes(ele)) for ele in image_vision_infos]


def image_token_spans(
    input_tokens: Sequence[int],
    vision_srt: Sequence[int],
    vision_end: Sequence[int],
    image_token_id: int,
) -> List[Tuple[int, int]]:
    """Closed spans whose first token is this modality's placeholder."""
    spans = []
    for start, end in zip(vision_srt, vision_end):
        if 0 <= start < len(input_tokens) and input_tokens[start] == image_token_id:
            spans.append((start, end))
    return spans


def replace_image_spans(
    input_tokens: Sequence[int],
    spans: Sequence[Tuple[int, int]],
    hashes: Optional[Sequence[Optional[int]]],
) -> List[int]:
    """Fill each image span with its SHA64 words. Text tokens are copied through."""
    if hashes is None or len(spans) != len(hashes):
        raise MmPrefixCacheError("content hash count does not match image spans")
    out = list(input_tokens)
    for (start, end), content_hash in zip(spans, hashes):
        if content_hash is None:
            raise MmPrefixCacheError("missing content hash for an image span")
        if start < 0 or end >= len(out) or start > end:
            raise MmPrefixCacheError("image span is outside the token list")
        out[start: end + 1] = pad_values(content_hash, end - start + 1)
    return out


def maybe_replace_image_prefix(
    enabled: bool,
    input_tokens: Sequence[int],
    vision_srt: Sequence[int],
    vision_end: Sequence[int],
    image_token_id: int,
    hashes: Optional[Sequence[Optional[int]]],
) -> List[int]:
    """Replace image placeholders when prefix cache is on. Off leaves the token list unchanged."""
    if not enabled:
        return list(input_tokens)
    spans = image_token_spans(input_tokens, vision_srt, vision_end, image_token_id)
    if not spans:
        return list(input_tokens)
    return replace_image_spans(input_tokens, spans, hashes)


def should_reraise_preprocess_error(exc: BaseException) -> bool:
    """True when a preprocess failure must abort the request instead of being logged.

    插件和 ksana_llm 可能各加载一份本模块，isinstance 对不上另一份里的异常类。
    """
    return isinstance(exc, MmPrefixCacheError) or type(exc).__name__ == "MmPrefixCacheError"
