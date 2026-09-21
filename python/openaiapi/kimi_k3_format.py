# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tencent Inc. All rights reserved.
"""Kimi-K3 XTML text helpers shared by reasoning and tool parsers.

Adapted from SGLang's kimik3_format.py at
https://github.com/sgl-project/sglang/blob/1fdd6c89214d5c2f8a3529867b29de996ceb3237/python/sglang/srt/function_call/kimik3_format.py
"""

import re
from collections.abc import Sequence

THINK_OPEN = "<|open|>think<|sep|>"
THINK_CLOSE = "<|close|>think<|sep|>"
RESPONSE_OPEN = "<|open|>response<|sep|>"
RESPONSE_CLOSE = "<|close|>response<|sep|>"
TOOLS_OPEN = "<|open|>tools<|sep|>"
TOOLS_CLOSE = "<|close|>tools<|sep|>"
MESSAGE_CLOSE = "<|close|>message<|sep|>"
END_OF_MSG = "<|end_of_msg|>"
CONTENT_MARKERS = (RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE, END_OF_MSG)

# Keep the whitespace tolerance of Ksana's original XTML parsers. Only complete
# channel headers are normalized; argument text and attributes remain untouched.
_CHANNEL_RE = re.compile(r"(<\|(?:open|close)\|>)\s*(think|response|tools|message)\s*<\|sep\|>")


def normalize_channel_markers(text: str) -> str:
    return _CHANNEL_RE.sub(lambda match: f"{match[1]}{match[2]}<|sep|>", text)


def partial_suffix_len(text: str, markers: Sequence[str]) -> int:
    best = 0
    for marker in markers:
        for length in range(min(len(marker) - 1, len(text)), best, -1):
            if text.endswith(marker[:length]):
                best = length
                break
    # A header with spaces can be split before its separator as well.
    start = max(text.rfind("<|open|>"), text.rfind("<|close|>"))
    if start != -1:
        control, _, tail = text[start:].partition(">")
        compact = re.sub(r"\s+", "", tail)
        for marker in markers:
            if marker.startswith(control + ">"):
                header = marker.split(">", 1)[1]
                if header.startswith(compact) and header != compact:
                    best = max(best, len(text) - start)
    return best


def strip_partial_marker_suffix(text: str) -> str:
    # At EOS retain a literal '<', but drop an incomplete XTML control/header.
    markers = (THINK_OPEN, THINK_CLOSE, TOOLS_OPEN, TOOLS_CLOSE, *CONTENT_MARKERS)
    holdback = partial_suffix_len(text, markers)
    if holdback and text[-holdback:].startswith("<|"):
        return text[:-holdback]
    return text


def strip_response_wrappers(text: str) -> str:
    text = normalize_channel_markers(text)
    open_idx = text.find(RESPONSE_OPEN)
    if open_idx != -1:
        text = text[open_idx + len(RESPONSE_OPEN):]
        close_idx = text.find(RESPONSE_CLOSE)
        if close_idx != -1:
            text = text[:close_idx]
    for marker in CONTENT_MARKERS:
        text = text.replace(marker, "")
    return strip_partial_marker_suffix(text)
