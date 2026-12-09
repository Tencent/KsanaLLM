import re
from typing import Sequence

THINK_OPEN = "<|open|>think<|sep|>"
THINK_CLOSE = "<|close|>think<|sep|>"
RESPONSE_OPEN = "<|open|>response<|sep|>"
RESPONSE_CLOSE = "<|close|>response<|sep|>"
TOOLS_OPEN = "<|open|>tools<|sep|>"
TOOLS_CLOSE = "<|close|>tools<|sep|>"
MESSAGE_CLOSE = "<|close|>message<|sep|>"
END_OF_MSG = "<|end_of_msg|>"
CALL_OPEN = "<|open|>call"
CALL_CLOSE = "<|close|>call<|sep|>"
ARGUMENT_CLOSE = "<|close|>argument<|sep|>"

_CONTENT_MARKERS = (RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE, END_OF_MSG)
_ALL_CONTROL_MARKERS = (
    THINK_OPEN,
    THINK_CLOSE,
    TOOLS_OPEN,
    TOOLS_CLOSE,
    *_CONTENT_MARKERS,
)

# Normalize complete channel headers that contain optional whitespace around the channel name,
# while leaving argument text and attributes untouched.
_CHANNEL_RE = re.compile(
    r"(<\|(?:open|close)\|>)\s*(think|response|tools|message)\s*<\|sep\|>"
)


def normalize_channel_markers(text: str) -> str:
    return _CHANNEL_RE.sub(lambda match: f"{match[1]}{match[2]}<|sep|>", text)


def partial_suffix_len(text: str, markers: Sequence[str]) -> int:
    best = 0
    for marker in markers:
        for length in range(min(len(marker) - 1, len(text)), best, -1):
            if text.endswith(marker[:length]):
                best = length
                break
    # Also hold back channel headers with whitespace before <|sep|> (e.g. "<|close|> think ").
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
    # At EOS retain a literal '<' or '<3', but drop an incomplete XTML control/header starting with '<|'.
    holdback = partial_suffix_len(text, _ALL_CONTROL_MARKERS)
    if holdback and text[-holdback:].startswith("<|"):
        return text[:-holdback]
    return text


def strip_response_wrappers(text: str) -> str:
    text = normalize_channel_markers(text)
    open_idx = text.find(RESPONSE_OPEN)
    if open_idx != -1:
        close_idx = text.find(RESPONSE_CLOSE, open_idx + len(RESPONSE_OPEN))
        if close_idx != -1:
            text = text[open_idx + len(RESPONSE_OPEN):close_idx]
        else:
            text = text[open_idx + len(RESPONSE_OPEN):]
    else:
        text = text.replace(RESPONSE_CLOSE, "")
    for marker in (MESSAGE_CLOSE, END_OF_MSG):
        text = text.replace(marker, "")
    return strip_partial_marker_suffix(text)
