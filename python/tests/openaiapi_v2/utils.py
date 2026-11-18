# Copyright 2026 Tencent Inc.  All rights reserved.
"""Shared helpers for the Chat Completions v2 tests: tokenizers, fake engine, folding."""

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

from openaiapi.encodings import ChatEncodingManager
from openaiapi.output_parsers import ParserEventType
from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.serving_chat_v2 import KsanaOpenAIServingChatV2

FIXTURES = Path(__file__).parent / "fixtures"
EOS = "<｜end▁of▁sentence｜>"
SPECIAL_TOKENS = ("<think>", "</think>", EOS, "｜DSML｜", "<tool_call>", "</tool_call>", "<|im_end|>")

WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}}}}}


# Like the real DeepSeek and Qwen3 tokenizers, skip_special_tokens only drops end-of-turn tokens.
SKIPPED_TOKENS = (EOS, "<|im_end|>")


class FakeTokenizer:
    """One id per character; listed special tokens are single ids (like a real vocab)."""

    def __init__(self, special_tokens: Sequence[str] = SPECIAL_TOKENS):
        self._special = {token: 0x110000 + i for i, token in enumerate(special_tokens)}
        self._skipped = {self._special[token] for token in SKIPPED_TOKENS if token in self._special}
        self._by_id = {i: token for token, i in self._special.items()}
        self._pattern = re.compile("|".join(map(re.escape, special_tokens)))
        self.chat_template = None

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._special)

    def encode(self, text: str, add_special_tokens: bool = False, **_) -> List[int]:
        ids, pos = [], 0
        for match in self._pattern.finditer(text):
            ids += [ord(char) for char in text[pos:match.start()]] + [self._special[match.group()]]
            pos = match.end()
        return ids + [ord(char) for char in text[pos:]]

    def decode(self, token_ids, skip_special_tokens: bool = False, spaces_between_special_tokens: bool = True) -> str:
        del spaces_between_special_tokens
        return "".join(("" if skip_special_tokens and i in self._skipped else self._by_id[i])
                       if i in self._by_id else chr(i) for i in token_ids)


class ByteTokenizer:
    """UTF-8 bytes as ids: exercises incomplete-character handling."""

    def decode(self, token_ids, skip_special_tokens=False, spaces_between_special_tokens=True) -> str:
        return bytes(token_ids).decode("utf-8", errors="replace")

    def encode(self, text, add_special_tokens=False, **_) -> List[int]:
        return list(text.encode("utf-8"))


class Status:
    def __init__(self, ok: bool = True, message: str = ""):
        self._ok, self._message = ok, message

    def OK(self):  # pylint: disable=invalid-name
        return self._ok

    def GetMessage(self):  # pylint: disable=invalid-name
        return self._message


@dataclass
class Timing:
    preprocess_time_ms: float = 0
    waiting_time_ms: float = 0
    encoder_time_ms: float = 0
    encoder_send_time_ms: float = 0
    encoder_queue_time_ms: float = 0
    encoder_encode_time_ms: float = 0
    encoder_recv_time_ms: float = 0


def snapshot(tokens: List[List[int]], reasons=None, logprobs=None, status=None, **extra):
    return SimpleNamespace(output_tokens=tokens, finish_reasons=reasons or [""] * len(tokens),
                           logprobs=logprobs, finish_status=status or Status(), input_tokens=[1, 2, 3],
                           prefix_cache_hit_tokens=extra.get("cached", 0))


class FakeStreamingIterator:
    def __init__(self, snapshots):
        self._snapshots = list(snapshots)
        self.aborted = False

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for item in self._snapshots:
            yield item

    def abort(self):
        self.aborted = True


def cumulative_snapshots(choices: List[List[int]], step: int, reasons: Sequence[str], logprobs=None):
    """Engine-style cumulative snapshots, ``step`` tokens per choice at a time."""
    longest = max((len(c) for c in choices), default=0)
    snaps = []
    for end in range(step, longest + step, step):
        lps = [lp[:end] for lp in logprobs] if logprobs else None
        snaps.append(snapshot([c[:end] for c in choices], [""] * len(choices), lps))
    final_lps = [list(lp) for lp in logprobs] if logprobs else None
    snaps.append(snapshot([list(c) for c in choices], list(reasons), final_lps))
    return snaps


class FakeModel:
    def __init__(self, choices: List[List[int]], reasons: Sequence[str] = ("stop",), step: int = 1,
                 logprobs=None, status=None, error_at: Optional[int] = None):
        self.choices, self.reasons, self.step, self.logprobs = choices, reasons, step, logprobs
        self.status, self.error_at = status or Status(), error_at
        self.requests, self.iterators = [], []

    async def generate(self, request_dict, req_ctx=None, streamer=False):
        del req_ctx
        self.requests.append(request_dict)
        if streamer:
            snaps = cumulative_snapshots(self.choices, self.step, self.reasons, self.logprobs)
            if self.error_at is not None:
                snaps = snaps[:self.error_at] + [snapshot([[]], status=Status(False, "engine boom"))]
            iterator = FakeStreamingIterator(snaps)
            self.iterators.append(iterator)
            return self.status, iterator, Timing()
        return self.status, snapshot([list(c) for c in self.choices], list(self.reasons), self.logprobs), Timing()


def make_serving(tokenizer, model: FakeModel, *, reasoning_parser=None, tool_call_parser=None,
                 chat_encoding="auto", enable_auto_tool_choice=True) -> KsanaOpenAIServingChatV2:
    config = OpenAIConfig(reasoning_parser=reasoning_parser, tool_call_parser=tool_call_parser,
                          enable_auto_tool_choice=enable_auto_tool_choice, openai_impl="v2",
                          chat_encoding=chat_encoding)
    server = SimpleNamespace(tokenizer=tokenizer, model=model,
                             engine_args=SimpleNamespace(trust_remote_code=True, model_type=None,
                                                         max_token_len=1 << 20))
    encoding = ChatEncodingManager.create(tokenizer, server.engine_args, chat_encoding=chat_encoding,
                                          reasoning_parser=reasoning_parser, tool_call_parser=tool_call_parser,
                                          enable_auto_tool_choice=enable_auto_tool_choice)
    return KsanaOpenAIServingChatV2(server, config, encoding)


async def fake_render(request):
    """Stand-in for ``KsanaOpenAIServingChatV2.render`` when only output handling is under test."""
    return request.messages, {"prompt_token_ids": [1, 2, 3]}


def make_request(**overrides) -> ChatCompletionRequest:
    data = {"model": "ksana-llm", "messages": [{"role": "user", "content": "Weather in Paris?"}]}
    data.update(overrides)
    return ChatCompletionRequest.model_validate(data)


# ---- folding
def fold_events(events) -> dict:
    result = {"reasoning": "", "content": "", "calls": []}
    calls: Dict[int, list] = {}
    for event in events:
        if event.type is ParserEventType.REASONING_DELTA:
            result["reasoning"] += event.text
        elif event.type is ParserEventType.CONTENT_DELTA:
            result["content"] += event.text
        elif event.type is ParserEventType.TOOL_CALL_START:
            assert event.tool_index not in calls, "duplicate TOOL_CALL_START"
            calls[event.tool_index] = [event.name, "", None]
        elif event.type is ParserEventType.TOOL_CALL_ARGUMENTS_DELTA:
            calls[event.tool_index][1] += event.text
        else:
            assert calls[event.tool_index][2] is None, "duplicate TOOL_CALL_END"
            calls[event.tool_index][2] = event.complete
    result["calls"] = [tuple(calls[i]) for i in sorted(calls)]
    return result


def split_points(length: int, seed: Optional[int], step: int = 0) -> List[int]:
    """Chunk sizes covering ``length``: whole (step=0, seed=None), fixed ``step``, or random."""
    if seed is None:
        return [length] if not step else [step] * (length // step + 1)
    rng = random.Random(seed)
    return [rng.randint(1, 16) for _ in range(length)]


SPLITS = (("whole", None, 0), ("per_token", None, 1), ("every_7", None, 7), ("random_0", 0, 0), ("random_1", 1, 0))


def feed_text(parser, text: str, sizes: Sequence[int]):
    """Feed ``text`` in chunks; its marker pieces count as generated tokens (``parser.spell``)."""
    text, events, pos = parser.spell(text), [], 0
    for size in sizes:
        if pos >= len(text):
            break
        events += parser.feed(text[pos:pos + size], [])
        pos += size
    events += parser.finish()
    assert parser.finish() == [], "finish() must be idempotent"
    return events


def feed_ids(parser, tokenizer, ids: List[int], sizes: Sequence[int]):
    from openaiapi.engine_output import IncrementalDetokenizer
    decoder = IncrementalDetokenizer(tokenizer, skip_special_tokens=False, token_markers=parser.token_markers)
    events, pos = [], 0
    for size in sizes:
        if pos >= len(ids):
            break
        chunk = ids[pos:pos + size]
        events += parser.feed(decoder.decode(chunk), chunk)
        pos += size
    events += parser.finish()
    return events


def reduce_sse(chunks: List[str]) -> Dict[int, dict]:
    """Fold SSE chunks into per-choice results."""
    choices: Dict[int, dict] = {}
    for chunk in chunks:
        assert chunk.startswith("data: ") and chunk.endswith("\n\n"), chunk
        if chunk == "data: [DONE]\n\n":
            continue
        payload = json.loads(chunk[6:])
        assert "error" not in payload, payload
        for choice in payload["choices"]:
            state = choices.setdefault(choice["index"], {
                "reasoning": "", "content": "", "calls": {}, "finish_reason": None, "logprobs": []})
            assert state["finish_reason"] is None, "content after finish_reason"
            delta = choice.get("delta", {})
            state["reasoning"] += delta.get("reasoning_content") or ""
            state["content"] += delta.get("content") or ""
            for call in delta.get("tool_calls") or []:
                merged = state["calls"].setdefault(call["index"], {"id": None, "name": "", "arguments": ""})
                if "id" in call:
                    assert merged["id"] is None, "tool call id sent twice"
                    merged["id"] = call["id"]
                merged["name"] += call.get("function", {}).get("name") or ""
                merged["arguments"] += call.get("function", {}).get("arguments") or ""
            if choice.get("logprobs"):
                state["logprobs"] += [item["logprob"] for item in choice["logprobs"]["content"]]
            state["finish_reason"] = choice.get("finish_reason")
    return choices


def reduce_response(response) -> Dict[int, dict]:
    choices = {}
    for choice in response.choices:
        message = choice.message
        choices[choice.index] = {
            "reasoning": message.reasoning_content or "", "content": message.content or "",
            "calls": {i: {"id": call.id, "name": call.function.name, "arguments": call.function.arguments}
                      for i, call in enumerate(message.tool_calls or [])},
            "finish_reason": choice.finish_reason,
            "logprobs": [item.logprob for item in choice.logprobs.content] if choice.logprobs else []}
    return choices


def without_ids(choices: Dict[int, dict]) -> Dict[int, dict]:
    return {index: {**state, "calls": {i: {**call, "id": None} for i, call in state["calls"].items()}}
            for index, state in choices.items()}
