# Copyright 2026 Tencent Inc.  All rights reserved.
"""Stage 4 end-to-end pipeline tests for OpenAIServingBase -> KsanaOpenAIServingChat -> Ksana parsers."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from openaiapi.engine_output import EngineError, EngineOutputStream, IncrementalDetokenizer
from openaiapi.openai_adapter import OpenAIAdapter, OpenAIConfig
from openaiapi.openai_protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Function,
    Tool,
)
from openaiapi.serving_chat import KsanaOpenAIServingChat


class _FakeStatus:
    def __init__(self, ok: bool = True, msg: str = "ok"):
        self._ok = ok
        self._msg = msg

    def OK(self) -> bool:  # pylint: disable=invalid-name
        return self._ok

    def GetMessage(self) -> str:  # pylint: disable=invalid-name
        return self._msg


class _FakeOutput:
    def __init__(self, output_tokens, finish_reason=None, logprobs=None, ok: bool = True, msg: str = "ok"):
        self.output_tokens = output_tokens
        self.finish_reason = finish_reason or ["stop"] * len(output_tokens)
        self.logprobs = logprobs
        self.finish_status = _FakeStatus(ok, msg)
        self.input_tokens = [1, 2, 3]
        self.embedding_cache_hit_count = 0
        self.matched_stop = [None] * len(output_tokens)
        self.timing_metrics = None


class _FakeStream:
    def __init__(self, snapshots):
        self._snapshots = list(snapshots)
        self.aborted = False

    def abort(self):
        self.aborted = True

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for snap in self._snapshots:
            yield snap


class _FakeModel:
    def __init__(self, non_stream_output=None, stream_snapshots=None):
        self._non_stream_output = non_stream_output
        self._stream_snapshots = stream_snapshots
        self.requests = []

    async def generate(self, request_dict=None, req_ctx=None, streamer=False):
        self.requests.append((request_dict, streamer))
        if streamer:
            return _FakeStatus(True), _FakeStream(self._stream_snapshots), None
        return _FakeStatus(True), self._non_stream_output, None


class _Utf8Tokenizer:
    eos_token_id = 2
    eos_token = "</s>"
    all_special_tokens = ["</s>"]

    def __init__(self):
        self._id_to_bytes = {
            10: b"\xe4\xb8",
            11: b"\xad\xe6\x96",
            12: b"\x87",
            13: b"hello ",
            14: b"world",
            15: "<｜end▁of▁sentence｜>".encode("utf-8"),
            16: b"<think>",
            17: b"</think>",
            18: b'<tool_call>\n{"name": "get_weather", "arguments": {"city": "SZ"}}\n</tool_call>',
            19: b'{"answer": 42}',
            20: b"<tool_call>",
            21: b"</tool_call>",
        }
        self._bytes_to_id = {v: k for k, v in self._id_to_bytes.items()}
        self.vocab = {"<think>": 16, "</think>": 17, "<tool_call>": 20, "</tool_call>": 21, "</s>": 2}

    def get_vocab(self):
        return self.vocab

    def encode(self, text, add_special_tokens=False):
        out = []
        raw = text.encode("utf-8")
        # Simple greedy scan for known tokens, fallback byte-by-byte
        i = 0
        while i < len(raw):
            matched = False
            for tok_bytes, tid in sorted(self._bytes_to_id.items(), key=lambda kv: -len(kv[0])):
                if raw[i:].startswith(tok_bytes):
                    out.append(tid)
                    i += len(tok_bytes)
                    matched = True
                    break
            if not matched:
                out.append(1000 + raw[i])
                i += 1
        return out

    def decode(self, token_ids, skip_special_tokens=True, spaces_between_special_tokens=True):
        buf = bytearray()
        for tid in token_ids:
            if tid in self._id_to_bytes:
                buf.extend(self._id_to_bytes[tid])
            elif tid >= 1000:
                buf.append(tid - 1000)
        return buf.decode("utf-8", errors="replace")

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=True, **kwargs):
        return "PROMPT"


def _weather_tools():
    return [
        Tool(
            type="function",
            function=Function(
                name="get_weather",
                description="Get weather",
                parameters={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            ),
        )
    ]


@pytest.mark.asyncio
async def test_engine_output_stream_and_incremental_detokenizer_utf8():
    tok = _Utf8Tokenizer()
    detok = IncrementalDetokenizer(tok, skip_special_tokens=True)
    stream = EngineOutputStream(
        _FakeStream([
            _FakeOutput([[10]]),
            _FakeOutput([[10, 11]]),
            _FakeOutput([[10, 11]]),  # duplicate snapshot produces no token delta
            _FakeOutput([[10, 11, 12]], finish_reason=["stop"]),
        ]),
        streaming=True,
        num_choices=1,
    )
    decoded = []
    finish_reasons = []
    async for delta in stream:
        if delta.token_ids:
            decoded.append(detok.decode(delta.token_ids))
        if delta.finish_reason is not None:
            decoded.append(detok.flush())
            finish_reasons.append(delta.finish_reason)
    assert "".join(decoded) == "中文"
    assert finish_reasons == ["stop"]

    err_stream = EngineOutputStream(
        _FakeStream([_FakeOutput([[]], ok=False, msg="oom")]),
        streaming=True,
        num_choices=1,
    )
    with pytest.raises(EngineError, match="oom"):
        async for _ in err_stream:
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_adapter_chat_completions_uses_handle_request_ksana_qwen3_parsers(stream):
    tok = _Utf8Tokenizer()
    full_ids = [16, 13, 17, 18]
    model = _FakeModel(
        non_stream_output=_FakeOutput([full_ids], finish_reason=["stop"]),
        stream_snapshots=[
            _FakeOutput([full_ids[:k]], finish_reason=["stop" if k == len(full_ids) else None])
            for k in range(1, len(full_ids) + 1)
        ],
    )
    server = SimpleNamespace(
        tokenizer=tok,
        model=model,
        engine_args=SimpleNamespace(trust_remote_code=True, model_type="qwen3", max_token_len=1024),
    )
    cfg = OpenAIConfig(
        default_model_name="qwen3-test",
        reasoning_parser="qwen3",
        tool_call_parser="hermes",
        enable_auto_tool_choice=True,
    )
    adapter = OpenAIAdapter(server, cfg, chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}")
    req = ChatCompletionRequest(
        model="qwen3-test",
        messages=[{"role": "user", "content": "weather in SZ?"}],
        tools=_weather_tools(),
        tool_choice="auto",
        stream=stream,
    )
    resp = await adapter.chat_completions(req, None)
    if not stream:
        body = json.loads(resp.body)
        choice = body["choices"][0]
        assert choice["message"]["reasoning_content"] == "hello "
        assert choice["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"city": "SZ"}
        assert choice["finish_reason"] == "tool_calls"
    else:
        reasoning, args, name, finish = [], [], None, None
        async for raw in resp.body_iterator:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            for line in raw.splitlines():
                if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                    continue
                payload = json.loads(line[len("data: "):])
                ch = payload["choices"][0]
                if ch["finish_reason"] is not None:
                    finish = ch["finish_reason"]
                delta = ch["delta"]
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                for tc in delta.get("tool_calls") or []:
                    if tc.get("function", {}).get("name"):
                        name = tc["function"]["name"]
                    if tc.get("function", {}).get("arguments"):
                        args.append(tc["function"]["arguments"])
        assert "".join(reasoning) == "hello "
        assert name == "get_weather"
        assert json.loads("".join(args)) == {"city": "SZ"}
        assert finish == "tool_calls"


@pytest.mark.asyncio
async def test_serving_chat_json_array_required_and_parallel_tool_calls_false():
    tok = _Utf8Tokenizer()
    json_arr = tok.encode(
        '[{"name": "get_weather", "parameters": {"city": "BJ"}}, '
        '{"name": "get_weather", "parameters": {"city": "SH"}}]'
    )
    model = _FakeModel(non_stream_output=_FakeOutput([json_arr], finish_reason=["stop"]))
    server = SimpleNamespace(
        tokenizer=tok,
        model=model,
        engine_args=SimpleNamespace(trust_remote_code=True, model_type="qwen3", max_token_len=1024),
    )
    serving = KsanaOpenAIServingChat(
        server,
        OpenAIConfig(default_model_name="qwen3-test", enable_auto_tool_choice=True),
        chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}",
    )
    req = ChatCompletionRequest(
        model="qwen3-test",
        messages=[{"role": "user", "content": "weather"}],
        tools=_weather_tools(),
        tool_choice="required",
        parallel_tool_calls=False,
        stream=False,
    )
    if True:
        resp = await serving.create_chat_completion(req)
    assert isinstance(resp, ChatCompletionResponse)
    tcs = resp.choices[0].message.tool_calls
    assert len(tcs) == 1
    assert json.loads(tcs[0].function.arguments) == {"city": "BJ"}
    assert resp.choices[0].finish_reason == "tool_calls"


_V41_MODEL_DIR = "/data1/models/DeepSeek-V41Flash1017"


@pytest.mark.skipif(
    not os.path.exists(os.path.join(_V41_MODEL_DIR, "tokenizer.json")),
    reason="DeepSeek-V41Flash1017 local tokenizer unavailable",
)
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_deepseek_recipe_serving_chat_filters_trailing_eos_and_parses_dsml(stream):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(_V41_MODEL_DIR, trust_remote_code=True)
    # Build real DeepSeek V4.1 token output with thinking + DSML tool call + trailing EOS token id
    sample_text = (
        "check weather</think>"
        "Let me check."
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="get_weather">\n'
        '<｜DSML｜parameter name="city" string="true">Shenzhen</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls>"
    )
    ids = tok.encode(sample_text, add_special_tokens=False) + [tok.eos_token_id]

    if stream:
        snapshots = [_FakeOutput([ids[:k]], finish_reason=["stop" if k == len(ids) else None])
                     for k in range(1, len(ids) + 1)]
        model = _FakeModel(stream_snapshots=snapshots)
    else:
        model = _FakeModel(non_stream_output=_FakeOutput([ids], finish_reason=["stop"]))

    server = SimpleNamespace(
        tokenizer=tok,
        model=model,
        engine_args=SimpleNamespace(trust_remote_code=True, model_type="deepseek_v41", max_token_len=4096),
    )
    cfg = OpenAIConfig(
        default_model_name="dsv41",
        reasoning_parser="deepseek_v41",
        tool_call_parser="deepseek_v41",
        enable_auto_tool_choice=True,
    )
    serving = KsanaOpenAIServingChat(server, cfg)
    assert serving._get_encoding_adapter() is not None
    assert serving._encoding_output() is not None

    req = ChatCompletionRequest(
        model="dsv41",
        messages=[{"role": "user", "content": "weather in Shenzhen"}],
        tools=_weather_tools(),
        tool_choice="auto",
        chat_template_kwargs={"thinking": True},
        stream=stream,
    )
    result = await serving.create_chat_completion(req)
    if not stream:
        assert isinstance(result, ChatCompletionResponse)
        msg = result.choices[0].message
        assert msg.reasoning_content == "check weather"
        assert msg.content == "Let me check."
        assert "<｜end▁of▁sentence｜>" not in (msg.content or "")
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0].function.name == "get_weather"
        assert json.loads(msg.tool_calls[0].function.arguments) == {"city": "Shenzhen"}
        assert result.choices[0].finish_reason == "tool_calls"
    else:
        reasoning, content, args_by_idx, names_by_idx, finish = [], [], {}, {}, None
        async for raw in result:
            if not raw.startswith("data: ") or raw.strip() == "data: [DONE]":
                continue
            payload = json.loads(raw[len("data: "):])
            ch = payload["choices"][0]
            if ch["finish_reason"] is not None:
                finish = ch["finish_reason"]
            delta = ch["delta"]
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            if delta.get("content"):
                content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                idx = tc["index"]
                if tc.get("function", {}).get("name"):
                    names_by_idx[idx] = tc["function"]["name"]
                if tc.get("function", {}).get("arguments"):
                    args_by_idx[idx] = args_by_idx.get(idx, "") + tc["function"]["arguments"]
        full_content = "".join(content)
        assert "".join(reasoning) == "check weather"
        assert full_content == "Let me check."
        assert "<｜end▁of▁sentence｜>" not in full_content
        assert names_by_idx == {0: "get_weather"}
        assert json.loads(args_by_idx[0]) == {"city": "Shenzhen"}
        assert finish == "tool_calls"


@pytest.mark.skipif(
    not os.path.exists(os.path.join(_V41_MODEL_DIR, "tokenizer.json")),
    reason="DeepSeek-V41Flash1017 local tokenizer unavailable",
)
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("use_tools_none", [False, True])
async def test_dsv41_recipe_strips_trailing_eos_without_auto_tool_choice(
    stream, use_tools_none
):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(_V41_MODEL_DIR, trust_remote_code=True)
    ids = tok.encode("step</think>answer", add_special_tokens=False) + [tok.eos_token_id]

    if stream:
        snapshots = [
            _FakeOutput([ids[:k]], finish_reason=["stop" if k == len(ids) else None])
            for k in range(1, len(ids) + 1)
        ]
        model = _FakeModel(stream_snapshots=snapshots)
    else:
        model = _FakeModel(non_stream_output=_FakeOutput([ids], finish_reason=["stop"]))

    server = SimpleNamespace(
        tokenizer=tok,
        model=model,
        engine_args=SimpleNamespace(trust_remote_code=True, model_type="deepseek_v41", max_token_len=4096),
    )
    cfg = OpenAIConfig(
        default_model_name="dsv41",
        reasoning_parser="deepseek_v41",
        tool_call_parser="deepseek_v41",
        enable_auto_tool_choice=True,
    )
    serving = KsanaOpenAIServingChat(server, cfg)
    kwargs = {"tools": _weather_tools(), "tool_choice": "none"} if use_tools_none else {}
    req = ChatCompletionRequest(
        model="dsv41",
        messages=[{"role": "user", "content": "hello"}],
        chat_template_kwargs={"thinking": True},
        stream=stream,
        **kwargs,
    )
    result = await serving.create_chat_completion(req)
    if not stream:
        assert isinstance(result, ChatCompletionResponse)
        msg = result.choices[0].message
        assert msg.reasoning_content == "step"
        assert msg.content == "answer"
        assert "tool_calls" not in msg.model_dump(exclude_none=True)
        assert "<｜end▁of▁sentence｜>" not in (msg.content or "")
    else:
        reasoning, content, finish = [], [], None
        async for raw in result:
            if not raw.startswith("data: ") or raw.strip() == "data: [DONE]":
                continue
            ch = json.loads(raw[len("data: "):])["choices"][0]
            if ch["finish_reason"] is not None:
                finish = ch["finish_reason"]
            delta = ch["delta"]
            assert "tool_calls" not in delta
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            if delta.get("content"):
                content.append(delta["content"])
        assert "".join(reasoning) == "step"
        assert "".join(content) == "answer"
        assert "<｜end▁of▁sentence｜>" not in "".join(content)
        assert finish == "stop"


class _SpecialEosTokenizer(_Utf8Tokenizer):
    eos_token_id = 15
    eos_token = "<｜end▁of▁sentence｜>"
    all_special_tokens = ["</s>", "<｜end▁of▁sentence｜>"]

    def __init__(self):
        super().__init__()
        self.vocab["<｜end▁of▁sentence｜>"] = 15

    def decode(
        self,
        token_ids,
        skip_special_tokens=True,
        spaces_between_special_tokens=True,
    ):
        del spaces_between_special_tokens
        filtered = [
            tid for tid in token_ids if not (skip_special_tokens and tid == 15)
        ]
        return super().decode(filtered, skip_special_tokens=skip_special_tokens)


class _FakeRecipeEncodingOutput:
    def __init__(self, tok: _SpecialEosTokenizer):
        self._tok = tok
        self.called = False

    def new_output_parser(self, request, *, parse_tool_calls: bool):
        del request, parse_tool_calls
        self.called = True
        return SimpleNamespace(tokens=[])

    def parse_chat_response(self, *, request, output_ids, finish_reason, **_kwargs):
        self.called = True
        del request
        text = self._tok.decode(output_ids, skip_special_tokens=True)
        return None, text, [], finish_reason

    def parse_stream_delta(
        self, parser, token_ids, *, request, finish_reason=None, **_kwargs
    ):
        from openaiapi.openai_protocol import DeltaMessage

        self.called = True
        del request, finish_reason
        parser.tokens.extend(token_ids)
        piece = self._tok.decode(token_ids, skip_special_tokens=True)
        if not piece:
            return None, False
        return DeltaMessage(content=piece), False


async def _collect_stream_content(result):
    chunks, finish = [], None
    async for raw in result:
        if not raw.startswith("data: ") or raw.strip() == "data: [DONE]":
            continue
        ch = json.loads(raw[len("data: "):])["choices"][0]
        if ch["finish_reason"] is not None:
            finish = ch["finish_reason"]
        delta = ch["delta"]
        if delta.get("content"):
            chunks.append(delta["content"])
    return "".join(chunks), finish


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("no_stop_trim", [False, True])
async def test_deepseek_v4_trailing_eos_controlled_only_by_no_stop_trim(
    stream, no_stop_trim
):
    """Ksana parser alignment: skip_special_tokens=False does not keep trailing EOS without no_stop_trim."""
    tok = _SpecialEosTokenizer()
    ids = [13, 14, 15]
    if stream:
        snapshots = [
            _FakeOutput([ids[:k]], finish_reason=["stop" if k == len(ids) else None])
            for k in range(1, len(ids) + 1)
        ]
        model = _FakeModel(stream_snapshots=snapshots)
    else:
        model = _FakeModel(non_stream_output=_FakeOutput([ids], finish_reason=["stop"]))

    server = SimpleNamespace(
        tokenizer=tok,
        model=model,
        engine_args=SimpleNamespace(
            trust_remote_code=True, model_type="deepseek_v4", max_token_len=4096
        ),
    )
    cfg = OpenAIConfig(
        default_model_name="dsv4",
        reasoning_parser="deepseek_v4",
        tool_call_parser="deepseek_v4",
        enable_auto_tool_choice=True,
    )
    serving = KsanaOpenAIServingChat(
        server,
        cfg,
        chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}",
    )
    req = ChatCompletionRequest(
        model="dsv4",
        messages=[{"role": "user", "content": "hello"}],
        skip_special_tokens=False,
        no_stop_trim=no_stop_trim,
        stream=stream,
    )
    result = await serving.create_chat_completion(req)
    expected = "hello world<｜end▁of▁sentence｜>" if no_stop_trim else "hello world"
    if not stream:
        assert isinstance(result, ChatCompletionResponse)
        assert result.choices[0].message.content == expected
    else:
        content, finish = await _collect_stream_content(result)
        assert content == expected
        assert finish == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_deepseek_v4_skip_special_tokens_false_still_uses_recipe_output(
    stream,
):
    """Ksana parser alignment: skip_special_tokens=False does not bypass DeepSeekRecipe output."""
    tok = _SpecialEosTokenizer()
    ids = [13, 14, 15]
    if stream:
        snapshots = [
            _FakeOutput([ids[:k]], finish_reason=["stop" if k == len(ids) else None])
            for k in range(1, len(ids) + 1)
        ]
        model = _FakeModel(stream_snapshots=snapshots)
    else:
        model = _FakeModel(non_stream_output=_FakeOutput([ids], finish_reason=["stop"]))
    server = SimpleNamespace(
        tokenizer=tok,
        model=model,
        engine_args=SimpleNamespace(
            trust_remote_code=True, model_type="deepseek_v4", max_token_len=4096
        ),
    )
    cfg = OpenAIConfig(
        default_model_name="dsv4",
        reasoning_parser="deepseek_v4",
        tool_call_parser="deepseek_v4",
        enable_auto_tool_choice=True,
    )
    serving = KsanaOpenAIServingChat(
        server,
        cfg,
        chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}",
    )
    fake_recipe_output = _FakeRecipeEncodingOutput(tok)
    serving._encoding_output = lambda: fake_recipe_output
    req = ChatCompletionRequest(
        model="dsv4",
        messages=[{"role": "user", "content": "hello"}],
        skip_special_tokens=False,
        stream=stream,
    )
    res = await serving.create_chat_completion(req)
    if not stream:
        msg = res.choices[0].message.model_dump(exclude_none=True)
        assert msg == {"role": "assistant", "content": "hello world"}
    else:
        content, _ = await _collect_stream_content(res)
        assert content == "hello world"
    assert fake_recipe_output.called
