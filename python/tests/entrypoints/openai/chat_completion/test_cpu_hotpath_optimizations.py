# Copyright 2026 Tencent Inc.  All rights reserved.

"""Unit tests for OpenAI Chat API CPU hot-path optimizations and non-streaming EOS fallback."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from openaiapi.parser import jinja_template_utils as jtu
from openaiapi import sse_utils
from openaiapi.function_call import utils as fc_utils
from openaiapi.function_call.utils import Draft202012Validator
from openaiapi.openai_protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    TimesInfo,
    UsageInfo,
)
from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.request_converter import RequestConverter
from openaiapi.serving_chat import KsanaOpenAIServingChat
from .utils import (
    Output,
    Status,
    Timing,
    WEATHER_TOOL,
    make_request as _request,
    make_serving as _make_serving,
)


def test_jinja_template_ast_caches_and_guards_non_str(monkeypatch):
    """Jinja AST 解析和探测函数对同一模板命中缓存，且非 str 入参不会抛 TypeError。"""
    jtu._try_extract_ast.cache_clear()
    jtu.detect_jinja_template_content_format.cache_clear()
    jtu.jinja_template_may_reorder_tool_results.cache_clear()
    jtu.jinja_template_reads_reasoning_content.cache_clear()

    compile_calls = 0
    orig_compile = jtu.hf_chat_utils._compile_jinja_template

    def counted_compile(template):
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(template)

    monkeypatch.setattr(jtu.hf_chat_utils, "_compile_jinja_template", counted_compile)

    tmpl = (
        "{% for m in messages %}"
        "{{ m.reasoning_content or '' }}{{ m.tool_call_id or '' }}{{ m.content }}"
        "{% endfor %}"
    )
    assert jtu.detect_jinja_template_content_format(tmpl) == "string"
    assert jtu.detect_jinja_template_content_format(tmpl) == "string"
    assert jtu.jinja_template_may_reorder_tool_results(tmpl) is True
    assert jtu.jinja_template_may_reorder_tool_results(tmpl) is True
    assert jtu.jinja_template_reads_reasoning_content(tmpl) is True
    assert jtu.jinja_template_reads_reasoning_content(tmpl) is True
    assert compile_calls == 1
    assert jtu._try_extract_ast.cache_info().hits >= 2
    assert jtu.detect_jinja_template_content_format.cache_info().hits == 1
    assert jtu.jinja_template_may_reorder_tool_results.cache_info().hits == 1
    assert jtu.jinja_template_reads_reasoning_content.cache_info().hits == 1

    # Unhashable / non-str inputs must return safe defaults without TypeError
    for bad in (None, 123, ["unhashable"], {"role": "user"}):
        assert jtu._try_extract_ast(bad) is None
        assert jtu.detect_jinja_template_content_format(bad) == "string"
        assert jtu.jinja_template_may_reorder_tool_results(bad) is False
        assert jtu.jinja_template_reads_reasoning_content(bad) is False


def test_tool_schema_validation_cache_hits_errors_cycles_and_isolation(monkeypatch):
    """Tool JSON Schema 校验缓存覆盖命中、报错索引、循环引用与规范化副作用隔离。"""
    fc_utils._validate_tool_schema_cached.cache_clear()
    serving = _make_serving()

    check_calls = 0
    orig_check = Draft202012Validator.check_schema

    def counted_check(schema, *args, **kwargs):
        nonlocal check_calls
        check_calls += 1
        return orig_check(schema, *args, **kwargs)

    monkeypatch.setattr(Draft202012Validator, "check_schema", staticmethod(counted_check))

    # 1. Non-standard DB type ("varchar") must still normalize on cache hits without polluting cache
    def make_db_tool():
        return {
            "type": "function",
            "function": {
                "name": "query_user",
                "parameters": {
                    "type": "object",
                    "properties": {"uid": {"type": "varchar"}},
                },
            },
        }

    req1 = _request(tools=[make_db_tool()])
    req2 = _request(tools=[make_db_tool()])
    assert serving._validate_request(req1) is None
    assert serving._validate_request(req2) is None
    assert check_calls == 1
    assert req1.tools[0].function.parameters["properties"]["uid"]["type"] == "string"
    assert req2.tools[0].function.parameters["properties"]["uid"]["type"] == "string"

    # Mutate req1 parameters downstream; req2 / req3 must stay isolated
    req1.tools[0].function.parameters["properties"]["uid"]["type"] = "mutated_downstream"
    req3 = _request(tools=[make_db_tool()])
    assert serving._validate_request(req3) is None
    assert req3.tools[0].function.parameters["properties"]["uid"]["type"] == "string"

    # 2. Invalid schema caching preserves per-request tool index
    bad_tool = {
        "type": "function",
        "function": {
            "name": "bad",
            "parameters": {"type": "object", "properties": 123},
        },
    }
    good_tool = {
        "type": "function",
        "function": {
            "name": "good",
            "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
        },
    }
    err0 = serving._validate_request(_request(tools=[bad_tool]))
    err1 = serving._validate_request(_request(tools=[good_tool, bad_tool]))
    assert err0 is not None and err0.startswith("Tool 0 function has invalid")
    assert err1 is not None and err1.startswith("Tool 1 function has invalid")
    assert check_calls == 3  # once for bad_tool, once for good_tool, cached on 2nd bad_tool

    # 3. Circular schema triggers RecursionError guard cleanly
    cyclic = {"type": "object", "properties": {}}
    cyclic["properties"]["self"] = cyclic
    cyclic_req = SimpleNamespace(
        messages=[{"role": "user", "content": "hi"}],
        tools=[
            SimpleNamespace(
                function=SimpleNamespace(name="cyc", parameters=cyclic)
            )
        ],
        tool_choice=None,
        response_format=None,
    )
    cyc_err = serving._validate_request(cyclic_req)
    assert cyc_err is not None and "cycle" in cyc_err

    # 4. Bool vs int enum distinction in frozen cache key
    bool_req = _request(
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "f_bool",
                    "parameters": {"type": "object", "properties": {"x": {"enum": [True]}}},
                },
            }
        ]
    )
    int_req = _request(
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "f_int",
                    "parameters": {"type": "object", "properties": {"x": {"enum": [1]}}},
                },
            }
        ]
    )
    assert serving._validate_request(bool_req) is None
    assert serving._validate_request(int_req) is None
    assert check_calls == 5


def test_sse_serialization_matches_openai_wire_format_and_utf8():
    """orjson SSE 序列化与 exclude_unset/exclude_none/空串剔除/UTF-8 不转义语义完全一致。"""
    serving = _make_serving()

    # Empty content delta yields empty string
    empty_chunk = serving._generate_stream_chunk(
        "chatcmpl-1",
        "m",
        serving.tokenizer,
        delta_message=DeltaMessage(content=""),
    )
    assert empty_chunk == ""

    # Role + empty content drops "" while preserving role and Chinese UTF-8
    delta = DeltaMessage(
        role="assistant",
        content="",
        reasoning_content="推理中",
        tool_calls=[
            DeltaToolCall(
                index=0,
                function=DeltaFunctionCall(name=None, arguments='{"city":"北京"}'),
            )
        ],
    )
    chunk = serving._generate_stream_chunk(
        "chatcmpl-1",
        "m",
        serving.tokenizer,
        delta_message=delta,
        usage=UsageInfo(prompt_tokens=3, completion_tokens=4, total_tokens=7),
        times=TimesInfo(preprocess_time_ms=1.5),
    )
    assert "\\u5317\\u4eac" not in chunk
    assert "\\u63a8\\u7406\\u4e2d" not in chunk
    assert chunk.startswith("data: ") and chunk.endswith("\n\n")
    payload = json.loads(chunk.removeprefix("data: "))
    choice_delta = payload["choices"][0]["delta"]
    assert choice_delta == {
        "role": "assistant",
        "reasoning_content": "推理中",
        "tool_calls": [{"index": 0, "function": {"arguments": '{"city":"北京"}'}}],
    }
    assert payload["usage"]["total_tokens"] == 7
    assert payload["times"]["preprocess_time_ms"] == 1.5

    # Finish chunk with delta_message=None uses fast path cleanly
    fin_chunk = serving._generate_stream_chunk(
        "chatcmpl-1",
        "m",
        serving.tokenizer,
        finish_reason="stop",
    )
    fin_payload = json.loads(fin_chunk.removeprefix("data: "))
    assert fin_payload["choices"] == [
        {"index": 0, "delta": {}, "finish_reason": "stop", "logprobs": None}
    ]
    assert "usage" not in fin_payload

    # Direct sse_utils serialization matches wire format
    for tool_calls in (None, []):
        delta = DeltaMessage(content="", role="assistant", tool_calls=tool_calls)
        assert sse_utils.serialize_delta_message(delta) == {"role": "assistant"}


@pytest.mark.asyncio
async def test_create_chat_completion_reuses_constraint_and_avoids_request_redump(monkeypatch):
    """单次请求内 _get_model_tool_constraint 仅计算一次且不触发全量 request.model_dump。"""

    class FakeTokenizerWithTemplate:
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        truncation_side = "right"
        name_or_path = ""

        def get_chat_template(self, chat_template=None, tools=None):
            del tools
            return chat_template or self.chat_template

        def encode(self, text, add_special_tokens=False):
            del add_special_tokens
            return [ord(ch) for ch in text]

        def decode(self, token_ids, skip_special_tokens=False, spaces_between_special_tokens=True):
            del skip_special_tokens, spaces_between_special_tokens
            return "".join(chr(tid) for tid in token_ids)

        def apply_chat_template(self, conversation, **_kw):
            del conversation
            return "prompt"

    class FakeModel:
        async def generate(self, request_dict, req_ctx=None, streamer=False):
            del request_dict, req_ctx, streamer
            return Status(), Output("ok"), Timing()

    server = SimpleNamespace(
        tokenizer=FakeTokenizerWithTemplate(),
        engine_args=SimpleNamespace(model_type="qwen2", max_token_len=4096, trust_remote_code=True),
        model=FakeModel(),
    )
    cfg = OpenAIConfig(tool_call_parser="deepseekv3", enable_auto_tool_choice=True)
    serving = KsanaOpenAIServingChat(
        server, cfg, chat_template=FakeTokenizerWithTemplate.chat_template
    )

    async def fake_check_model(_req):
        return None

    serving._check_model = fake_check_model
    serving._get_model_name = lambda model: model or "test-model"

    constraint_calls = 0
    orig_constraint = RequestConverter._get_model_tool_constraint

    def counted_constraint(self_conv, req):
        nonlocal constraint_calls
        constraint_calls += 1
        return orig_constraint(self_conv, req)

    monkeypatch.setattr(RequestConverter, "_get_model_tool_constraint", counted_constraint)

    request = _request(tools=[WEATHER_TOOL], tool_choice="auto")

    def forbid_request_dump(*_args, **_kwargs):
        pytest.fail("create_chat_completion must not re-dump full ChatCompletionRequest")

    monkeypatch.setattr(type(request), "model_dump", forbid_request_dump)

    response = await serving.create_chat_completion(request)
    assert response.choices[0].message.content == "ok"
    assert constraint_calls == 1


@pytest.mark.asyncio
async def test_non_streaming_legacy_named_and_required_strip_trailing_eos():
    """非流式 legacy Named / required 分支通过 token 级 eos_token_id 剥离尾部 EOS，且受 no_stop_trim 控制。"""
    eos = "<｜end▁of▁sentence｜>"
    eos_id = 0xE001

    class EosCharTokenizer:
        eos_token = eos
        eos_token_id = eos_id
        vocab = {eos: eos_id}

        def get_vocab(self):
            return self.vocab

        def encode(self, text, add_special_tokens=False):
            del add_special_tokens
            tokens = []
            idx = 0
            while idx < len(text):
                if text.startswith(eos, idx):
                    tokens.append(eos_id)
                    idx += len(eos)
                else:
                    tokens.append(ord(text[idx]))
                    idx += 1
            return tokens

        def decode(self, token_ids, skip_special_tokens=False, spaces_between_special_tokens=True):
            del skip_special_tokens, spaces_between_special_tokens
            return "".join(eos if tid == eos_id else chr(tid) for tid in token_ids)

    def _make_eos_serving():
        serving = _make_serving(tool_parser="deepseekv32")
        serving.tokenizer = EosCharTokenizer()
        serving._uses_model_structural_tag = lambda _req: False
        return serving

    def _eos_output(text):
        out = Output("")
        out.output_tokens = [EosCharTokenizer().encode(text)]
        return out

    # Named branch trims trailing eos_token_id and records matched_stop
    serving_named = _make_eos_serving()
    named_req = _request(
        tools=[WEATHER_TOOL],
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
    )
    resp_named = await serving_named._build_chat_response(
        [(Status(), _eos_output(f'{{"city":"Beijing"}}{eos}'), Timing())],
        "chatcmpl-eos-named",
        "test-model",
        named_req,
        None,
        serving_named.tokenizer,
        [3],
    )
    assert resp_named.choices[0].finish_reason == "tool_calls"
    assert resp_named.choices[0].matched_stop == eos_id
    assert resp_named.choices[0].message.tool_calls[0].function.arguments == '{"city":"Beijing"}'

    # no_stop_trim=True preserves EOS
    named_keep_req = _request(
        tools=[WEATHER_TOOL],
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
        no_stop_trim=True,
    )
    resp_keep = await serving_named._build_chat_response(
        [(Status(), _eos_output(f'{{"city":"Beijing"}}{eos}'), Timing())],
        "chatcmpl-eos-keep",
        "test-model",
        named_keep_req,
        None,
        serving_named.tokenizer,
        [3],
    )
    assert (
        resp_keep.choices[0].message.tool_calls[0].function.arguments
        == f'{{"city":"Beijing"}}{eos}'
    )

    # Required branch
    serving_req = _make_eos_serving()
    req_required = _request(tools=[WEATHER_TOOL], tool_choice="required")
    resp_required = await serving_req._build_chat_response(
        [
            (
                Status(),
                _eos_output(f'[{{"name":"get_weather","parameters":{{"city":"Shanghai"}}}}]{eos}'),
                Timing(),
            )
        ],
        "chatcmpl-eos-req",
        "test-model",
        req_required,
        None,
        serving_req.tokenizer,
        [3],
    )
    assert resp_required.choices[0].finish_reason == "tool_calls"
    assert resp_required.choices[0].matched_stop == eos_id
    assert resp_required.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert json.loads(
        resp_required.choices[0].message.tool_calls[0].function.arguments
    ) == {"city": "Shanghai"}


async def _stream_payloads(serving, text, request):
    async def output_stream():
        for idx in range(len(text)):
            yield Output(text[: idx + 1])

    payloads = []
    async for chunk in serving._generate_chat_stream(
        output_stream(),
        "chatcmpl-test",
        "test-model",
        serving.tokenizer,
        False,
        request,
        request.messages,
        [3],
    ):
        for line in chunk.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                payloads.append(json.loads(line.removeprefix("data: ")))
    return payloads


@pytest.mark.asyncio
async def test_stream_generator_role_echo_and_converter_reuse():
    """流式 role/echo chunk 输出兼容 OpenAI SSE 格式，且同配置复用 RequestConverter 实例。"""
    serving = _make_serving()
    conv1 = serving._get_request_converter()
    conv2 = serving._get_request_converter()
    assert conv1 is conv2

    req = _request(
        messages=[{"role": "assistant", "content": "回显内容"}],
        echo=True,
        add_generation_prompt=False,
        stream=True,
    )
    payloads = await _stream_payloads(serving, "你好", req)
    assert payloads[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert payloads[1]["choices"][0]["delta"] == {"content": "回显内容"}
    streamed_text = "".join(
        p["choices"][0]["delta"].get("content", "") for p in payloads[2:]
    )
    assert streamed_text == "你好"
    assert payloads[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_stream_generator_reuses_created_time_across_chunks(monkeypatch):
    from openaiapi import serving_chat as serving_chat_mod

    serving = _make_serving()
    time_calls = []

    def fake_time():
        time_calls.append(1)
        return 1700000123.0 + len(time_calls)

    monkeypatch.setattr(serving_chat_mod.time, "time", fake_time)
    monkeypatch.setattr(sse_utils.time, "time", fake_time)
    req = _request(messages=[{"role": "user", "content": "hi"}], stream=True)
    payloads = await _stream_payloads(serving, "abcdef", req)
    assert payloads
    assert len({p["created"] for p in payloads}) == 1
    assert payloads[0]["created"] == 1700000124


def test_normalize_prompt_tokens_can_skip_decode():
    serving = _make_serving()
    serving.llm_server = SimpleNamespace(engine_args=SimpleNamespace(max_token_len=8192))

    def forbid_decode(*_args, **_kwargs):
        raise AssertionError("decode must not be called when decode_prompt=False")

    serving.tokenizer.decode = forbid_decode
    req = _request()
    out = serving._normalize_prompt_tokens_to_input(
        req,
        serving.tokenizer,
        [10, 20, 30],
        truncate_prompt_tokens=None,
        decode_prompt=False,
    )
    assert out["prompt"] == ""
    assert out["prompt_token_ids"] == [10, 20, 30]


def test_deepseek_recipe_parser_orjson_single_chunk_and_direct_feed(monkeypatch):
    from openaiapi.chat_encoding import deepseek_recipe_output as dro

    class FakeChunk:
        def __init__(self, payload):
            self._payload = payload

        def to_json(self):
            return json.dumps(self._payload)

    class FakeInferenceChunk:
        @staticmethod
        def tokens(ids):
            return ("tokens", list(ids))

        @staticmethod
        def finish(reason):
            return ("finish", reason)

    class FakeProcessor:
        def __init__(self, *_args):
            self.finished = False
            self.pushed = []

        def push(self, chunk):
            self.pushed.append(chunk)
            if chunk[0] == "tokens":
                return [
                    FakeChunk(
                        {
                            "choices": [
                                {
                                    "delta": {"reasoning_content": "step1"},
                                    "finish_reason": None,
                                }
                            ]
                        }
                    )
                ]
            self.finished = True
            return []

    fake_recipe = SimpleNamespace(
        ParsingOptions=lambda **kwargs: kwargs,
        Conversation=lambda: "conv",
        ConversationRequest=lambda c, v: (c, v),
        ChatCompletionRequest=SimpleNamespace(chunk_generator=lambda r, s, m: "gen"),
        StreamProcessor=FakeProcessor,
        InferenceChunk=FakeInferenceChunk,
        InferenceFinishReason=SimpleNamespace(Stop="stop", Length="length"),
    )
    monkeypatch.setattr(dro, "load_deepseek_recipe", lambda: fake_recipe)
    ds_recipe = SimpleNamespace(
        special_tokens="sp",
        model_version="v41",
        model="deepseek-v41",
        tokenizer="tok",
        hf_tokenizer=None,
    )
    parser = dro.DeepSeekRecipeOutputParser(
        ds_recipe,
        thinking_stage="think",
        parse_tool_calls=True,
        stop=(),
    )
    assert parser._stop_hold_chars == 0
    delta = parser.feed([101, 102])
    assert delta.reasoning == "step1"
    assert delta.content == ""
    assert delta.tool_calls == ()
    assert parser.feed([]) is dro._EMPTY_DELTA
