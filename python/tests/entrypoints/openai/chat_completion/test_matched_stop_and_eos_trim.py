# Copyright 2026 Tencent Inc.  All rights reserved.
"""KSAN-1043 unit tests: matched_stop propagation, multi-model EOS trim, and converged lifecycle."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from openaiapi.openai_adapter import OpenAIAdapter, OpenAIConfig
from openaiapi.openai_protocol import (
    ChatCompletionRequest,
    DeltaMessage,
)
from openaiapi.serving_chat import KsanaOpenAIServingChat

from .utils import Status, Timing, WEATHER_TOOL


class _MultiModelEosTokenizer:
    def __init__(self, eos_token_ids, special_map):
        if isinstance(eos_token_ids, int):
            self.eos_token_id = eos_token_ids
            self.all_eos_ids = [eos_token_ids]
        else:
            self.eos_token_id = eos_token_ids[0]
            self.all_eos_ids = list(eos_token_ids)
        self._id_to_text = dict(special_map)
        self.vocab = {tok: tid for tid, tok in special_map.items()}
        self.all_special_tokens = list(special_map.values())
        self.truncation_side = "right"
        self.name_or_path = "test-model"
        self.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"

    def get_chat_template(self, chat_template=None, tools=None):
        del tools
        return chat_template or self.chat_template

    def get_vocab(self):
        return self.vocab

    def apply_chat_template(self, conversation, **_kwargs):
        return " ".join(str(m.get("content", "")) for m in conversation)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(ch) for ch in text]

    def decode(self, token_ids, skip_special_tokens=False, spaces_between_special_tokens=True):
        del skip_special_tokens, spaces_between_special_tokens
        return "".join(self._id_to_text.get(tid, chr(tid)) for tid in token_ids)


class _DummyOutputStream:
    def __init__(self, snapshots):
        self._snapshots = list(snapshots)

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for snap in self._snapshots:
            yield snap


class _StubRecipeOutput:
    def new_output_parser(self, request, *, parse_tool_calls: bool):
        del request, parse_tool_calls
        return SimpleNamespace(tokens=[])

    def parse_chat_response(
        self,
        *,
        request,
        output_ids,
        finish_reason,
        matched_stop=None,
        **_kwargs,
    ):
        del request
        text = "".join(
            "<｜end▁of▁sentence｜>" if tid == 1 else ("STOP" if tid == 2 else chr(tid))
            for tid in output_ids
        )
        del matched_stop
        return None, text, [], finish_reason

    def parse_stream_delta(self, parser, token_ids, *, finish_reason=None, **_kwargs):
        del finish_reason
        parser.tokens.extend(token_ids)
        piece = "".join(
            "<｜end▁of▁sentence｜>" if tid == 1 else chr(tid) for tid in token_ids
        )
        return (DeltaMessage(content=piece), False) if piece else (None, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("no_stop_trim", [False, True])
@pytest.mark.parametrize(
    ("model_family", "eos_token", "gen_eos_ids", "parser_cfg"),
    [
        ("qwen", "<|im_end|>", 151645, ("qwen3", "hermes")),
        ("llama", "<|eot_id|>", [128001, 128009], (None, "llama3_json")),
        ("kimi_k3", "<|endoftext|>", 163800, ("kimi_k3", "kimi_k3")),
        ("deepseek_v32", "<｜end▁of▁sentence｜>", 1, ("deepseek-v3", "deepseekv32")),
        ("deepseek_v4", "<｜end▁of▁sentence｜>", 1, ("deepseek-v4", "deepseekv4")),
        ("deepseek_v41", "<｜end▁of▁sentence｜>", 1, ("deepseek-v4", "deepseekv41")),
    ],
)
async def test_multi_model_trailing_eos_stripped_without_filter_under_skip_special_false(
    stream, no_stop_trim, model_family, eos_token, gen_eos_ids, parser_cfg
):
    """Multi-model trailing EOS tokens strip under skip_special_tokens=False unless no_stop_trim."""
    del model_family
    eos_id = gen_eos_ids[-1] if isinstance(gen_eos_ids, list) else gen_eos_ids
    tok_eos = gen_eos_ids[0] if isinstance(gen_eos_ids, list) else gen_eos_ids
    tokenizer = _MultiModelEosTokenizer(tok_eos, {eos_id: eos_token})
    token_ids = [ord(ch) for ch in "hello world"] + [eos_id]

    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.config = OpenAIConfig(
        reasoning_parser=parser_cfg[0],
        tool_call_parser=parser_cfg[1],
        enable_auto_tool_choice=True,
    )
    serving.response_role = "assistant"
    serving.tool_call_id_type = "random"
    serving.tokenizer = tokenizer
    serving.llm_server = SimpleNamespace(
        tokenizer=tokenizer,
        engine_args=SimpleNamespace(
            generation_config=SimpleNamespace(eos_token_id=gen_eos_ids),
            hf_config=None,
        ),
    )
    serving.chat_encoding_spec = None
    serving.use_deepseek_v32_encoding = False
    serving.use_deepseek_v4_encoding = False
    serving.use_deepseek_v41_encoding = False
    serving.use_kimi_k3_encoding = False
    serving._encoding_adapter = None
    serving.reasoning_parser_name = None
    serving.tool_call_parser_name = parser_cfg[1]
    serving._uses_model_structural_tag = lambda _req: False
    serving._encoding_output = lambda: None

    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        skip_special_tokens=False,
        no_stop_trim=no_stop_trim,
        chat_template_kwargs={"thinking": False, "enable_thinking": False},
        stream=stream,
    )
    expected = f"hello world{eos_token}" if no_stop_trim else "hello world"

    if not stream:
        output = SimpleNamespace(
            output_tokens=[token_ids],
            finish_reasons=["stop"],
            matched_stop=[None],
            logprobs=None,
        )
        resp = await serving._build_chat_response(
            [(Status(), output, Timing())],
            "chatcmpl-eos",
            "test-model",
            request,
            None,
            tokenizer,
            [3],
        )
        assert resp.choices[0].message.content == expected
        assert resp.choices[0].matched_stop == (None if no_stop_trim else eos_id)
    else:
        snapshots = [
            SimpleNamespace(
                output_tokens=[token_ids[:k]],
                finish_reasons=["stop" if k == len(token_ids) else ""],
                finish_status=Status(),
                matched_stop=[None],
                logprobs=None,
            )
            for k in range(1, len(token_ids) + 1)
        ]
        chunks = [
            chunk
            async for chunk in serving._generate_chat_stream(
                _DummyOutputStream(snapshots),
                "chatcmpl-eos",
                "test-model",
                tokenizer,
                False,
                request,
                None,
                [3],
            )
        ]
        content_parts = []
        finish_choice = None
        for raw in chunks:
            for line in raw.splitlines():
                if not line.startswith("data: {"):
                    continue
                choice = json.loads(line.removeprefix("data: "))["choices"][0]
                piece = choice["delta"].get("content")
                if piece:
                    content_parts.append(piece)
                if choice["finish_reason"] is not None:
                    finish_choice = choice
        assert "".join(content_parts) == expected
        if no_stop_trim:
            assert "matched_stop" not in finish_choice
        else:
            assert finish_choice["matched_stop"] == eos_id


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("use_route1", [False, True])
async def test_per_choice_matched_stop_propagated_for_multiple_choices(stream, use_route1):
    """Per-choice matched_stop (int/str/None) propagates for n > 1 in Route 1 and Route 2/3."""
    tokenizer = _MultiModelEosTokenizer(1, {1: "<｜end▁of▁sentence｜>"})
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.config = OpenAIConfig()
    serving.response_role = "assistant"
    serving.tool_call_id_type = "random"
    serving.tokenizer = tokenizer
    serving.llm_server = SimpleNamespace(tokenizer=tokenizer, engine_args=SimpleNamespace())
    serving.chat_encoding_spec = None
    serving.use_deepseek_v32_encoding = False
    serving.use_deepseek_v4_encoding = False
    serving.use_deepseek_v41_encoding = False
    serving.use_kimi_k3_encoding = False
    serving._encoding_adapter = None
    serving.reasoning_parser_name = None
    serving.tool_call_parser_name = None
    serving._uses_model_structural_tag = lambda _req: False
    stub_recipe = _StubRecipeOutput()
    serving._encoding_output = (lambda: stub_recipe) if use_route1 else (lambda: None)

    choice0_ids = [ord("a"), ord("b")]
    choice1_ids = [ord("c"), ord("d")]
    choice2_ids = [ord("e")]
    matched_list = [1, "STOP", None]
    reasons_list = ["stop", "stop", "length"]

    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        n=3,
        stream=stream,
    )

    if not stream:
        output = SimpleNamespace(
            output_tokens=[choice0_ids, choice1_ids, choice2_ids],
            finish_reasons=reasons_list,
            matched_stop=matched_list,
            logprobs=None,
        )
        resp = await serving._build_chat_response(
            [(Status(), output, Timing())],
            "chatcmpl-n3",
            "test-model",
            request,
            None,
            tokenizer,
            [3],
        )
        assert [c.matched_stop for c in resp.choices] == [1, "STOP", None]
        assert [c.finish_reason for c in resp.choices] == ["stop", "stop", "length"]
    else:
        snapshots = [
            SimpleNamespace(
                output_tokens=[choice0_ids[:1], choice1_ids[:1], []],
                finish_reasons=["", "", ""],
                finish_status=Status(),
                matched_stop=[None, None, None],
                logprobs=None,
            ),
            SimpleNamespace(
                output_tokens=[choice0_ids, choice1_ids, choice2_ids],
                finish_reasons=reasons_list,
                finish_status=Status(),
                matched_stop=matched_list,
                logprobs=None,
            ),
        ]
        chunks = [
            chunk
            async for chunk in serving._generate_chat_stream(
                _DummyOutputStream(snapshots),
                "chatcmpl-n3",
                "test-model",
                tokenizer,
                False,
                request,
                None,
                [3],
            )
        ]
        finish_by_idx = {}
        for raw in chunks:
            for line in raw.splitlines():
                if not line.startswith("data: {"):
                    continue
                choice = json.loads(line.removeprefix("data: "))["choices"][0]
                if choice["finish_reason"] is not None:
                    finish_by_idx[choice["index"]] = choice
        assert finish_by_idx[0]["matched_stop"] == 1
        assert finish_by_idx[1]["matched_stop"] == "STOP"
        assert "matched_stop" not in finish_by_idx[2]


@pytest.mark.asyncio
async def test_converged_handle_request_preserves_chat_completions_and_siblings():
    """KsanaOpenAIServingChat uses OpenAIServingBase.handle_request without breaking /completions."""
    tokenizer = _MultiModelEosTokenizer(151645, {151645: "<|im_end|>"})

    class FakeModel:
        def __init__(self):
            self.calls = []

        async def generate(self, request_dict=None, req_ctx=None, streamer=False):
            del req_ctx, streamer
            self.calls.append(request_dict)
            if request_dict.get("input_tokens") == [1, 2]:
                out = SimpleNamespace(
                    output_tokens=[[ord("o"), ord("k")]],
                    finish_reasons=["stop"],
                    matched_stop=[None],
                    finish_status=Status(),
                    input_tokens=[1, 2],
                )
            else:
                out = SimpleNamespace(
                    output_tokens=[[ord("h"), ord("i"), 151645]],
                    finish_reasons=["stop"],
                    matched_stop=[None],
                    finish_status=Status(),
                    input_tokens=[104, 105],
                )
            return Status(), out, Timing()

    server = SimpleNamespace(
        tokenizer=tokenizer,
        model=FakeModel(),
        engine_args=SimpleNamespace(model_type="qwen3", max_token_len=4096, trust_remote_code=True),
        pre_post_processor=SimpleNamespace(decode=lambda ids, *_args, **_kw: tokenizer.decode(ids)),
    )
    cfg = OpenAIConfig(default_model_name="qwen3", tool_call_parser="hermes", enable_auto_tool_choice=True)
    adapter = OpenAIAdapter(server, cfg)
    adapter.chat_serving._uses_model_structural_tag = lambda _req, **_kw: False

    chat_req = ChatCompletionRequest(
        model="qwen3",
        messages=[{"role": "user", "content": "hi"}],
        tools=[WEATHER_TOOL],
        tool_choice="auto",
        stream=False,
    )
    chat_resp = await adapter.chat_completions(chat_req, None)
    body = json.loads(chat_resp.body)
    assert body["choices"][0]["message"]["content"] == "hi"
    assert body["choices"][0]["matched_stop"] == 151645

    # Ensure completion_serving remains functional on KsanaOpenAIServing
    class _FakeRawRequest:
        headers = {}

        async def json(self):
            return {
                "model": "qwen3",
                "prompt": [1, 2],
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": False,
                "echo": False,
            }

    comp_result = await adapter.completions(_FakeRawRequest())
    comp_body = json.loads(comp_result.body) if hasattr(comp_result, "body") else comp_result
    assert comp_body["choices"][0]["text"] == "ok"
