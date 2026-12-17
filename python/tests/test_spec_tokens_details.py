import asyncio
import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, List

import pytest

from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.openai_protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    SglangExtensionInfo,
    SpecTokensDetails,
    build_spec_tokens_extension,
)
from openaiapi.request_converter import RequestConverter
from openaiapi.serving_chat import KsanaOpenAIServingChat
from openaiapi.serving_completion import KsanaOpenAIServingCompletion


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        del add_special_tokens
        return [ord(ch) for ch in text]

    def decode(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = False,
        spaces_between_special_tokens: bool = True,
    ) -> str:
        del skip_special_tokens, spaces_between_special_tokens
        return "".join(chr(tid) for tid in token_ids)


class _Status:
    def __init__(self, ok: bool = True, message: str = ""):
        self._ok = ok
        self._message = message

    def OK(self) -> bool:  # pylint: disable=invalid-name
        return self._ok

    def GetMessage(self) -> str:  # pylint: disable=invalid-name
        return self._message


@dataclass
class _Timing:
    preprocess_time_ms: float = 0.0
    waiting_time_ms: float = 0.0
    encoder_time_ms: float = 0.0
    encoder_send_time_ms: float = 0.0
    encoder_queue_time_ms: float = 0.0
    encoder_encode_time_ms: float = 0.0
    encoder_recv_time_ms: float = 0.0


def _make_output(
    text: str,
    *,
    draft_hit_tokens: Any = 0,
    draft_tokens: Any = 0,
    draft_verify_ct: Any = 0,
    cached_tokens: int = 0,
):
    return SimpleNamespace(
        output_tokens=[[ord(ch) for ch in text]],
        input_tokens=[1, 2],
        logprobs=None,
        prefix_cache_hit_tokens=cached_tokens,
        global_cache_ext_tokens=0,
        embedding_cache_hit_count=0,
        draft_hit_tokens=draft_hit_tokens,
        draft_tokens=draft_tokens,
        draft_verify_ct=draft_verify_ct,
        finish_status=_Status(True),
    )


def _make_chat_serving() -> KsanaOpenAIServingChat:
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.tokenizer = _DummyTokenizer()
    serving.config = OpenAIConfig()
    serving.reasoning_parser_name = None
    serving.tool_call_parser_name = None
    serving.response_role = "assistant"
    serving.tool_call_id_type = "random"
    serving.chat_encoding_spec = None
    serving.use_deepseek_v32_encoding = False
    serving.use_deepseek_v4_encoding = False
    serving.use_deepseek_v41_encoding = False
    serving.use_kimi_k3_encoding = False
    return serving


def _make_completion_serving() -> KsanaOpenAIServingCompletion:
    serving = KsanaOpenAIServingCompletion.__new__(KsanaOpenAIServingCompletion)
    serving.tokenizer = _DummyTokenizer()
    serving.config = OpenAIConfig()
    serving.llm_server = SimpleNamespace(
        pre_post_processor=SimpleNamespace(
            decode=lambda token_ids, _skip_special=True: _DummyTokenizer().decode(list(token_ids))
        )
    )
    return serving


def test_chat_request_accepts_spec_tokens_details_flag():
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        return_spec_tokens_details=True,
    )

    assert request.return_spec_tokens_details is True


def test_stream_final_chunk_has_sglang_compatible_spec_details():
    details = SpecTokensDetails(
        spec_num_correct_drafts=11,
        spec_num_proposed_drafts=21,
        spec_verify_ct=3,
    )
    chunk = RequestConverter().format_chat_completion_stream_chunk(
        request_id="chatcmpl-test",
        model_name="test-model",
        finish_reason="stop",
        sglext=SglangExtensionInfo(spec_tokens_details=details),
    )

    payload = json.loads(chunk.removeprefix("data: "))
    assert payload["sglext"]["spec_tokens_details"] == {
        "spec_num_correct_drafts": 11,
        "spec_num_proposed_drafts": 21,
        "spec_verify_ct": 3,
    }


def test_stream_chunk_omits_spec_details_by_default():
    chunk = RequestConverter().format_chat_completion_stream_chunk(
        request_id="chatcmpl-test",
        model_name="test-model",
        content="hello",
    )

    payload = json.loads(chunk.removeprefix("data: "))
    assert "sglext" not in payload


def test_build_spec_tokens_extension_computes_stats_and_omits_block_accept_length():
    out1 = _make_output("abcd", draft_hit_tokens=3, draft_tokens=5, draft_verify_ct=2)
    out2 = SimpleNamespace(
        output_tokens=[[1, 2], None],
        draft_hit_tokens=1,
        draft_tokens=3,
        draft_verify_ct=1,
    )
    ext = build_spec_tokens_extension([out1, None, out2])
    assert ext is not None
    details = ext.spec_tokens_details
    assert details is not None
    assert details.spec_num_correct_drafts == 4
    assert details.spec_num_proposed_drafts == 8
    assert details.spec_verify_ct == 3
    assert details.spec_accept_rate == pytest.approx(0.5)
    assert details.spec_accept_length == pytest.approx(2.0)
    assert details.spec_block_accept_length is None
    assert "spec_block_accept_length" not in details.model_dump(exclude_none=True)
    assert "spec_block_accept_length" not in details.model_dump(exclude_unset=True)


def test_build_spec_tokens_extension_returns_none_without_spec_activity():
    assert build_spec_tokens_extension([]) is None
    assert build_spec_tokens_extension([None]) is None
    assert build_spec_tokens_extension([_make_output("hi", draft_tokens=0, draft_verify_ct=0)]) is None
    assert build_spec_tokens_extension([_make_output("hi", draft_tokens=5, draft_verify_ct=0)]) is None
    assert build_spec_tokens_extension([_make_output("hi", draft_tokens=0, draft_verify_ct=2)]) is None


def test_build_spec_tokens_extension_handles_none_attributes():
    none_attrs = _make_output("abc", draft_hit_tokens=None, draft_tokens=None, draft_verify_ct=None)
    assert build_spec_tokens_extension([none_attrs]) is None

    partial_none = _make_output("abcd", draft_hit_tokens=None, draft_tokens=4, draft_verify_ct=2)
    ext = build_spec_tokens_extension([partial_none])
    assert ext is not None
    assert ext.spec_tokens_details.spec_num_correct_drafts == 0
    assert ext.spec_tokens_details.spec_accept_rate == pytest.approx(0.0)
    assert ext.spec_tokens_details.spec_accept_length == pytest.approx(2.0)


def test_completion_stream_chunk_omits_spec_block_accept_length():
    sglext = build_spec_tokens_extension(
        [_make_output("abcdef", draft_hit_tokens=4, draft_tokens=5, draft_verify_ct=2)]
    )
    chunk = RequestConverter().format_completion_stream_chunk(
        request_id="cmpl-test",
        model_name="test-model",
        finish_reason="stop",
        sglext=sglext,
    )
    payload = json.loads(chunk.removeprefix("data: "))
    assert payload["sglext"]["spec_tokens_details"] == {
        "spec_accept_rate": pytest.approx(0.8),
        "spec_accept_length": pytest.approx(3.0),
        "spec_num_correct_drafts": 4,
        "spec_num_proposed_drafts": 5,
        "spec_verify_ct": 2,
    }


def test_serving_chat_reuses_shared_spec_builder_non_streaming():
    assert not hasattr(KsanaOpenAIServingChat, "_build_spec_tokens_extension")
    serving = _make_chat_serving()
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        return_spec_tokens_details=True,
    )

    spec_out = _make_output("abcdef", draft_hit_tokens=3, draft_tokens=6, draft_verify_ct=2)
    response = asyncio.run(
        serving._build_chat_response(
            [(_Status(True), spec_out, _Timing())],
            request_id="chatcmpl-spec",
            model_name="test-model",
            request=request,
            conversation=request.messages,
            tokenizer=serving.tokenizer,
            prompt_tokens_per_request=[2],
        )
    )
    dumped = response.model_dump(exclude_none=True)
    assert dumped["sglext"]["spec_tokens_details"] == {
        "spec_accept_rate": pytest.approx(0.5),
        "spec_accept_length": pytest.approx(3.0),
        "spec_num_correct_drafts": 3,
        "spec_num_proposed_drafts": 6,
        "spec_verify_ct": 2,
    }

    no_spec_out = _make_output("abc", draft_hit_tokens=None, draft_tokens=None, draft_verify_ct=0)
    no_spec_resp = asyncio.run(
        serving._build_chat_response(
            [(_Status(True), no_spec_out, _Timing())],
            request_id="chatcmpl-nospec",
            model_name="test-model",
            request=request,
            conversation=request.messages,
            tokenizer=serving.tokenizer,
            prompt_tokens_per_request=[2],
        )
    )
    assert no_spec_resp.sglext is None
    assert "sglext" not in no_spec_resp.model_dump(exclude_none=True)


def test_serving_chat_stream_matches_completion_no_spec_semantics():
    serving = _make_chat_serving()
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        return_spec_tokens_details=True,
    )

    async def _collect(out_obj):
        async def _iter():
            yield out_obj
            yield None

        chunks = []
        async for item in serving._generate_chat_stream(
            _iter(),
            request_id="chatcmpl-stream",
            model_name="test-model",
            tokenizer=serving.tokenizer,
            request=request,
            conversation=request.messages,
            prompt_tokens_count=[2],
        ):
            if item.startswith("data: {"):
                chunks.append(json.loads(item.removeprefix("data: ")))
        return chunks

    no_spec_chunks = asyncio.run(
        _collect(_make_output("hi", draft_hit_tokens=None, draft_tokens=0, draft_verify_ct=0))
    )
    assert no_spec_chunks
    assert all("sglext" not in chunk for chunk in no_spec_chunks)

    spec_chunks = asyncio.run(
        _collect(_make_output("abcd", draft_hit_tokens=3, draft_tokens=4, draft_verify_ct=2))
    )
    assert "sglext" in spec_chunks[-1]
    assert spec_chunks[-1]["sglext"]["spec_tokens_details"] == {
        "spec_accept_rate": pytest.approx(0.75),
        "spec_accept_length": pytest.approx(2.0),
        "spec_num_correct_drafts": 3,
        "spec_num_proposed_drafts": 4,
        "spec_verify_ct": 2,
    }


def test_serving_completion_stream_spec_details_parity():
    serving = _make_completion_serving()
    request = CompletionRequest(
        model="test-model",
        prompt="hi",
        stream=True,
        return_spec_tokens_details=True,
    )

    async def _collect(out_obj):
        async def _iter():
            yield out_obj
            yield None

        chunks = []
        async for item in serving._completion_stream_generator(
            _iter(),
            request_id="cmpl-stream",
            model_name="test-model",
            request=request,
            prompt_input={"prompt": "hi", "input_tokens": [1, 2]},
        ):
            if item.startswith("data: {"):
                chunks.append(json.loads(item.removeprefix("data: ")))
        return chunks

    no_spec_chunks = asyncio.run(
        _collect(_make_output("hi", draft_hit_tokens=None, draft_tokens=0, draft_verify_ct=0))
    )
    assert no_spec_chunks
    assert all("sglext" not in chunk for chunk in no_spec_chunks)

    spec_chunks = asyncio.run(
        _collect(_make_output("abcd", draft_hit_tokens=3, draft_tokens=4, draft_verify_ct=2))
    )
    assert spec_chunks[-1]["sglext"]["spec_tokens_details"] == {
        "spec_accept_rate": pytest.approx(0.75),
        "spec_accept_length": pytest.approx(2.0),
        "spec_num_correct_drafts": 3,
        "spec_num_proposed_drafts": 4,
        "spec_verify_ct": 2,
    }
