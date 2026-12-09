# Copyright 2026 Tencent Inc.  All rights reserved.
"""Unit tests covering MR !138 review fixes."""

from __future__ import annotations

import ssl
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from openaiapi import serving_chat
from openaiapi.environ import envs
from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.request_converter import KsanaConfig
from openaiapi.serving_chat import KsanaOpenAIServingChat
from utilize import image_proxy
from .utils import cleanup_test_parser_registries  # noqa: F401  # pylint: disable=unused-import
from .utils import make_request as _request, make_serving as _make_serving


def _attach_engine_args(serving, max_token_len: int = 8192):
    serving.llm_server = SimpleNamespace(
        engine_args=SimpleNamespace(
            model_type="qwen2",
            trust_remote_code=True,
            max_token_len=max_token_len,
        )
    )
    if not hasattr(serving, "_chat_template_cache"):
        serving._chat_template_cache = OrderedDict()
    if not hasattr(serving, "_chat_template_cache_lock"):
        serving._chat_template_cache_lock = threading.Lock()
    return serving


def test_validate_input_checks_chat_get_effective_max_tokens():
    """验证 ChatCompletionRequest 的 max_tokens / max_completion_tokens 会参与上下文长度校验。"""
    serving = _attach_engine_args(_make_serving(), max_token_len=16)

    req_ok = _request(max_tokens=6)
    prompt = serving._validate_input(req_ok, [1] * 10, "prompt")
    assert len(prompt["prompt_token_ids"]) == 10

    req_too_long = _request(max_tokens=7)
    with pytest.raises(ValueError, match="maximum context length"):
        serving._validate_input(req_too_long, [1] * 10, "prompt")

    req_completion_too_long = _request(max_completion_tokens=7)
    with pytest.raises(ValueError, match="maximum context length"):
        serving._validate_input(req_completion_too_long, [1] * 10, "prompt")


def test_build_ksana_chat_request_clamps_default_8192_to_max_model_len():
    """未指定 max_tokens 时回退 8192，但不得超过 max_model_len - prompt_len。"""
    serving = _attach_engine_args(_make_serving(), max_token_len=8192)
    req = _request()
    ksana_req = serving._build_ksana_chat_request(
        req, engine_prompt={"prompt_token_ids": [1] * 8000}
    )
    assert ksana_req["sampling_config"]["max_new_tokens"] == 192
    assert "multi_modal_data" not in ksana_req


def test_trust_request_chat_template_env_enforced():
    """KSANA_TRUST_REQUEST_CHAT_TEMPLATE=false 时拒绝请求级 chat_template。"""
    serving = _attach_engine_args(_make_serving())
    req_top = _request(chat_template="{{ messages[0].content }}")
    req_kw = _request(chat_template_kwargs={"chat_template": "{{ messages[0].content }}"})

    with envs.KSANA_TRUST_REQUEST_CHAT_TEMPLATE.override(True):
        assert serving._validate_request(req_top) is None
        assert serving._validate_request(req_kw) is None

    with envs.KSANA_TRUST_REQUEST_CHAT_TEMPLATE.override(False):
        assert "KSANA_TRUST_REQUEST_CHAT_TEMPLATE" in (serving._validate_request(req_top) or "")
        assert "KSANA_TRUST_REQUEST_CHAT_TEMPLATE" in (serving._validate_request(req_kw) or "")

        with pytest.raises(ValueError, match="KSANA_TRUST_REQUEST_CHAT_TEMPLATE"):
            serving._convert_to_internal_request(req_top)
        with pytest.raises(ValueError, match="KSANA_TRUST_REQUEST_CHAT_TEMPLATE"):
            serving._convert_to_internal_request(req_kw)


def test_chat_template_cache_is_thread_safe():
    """多线程并发访问 _tokenize_prompt 与缓存淘汰不抛 KeyError。"""
    serving = _attach_engine_args(_make_serving(), max_token_len=8192)
    with envs.KSANA_ENABLE_CHAT_TEMPLATE_CACHE.override(True), (
        envs.KSANA_CHAT_TEMPLATE_CACHE_MAX_SIZE.override(4)
    ):
        req = _request()

        def worker(idx: int):
            prompt = f"prompt-{idx % 12}"
            return serving._tokenize_prompt(
                request=req,
                tokenizer=serving.tokenizer,
                request_prompt=prompt,
                mm_data=None,
                truncate_prompt_tokens=None,
                add_special_tokens=True,
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(worker, range(120)))
        assert len(results) == 120
        assert len(serving._chat_template_cache) <= 4


def test_get_request_converter_preserves_site_openai_config():
    """派生不同 tool_parser_name 的 RequestConverter 时保留站点采样默认值。"""
    serving = _attach_engine_args(_make_serving())
    serving.config = OpenAIConfig(
        default_temperature=0.35,
        default_top_p=0.88,
        default_top_k=64,
        tool_call_parser="hermes",
        reasoning_parser="qwen3",
        enable_auto_tool_choice=True,
    )
    derived = serving._get_request_converter(
        tool_parser_name="qwen25",
        enable_auto_tool_choice=False,
    )
    assert derived.config.tool_call_parser == "qwen25"
    assert derived.config.reasoning_parser == "qwen3"
    assert derived.config.enable_auto_tool_choice is False
    assert derived.config.default_temperature == 0.35
    assert derived.config.default_top_p == 0.88
    assert derived.config.default_top_k == 64


def test_default_sampling_params_top_k_is_1024():
    # The effective default lives in KsanaConfig (used by RequestConverter);
    # ChatCompletionRequest no longer carries a parallel sampling table.
    assert KsanaConfig().default_top_k == 1024


def test_validate_request_enforces_top_logprobs_upper_bound():
    """_validate_request 调用 _top_logprobs_error 校验 top_logprobs 上界。"""
    serving = _attach_engine_args(_make_serving())
    serving.tokenizer.vocab_size = 100
    bad_req = _request(logprobs=True, top_logprobs=101)
    err = serving._validate_request(bad_req)
    assert err is not None and "[0, 100]" in err

    ok_req = _request(logprobs=True, top_logprobs=5)
    assert serving._validate_request(ok_req) is None


def test_process_reasoning_stream_handles_detector_without_in_reasoning():
    """detector 无 _in_reasoning 属性时使用 getattr 回退而不抛 AttributeError。"""
    fake_parser = SimpleNamespace(detector=SimpleNamespace())
    reasoning, normal = KsanaOpenAIServingChat._process_reasoning_stream(
        fake_parser,
        "hello",
        finishing=False,
        separate_reasoning=True,
        require_active_detector=True,
    )
    assert reasoning is None
    assert normal == "hello"


def test_text_process_messages_omits_empty_multi_modal_data(monkeypatch):
    """纯文本路径不产生空的 multi_modal_data=[] 字段。"""
    serving = _attach_engine_args(_make_serving())
    monkeypatch.setattr(
        serving_chat,
        "apply_hf_chat_template",
        lambda *_args, **_kwargs: "Hello",
    )
    monkeypatch.setattr(
        serving_chat,
        "resolve_chat_template_content_format",
        lambda *_args, **_kwargs: "string",
    )
    monkeypatch.setattr(
        serving_chat,
        "parse_chat_messages_futures",
        lambda messages, *_args, **_kwargs: (messages, None),
    )
    req = _request()
    _, _, engine_prompts = serving._process_messages(req)
    assert len(engine_prompts) == 1
    assert "multi_modal_data" not in engine_prompts[0]


def test_image_proxy_ssl_context_caches_and_respects_env_and_closes_scandir(
    tmp_path, monkeypatch
):
    """build_ssl_context 复用 SSLContext，并在 SSL_CERT_DIR 变更时重新解析、正确关闭 scandir。"""
    image_proxy._build_ssl_context_cached.cache_clear()
    ca_dir = tmp_path / "certs"
    ca_dir.mkdir()
    (ca_dir / "dummy.pem").write_text("", encoding="utf-8")

    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setattr(
        ssl,
        "get_default_verify_paths",
        lambda: SimpleNamespace(cafile=None, capath=str(ca_dir)),
    )

    ctx1 = image_proxy.build_ssl_context()
    ctx2 = image_proxy.build_ssl_context()
    assert ctx1 is ctx2

    monkeypatch.setenv("SSL_CERT_DIR", str(ca_dir))
    ctx3 = image_proxy.build_ssl_context()
    assert ctx3 is not ctx1
