# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Unit tests for no_stop_trim and include_stop_str_in_output pass-through."""

from __future__ import annotations

import importlib.util
import os
import sys
from types import SimpleNamespace

from openaiapi.openai_protocol import ChatCompletionRequest, CompletionRequest
from openaiapi.request_converter import RequestConverter


class _FakeInputWithStopTrim:
    def __init__(self, *, has_fields: bool):
        sc = SimpleNamespace(
            num_beams=1,
            topk=1,
            topp=1.0,
            temperature=1.0,
            max_new_tokens=1024,
            logprobs_num=0,
            num_return_sequences=1,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            encoder_no_repeat_ngram_size=0,
            decoder_no_repeat_ngram_size=0,
            enable_structured_output=False,
            json_schema="",
            regex="",
            grammar="",
            structural_tag="",
            length_penalty=1.0,
            stop_token_ids=[],
            ignore_eos=False,
            stop_strings=[],
            enable_thinking=True,
            ptp_token_num=-1,
        )
        if has_fields:
            sc.no_stop_trim = False
            sc.include_stop_str_in_output = False
        self.sampling_config = sc
        self.input_tokens = []
        self.model_name = ""
        self.return_cache_stat = False
        self.clear = False


def _load_ksana_engine_class(monkeypatch, *, has_fields: bool):
    repo_python = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..")
    )
    engine_path = os.path.join(repo_python, "ksana_llm", "ksana_engine.py")
    fake_libtorch = SimpleNamespace(
        SamplingConfig=SimpleNamespace,
        KsanaPythonInput=lambda: _FakeInputWithStopTrim(has_fields=has_fields),
        StreamingIterator=object,
        Serving=object,
        ServingOp=object,
        Tokenizer=object,
        RetCode=SimpleNamespace(RET_EXCEED_CAPACITY=1, RET_STOP_ITERATION=2),
        EndpointType=SimpleNamespace(RPC=1),
        get_text_config=lambda *_args, **_kwargs: {},
    )
    fake_pkg = SimpleNamespace(__path__=[os.path.join(repo_python, "ksana_llm")])
    fake_exceptions = SimpleNamespace(KsanaEngineError=RuntimeError)
    fake_arg_utils = SimpleNamespace(EngineArgs=object)
    fake_plugin = SimpleNamespace(
        KsanaPlugin=object,
        PluginConfig=object,
        PluginTimingMetrics=lambda: SimpleNamespace(),
    )
    fake_processor_base = SimpleNamespace(TokenizerProcessorOpBase=object)
    fake_driver = SimpleNamespace(ModelDriver=object)
    fake_utils = SimpleNamespace(get_tokenizer=lambda *_args, **_kwargs: None)
    fake_logger_obj = SimpleNamespace(
        debug=lambda *a, **k: None,
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        error=lambda *a, **k: None,
    )
    fake_logger = SimpleNamespace(
        init_logger=lambda _name: fake_logger_obj,
        get_logger=lambda _name: fake_logger_obj,
    )
    fake_req_id = SimpleNamespace(get_request_id=lambda: "req-1")
    for mod_name, mod_obj in {
        "ksana_llm": fake_pkg,
        "ksana_llm.arg_utils": fake_arg_utils,
        "ksana_llm.libtorch_serving": fake_libtorch,
        "libtorch_serving": fake_libtorch,
        "ksana_llm.exceptions": fake_exceptions,
        "ksana_llm.ksana_plugin": fake_plugin,
        "ksana_llm.processor_op_base": fake_processor_base,
        "ksana_llm.model_driver": fake_driver,
        "utilize": SimpleNamespace(logger=fake_logger, utils=fake_utils),
        "utilize.utils": fake_utils,
        "utilize.logger": fake_logger,
        "request_id": fake_req_id,
    }.items():
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    spec = importlib.util.spec_from_file_location("ksana_llm.ksana_engine", engine_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.KsanaLLMEngine


def _make_dummy_engine(engine_cls):
    engine = object.__new__(engine_cls)
    engine.pre_post_processor = SimpleNamespace(
        get_stop_token_ids=lambda: [2],
        get_tokenizer_stop_token_ids=lambda: 2,
    )
    engine._enable_mm_prefix_cache = False
    engine._ksana_plugin = SimpleNamespace(
        check_input_is_valid=lambda *_args, **_kwargs: None
    )
    return engine


def test_request_converter_forwards_no_stop_trim_and_include_stop():
    converter = RequestConverter()

    chat_req = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        no_stop_trim=True,
        include_stop_str_in_output=True,
    )
    chat_out = converter.convert_chat_completion(chat_req)
    assert chat_out["sampling_config"]["no_stop_trim"] is True
    assert chat_out["sampling_config"]["include_stop_str_in_output"] is True

    chat_default = converter.convert_chat_completion(
        ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "hi"}],
        )
    )
    assert chat_default["sampling_config"]["no_stop_trim"] is False
    assert chat_default["sampling_config"]["include_stop_str_in_output"] is False

    comp_req = CompletionRequest(
        model="test",
        prompt="hi",
        no_stop_trim=True,
        include_stop_str_in_output=True,
    )
    comp_out = converter.convert_completion(comp_req)
    assert comp_out["sampling_config"]["no_stop_trim"] is True
    assert comp_out["sampling_config"]["include_stop_str_in_output"] is True


def test_ksana_engine_passthrough_and_legacy_libtorch_fallback(monkeypatch):
    engine_cls = _load_ksana_engine_class(monkeypatch, has_fields=True)
    engine = _make_dummy_engine(engine_cls)
    gen_cfg = engine._build_generator_config(
        {"no_stop_trim": True, "include_stop_str_in_output": True}
    )
    assert gen_cfg.no_stop_trim is True
    assert gen_cfg.include_stop_str_in_output is True

    py_input, _, _ = engine._build_python_input({"input_tokens": [1, 2]}, gen_cfg)
    assert py_input.sampling_config.no_stop_trim is True
    assert py_input.sampling_config.include_stop_str_in_output is True

    # Older un-rebuilt libtorch_serving without those attributes must not raise.
    legacy_cls = _load_ksana_engine_class(monkeypatch, has_fields=False)
    legacy_engine = _make_dummy_engine(legacy_cls)
    legacy_input, _, _ = legacy_engine._build_python_input(
        {"input_tokens": [1, 2]}, gen_cfg
    )
    assert not hasattr(legacy_input.sampling_config, "no_stop_trim")
    assert not hasattr(legacy_input.sampling_config, "include_stop_str_in_output")


def test_ksana_engine_sampling_zero_temp_and_omitted_topk(monkeypatch, capsys):
    engine_cls = _load_ksana_engine_class(monkeypatch, has_fields=True)
    engine = _make_dummy_engine(engine_cls)

    # do_sample=True without topk must default to 1024 rather than downgrading to greedy.
    gen_sample = engine._build_generator_config({"do_sample": True, "temperature": 0.2})
    assert gen_sample.top_k == 1024
    py_sample, _, _ = engine._build_python_input({"input_tokens": [1, 2]}, gen_sample)
    assert py_sample.sampling_config.topk == 1024
    assert py_sample.sampling_config.temperature == 0.2

    # temperature=0.0 must normalize to greedy even when do_sample=True and topk=20.
    gen_zero = engine._build_generator_config(
        {"do_sample": True, "temperature": 0.0, "topk": 20, "topp": 0.8}
    )
    py_zero, _, _ = engine._build_python_input({"input_tokens": [1, 2]}, gen_zero)
    assert py_zero.sampling_config.topk == 1
    assert py_zero.sampling_config.topp == 1.0
    assert py_zero.sampling_config.temperature == 1.0

    # temperature=0.0 with topk=1 and do_sample=True must normalize quietly without topk warning.
    gen_zero_k1 = engine._build_generator_config(
        {"do_sample": True, "temperature": 0.0, "topk": 1}
    )
    py_zero_k1, _, _ = engine._build_python_input({"input_tokens": [1, 2]}, gen_zero_k1)
    assert py_zero_k1.sampling_config.topk == 1
    assert py_zero_k1.sampling_config.temperature == 1.0
    assert "topk cannot be 1" not in capsys.readouterr().out
