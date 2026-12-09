# Copyright 2026 Tencent Inc.  All rights reserved.

"""Stage 5 verification: unified Ksana OpenAI pipeline, cleaned CLI flags, and removed legacy modules."""

import argparse
import importlib
import importlib.util
import inspect
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from openaiapi.function_call.function_call_parser import FunctionCallParser
from openaiapi.function_call.parser_names import TOOL_CALL_PARSER_ALIASES
from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.parser.reasoning_parser import ReasoningParser
from openaiapi.parser.reasoning_parser_names import REASONING_PARSER_ALIASES
from openaiapi import serving_chat as serving_chat_mod
from openaiapi.openai_adapter import KsanaOpenAIServing
from openaiapi.request_converter import RequestConverter
from openaiapi.serving_base import OpenAIServingBase
from openaiapi.serving_chat import KsanaOpenAIServingChat


def _load_arg_utils_module(monkeypatch):
    python_root = Path(__file__).resolve().parents[3]
    monkeypatch.setitem(sys.modules, "ksana_llm", ModuleType("ksana_llm"))
    perf_path = python_root / "ksana_llm" / "model_perf_args.py"
    perf_spec = importlib.util.spec_from_file_location("ksana_llm.model_perf_args", perf_path)
    perf_mod = importlib.util.module_from_spec(perf_spec)
    monkeypatch.setitem(sys.modules, "ksana_llm.model_perf_args", perf_mod)
    perf_spec.loader.exec_module(perf_mod)

    arg_path = python_root / "ksana_llm" / "arg_utils.py"
    arg_spec = importlib.util.spec_from_file_location("ksana_llm.arg_utils", arg_path)
    arg_mod = importlib.util.module_from_spec(arg_spec)
    monkeypatch.setitem(sys.modules, "ksana_llm.arg_utils", arg_mod)
    arg_spec.loader.exec_module(arg_mod)
    return arg_mod


def _load_ksana_service_module(monkeypatch):
    arg_mod = _load_arg_utils_module(monkeypatch)
    python_root = Path(__file__).resolve().parents[3]
    stubs = {
        "ksana_llm": {"KsanaLLMEngine": SimpleNamespace(from_engine_args=Mock())},
        "ksana_llm.exceptions": {"KsanaEngineError": RuntimeError},
        "request_id": {"generate_request_id": Mock(), "try_install_redis_allocator_from_yaml": Mock()},
        "openaiapi.openai_adapter": {"OpenAIConfig": OpenAIConfig, "add_openai_routes": Mock()},
    }
    for name, attrs in stubs.items():
        mod = ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
    svc_path = python_root / "ksana_llm" / "ksana_service.py"
    svc_spec = importlib.util.spec_from_file_location("ksana_service_stage5_test", svc_path)
    svc_mod = importlib.util.module_from_spec(svc_spec)
    svc_spec.loader.exec_module(svc_mod)
    return svc_mod, arg_mod


@pytest.mark.parametrize(
    "removed_module",
    [
        "openaiapi.serving_chat_v2",
        "openaiapi.chat_stream_processor",
        "openaiapi.encodings",
        "openaiapi.output_parsers",
        "openaiapi.tool_parsers",
        "openaiapi.reasoning",
        "openaiapi.kimi_k3_format",
        "openaiapi.kimi_k3_structural_tag",
    ],
)
def test_legacy_modules_are_removed(removed_module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(removed_module)


def test_cli_args_remove_chat_encoding_and_expose_ksana_parsers(monkeypatch):
    arg_mod = _load_arg_utils_module(monkeypatch)
    engine_args_cls = arg_mod.EngineArgs

    captured = {}
    real_parse_known_args = argparse.ArgumentParser.parse_known_args

    def capture_parse_known_args(self, args=None, namespace=None):
        captured["parser"] = self
        return real_parse_known_args(self, args, namespace=namespace)

    monkeypatch.setattr(sys, "argv", ["ksana_service"])
    monkeypatch.setattr(argparse.ArgumentParser, "parse_known_args", capture_parse_known_args)
    monkeypatch.setattr(
        engine_args_cls,
        "from_config_file",
        classmethod(
            lambda cls, _path: cls(
                config_file="examples/ksana_llm.yaml",
                model_dir="/tmp/model",
                tokenizer_path="/tmp/model",
                model_type="deepseek_v3",
                endpoint="python",
                host="0.0.0.0",
                port=8080,
                access_log=True,
            )
        ),
    )

    parsed = engine_args_cls.from_command_line()
    assert not hasattr(parsed, "chat_encoding")
    parser = captured["parser"]
    option_strings = {opt for action in parser._actions for opt in action.option_strings}

    assert "--chat-encoding" not in option_strings
    assert "--openai-impl" not in option_strings
    assert "--tool-call-parser" in option_strings
    assert "--reasoning-parser" in option_strings
    assert "chat_encoding" not in engine_args_cls.__dataclass_fields__

    tool_help = next(
        a.help for a in parser._actions if "--tool-call-parser" in a.option_strings
    )
    for key in FunctionCallParser.ToolCallParserEnum:
        assert key in tool_help
    for alias in TOOL_CALL_PARSER_ALIASES:
        assert alias in tool_help

    reasoning_help = next(
        a.help for a in parser._actions if "--reasoning-parser" in a.option_strings
    )
    for key in ReasoningParser.DetectorMap:
        assert key in reasoning_help
    for alias in REASONING_PARSER_ALIASES:
        assert alias in reasoning_help

    with pytest.raises(SystemExit):
        parser.parse_args(["--chat-encoding", "auto"])


def test_ksana_enable_openai_v2_env_is_inert_and_config_is_clean(monkeypatch):
    svc_mod, arg_mod = _load_ksana_service_module(monkeypatch)
    monkeypatch.setenv("KSANA_ENABLE_OPENAI_V2", "1")

    cfg = OpenAIConfig()
    assert not hasattr(cfg, "openai_impl")
    assert not hasattr(cfg, "chat_encoding")

    svc = object.__new__(svc_mod.LLMService)
    svc.engine_args = SimpleNamespace(
        tool_call_parser="deepseekv32",
        reasoning_parser="deepseek-v3",
        enable_auto_tool_choice=True,
        tool_parser_plugin=None,
    )
    svc.reasoning_parser = "deepseek-v3"
    built_cfg = svc._openai_config()
    assert isinstance(built_cfg, OpenAIConfig)
    assert built_cfg.tool_call_parser == "deepseekv32"
    assert built_cfg.reasoning_parser == "deepseek-v3"
    assert built_cfg.enable_auto_tool_choice is True
    assert not hasattr(built_cfg, "chat_encoding")
    assert not hasattr(arg_mod.EngineArgs, "chat_encoding")


def test_unified_serving_and_converter_surfaces():
    assert not hasattr(RequestConverter, "format_chat_completion_response")
    for method in ("_process_messages",):
        sig = inspect.signature(getattr(KsanaOpenAIServingChat, method))
        assert "tool_parser" not in sig.parameters

    sig = inspect.signature(ReasoningParser.__init__)
    assert sig.parameters["tool_call_parser_active"].default is True


def test_stage3_converged_lifecycle_and_removed_eos_filters():
    """KSAN-1043: chat preprocessing moved out of KsanaOpenAIServing and _TrailingEosFilter removed."""
    for removed in (
        "_TrailingEosFilter",
        "_EOS_FILTER_PARSERS",
        "_EOS_SENTENCE_TOKEN",
    ):
        assert not hasattr(serving_chat_mod, removed)

    for chat_only_method in ("_init_chat_encoding", "_process_messages"):
        assert not hasattr(KsanaOpenAIServing, chat_only_method)
        assert hasattr(KsanaOpenAIServingChat, chat_only_method)
    for removed_method in (
        "_preprocess_chat",
        "_preprocess_chat_sync",
        "_preprocess_chat_core",
    ):
        assert not hasattr(KsanaOpenAIServingChat, removed_method)

    assert KsanaOpenAIServingChat.handle_request is OpenAIServingBase.handle_request
    assert KsanaOpenAIServingChat._convert_to_internal_request is not OpenAIServingBase._convert_to_internal_request
    assert KsanaOpenAIServingChat._handle_streaming_request is not OpenAIServingBase._handle_streaming_request
    assert KsanaOpenAIServingChat._handle_non_streaming_request is not OpenAIServingBase._handle_non_streaming_request
