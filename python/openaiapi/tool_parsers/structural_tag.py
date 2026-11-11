# Copyright 2026 Tencent Inc.  All rights reserved.

"""使用 XGrammar v0.2.8 约束模型原生工具协议。

维护说明见 ``csrc/runtime/structured_generation/README.md``。
"""

from __future__ import annotations

from typing import Any, Optional

try:
    from openaiapi._xgrammar import get_model_structural_tag
except ImportError:
    get_model_structural_tag = None

from openaiapi.openai_protocol import ChatCompletionNamedToolChoiceParam
from openaiapi.kimi_k3_structural_tag import (
    build_kimi_k3_auto_tool_call_structural_tag,
    build_kimi_k3_tool_structural_tag,
    dumps_structural_tag,
)
from openaiapi.utils import get_enable_thinking_from_request

from .abstract_tool_parser import ToolParserManager


_KIMI_K3_STRUCTURAL_TAG_MODEL = "kimi_k3"


def _dump_tool_choice(tool_choice: Any) -> Any:
    if isinstance(tool_choice, ChatCompletionNamedToolChoiceParam):
        return tool_choice.model_dump(mode="json", exclude_none=True)
    return tool_choice


def _resolve_structural_tag_model(
    *,
    tool_parser_name: Optional[str],
    structural_tag_model: Optional[str] = None,
) -> Optional[str]:
    if structural_tag_model is not None:
        return structural_tag_model
    if not tool_parser_name:
        return None
    parser_cls = ToolParserManager.get_tool_parser(tool_parser_name)
    return getattr(parser_cls, "structural_tag_model", None)


def uses_model_tool_structural_tag(
    request: Any,
    *,
    enable_auto_tool_choice: bool,
    tool_parser_name: Optional[str] = None,
    structural_tag_model: Optional[str] = None,
) -> bool:
    """判断最终采样约束是否使用模型原生工具文法，供转换器和解析器共用。"""
    tools = getattr(request, "tools", None)
    tool_choice = getattr(request, "tool_choice", None)
    if (
        not enable_auto_tool_choice
        or not tools
        or tool_choice == "none"
    ):
        return False
    if tool_choice in (None, "auto"):
        if (getattr(request, "parallel_tool_calls", True) is not False
                and not any(tool.function.strict is True for tool in tools)):
            return False
        # auto 的 JSON 正文格式优先，不叠加工具参数或调用次数文法。
        # 用户自带 Structural Tag 同样保留完整文法，避免被工具协议覆盖。
        response_format = getattr(request, "response_format", None)
        if response_format is not None and response_format.type != "text":
            if response_format.type in ("json_object", "json_schema", "structural_tag"):
                return False
        else:
            structured_outputs = getattr(request, "structured_outputs", None)
            if structured_outputs is not None and structured_outputs.structural_tag is not None:
                return False
    model = _resolve_structural_tag_model(
        tool_parser_name=tool_parser_name,
        structural_tag_model=structural_tag_model,
    )
    if model == _KIMI_K3_STRUCTURAL_TAG_MODEL:
        return True
    return model is not None and get_model_structural_tag is not None


def build_model_tool_structural_tag(
    request: Any,
    *,
    tool_parser_name: Optional[str],
    reasoning_parser_name: Optional[str],
    enable_auto_tool_choice: bool,
) -> Optional[str]:
    """构建原生工具文法；auto 的 JSON response_format 优先。

    auto 未选中 JSON response_format 或用户 Structural Tag 时，在 strict
    或禁止并行调用时启用。strict 约束工具参数，parallel_tool_calls 约束调用总数。
    直接返回 builder 的完整文法，不与正文格式组合。
    """
    if not uses_model_tool_structural_tag(
        request,
        enable_auto_tool_choice=enable_auto_tool_choice,
        tool_parser_name=tool_parser_name,
    ):
        return None
    model = _resolve_structural_tag_model(tool_parser_name=tool_parser_name)
    assert model is not None
    tools = request.tools
    tool_choice = getattr(request, "tool_choice", None)
    reasoning = get_enable_thinking_from_request(
        request,
        (
            _KIMI_K3_STRUCTURAL_TAG_MODEL
            if model == _KIMI_K3_STRUCTURAL_TAG_MODEL
            else reasoning_parser_name
        ),
    )

    parallel_tool_calls = getattr(request, "parallel_tool_calls", True) is not False

    if model == _KIMI_K3_STRUCTURAL_TAG_MODEL:
        if tool_choice == "required" or isinstance(
            tool_choice, ChatCompletionNamedToolChoiceParam
        ):
            structural_tag = build_kimi_k3_tool_structural_tag(
                tools,
                tool_choice=tool_choice,
                thinking_mode=reasoning,
                parallel_tool_calls=parallel_tool_calls,
            )
        else:
            structural_tag = build_kimi_k3_auto_tool_call_structural_tag(
                tools,
                thinking_mode=reasoning,
                parallel_tool_calls=parallel_tool_calls,
            )
        return dumps_structural_tag(structural_tag)

    assert get_model_structural_tag is not None
    dumped_tools = [
        tool.model_dump(mode="json", exclude_none=True) for tool in tools
    ]
    structural_tag = get_model_structural_tag(
        model=model,
        tools=dumped_tools,
        tool_choice=_dump_tool_choice(tool_choice),
        reasoning=reasoning,
        parallel_tool_calls=parallel_tool_calls,
    )
    return dumps_structural_tag(structural_tag.model_dump(mode="json"))
