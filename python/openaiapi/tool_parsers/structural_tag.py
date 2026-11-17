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
from utilize.logger import get_logger

from .abstract_tool_parser import ToolParserManager


logger = get_logger(__name__)

_KIMI_K3_STRUCTURAL_TAG_MODEL = "kimi_k3"
# auto + JSON response_format 时使用“工具调用或 JSON 答案”联合文法的模型。
_AUTO_JSON_OR_TOOL_MODELS = frozenset({"deepseek_v4_1"})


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


def _auto_json_answer_schema(request: Any, model: Optional[str]) -> Optional[Any]:
    """白名单模型的 auto + JSON response_format 请求返回答案 Schema，否则返回 None。"""
    response_format = getattr(request, "response_format", None)
    if (model not in _AUTO_JSON_OR_TOOL_MODELS
            or getattr(request, "tool_choice", None) not in (None, "auto")
            or response_format is None):
        return None
    if response_format.type == "json_object":
        return {"type": "object"}
    if response_format.type == "json_schema":
        return getattr(response_format.json_schema, "schema_", None)
    return None


def _or_json_answer(structural_tag: dict, answer_schema: Any, reasoning: bool) -> dict:
    """把 required 工具文法改成 OR(工具调用, JSON 答案)，思考段留在 OR 之外。

    builder 输出为 sequence[思考 tag, 工具序列]（思考开启）或工具序列（思考关闭）。
    """
    tool_format = structural_tag["format"]
    if reasoning:
        think, tool_format = tool_format["elements"]
    joint = {"type": "or", "elements": [
        tool_format, {"type": "json_schema", "json_schema": answer_schema}]}
    if reasoning:
        joint = {"type": "sequence", "elements": [think, joint]}
    return {**structural_tag, "format": joint}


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
    model = _resolve_structural_tag_model(
        tool_parser_name=tool_parser_name,
        structural_tag_model=structural_tag_model,
    )
    # 白名单模型的 auto + JSON 使用联合文法，跳过下面 auto 的启用条件。
    if (tool_choice in (None, "auto")
            and _auto_json_answer_schema(request, model) is None):
        if (getattr(request, "parallel_tool_calls", True) is not False
                and not any(tool.function.strict is True for tool in tools)):
            return False
        # 其他模型 auto 的 JSON 正文格式优先，不叠加工具参数或调用次数文法。
        # 用户自带 Structural Tag 同样保留完整文法，避免被工具协议覆盖。
        response_format = getattr(request, "response_format", None)
        if response_format is not None and response_format.type != "text":
            if response_format.type in ("json_object", "json_schema", "structural_tag"):
                return False
        else:
            structured_outputs = getattr(request, "structured_outputs", None)
            if structured_outputs is not None and structured_outputs.structural_tag is not None:
                return False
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
    """构建原生工具文法。

    auto 未选中 JSON response_format 或用户 Structural Tag 时，在 strict
    或禁止并行调用时启用。strict 约束工具参数，parallel_tool_calls 约束调用总数。
    白名单模型的 auto + JSON response_format 按 required 构建工具文法，再与 JSON
    答案组成 OR；其他情况直接返回 builder 的完整文法。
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
    answer_schema = _auto_json_answer_schema(request, model)
    try:
        structural_tag = get_model_structural_tag(
            model=model,
            tools=dumped_tools,
            tool_choice=(
                "required" if answer_schema is not None
                else _dump_tool_choice(tool_choice)
            ),
            reasoning=reasoning,
            parallel_tool_calls=parallel_tool_calls,
        ).model_dump(mode="json")
        if answer_schema is not None:
            structural_tag = _or_json_answer(structural_tag, answer_schema, reasoning)
        return dumps_structural_tag(structural_tag)
    except Exception as error:
        response_format = getattr(request, "response_format", None)
        logger.warning(
            "构建原生工具文法失败：model=%s, tools=%d, tool_choice=%s, "
            "response_format=%s, thinking=%s, error=%s: %s",
            model, len(tools), _dump_tool_choice(tool_choice),
            getattr(response_format, "type", None), reasoning,
            type(error).__name__, error,
        )
        raise
