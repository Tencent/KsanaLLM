# Copyright 2026 Tencent Inc.  All rights reserved.

"""Tool-choice response regressions adapted from the bad-case catalog."""

import json

import pytest

from tool_use.badcases.cases import BAD_CASES_BY_ID

from .corpus_utils import make_corpus_request
from .utils import IMPLS, RecordingToolParser, full_response, make_serving


pytestmark = pytest.mark.filterwarnings(
    "ignore:max_tokens is deprecated in favor of the max_completion_tokens field:DeprecationWarning"
)


NAMED_TOOL_CASE_IDS = (
    "specified_tool",
    "null_description_specified_tool",
)
REQUIRED_TOOL_CASE_IDS = (
    "required_tool",
    "required_tool_v2",
    "fully_think_required_stream",
    "fully_think_required_nostream",
    "fully_nothink_required_stream",
    "fully_nothink_required_nostream",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("case_id", NAMED_TOOL_CASE_IDS)
async def test_badcase_named_tool_projects_selected_call(case_id, impl):
    """【测试场景】：指定命名工具调用 (Named Tool Choice) 响应映射。

    【背景与目的】：
    基于 badcase catalog 中的历史 Case（如 `specified_tool`、`null_description_specified_tool`），
    验证当客户端显式指定调用某一具体工具时，服务层生成的 `ChatCompletionResponse` 只包含该指定函数
    及其 JSON 参数，finish_reason 为 `tool_calls`，且 `message.content` 为 None。
    """
    request = make_corpus_request(case_id)

    response = await full_response(
        make_serving(impl=impl),
        '{"query":"Tokyo"}',
        request,
    )

    choice = response.choices[0]
    assert choice.message.content is None
    assert len(choice.message.tool_calls) == 1
    assert choice.message.tool_calls[0].function.name == "tool_0"
    assert json.loads(choice.message.tool_calls[0].function.arguments) == {
        "query": "Tokyo"
    }
    assert choice.finish_reason == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("case_id", REQUIRED_TOOL_CASE_IDS)
async def test_badcase_required_tool_projects_parallel_calls(case_id, impl):
    """【测试场景】：强制工具调用 (`tool_choice="required"`) 下的并行工具调用生成与 ID 唯一性。

    【背景与目的】：
    涵盖各种思考与非思考、流式与非流式 required badcase。
    验证模型返回多个工具调用时，服务层能够将其完整映射为有序的 `tool_calls` 列表，
    每个调用具有独立的随机或哈希 ID，参数正确且 `finish_reason` 标记为 `tool_calls`。
    """
    spec = BAD_CASES_BY_ID[case_id]
    request = make_corpus_request(case_id)
    last_tool_name = f"tool_{spec.tool_count - 1}"
    model_output = json.dumps(
        [
            {"name": "tool_0", "parameters": {"query": "Tokyo"}},
            {"name": last_tool_name, "parameters": {"value": "Paris"}},
        ]
    )

    response = await full_response(make_serving(impl=impl), model_output, request)

    choice = response.choices[0]
    # v2 folds the stream, which has no content here; v1's non-streaming path returns "".
    assert choice.message.content == ("" if impl == "v1" else None)
    assert [call.function.name for call in choice.message.tool_calls] == [
        "tool_0",
        last_tool_name,
    ]
    assert [
        json.loads(call.function.arguments) for call in choice.message.tool_calls
    ] == [{"query": "Tokyo"}, {"value": "Paris"}]
    assert len({call.id for call in choice.message.tool_calls}) == 2
    assert choice.finish_reason == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize("impl", IMPLS)
async def test_badcase_tool_choice_none_bypasses_auto_parser(impl):
    """【测试场景】：禁用工具调用 (`tool_choice="none"`) 时绕过工具解析器。

    【背景与目的】：
    即使模型输出中包含类似工具调用的文本，但由于请求显式指定了 `tool_choice="none"`，
    验证服务层绝不将文本交由 ToolParser 提取，而是全量作为纯文本 content 返回，且 tool_calls 为空。
    """
    RecordingToolParser.received.clear()
    request = make_corpus_request("kimi_k26_toolnone_returntool")

    response = await full_response(
        make_serving(tool_parser=RecordingToolParser, impl=impl),
        "unexpected|call",
        request,
    )

    choice = response.choices[0]
    assert RecordingToolParser.received == []
    assert choice.message.content == "unexpected|call"
    assert choice.message.tool_calls == []
    assert choice.finish_reason == "stop"
