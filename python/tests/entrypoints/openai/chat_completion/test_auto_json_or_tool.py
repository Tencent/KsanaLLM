# Copyright 2026 Tencent Inc.  All rights reserved.

"""DeepSeek V4.1 auto + JSON response_format：生成 DSML 得到 tool_calls，生成 JSON 答案留在 content。"""

import pytest

from openaiapi.reasoning import ReasoningParserManager
from openaiapi.tool_parsers import ToolParserManager

from . import kimi_k3_utils as kimi
from .utils import WEATHER_TOOL, make_request, make_serving


CALL = ('\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">北京</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
ANSWER = '{"city": "北京", "weather": "晴"}'
THINK_END_ID = 100_001
RESPONSE_FORMATS = [
    {"type": "json_object"},
    {"type": "json_schema", "json_schema": {"name": "weather", "schema": {"type": "object"}}},
]


def _serving(monkeypatch):
    reasoning = ReasoningParserManager.get_reasoning_parser("deepseek_v41")
    # 与真实 V4.1 词表一致，</think> 是单个 token；其余文字按字符编码。
    tokenizer = kimi.FakeTokenizer()
    tokenizer.controls = {"</think>": THINK_END_ID}
    monkeypatch.setattr(reasoning, "think_start_token_id", THINK_END_ID - 1)
    monkeypatch.setattr(reasoning, "think_end_token_ids", [THINK_END_ID])
    serving = make_serving(reasoning_parser=reasoning,
                           tool_parser=ToolParserManager.get_tool_parser("deepseek_v41"))
    serving.tokenizer = tokenizer
    serving.config.tool_call_parser = "deepseek_v41"
    serving.config.reasoning_parser = "deepseek_v41"
    return serving


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", RESPONSE_FORMATS)
@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("body,expected", [
    (CALL, {"content": "", "tools": [{"name": "get_weather", "arguments": {"city": "北京"}}],
            "finish_reason": "tool_calls"}),
    (ANSWER, {"content": ANSWER, "tools": [], "finish_reason": "stop"}),
])
async def test_v41_auto_json_tool_call_or_answer(monkeypatch, response_format, thinking, body, expected):
    serving = _serving(monkeypatch)
    request = make_request(tools=[WEATHER_TOOL], tool_choice="auto", response_format=response_format,
                           chat_template_kwargs={"thinking": thinking})
    assert serving._uses_model_structural_tag(request)
    # 与服务入口一致：DSML 解析器保留特殊 token，</think> 留在解码文本中。
    request = serving.tool_parser().adjust_request(request)
    ids = serving.tokenizer.encode(("reason</think>" if thinking else "") + body)

    response = await kimi.full(serving, request, [ids])
    full = kimi._message_semantics(response.choices[0].message, response.choices[0].finish_reason)
    assert full["reasoning"] == ("reason" if thinking else "")
    assert full["content"] == expected["content"]
    assert [{k: t[k] for k in ("name", "arguments")} for t in full["tools"]] == expected["tools"]
    assert full["finish_reason"] == expected["finish_reason"]

    request.stream = True
    for step in (1, 7, len(ids)):
        stream = (await kimi.stream(serving, request,
                                    [[ids[:end]] for end in range(step, len(ids) + step, step)]))[0]
        for key in ("reasoning", "content", "finish_reason"):
            assert stream[key] == full[key], (step, key)
        assert ([{k: t[k] for k in ("name", "arguments")} for t in stream["tools"]]
                == expected["tools"])
