# Copyright 2026 Tencent Inc.  All rights reserved.

"""thinking 开启判定的穷举矩阵单测（方案 P0，域 D / 域 B 判定层）。

被测对象是纯函数 ``get_enable_thinking_from_request(request, parser_name)``
（``openaiapi/utils.py``）——它把"请求里的思考开关字段"翻译成布尔值，且
**按 reasoning parser 名读取各自约定的字段**。此前该函数没有直接的、覆盖全
分支的单测：kimi_k3 只在目录外文件里点测了一部分，badcase 也只覆盖语料里出
现过的组合。

顶层 ``reasoning_effort`` 由 ``ChatCompletionRequest`` 先归一化为默认的
``chat_template_kwargs.thinking=true``，因此同一判定同时作用于模板编码和
reasoning parser；客户端显式提供的 ``thinking`` 值仍具有更高优先级。

矩阵刻意包含"字段兼容"这一团队重点关注的场景：请求给了**当前模型并不识别**
的思考字段时，思考态应保持该 parser 的默认，而**不被错误字段影响**。例如
qwen3/glm45 只认 ``enable_thinking``，请求里只给 ``thinking`` 时不应改变结果；
deepseek 只认 ``thinking``，请求里只给 ``enable_thinking`` 时同样不应改变结果。

参见：docs/design/openaiapi/openai-parser-test-plan.md §5.1 / §7.1。
"""

import pytest

from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.utils import get_enable_thinking_from_request


def _request(chat_template_kwargs=None) -> ChatCompletionRequest:
    values = {
        "model": "test",
        "messages": [{"role": "user", "content": "hi"}],
    }
    if chat_template_kwargs is not None:
        values["chat_template_kwargs"] = chat_template_kwargs
    return ChatCompletionRequest(**values)


# (parser_name, chat_template_kwargs, expected_enable_thinking)
# 每行末尾注释说明它锁住的是"默认态""正确字段"还是"错误字段被忽略"。
THINKING_MATRIX = [
    # deepseek_v3 / deepseek_v4：只认 `thinking`，默认关闭。
    ("deepseek_v3", None, False),                       # 缺省 -> 默认关
    ("deepseek_v3", {}, False),                         # 空 kwargs -> 默认关
    ("deepseek_v3", {"thinking": False}, False),        # 正确字段关
    ("deepseek_v3", {"thinking": True}, True),          # 正确字段开
    ("deepseek_v3", {"enable_thinking": True}, False),  # 错误字段被忽略 -> 仍关
    ("deepseek_v4", None, False),
    ("deepseek_v4", {"thinking": True}, True),
    ("deepseek_v4", {"enable_thinking": True}, False),  # 错误字段被忽略 -> 仍关
    # kimi_k2：只认 `thinking`，默认开启；仅 `thinking is False` 关闭。
    ("kimi_k2", None, True),                            # 缺省 -> 默认开
    ("kimi_k2", {}, True),                              # 空 kwargs -> 默认开
    ("kimi_k2", {"thinking": False}, False),            # 正确字段关
    ("kimi_k2", {"thinking": True}, True),              # 正确字段开
    ("kimi_k2", {"enable_thinking": False}, True),      # 错误字段被忽略 -> 仍开
    # kimi_k3：优先 `thinking`，回退 `enable_thinking`，默认开启。
    ("kimi_k3", None, True),                            # 缺省 -> 默认开
    ("kimi_k3", {"thinking": False}, False),            # 主字段关
    ("kimi_k3", {"thinking": True}, True),              # 主字段开
    ("kimi_k3", {"enable_thinking": False}, False),     # 回退字段关
    ("kimi_k3", {"enable_thinking": True}, True),       # 回退字段开
    ("kimi_k3", {"thinking": True, "enable_thinking": False}, True),  # 主字段优先
    # qwen3 / glm45：只认 `enable_thinking`，默认开启。
    ("qwen3", None, True),                              # 缺省 -> 默认开
    ("qwen3", {}, True),                                # 空 kwargs -> 默认开
    ("qwen3", {"enable_thinking": False}, False),       # 正确字段关
    ("qwen3", {"enable_thinking": True}, True),         # 正确字段开
    ("qwen3", {"thinking": False}, True),               # 错误字段被忽略 -> 仍开
    ("glm45", None, True),
    ("glm45", {"enable_thinking": False}, False),
    ("glm45", {"thinking": False}, True),               # 错误字段被忽略 -> 仍开
    # 未注册名：宽松兜底，默认开启。
    ("mystery_parser", None, True),
    ("mystery_parser", {"thinking": False}, True),
    # 空 / 缺省 parser 名：判定为关闭。
    ("", None, False),
    (None, None, False),
]


@pytest.mark.parametrize(
    "parser_name, chat_template_kwargs, expected",
    THINKING_MATRIX,
    ids=[
        f"{name or 'none'}-{kwargs}" for name, kwargs, _ in THINKING_MATRIX
    ],
)
def test_enable_thinking_judgment_matrix(
    parser_name, chat_template_kwargs, expected
):
    """【测试场景】：思考开关判定穷举矩阵——按各模型规则精准提取开关，并对异构字段保持默认行为。

    【背景与目的】：
    验证 `get_enable_thinking_from_request` 在全量 parser 命名与 `chat_template_kwargs` 组合下的判定规则：
    1. 默认态：当未提供 kwargs 或 kwargs 为空时，按对应模型规范赋予默认开关值（如 deepseek 默认关，kimi/qwen/glm 默认开）。
    2. 有效配置：当提供各模型绑定的合法字段时（如 deepseek 认 thinking，qwen 认 enable_thinking），正确响应布尔值设置。
    3. 异构字段防串扰：传入其他模型使用的非约定字段时（如给 deepseek 传 enable_thinking），该字段被安全忽略，维持模型默认值。
    4. 优先级与降级：如 kimi_k3 支持 thinking 优先于 enable_thinking，兜底未知 parser 宽容默认开，空 parser 判定关。
    """
    result = get_enable_thinking_from_request(
        _request(chat_template_kwargs), parser_name
    )

    assert result is expected


def test_wrong_field_does_not_toggle_thinking_for_qwen():
    """【测试场景】：Qwen 系列模型（只认 enable_thinking）在误传 thinking 字段时的防误触验证。

    【背景与目的】：
    业务调用中客户端可能混用 OpenAI/DeepSeek 习惯的 `thinking` 参数传递给 Qwen 模型。
    验证防误触保护：无论请求中传入 `thinking: False` 还是 `thinking: True`，
    由于 Qwen 仅绑定 `enable_thinking`，未识别的 `thinking` 参数一律被静默忽略，
    判定结果必须恒等于默认状态（开启思考 True）。
    """
    baseline = get_enable_thinking_from_request(_request(), "qwen3")

    assert baseline is True
    assert get_enable_thinking_from_request(
        _request({"thinking": False}), "qwen3"
    ) is baseline
    assert get_enable_thinking_from_request(
        _request({"thinking": True}), "qwen3"
    ) is baseline


def test_wrong_field_does_not_toggle_thinking_for_deepseek():
    """【测试场景】：DeepSeek 系列模型（只认 thinking）在误传 enable_thinking 字段时的防误触验证。

    【背景与目的】：
    业务调用中客户端可能混用 Qwen 习惯的 `enable_thinking` 参数传递给 DeepSeek 模型。
    验证防误触保护：无论请求中传入 `enable_thinking: True` 还是 `enable_thinking: False`，
    由于 DeepSeek 仅绑定 `thinking`，未识别的 `enable_thinking` 参数一律被静默忽略，
    判定结果必须恒等于默认状态（关闭思考 False）。
    """
    baseline = get_enable_thinking_from_request(_request(), "deepseek_v3")

    assert baseline is False
    assert get_enable_thinking_from_request(
        _request({"enable_thinking": True}), "deepseek_v3"
    ) is baseline
    assert get_enable_thinking_from_request(
        _request({"enable_thinking": False}), "deepseek_v3"
    ) is baseline


@pytest.mark.parametrize("parser_name", ["deepseek_v3", "deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize("reasoning_effort", ["low", "high", "max"])
def test_reasoning_effort_enables_deepseek_thinking(parser_name, reasoning_effort):
    """顶层 reasoning_effort 在未显式指定 thinking 时默认开启思考。"""
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort=reasoning_effort,
    )

    assert request.chat_template_kwargs == {
        "thinking": True,
        "enable_thinking": True,
    }
    assert get_enable_thinking_from_request(request, parser_name) is True


def test_explicit_thinking_overrides_reasoning_effort_default():
    """显式 thinking 开关优先于 reasoning_effort 补充的默认值。"""
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="high",
        chat_template_kwargs={"thinking": False},
    )

    assert request.chat_template_kwargs == {
        "thinking": False,
        "enable_thinking": True,
    }
    assert get_enable_thinking_from_request(request, "deepseek_v4") is False
