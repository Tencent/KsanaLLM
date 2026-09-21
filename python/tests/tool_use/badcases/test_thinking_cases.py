# Copyright 2026 Tencent Inc.  All rights reserved.

"""各模型思考开关 (Thinking Flags) 在历史 Badcase 中的字段映射单测。

验证 DeepSeek、Kimi 与 Qwen 等模型各自的 reasoning parser 在读取历史 Badcase 请求时，
严格遵循各自绑定的字段名称与优先级规则。
"""

import pytest

from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.utils import get_enable_thinking_from_request

from .builders import build_request
from .cases import BAD_CASES


THINKING_CASES = tuple(
    case
    for case in BAD_CASES
    if case.thinking is not None or case.enable_thinking is not None
)


@pytest.mark.parametrize(
    "case", THINKING_CASES, ids=lambda case: case.case_id
)
def test_badcase_thinking_flags_follow_parser_specific_keys(case):
    """【测试场景】：跨模型异构思考开关参数读取与解析逻辑验证。

    【背景与目的】：
    遍历包含 `thinking` 或 `enable_thinking` 参数的历史 Badcase 样本。
    验证：
    1. DeepSeek (deepseek_v4) 仅绑定 `thinking` 字段，且默认为 False（仅当 thinking=True 时开启）；
    2. Kimi (kimi_k3) 优先读取 `thinking`，回退读取 `enable_thinking`，且默认为 True；
    3. Qwen (qwen3) 仅绑定 `enable_thinking`，且默认为 True。
    确保各模型不会受到不识别的外部思考字段干扰。
    """
    request = ChatCompletionRequest.model_validate(build_request(case))

    expected_kimi = (
        case.thinking
        if case.thinking is not None
        else case.enable_thinking
    ) is not False
    expected_qwen = case.enable_thinking is not False

    assert get_enable_thinking_from_request(
        request, "deepseek_v4"
    ) is (case.thinking is True)
    assert get_enable_thinking_from_request(
        request, "kimi_k3"
    ) is expected_kimi
    assert get_enable_thinking_from_request(
        request, "qwen3"
    ) is expected_qwen
