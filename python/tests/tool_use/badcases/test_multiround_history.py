# Copyright 2026 Tencent Inc.  All rights reserved.

"""多轮对话与工具调用历史结构 (Multiround History) 保真性校验。

验证包含工具调用反馈、多角色交替及 null content 的复杂对话历史在 Pydantic 请求校验前后保持拓扑与字段不变。
"""

import pytest

from openaiapi.openai_protocol import ChatCompletionRequest

from .builders import build_request
from .cases import BAD_CASES


HISTORY_CASES = tuple(
    case
    for case in BAD_CASES
    if "T" in case.roles or case.null_content or case.list_content
)
ROLE_CODES = {
    "system": "S",
    "user": "U",
    "assistant": "A",
    "tool": "T",
}


def _field(message, name, default=None):
    if isinstance(message, dict):
        return message.get(name, default)
    return getattr(message, name, default)


@pytest.mark.parametrize(
    "case", HISTORY_CASES, ids=lambda case: case.case_id
)
def test_badcase_multiround_history_shape_survives_validation(case):
    """【测试场景】：复杂多轮对话历史经过请求校验后的角色拓扑与引用完整性。

    【背景与目的】：
    遍历包含 Tool 消息 ("T")、Assistant 携带 null content 或 List 内容的历史 Badcase。
    验证：
    1. 消息角色顺序代码串（roles）在反序列化后与原始标注严格一致；
    2. 工具调用数量、tool 角色消息数量以及 tool_call_id 的绑定关系完备无缺失；
    3. Assistant 仅触发工具调用时的 `content: null` 语义在解析后完整保留。
    """
    request = ChatCompletionRequest.model_validate(build_request(case))

    roles = "".join(
        ROLE_CODES[_field(message, "role")] for message in request.messages
    )
    tool_calls = sum(
        len(list(_field(message, "tool_calls", None) or ()))
        for message in request.messages
    )
    tool_messages = [
        message
        for message in request.messages
        if _field(message, "role") == "tool"
    ]
    null_content = sum(
        _field(message, "content") is None for message in request.messages
    )

    assert roles == case.roles
    assert tool_calls == len(tool_messages) == case.roles.count("T")
    assert null_content == case.null_content
    assert all(_field(message, "tool_call_id") for message in tool_messages)
