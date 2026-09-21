# Copyright 2026 Tencent Inc.  All rights reserved.

"""Logprobs response regressions adapted from the bad-case catalog."""

import pytest

from .corpus_utils import make_corpus_request
from .utils import full_response, make_serving


pytestmark = pytest.mark.filterwarnings(
    "ignore:max_tokens is deprecated in favor of the max_completion_tokens field:DeprecationWarning"
)


@pytest.mark.asyncio
async def test_badcase_logprobs_projects_engine_candidates():
    """【测试场景】：推理引擎输出候选 Token Logprobs 映射为 OpenAI 响应格式。

    【背景与目的】：
    验证服务层能把底层推理引擎产生的 logprobs 多维结构准确映射到 OpenAI ChatCompletion 的
    `choice.logprobs.content` 结构，包括选中 token 的对数概率以及各位置的 `top_logprobs` 备选列表。
    """
    request = make_corpus_request("logprobs_r1")
    ksana_logprobs = [
        [
            [(ord("o"), -0.1), (ord("x"), -1.0)],
            [(ord("k"), -0.2), (ord("y"), -2.0)],
        ]
    ]

    response = await full_response(
        make_serving(),
        "ok",
        request,
        logprobs=ksana_logprobs,
    )

    choice = response.choices[0]
    assert choice.message.content == "ok"
    assert choice.logprobs is not None
    assert [item.token for item in choice.logprobs.content] == ["o", "k"]
    assert [item.logprob for item in choice.logprobs.content] == pytest.approx(
        [-0.1, -0.2]
    )
    assert [
        [candidate.token for candidate in item.top_logprobs]
        for item in choice.logprobs.content
    ] == [["o", "x"], ["k", "y"]]
    assert choice.finish_reason == "stop"
