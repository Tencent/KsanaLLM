# Copyright 2026 Tencent Inc.  All rights reserved.

"""Kimi-K3 推理思考通道解析器 (KimiK3ReasoningParser) 单元测试。

测试覆盖场景：
1. 通道标签解析：包括完整 think 标签、预填缺少起始标签、仅输出回答通道、未闭合容错、标签内部空白符兼容。
2. 思考开关控制：默认启用、显式关闭 (thinking=False / enable_thinking=False)、冲突配置优先级判断。
3. 下游协同：多通道协同（保留 tools 通道交给 ToolParser）、工具参数内嵌字面量 response 标签保护。
4. 流式传输与边界安全：逐字符分块、半标签前缀缓存防止泄漏、任意两分块边界切分验证、带缓冲非即时模式 flush。
5. 性能与幂等性：避免全历史回溯解析、flush 幂等性、丢弃无用 tools 通道时的安全截断。
"""

import pytest

from openaiapi.kimi_k3_format import MESSAGE_CLOSE, RESPONSE_CLOSE
from openaiapi.openai_protocol import ChatCompletionRequest, DeltaMessage
from openaiapi.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser
from openaiapi.utils import get_enable_thinking_from_request

from .common_tests import ReasoningParserTestConfig, ReasoningParserTests

# Kimi-K3 专用通道控制标签常量
THINK_OPEN = "<|open|>think<|sep|>"       # 思考通道起始标签
THINK_CLOSE = "<|close|>think<|sep|>"     # 思考通道结束标签
RESPONSE_OPEN = "<|open|>response<|sep|>"  # 正式回答通道起始标签
TOOLS_OPEN = "<|open|>tools<|sep|>"       # 工具调用通道起始标签（供后续工具解析器使用）

CONFIG = ReasoningParserTestConfig(
    parser_name="kimi_k3",
    output="plan<|close|>think<|sep|><|open|>response<|sep|>answer",
    reasoning="plan",
    content="answer",
    truncated_output="<|open|>think<|sep|>plan",
)


class TestKimiK3ReasoningParser(ReasoningParserTests):
    """继承通用思考解析测试套件，注入 Kimi-K3 格式配置以执行通用基类验证。"""

    @pytest.fixture
    def test_config(self) -> ReasoningParserTestConfig:
        """向公共测试套件注入 Kimi-K3 的思考/回答标签规范配置。"""
        return CONFIG


def _request(**kwargs):
    """构造用于单元测试的 ChatCompletionRequest 请求对象辅助函数。"""
    values = {
        "model": "test",
        "messages": [{"role": "user", "content": "hi"}],
    }
    values.update(kwargs)
    return ChatCompletionRequest(**values)


def _stream(text: str) -> list[DeltaMessage]:
    """模拟极限流式分块输入：逐字符输入文本并收集解析器每次吐出的 DeltaMessage。

    【测试目的】：模拟网络传输中极端的单字符分块（如标签被切为 '<'、'|'、'c' 等碎片），
    检验解析器内部的状态机与前缀缓冲机制是否能有效阻断未完整匹配的控制标签，
    确保客户端绝不会收到破损的控制标签片段。
    """
    parser = KimiK3ReasoningParser()
    deltas = []
    previous = ""
    for index in range(1, len(text) + 1):
        current = text[:index]
        delta = parser.extract_reasoning_content_streaming(
            previous,
            current,
            current[len(previous):],
            (),
            (),
            (),
        )
        if delta is not None:
            deltas.append(delta)
        previous = current
    return deltas


def test_consumed_think_prefix_splits_on_think_close():
    """【测试场景】：Prompt 模板已预填（prefill）思考起始标签，模型生成输出中缺少 THINK_OPEN。

    【背景与目的】：
    当推理框架以预填方式向模型注入 `<|open|>think<|sep|>` 时，模型生成的起始内容就是思考正文（如 "step"），
    紧随其后的是闭合标签 `<|close|>think<|sep|>` 与回答起始标签 `<|open|>response<|sep|>`。
    测试必须验证解析器在未捕获到显式 THINK_OPEN 的情况下，依然能够将 THINK_CLOSE 之前的内容正确归入思考字段，
    并将后续内容归入回答字段，避免将思考内容误判为普通回答。
    """
    parser = KimiK3ReasoningParser()
    reasoning, rest = parser.extract_reasoning_content(
        f"step{THINK_CLOSE}{RESPONSE_OPEN}done"
    )

    assert reasoning == "step"
    assert rest == "done"


def test_explicit_think_open_is_stripped():
    """【测试场景】：模型完整输出了标准思考通道与回答通道的全部起止标签。

    【背景与目的】：
    模型正常生成 `<|open|>think<|sep|>step<|close|>think<|sep|><|open|>response<|sep|>done`。
    验证非流式解析器能否准确剥除所有通道控制标签，分别提取纯净的思考正文 ("step") 和回答正文 ("done")。
    """
    parser = KimiK3ReasoningParser()
    reasoning, rest = parser.extract_reasoning_content(
        f"{THINK_OPEN}step{THINK_CLOSE}{RESPONSE_OPEN}done"
    )

    assert reasoning == "step"
    assert rest == "done"


def test_missing_think_markers_are_plain_content():
    """【测试场景】：未触发思考模式，模型直接输出回答通道。

    【背景与目的】：
    模型未进行显式思考，直接输出 `<|open|>response<|sep|>hello`。
    验证解析器不会因为缺少思考标签而产生异常，能够正确将 reasoning 判定为 None，并将 hello 作为纯文本回答返回。
    """
    parser = KimiK3ReasoningParser()
    reasoning, rest = parser.extract_reasoning_content(f"{RESPONSE_OPEN}hello")

    assert reasoning is None
    assert rest == "hello"


def test_thinking_disabled_returns_all_content():
    """【测试场景】：请求显式配置 thinking=False 关闭思考，但模型输出中仍然夹带了思考通道标签。

    【背景与目的】：
    客户端在请求中指定 `chat_template_kwargs={"thinking": False}`。
    验证思考解析器必须遵循用户配置，过滤/丢弃思考通道内容，仅提取并返回正式回答内容，且 reasoning 必须为 None。
    """
    parser = KimiK3ReasoningParser()
    reasoning, rest = parser.extract_reasoning_content(
        f"{THINK_OPEN}step{THINK_CLOSE}{RESPONSE_OPEN}done",
        _request(chat_template_kwargs={"thinking": False}),
    )

    assert reasoning is None
    assert rest == "done"


def test_enable_thinking_alias_disables_reasoning_split():
    """【测试场景】：请求使用别名参数 `enable_thinking=False` 关闭思考。

    【背景与目的】：
    验证兼顾不同客户端 SDK 的兼容性参数命名：当传入 `enable_thinking=False` 时，
    其行为与 `thinking=False` 完全一致，丢弃思考正文，只返回正式回答内容。
    """
    parser = KimiK3ReasoningParser()
    reasoning, rest = parser.extract_reasoning_content(
        f"{THINK_OPEN}step{THINK_CLOSE}{RESPONSE_OPEN}done",
        _request(chat_template_kwargs={"enable_thinking": False}),
    )

    assert reasoning is None
    assert rest == "done"


def test_kimi_k3_thinking_flag_prefers_thinking_over_enable_thinking():
    """【测试场景】：检验 Kimi-K3 思考模式开关解析函数 `get_enable_thinking_from_request` 的优先级策略。

    【背景与目的】：
    验证以下优先级与默认行为：
    1. 默认未指定时，Kimi-K3 默认开启思考 (True)。
    2. 单独设置 thinking=False 或 enable_thinking=False 时正确关闭思考 (False)。
    3. 单独设置 enable_thinking=True 时正确开启思考 (True)。
    4. 当 thinking=True 与 enable_thinking=False 同时存在（冲突场景）时，优先以标准的 thinking 为准 (True)。
    """
    assert get_enable_thinking_from_request(_request(), "kimi_k3") is True
    assert get_enable_thinking_from_request(
        _request(chat_template_kwargs={"thinking": False}), "kimi_k3"
    ) is False
    assert get_enable_thinking_from_request(
        _request(chat_template_kwargs={"enable_thinking": False}), "kimi_k3"
    ) is False
    assert get_enable_thinking_from_request(
        _request(chat_template_kwargs={"enable_thinking": True}), "kimi_k3"
    ) is True
    assert get_enable_thinking_from_request(
        _request(chat_template_kwargs={
            "thinking": True,
            "enable_thinking": False,
        }),
        "kimi_k3",
    ) is True


def test_tools_are_preserved_for_the_tool_parser():
    """【测试场景】：多通道共存——模型输出依次包含思考过程、正式回答以及工具调用通道。

    【背景与目的】：
    模型输出结构为：思考 (reason) + 回答 (answer) + 工具调用 (`<|open|>tools<|sep|>calls`)。
    在执行流中，Reasoning Parser 处于前置链路，Tool Parser 处于后置链路。
    验证思考解析器在提取思考正文并清洗回答通道外层包装后，后续的 `<|open|>tools...` 通道及其参数必须原样完整保留，
    绝不能被思考解析器错误吞噬或损坏，以便下游工具解析器继续处理。
    """
    parser = KimiK3ReasoningParser()
    rest_text = f"{RESPONSE_OPEN}answer{TOOLS_OPEN}calls"
    reasoning, rest = parser.extract_reasoning_content(
        f"reason{THINK_CLOSE}{rest_text}",
        _request(
            tools=[{
                "type": "function",
                "function": {"name": "calc", "parameters": {"type": "object"}},
            }]
        ),
    )

    assert reasoning == "reason"
    assert rest == f"answer{TOOLS_OPEN}calls"


def test_response_open_recovers_unclosed_think():
    """【测试场景】：异常容错——模型遗漏了思考闭合标签 THINK_CLOSE，直接开始输出回答通道 RESPONSE_OPEN。

    【背景与目的】：
    因模型生成异常或上下文切断，未输出 `<|close|>think<|sep|>`，直接出现 `<|open|>response<|sep|>answer`。
    验证解析器能够自愈容错：将 RESPONSE_OPEN 视为思考状态的硬终止边界，将之前的内容识别为思考，
    将 RESPONSE_OPEN 之后的内容识别为回答，防止回答内容被错误吞没到思考字段中。
    """
    parser = KimiK3ReasoningParser()
    reasoning, rest = parser.extract_reasoning_content(
        f"{THINK_OPEN}reason{RESPONSE_OPEN}answer"
    )

    assert reasoning == "reason"
    assert rest == "answer"


def test_compatible_whitespace_inside_marker_is_accepted():
    """【测试场景】：模型生成的控制标签内部出现非标空白符变体（如 `<|close|> think <|sep|>`）。

    【背景与目的】：
    部分模型微调权重或解码生成在输出通道名两侧偶发带有空格（例如 `<|close|> think <|sep|>`）。
    验证解析器的正则匹配能够对标签内部空白符具备容错性，依然准确识别思考边界并提取正文，提高解析鲁棒性。
    """
    parser = KimiK3ReasoningParser()
    # 输入结构：思考 step + 带空格的思考结束标签 + 回答开始标签 + 回答 done
    reasoning, rest = parser.extract_reasoning_content(
        f"step<|close|> think <|sep|>{RESPONSE_OPEN}done"
    )

    assert reasoning == "step"
    assert rest == "done"


def test_streaming_does_not_leak_partial_think_markers():
    """【测试场景】：逐字符流式输入下，严防未闭合控制标签的前缀碎片向客户端泄漏。

    【背景与目的】：
    模拟网络每个字符逐一到来的极端场景，输入包含 "ab" + THINK_CLOSE + RESPONSE_OPEN + "cd"。
    当收到 '<'、'<|'、'<|close|>' 等半截标签前缀时，解析器必须将其暂存至 internal buffer，
    绝对不能把这些控制标签的字符碎片当作思考或回答正文流出。
    最终拼接的 reasoning_content 必须严格等于 "ab"，且所有发出的 delta 均不得包含任何控制标签标记。
    """
    text = f"ab{THINK_CLOSE}{RESPONSE_OPEN}cd"
    deltas = _stream(text)
    reasoning = "".join(delta.reasoning_content or "" for delta in deltas)

    assert reasoning == "ab"
    assert all(
        "<|open|>" not in (delta.reasoning_content or "") for delta in deltas
    )
    assert all(
        "<|close|>" not in (delta.reasoning_content or "") for delta in deltas
    )


def test_is_reasoning_end_uses_latest_open_close_pair():
    """【测试场景】：Token 序列级别判断思考是否结束（基于最新一对 start/end token）。

    【背景与目的】：
    验证 `is_reasoning_end(token_ids)` 的状态判断机制：
    1. 序列仅包含 `[2, 3]` (结束标记) 时 -> 思考已结束 (True)。
    2. 序列在 `[2, 3]` 之后又出现了 `1` (重新开启思考) -> 思考未结束 (False)。
    3. 序列在重新开启后再次出现 `[2, 3]` (最终结束) -> 思考已结束 (True)。
    确保状态机始终以 token 序列尾部最新的状态标记为准。
    """
    parser = KimiK3ReasoningParser()
    parser.think_start_token_ids = [1]
    parser.think_end_token_ids = [2, 3]

    assert parser.is_reasoning_end([2, 3]) is True
    assert parser.is_reasoning_end([2, 3, 1]) is False
    assert parser.is_reasoning_end([2, 3, 1, 2, 3]) is True


def test_thinking_disabled_is_already_ended():
    """【测试场景】：思考被禁用时的 Token 级方法行为。

    【背景与目的】：
    当 `_thinking_enabled=False` 时：
    1. `is_reasoning_end()` 应当立即返回 True，无需等待任何结束 token。
    2. `extract_content_ids()` 应当将接收到的全部 token 原样归为回答正文。
    """
    parser = KimiK3ReasoningParser()
    parser._thinking_enabled = False

    assert parser.is_reasoning_end([9, 9, 9]) is True
    assert parser.extract_content_ids([9, 9, 9]) == [9, 9, 9]


@pytest.mark.parametrize("stream_reasoning", [False, True])
@pytest.mark.parametrize("prefix,separator", [
    ("", THINK_CLOSE),
    (THINK_OPEN, THINK_CLOSE),
    ("<|open|> think <|sep|>", "<|close|> think <|sep|>"),
    (THINK_OPEN, ""),
    (THINK_OPEN, "<|close|>think"),
])
def test_every_two_chunk_boundary(prefix, separator, stream_reasoning):
    """【测试场景】：分块边界穷举测试——在任意字符切分点将输入拆为两块送入解析器。

    【背景与目的】：
    在网络流式传输中，chunk 的边界可能是任意的，往往恰好截断在控制标签内部（例如 `<|cl` 和 `ose|>...`）。
    本用例遍历从 0 到字符串全长的每一个下标位置执行 2-chunk 切分，并同时交叉覆盖：
    - 前缀省略（prefill 场景）
    - 前缀带标准标签与带空格标签
    - 结束标签缺失、残缺
    - 即时流式输出模式 (stream_reasoning=True) 与缓冲模式 (stream_reasoning=False)
    验证不论切分边界落在哪里，合并后的 reasoning 与 content 始终稳定正确，且后续 flush 无残留。
    """
    text = f"{prefix} plan \n{separator}{RESPONSE_OPEN}answer{RESPONSE_CLOSE}{MESSAGE_CLOSE}"
    for split in range(len(text) + 1):
        parser = KimiK3ReasoningParser()
        parser.stream_reasoning = stream_reasoning
        previous = ""
        deltas = []
        for chunk in (text[:split], text[split:]):
            result = parser.extract_reasoning_content_streaming(
                previous, previous + chunk, chunk, (), (), (),
            )
            if result:
                deltas.append(result)
            previous += chunk
        assert "".join(delta.reasoning_content or "" for delta in deltas) == " plan \n"
        assert "".join(delta.content or "" for delta in deltas) == "answer"
        assert parser.flush_streaming() is None


@pytest.mark.parametrize("suffix,expected", [("<", "<"), ("<|close|>thi", "")])
def test_buffered_reasoning_is_flushed_once(suffix, expected):
    """【测试场景】：非即时流式输出思考 (stream_reasoning=False) 模式下的尾部缓冲清空与幂等性。

    【背景与目的】：
    当 stream_reasoning 为 False 时，思考内容必须暂存在解析器内部，直至流结束时由 flush_streaming() 统一吐出。
    测试两种尾部字符情况：
    1. 末尾为普通文本符号 `<`：flush 时必须将其保留并追加到思考内容中返回。
    2. 末尾为残缺的控制标签 `<|close|>thi`：属于未完整生成的协议标签碎片，flush 时必须安全丢弃，不得作为思考正文泄漏。
    同时验证 flush_streaming() 的幂等性：第二次调用必须返回 None，防止重复发送。
    """
    parser = KimiK3ReasoningParser()
    parser.stream_reasoning = False
    previous = ""
    for chunk in (THINK_OPEN, "plan", suffix):
        assert parser.extract_reasoning_content_streaming(
            previous, previous + chunk, chunk, (), (), (),
        ) is None
        previous += chunk

    assert parser.flush_streaming().reasoning_content == "plan" + expected
    assert parser.flush_streaming() is None


def test_reasoning_parses_only_the_pending_suffix_and_delta(monkeypatch):
    """【测试场景】：流式增量解析性能测试——防范全历史文本重复扫描导致的 O(N^2) 性能衰退。

    【背景与目的】：
    当长思考链持续输出 64 个 chunk（每个 64 字符）、且均为普通文本无控制标签时，
    流式解析器内部应当只扫描“未决定的后缀缓冲区 + 当前到达的 chunk 增量”，而不是每次都对累积的历史全文做正则匹配。
    通过 monkeypatch 拦截 `_split_channels`，断言每次交由正则拆分的字符串长度恒定为 64，
    证明时间复杂度维持在 O(N) 线性增量级别。
    """
    parser = KimiK3ReasoningParser()
    split_channels = parser._split_channels
    parsed_lengths = []

    def record_input(text, in_reasoning):
        parsed_lengths.append(len(text))
        return split_channels(text, in_reasoning)

    monkeypatch.setattr(parser, "_split_channels", record_input)
    previous = ""
    for _ in range(64):
        chunk = "r" * 64
        result = parser.extract_reasoning_content_streaming(
            previous, previous + chunk, chunk, (), (), (),
        )
        assert result.reasoning_content == chunk
        assert parser._buffer == ""
        previous += chunk
    assert parsed_lengths == [64] * 64


def test_tool_arguments_are_not_unwrapped_as_response_content():
    """【测试场景】：工具调用的参数内容中包含字面量 response 标签字符串。

    【背景与目的】：
    当模型调用工具时，其生成的 JSON 参数内部可能碰巧包含 `<|open|>response<|sep|>` 或 `<|close|>response<|sep|>`
    （例如用户要求模型将一段模板字符串传递给工具函数）。
    验证思考解析器能够识别出当前已处于 tools 通道内，绝不能把工具参数中的 response 标签误当作回答外层标签而错误剥除，
    必须完整原样透传工具通道全文。
    """
    tools = f'{TOOLS_OPEN}<|open|>argument key="text"<|sep|>{RESPONSE_OPEN}literal{RESPONSE_CLOSE}'
    deltas = _stream(f"plan{THINK_CLOSE}{tools}")

    assert "".join(delta.reasoning_content or "" for delta in deltas) == "plan"
    assert "".join(delta.content or "" for delta in deltas) == tools


def test_skipped_think_with_split_whitespace_close_after_tools():
    """【测试场景】：异常输出顺序——模型跳过思考直接输出 answer，紧随 tools 通道，并在最后追加了带空格的迟到 THINK_CLOSE。

    【背景与目的】：
    测试异常的跨通道状态恢复：
    模型先输出 answer，在未遇到明确通道标签前部分前缀可能先被暂存或投递，但一旦确认 response/tools，
    整个 content 必须完整恢复出 answer 以及后续的 tools 调用内容，
    同时尾部带空格的迟到思考闭合标签 `<|close|> think <|sep|>` 必须被正确剔除，不泄漏到正文中。
    """
    tools = f'{TOOLS_OPEN}<|open|>call tool="calc"<|sep|><|close|>call<|sep|>'
    deltas = _stream(f"answer{RESPONSE_CLOSE}{tools}<|close|> think <|sep|>")

    assert "answer".startswith("".join(delta.reasoning_content or "" for delta in deltas))
    assert "".join(delta.content or "" for delta in deltas) == "answer" + tools


def test_kimi_parsers_use_text_interfaces_without_tokenizer():
    """【测试场景】：验证 Kimi-K3 解析器的解耦架构约束——纯文本流接口设计。

    【背景与目的】：
    Kimi-K3 的思考与工具调用解析器均基于高效的文本流式状态机设计，不依赖本地 tokenizer 实例，
    也不应暴露 tokenizer 依赖型接口（如 extract_reasoning_content_with_tokens）。
    本用例验证两个解析器在不注入 tokenizer 的情况下正常工作，保证服务层接口的精简与解耦。
    """
    from openaiapi.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser
    from openaiapi.tool_parsers.kimi_k3_tool_parser import KimiK3ToolParser
    for parser in (KimiK3ReasoningParser(), KimiK3ToolParser()):
        assert not hasattr(parser, 'tokenizer')
        assert not hasattr(parser, 'extract_reasoning_content_with_tokens')
        assert not hasattr(parser, 'extract_tool_calls_with_tokens')


@pytest.mark.parametrize('prefix', [
    '<|open|>response<|sep|>answer<|close|>response<|sep|>',
    'answer<|close|>response<|sep|>',
])
@pytest.mark.parametrize('tail', ['<', '<|close|>thi'])
def test_discarded_tools_do_not_reappear_during_flush(prefix, tail):
    """【测试场景】：未挂载下游工具解析器时，丢弃非预期的 tools 通道内容，并防范 flush 泄漏。

    【背景与目的】：
    当请求未启用 tools 解析（即下游无 Tool Parser 处理 tools）时，模型若意外生成了 tools 通道数据
    （其中可能包含工具内部私密参数 secret），思考解析器应通过 strip_content_streaming 将其拦截剥除。
    用例同时模拟 tools 起始标签被分块切割（'<|open|>too' + 'ls<|sep|>secret'）以及尾部残留半截标签的情况，
    验证在整个流处理及最终 flush_streaming() 时，被丢弃的 tools 内容绝不会复现泄漏，最终 content 仅为 'answer'。
    """
    from openaiapi.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser

    parser = KimiK3ReasoningParser()
    parser._thinking_enabled = False
    previous = ''
    content = ''
    for delta in [prefix, '<|open|>too', 'ls<|sep|>secret', tail]:
        parser.extract_reasoning_content_streaming(previous, previous + delta, delta, [], [], [])
        result = parser.strip_content_streaming(previous, previous + delta)
        if result:
            assert not result.reasoning_content
            content += result.content or ''
        previous += delta
    final = parser.flush_streaming()
    assert final is None or not final.content
    assert content == 'answer'


@pytest.mark.parametrize('chunk_size', [1, 3, 7, 10000])
def test_skipped_think_late_close_is_not_resent(chunk_size):
    """【测试场景】：跳过思考且末尾带有迟到 THINK_CLOSE 时，验证不同 chunk 分块大小下的内容一致性与防重复发送。

    【背景与目的】：
    测试模型输出序列为：`answer` + `RESPONSE_CLOSE` + `tools 调用` + 迟到的 `THINK_CLOSE`。
    按 1、3、7 以及整包 (10000) 等不同 chunk 大小喂入解析器，
    验证：
    1. 迟到的 THINK_CLOSE 和已闭合的 RESPONSE_CLOSE 会被静默移除，不泄漏在正文中。
    2. 回答与 tools 正文均被完整保留，且不会因标签迟到触发二次重复发送。
    3. 流结束调用 flush_streaming() 返回 None。
    """
    from openaiapi.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser

    parser = KimiK3ReasoningParser()
    text = ('answer<|close|>response<|sep|><|open|>tools<|sep|>'
            '<|open|>call tool="calc" index="1"<|sep|><|close|>call<|sep|>'
            '<|close|>tools<|sep|><|close|>think<|sep|>')
    previous = ''
    content = ''
    reasoning = ''
    for end in range(chunk_size, len(text) + chunk_size, chunk_size):
        current = text[:end]
        result = parser.extract_reasoning_content_streaming(
            previous, current, current[len(previous):], [], [], [])
        if result:
            reasoning += result.reasoning_content or ''
            content += result.content or ''
        previous = current
    assert content == text.replace('<|close|>response<|sep|>', '').replace('<|close|>think<|sep|>', '')
    assert 'answer'.startswith(reasoning)
    assert parser.flush_streaming() is None


def test_reasoning_buffer_is_only_the_unresolved_suffix():
    """【测试场景】：流式内部暂存缓冲区 (parser._buffer) 状态演变及尾部残余字符处理验证。

    【背景与目的】：
    细粒度检验流式解析器内部缓冲区的精准状态迁移：
    1. Chunk 1 送入 "reason<|close|>thi"：
       - "reason" 为确定思考内容，立即流出。
       - "<|close|>thi" 为潜在控制标签的前缀，暂存入 `_buffer`，不向外泄漏。
    2. Chunk 2 送入 "nk<|sep|><|open|>response<|sep|>answer <"：
       - 补全 THINK_CLOSE 与 RESPONSE_OPEN 标签并完成状态切换。
       - "answer " 为确定回答内容，立即流出。
       - 末尾单个字符 "<" 因可能是下一个标签的前缀，被放入 `_buffer`。
    3. 流结束调用 flush_streaming()：
       - 确认不再有后续字符，原本存疑的 `<` 被确认为普通正文内容并吐出。
       - 缓冲区 `_buffer` 彻底清空为 ""。
    """
    from openaiapi.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser

    parser = KimiK3ReasoningParser()
    first = 'reason<|close|>thi'
    result = parser.extract_reasoning_content_streaming('', first, first, [], [], [])
    assert result.reasoning_content == 'reason'
    assert parser._buffer == '<|close|>thi'
    second = first + 'nk<|sep|><|open|>response<|sep|>answer <'
    result = parser.extract_reasoning_content_streaming(first, second, second[len(first):], [], [], [])
    assert not result.reasoning_content
    assert result.content == 'answer '
    assert parser._buffer == '<'
    assert parser._in_reasoning is False
    assert parser.flush_streaming().content == '<'
    assert parser._buffer == ''
