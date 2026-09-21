# Copyright 2026 Tencent Inc.  All rights reserved.

from __future__ import annotations

from typing import Sequence

from openaiapi.reasoning import ReasoningParserManager


PLAIN_TEXT = "A plain assistant response."


def make_reasoning_parser(config, monkeypatch):
    """按配置创建真实解析器，不加载模型，也不替换解析方法。

    某些解析器要求初始化时已有思考标签的 token ID，因此临时填入测试编号；pytest 会在测试后恢复。
    """
    parser_class = ReasoningParserManager.get_reasoning_parser(
        config.parser_name
    )
    if config.needs_token_ids:
        monkeypatch.setattr(parser_class, "think_start_token_id", 120_001)
        monkeypatch.setattr(parser_class, "think_end_token_ids", [120_002])
    return parser_class()


def stream_reasoning_chunks(parser, chunks: Sequence[str]):
    """按给定顺序逐块输入，模拟同一次生成不断追加文本；返回解析器实际发出的非空结果。

    previous_text 是此前全部输入，current_text 再加上本块，delta_text 只有本块。
    不修改返回片段，不额外 flush，避免测试工具替解析器修补输出。
    """
    deltas = []
    previous_text = ""
    previous_token_ids: list[int] = []
    for delta_text in chunks:
        # 字符编码只用于填充接口参数，不是真实 tokenizer 的分词结果。
        delta_token_ids = [ord(char) for char in delta_text]
        current_text = previous_text + delta_text
        current_token_ids = previous_token_ids + delta_token_ids
        delta = parser.extract_reasoning_content_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
        )
        if delta is not None:
            deltas.append(delta)
        previous_text = current_text
        previous_token_ids = current_token_ids
    return deltas


def stream_reasoning_output(parser, text: str):
    """把完整样本拆成单个字符再输入，让起止标签也跨越多次调用，而不是一次到齐。"""
    return stream_reasoning_chunks(parser, list(text))


def reconstruct_reasoning_deltas(deltas):
    """分别拼接所有思考片段和回答片段；不去空白、不删标签，以保留丢字或多发字符的证据。"""
    reasoning = "".join(delta.reasoning_content or "" for delta in deltas)
    content = "".join(delta.content or "" for delta in deltas)
    return reasoning or None, content or None
