# Copyright 2026 Tencent Inc. All rights reserved.

"""使用固定版本的真实 matcher 验证参数约束与调用总数相互独立。"""

import pytest
import xgrammar as xgr

from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.request_converter import RequestConverter

pytestmark = pytest.mark.skipif(
    not hasattr(xgr, "StructuralTag"),
    reason="requires xgrammar >= 0.2.8 StructuralTag",
)


@pytest.fixture(scope="module")
def compiler():
    return xgr.GrammarCompiler(xgr.TokenizerInfo([bytes([i]) for i in range(256)] + [b"<eos>"],
                                                 stop_token_ids=[256]), max_threads=1)


def request_config(parser, *, parallel=False, strict=False, thinking=False, choice="auto", extra=None):
    tools = [{"type": "function", "function": {
        "name": name, "strict": strict if name == "calc" else False,
        "parameters": {"type": "object", "properties": {"x": {"type": "integer"}},
                       "required": ["x"], "additionalProperties": False},
    }} for name in ("calc", "other")]
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "calculate"}],
                                    tools=tools, tool_choice=choice, parallel_tool_calls=parallel,
                                    chat_template_kwargs={"thinking": thinking, "enable_thinking": thinking},
                                    **(extra or {}))
    converter = RequestConverter(OpenAIConfig(tool_call_parser=parser, reasoning_parser=parser,
                                              enable_auto_tool_choice=True))
    return converter.convert_chat_completion(request)["sampling_config"]


def output(parser, calls, *, thinking=False, body=""):
    if parser == "kimi_k3":
        prefix = "reason<|close|>think<|sep|>" if thinking else ""
        if not calls:
            return prefix + body
        tags = "".join(f'<|open|>call tool="{name}" index="{i + 1}"<|sep|>'
                       f'<|open|>argument key="x" type="number"<|sep|>{value}'
                       '<|close|>argument<|sep|><|close|>call<|sep|>' for i, (name, value) in enumerate(calls))
        return prefix + body + '<|open|>tools<|sep|>' + tags + '<|close|>tools<|sep|>'
    prefix = "reason</think>" if thinking else ""
    outer = " calls" if parser == "deepseek_v41" else "tool_calls"
    invoke = " invoke" if parser == "deepseek_v41" else "invoke"
    if not calls:
        return prefix + body
    parameter = " parameter" if parser == "deepseek_v41" else "parameter"
    tags = "".join(f'<｜DSML｜{invoke} name="{name}">\n'
                   f'<｜DSML｜{parameter} name="x" string="{str(value.startswith(chr(34))).lower()}">'
                   f'{value.strip(chr(34))}</｜DSML｜{parameter}>\n'
                   f'</｜DSML｜{invoke}>\n' for name, value in calls)
    return prefix + body + f'<｜DSML｜{outer}>\n' + tags + f'</｜DSML｜{outer}>'


def accepts(compiler, config, text):
    compiled = compiler.compile_structural_tag(config["structural_tag"])
    matcher = xgr.GrammarMatcher(compiled)
    return matcher.accept_string(text) and matcher.accept_token(256)


@pytest.mark.parametrize("parser", ["kimi_k3", "deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_auto_single_call_and_independent_schema(compiler, parser, thinking, strict):
    config = request_config(parser, strict=strict, thinking=thinking)
    assert accepts(compiler, config, output(parser, [], thinking=thinking, body="hello"))
    assert accepts(compiler, config, output(parser, [("calc", "1")], thinking=thinking))
    for name in ("calc", "other"):
        assert not accepts(compiler, config, output(parser, [("calc", "1"), (name, "2")], thinking=thinking))
    assert accepts(compiler, config, output(parser, [("calc", '"wrong"')], thinking=thinking)) is (not strict)
    assert accepts(compiler, config, output(parser, [("other", '"wrong"')], thinking=thinking))
    if strict:
        parallel = request_config(parser, parallel=True, strict=True, thinking=thinking)
        assert accepts(compiler, parallel, output(parser, [("calc", "1"), ("other", "2")], thinking=thinking))
        assert not accepts(compiler, parallel, output(parser, [("calc", '"wrong"')], thinking=thinking))


@pytest.mark.parametrize("parser", ["kimi_k3", "deepseek_v4"])
@pytest.mark.parametrize("strict,parallel", [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize("response_format,valid,invalid", [
    ({"type": "json_object"}, '{"answer":1}', '1'),
    ({"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "integer"}}},
     '1', '"wrong"'),
])
def test_json_response_format_constrains_body_only(compiler, parser, strict, parallel, response_format, valid, invalid):
    """非白名单模型只使用正文 JSON 文法，原生工具调用及混合输出不能绕过正文约束。V4.1 见下一个用例。"""
    config = request_config(parser, strict=strict, parallel=parallel,
                            extra={"response_format": response_format})
    assert "structural_tag" not in config
    compiled = compiler.compile_json_schema(config["json_schema"])
    matcher = xgr.GrammarMatcher(compiled)
    assert matcher.accept_string(valid) and matcher.accept_token(256)
    tool = output(parser, [("calc", "1")])
    for text in (invalid, "hello", tool, valid + tool):
        matcher = xgr.GrammarMatcher(compiled)
        assert not (matcher.accept_string(text) and matcher.accept_token(256))


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("strict,parallel", [(True, False), (True, True), (False, False), (False, True)])
@pytest.mark.parametrize("response_format,valid,invalid", [
    ({"type": "json_object"}, '{"answer":1}', '1'),
    ({"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "integer"}}},
     '1', '"wrong"'),
])
def test_v41_auto_json_tool_call_or_answer(compiler, thinking, strict, parallel, response_format, valid, invalid):
    """V4.1 auto + JSON：思考后二选一，原生工具调用或 JSON 答案；strict 只管参数，parallel 只管次数。"""
    parser = "deepseek_v41"
    config = request_config(parser, strict=strict, parallel=parallel, thinking=thinking,
                            extra={"response_format": response_format})
    assert "json_schema" not in config

    def text(calls, body=""):
        # required 工具文法以 "\n\n" 开始调用块，与模型模板一致。
        prefix = "reason</think>" if thinking else ""
        return prefix + body + ("\n\n" + output(parser, calls) if calls else "")

    assert accepts(compiler, config, text([], valid))
    assert accepts(compiler, config, text([("calc", "1")]))
    assert accepts(compiler, config, text([("calc", '"wrong"')])) is (not strict)
    assert accepts(compiler, config, text([("calc", "1"), ("other", "2")])) is parallel
    for rejected in (text([], invalid), text([], "hello"), text([("calc", "1")], valid),
                     text([("missing", "1")])):
        assert not accepts(compiler, config, rejected)
    if thinking:
        assert not accepts(compiler, config, valid)


@pytest.mark.parametrize("parser", ["kimi_k3", "deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("extra", [
    {"response_format": {"type": "text"}},
    {"structured_outputs": {"regex": "yes|no"}},
    {"structured_outputs": {"grammar": 'root ::= "ok"'}},
])
def test_body_format_keeps_native_text_and_tool_protocol(compiler, parser, thinking, extra):
    """扩展正文格式不拆改 builder，原生文法保留正文并约束参数和次数。"""
    config = request_config(parser, strict=True, thinking=thinking, extra=extra)
    expected = request_config(parser, strict=True, thinking=thinking)
    assert config["structural_tag"] == expected["structural_tag"]
    body = "hello"
    if parser == "kimi_k3":
        body = '<|open|>response<|sep|>hello<|close|>response<|sep|>'
    assert accepts(compiler, config, output(parser, [], thinking=thinking, body=body))
    assert accepts(compiler, config, output(parser, [("calc", "1")], thinking=thinking, body=body))
    assert not accepts(compiler, config, output(parser, [("calc", '"wrong"')], thinking=thinking, body=body))
    two_calls = output(parser, [("calc", "1"), ("other", "2")], thinking=thinking, body=body)
    assert not accepts(compiler, config, two_calls)
    parallel = request_config(parser, strict=True, thinking=thinking, parallel=True, extra=extra)
    assert accepts(compiler, parallel, two_calls)
    two_sections = (output(parser, [("calc", "1")], thinking=thinking, body=body)
                    + output(parser, [("other", "2")]))
    assert not accepts(compiler, config, two_sections)
    assert accepts(compiler, parallel, two_sections)


@pytest.mark.parametrize("parser", ["kimi_k3", "deepseek_v41"])
@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "calc"}}])
@pytest.mark.parametrize("response_format", [
    {"type": "json_object"},
    {"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "integer"}}},
])
def test_required_and_named_keep_tool_precedence(compiler, parser, choice, response_format):
    config = request_config(parser, strict=True, choice=choice,
                            extra={"response_format": response_format})
    assert accepts(compiler, config, output(parser, [("calc", "1")], body="\n\n"))
    assert not accepts(compiler, config, output(parser, [], body='{"answer":1}'))
    assert not accepts(compiler, config, output(parser, [("calc", "1"), ("calc", "2")]))


def test_legacy_required_real_matcher(compiler):
    request = ChatCompletionRequest(messages=[], tools=[{"type": "function", "function": {
        "name": "calc", "parameters": {"type": "object"}}}], tool_choice="required", parallel_tool_calls=False)
    schema = RequestConverter().convert_chat_completion(request)["sampling_config"]["json_schema"]
    compiled = compiler.compile_json_schema(schema)
    one = '[{"name":"calc","parameters":{}}]'
    two = '[{"name":"calc","parameters":{}},{"name":"calc","parameters":{}}]'
    matcher = xgr.GrammarMatcher(compiled)
    assert matcher.accept_string(one) and matcher.accept_token(256)
    assert not xgr.GrammarMatcher(compiled).accept_string(two)


@pytest.mark.parametrize("parser", ["kimi_k3", "deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize("entry", ["response_format", "structured_outputs"])
def test_custom_structural_tag_keeps_its_format(compiler, parser, entry):
    """自定义 Structural Tag 保留原文法及标签内部约束，不被模型工具文法覆盖。"""
    tag = {"type": "structural_tag", "format": {
        "type": "tag", "begin": "<result>",
        "content": {"type": "json_schema", "json_schema": {"type": "integer"}}, "end": "</result>",
    }}
    extra = {entry: tag if entry == "response_format" else {"structural_tag": tag}}
    config = request_config(parser, strict=True, extra=extra)
    assert accepts(compiler, config, "<result>1</result>")
    assert not accepts(compiler, config, '<result>"wrong"</result>')
    assert not accepts(compiler, config, output(parser, [("calc", "1")]))
