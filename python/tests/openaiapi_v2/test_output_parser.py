# Copyright 2026 Tencent Inc.  All rights reserved.
"""OutputParser tests: split invariance, DSML recovery and synthetic scenarios, guided JSON."""

import json

import pytest
from openaiapi.encodings import DeepSeekV41ChatEncoding
from openaiapi.output_parsers import (PARSER_METRICS, BaseFormatOutputParser, DeepSeekV4OutputParser,
                                      DeepSeekV32OutputParser, DeepSeekV41OutputParser, HermesOutputParser,
                                      JsonToolParser)

from .utils import (EOS, FIXTURES, SPLITS, WEATHER_TOOL, FakeTokenizer, feed_ids, feed_text, fold_events,
                    make_request, split_points)

BAD_CASES = json.loads((FIXTURES / "dsml_missing_think_end.json").read_text())
PARSERS = {"v32": DeepSeekV32OutputParser, "v4": DeepSeekV4OutputParser, "v41": DeepSeekV41OutputParser}


def parse(parser_cls, text, *, thinking=True, tools=True, split=("whole", None, 0)):
    _, seed, step = split
    return fold_events(feed_text(parser_cls(thinking, parse_tools=tools), text, split_points(len(text), seed, step)))


def assert_split_invariant(parser_cls, text, **kwargs):
    whole = parse(parser_cls, text, **kwargs)
    for split in SPLITS[1:]:
        assert parse(parser_cls, text, split=split, **kwargs) == whole, split[0]
    return whole


def dsml(parser_cls, calls, prefix="\n\n"):
    """Render calls in the parser's DSML dialect, the way the model emits them."""
    d, block, invoke, param = "｜DSML｜", parser_cls.block_name, parser_cls.invoke_name, parser_cls.parameter_name
    body = []
    for name, params in calls:
        lines = [f'<{d}{invoke} name="{name}">']
        if isinstance(params, str):
            lines.append(params)
        else:
            lines += [f'<{d}{param} name="{k}" string="{"true" if isinstance(v, str) else "false"}">'
                      f'{v if isinstance(v, str) else json.dumps(v)}</{d}{param}>' for k, v in params.items()]
        body.append("\n".join(lines) + f"\n</{d}{invoke}>")
    return f"{prefix}<{d}{block}>\n" + "\n".join(body) + f"\n</{d}{block}>"


# ---- 29 saved DeepSeek-V4.1 outputs that lack </think>
@pytest.mark.parametrize("case", BAD_CASES, ids=[case["id"] for case in BAD_CASES])
def test_dsml_bad_cases_match_sglang_recipe(case):
    expected = [(call["name"], call["arguments"], True) for call in case["expected_tool_calls"]]
    whole = parse(DeepSeekV41OutputParser, case["text"])
    assert whole["calls"] == expected            # byte-identical arguments
    assert EOS not in whole["reasoning"] + whole["content"]
    # EOS is a single token; character splits use the text without it.
    assert assert_split_invariant(DeepSeekV41OutputParser, case["text"].replace(EOS, "")) == whole


def test_dsml_bad_cases_recover_28_of_29():
    before = PARSER_METRICS["missing_reasoning_end"]
    recovered = sum(bool(parse(DeepSeekV41OutputParser, case["text"])["calls"]) for case in BAD_CASES)
    assert recovered == 28
    assert PARSER_METRICS["missing_reasoning_end"] - before == 28


# ---- synthetic DSML scenarios, every dialect
@pytest.mark.parametrize("dialect", PARSERS)
class TestDsmlScenarios:

    def test_explicit_think_end_then_content_and_calls(self, dialect):
        cls = PARSERS[dialect]
        calls = [("get_weather", {"city": " Paris ", "days": 3}), ("get_time", {"tz": "UTC"})]
        text = "think hard</think>Sure." + dsml(cls, calls)
        result = assert_split_invariant(cls, text)
        assert result == {"reasoning": "think hard", "content": "Sure.", "calls": [
            ("get_weather", '{"city": " Paris ", "days": 3}', True), ("get_time", '{"tz": "UTC"}', True)]}

    def test_immediate_think_end(self, dialect):
        cls = PARSERS[dialect]
        result = assert_split_invariant(cls, "</think>" + dsml(cls, [("f", {"a": 1})], prefix=""))
        assert result == {"reasoning": "", "content": "", "calls": [("f", '{"a": 1}', True)]}

    def test_missing_think_end_with_calls_ends_reasoning(self, dialect):
        cls = PARSERS[dialect]
        result = assert_split_invariant(cls, "plan the call" + dsml(cls, [("f", {"a": [1, 2]})]))
        assert result == {"reasoning": "plan the call", "content": "", "calls": [("f", '{"a": [1, 2]}', True)]}

    def test_missing_think_end_without_calls_is_all_reasoning(self, dialect):
        result = assert_split_invariant(PARSERS[dialect], "still thinking <think> about it")
        assert result == {"reasoning": "still thinking <think> about it", "content": "", "calls": []}

    def test_leading_think_start_is_stripped(self, dialect):
        result = assert_split_invariant(PARSERS[dialect], "<think>r</think>c", thinking=False)
        assert result == {"reasoning": "r", "content": "c", "calls": []}

    def test_thinking_off(self, dialect):
        cls = PARSERS[dialect]
        result = assert_split_invariant(cls, "Hi" + dsml(cls, [("f", {})]), thinking=False)
        assert result == {"reasoning": "", "content": "Hi", "calls": [("f", "{}", True)]}

    def test_tool_choice_none_keeps_markup_as_text(self, dialect):
        cls = PARSERS[dialect]
        text = "a</think>b" + dsml(cls, [("f", {"a": 1})])
        result = assert_split_invariant(cls, text, tools=False)
        assert result == {"reasoning": "a", "content": text[len("a</think>"):], "calls": []}

    def test_orphan_invoke_is_not_a_call(self, dialect):
        cls = PARSERS[dialect]
        orphan = dsml(cls, [("f", {"a": 1})], prefix="")
        orphan = orphan[orphan.index("\n") + 1:orphan.rindex("\n")]      # drop the calls wrapper
        result = assert_split_invariant(cls, "x</think>see " + orphan)
        assert result == {"reasoning": "x", "content": "see " + orphan, "calls": []}

    def test_direct_json_arguments(self, dialect):
        cls = PARSERS[dialect]
        result = assert_split_invariant(cls, "</think>" + dsml(cls, [("f", '{"a": {"b": "c"}}')]))
        assert result["calls"] == [("f", '{"a": {"b": "c"}}', True)]

    def test_truncated_inside_arguments_keeps_prefix(self, dialect):
        cls = PARSERS[dialect]
        text = "</think>" + dsml(cls, [("f", {"a": 1, "b": "long text"})])
        text = text[:text.index("long")]
        result = assert_split_invariant(cls, text)
        assert result == {"reasoning": "", "content": "", "calls": [("f", '{"a": 1, "b": "', False)]}

    def test_truncated_inside_a_value_keeps_generated_text(self, dialect):
        cls = PARSERS[dialect]
        text = "</think>" + dsml(cls, [("f", {"code": 'say "hi"\n' * 3})])
        text = text[:text.index('"hi') + 2]
        assert assert_split_invariant(cls, text)["calls"] == [("f", '{"code": "say \\"h', False)]

    def test_truncated_before_name_drops_call(self, dialect):
        cls = PARSERS[dialect]
        text = "</think>" + dsml(cls, [("get_weather", {})])
        result = assert_split_invariant(cls, text[:text.index("weather")])
        assert result == {"reasoning": "", "content": "", "calls": []}

    def test_string_values_keep_whitespace_and_escape(self, dialect):
        cls = PARSERS[dialect]
        result = assert_split_invariant(cls, "</think>" + dsml(cls, [("f", {"code": '\n  print("x")\n'})]))
        assert json.loads(result["calls"][0][1]) == {"code": '\n  print("x")\n'}

    def test_extra_think_end_in_content_is_dropped(self, dialect):
        cls = PARSERS[dialect]
        for text, content in (("a</think>b</think>c", "bc"), ("a</think></think>b", "b"),
                              ("a</think>c</think>" + dsml(cls, [("f", {})]) + "tail", "ctail")):
            result = assert_split_invariant(cls, text)
            assert (result["reasoning"], result["content"]) == ("a", content), text
        assert PARSER_METRICS["extra_reasoning_end"] > 0

    def test_text_after_calls_is_content(self, dialect):
        cls = PARSERS[dialect]
        text = "</think>" + dsml(cls, [("f", {})]) + "tail"
        assert assert_split_invariant(cls, text)["content"] == "tail"
        assert parse(cls, text + EOS)["content"] == "tail"     # EOS (one token) is dropped


SPELLED_TOKENIZER = FakeTokenizer()


def spelled(text):
    """``text`` in ordinary tokens only: what a model produces when it writes a marker out as text."""
    return [ord(char) for char in text]


@pytest.mark.parametrize("step", [1, 5, 1000])
def test_markers_count_only_as_generated_tokens(step):
    """deepseek-recipe / SGLang: ``</think>`` and ``｜DSML｜`` spelled with ordinary tokens are text."""
    ids = SPELLED_TOKENIZER.encode

    def run(enable_thinking, token_ids, parse_tools=True):
        parser = DeepSeekV41OutputParser(enable_thinking, parse_tools=parse_tools, tokenizer=SPELLED_TOKENIZER)
        return fold_events(feed_ids(parser, SPELLED_TOKENIZER, token_ids, [step] * len(token_ids)))

    # in content: kept; a generated extra </think> token is still dropped
    out = run(True, ids("why</think>Close with ") + spelled("</think>") + ids(" then.</think>"))
    assert (out["reasoning"], out["content"]) == ("why", "Close with </think> then.")
    # in reasoning: text does not end thinking, the token does
    out = run(True, ids("a ") + spelled("</think>") + ids(" b</think>c"))
    assert (out["reasoning"], out["content"]) == ("a </think> b", "c")
    # DSML spelled in content is text, the generated section is a call
    call = dsml(DeepSeekV41OutputParser, [("f", {"q": "x</think>y"})])
    out = run(False, spelled("Format: <｜DSML｜ calls>.") + ids(call))
    assert out["content"] == "Format: <｜DSML｜ calls>."
    assert [(name, json.loads(args), complete) for name, args, complete in out["calls"]] == [
        ("f", {"q": "x</think>y"}, True)]


# ---- guided JSON (named / required without a native grammar)
def run_guided(request, text, split=("whole", None, 0), thinking=False, prefix=""):
    encoding = DeepSeekV41ChatEncoding(FakeTokenizer(), enable_tools=True)
    parser = encoding.create_output_parser(request, thinking, use_structural_tag=False)
    _, seed, step = split
    full = prefix + text
    return fold_events(feed_text(parser, full, split_points(len(full), seed, step)))


NAMED = make_request(tools=[WEATHER_TOOL], tool_choice={"type": "function", "function": {"name": "get_weather"}})
REQUIRED = make_request(tools=[WEATHER_TOOL], tool_choice="required")


@pytest.mark.parametrize("split", SPLITS, ids=[s[0] for s in SPLITS])
def test_guided_named(split):
    result = run_guided(NAMED, '{"city": "Paris"}', split, thinking=True, prefix="hmm</think>")
    assert result == {"reasoning": "hmm", "content": "", "calls": [("get_weather", '{"city": "Paris"}', True)]}


@pytest.mark.parametrize("split", SPLITS, ids=[s[0] for s in SPLITS])
def test_guided_required(split):
    text = '[{"name": "get_weather", "parameters": {"city": "Pa\\"ris", "n": [1, {"x": "}"}]}}, ' \
           '{"parameters": {}, "name": "get_time"}]'
    assert run_guided(REQUIRED, text, split)["calls"] == [
        ("get_weather", '{"city": "Pa\\"ris", "n": [1, {"x": "}"}]}', True), ("get_time", "{}", True)]


def test_guided_required_truncated_keeps_prefix():
    result = run_guided(REQUIRED, '[{"name": "get_weather", "parameters": {"city": "Pa')
    assert result["calls"] == [("get_weather", '{"city": "Pa', True)]


def test_guided_named_without_output_still_returns_the_call():
    assert run_guided(NAMED, "")["calls"] == [("get_weather", "", True)]


def test_guided_non_streaming_extraction():
    info = JsonToolParser(REQUIRED).extract_tool_calls(
        '[{"name": "get_weather", "parameters": {"city": "Paris"}}]', REQUIRED)
    assert info.tools_called and info.tool_calls[0].function.arguments == '{"city": "Paris"}'


# ---- unwrapped format (Hermes / Qwen3): one marker pair per call, back to content after each
HERMES_CALL = '<tool_call>\n{{"name": "{}", "arguments": {}}}\n</tool_call>'


def hermes(*calls):
    return "\n".join(HERMES_CALL.format(name, json.dumps(args)) for name, args in calls)


@pytest.mark.parametrize("thinking", [False, True])
def test_unwrapped_calls_are_all_parsed(thinking):
    prefix = "why</think>" if thinking else ""
    text = prefix + "Sure.\n" + hermes(("a", {"x": 1}), ("b", {"y": {"z": "}"}}), ("c", {})) + "\ndone"
    result = assert_split_invariant(HermesOutputParser, text, thinking=thinking)
    # "\n" before the first call is the template prefix; whitespace between calls is a separator
    assert result == {"reasoning": "why" if thinking else "", "content": "Sure.\ndone", "calls": [
        ("a", '{"x": 1}', True), ("b", '{"y": {"z": "}"}}', True), ("c", "{}", True)]}


def test_unwrapped_truncated_call_keeps_generated_arguments():
    text = hermes(("a", {"x": 1}), ("b", {"code": "ls -la"}))
    result = assert_split_invariant(HermesOutputParser, text[:text.index("-la")], thinking=False)
    assert result["calls"] == [("a", '{"x": 1}', True), ("b", '{"code": "ls', False)]   # trailing space held


def test_unwrapped_malformed_call_is_skipped_and_parsing_continues():
    text = "<tool_call>\nnot json\n</tool_call>" + hermes(("a", {}))
    assert assert_split_invariant(HermesOutputParser, text, thinking=False)["calls"] == [("a", "{}", True)]


def test_unwrapped_without_implicit_reasoning_end_keeps_tool_text_in_reasoning():
    # tool_calls_start_ends_reasoning is a protocol rule; only DSML enables it.
    text = "plan " + hermes(("a", {}))
    assert assert_split_invariant(HermesOutputParser, text) == {"reasoning": text, "content": "", "calls": []}


def test_wrapped_sections_can_reopen():
    cls = DeepSeekV41OutputParser
    text = "</think>a" + dsml(cls, [("f", {"x": 1})]) + "b" + dsml(cls, [("g", {})])
    result = assert_split_invariant(cls, text)
    assert result == {"reasoning": "", "content": "ab", "calls": [("f", '{"x": 1}', True), ("g", "{}", True)]}


# ---- thinking markers: several alternatives, any number of tokens; reasoning-only parser
class MultiMarkerParser(BaseFormatOutputParser):
    think_start_token = ("<|open|>think<|sep|>", "<think>")
    think_end_token = ("<|close|>think<|sep|>", "</think>")


@pytest.mark.parametrize("text", ["<|open|>think<|sep|>plan<|close|>think<|sep|>answer", "<think>plan</think>answer",
                                  "<|open|>think<|sep|>plan</think>answer"])
def test_alternative_and_multi_token_think_markers(text):
    assert assert_split_invariant(MultiMarkerParser, text, thinking=False, tools=False) == {
        "reasoning": "plan", "content": "answer", "calls": []}


def test_reasoning_only_parser():
    assert assert_split_invariant(BaseFormatOutputParser, "a</think>b") == {
        "reasoning": "a", "content": "b", "calls": []}
    assert assert_split_invariant(BaseFormatOutputParser, "a</think>b", thinking=False) == {
        "reasoning": "", "content": "a</think>b", "calls": []}


def test_engine_think_end_ids_encode_the_first_marker():
    tokenizer = FakeTokenizer()
    assert MultiMarkerParser.get_engine_think_end_token_ids(tokenizer) == tokenizer.encode("<|close|>think<|sep|>")
    assert DeepSeekV41OutputParser.get_engine_think_end_token_ids(tokenizer) == [tokenizer.get_vocab()["</think>"]]


# ---- separators: whitespace-only content next to tool calls is dropped, other content is kept verbatim
@pytest.mark.parametrize("text,content", [
    ("\n\n" + HERMES_CALL.format("a", "{}") + "\n", ""),                       # before the first, after the last
    ("x\n" + HERMES_CALL.format("a", "{}") + " \n " + HERMES_CALL.format("b", "{}"), "x"),   # between
    (HERMES_CALL.format("a", "{}") + "\n\nThanks!", "\n\nThanks!"),           # visible text keeps its whitespace
    ("\n\nno tools at all\n", "\n\nno tools at all\n"),
])
def test_separators_around_tool_calls(text, content):
    assert assert_split_invariant(HermesOutputParser, text, thinking=False)["content"] == content


def test_whitespace_without_tool_calls_is_kept():
    assert assert_split_invariant(HermesOutputParser, "a</think>\n\n")["content"] == "\n\n"


# ---- a call that runs to the end of the output (only a start marker, e.g. Llama <|python_tag|>)
class PythonTagParser(BaseFormatOutputParser):
    tool_calls_start_token = "<|python_tag|>"

    def parse_tool_call(self, text):
        call = json.loads(text)
        return call["name"], json.dumps(call["parameters"])


def test_call_until_end_of_output():
    text = 'Let me check.<|python_tag|>{"name": "f", "parameters": {"x": 1}}'
    assert assert_split_invariant(PythonTagParser, text, thinking=False) == {
        "reasoning": "", "content": "Let me check.", "calls": [("f", '{"x": 1}', True)]}


def test_call_until_end_of_output_malformed():
    text = '<|python_tag|>{"name": "f", "param'
    assert assert_split_invariant(PythonTagParser, text, thinking=False)["calls"] == []


# ---- markers spelled with ordinary tokens
# 原生工具文法可以用普通 token 拼出 DSML；自由输出保持 deepseek-recipe 的 token 识别规则。
def _feed_raw(parser, text: str, step: int = 1):
    events, pos = [], 0
    while pos < len(text):
        events += parser.feed(text[pos:pos + step], [])
        pos += step
    events += parser.finish()
    return events


def parse_raw(parser_cls, text, *, thinking, tools=True, tokenizer=SPELLED_TOKENIZER, step=1,
              parse_text_tools=False):
    parser = parser_cls(thinking, parse_tools=tools, tokenizer=tokenizer, parse_text_tools=parse_text_tools)
    return fold_events(_feed_raw(parser, text, step))


@pytest.mark.parametrize("step", [1, 7, 1000])
def test_text_form_section_at_a_boundary_is_a_call(step):
    call = dsml(DeepSeekV41OutputParser, [("f", {"a": 1, "b": "x"})], prefix="")
    out = parse_raw(DeepSeekV41OutputParser, "\n" + call, thinking=False, step=step, parse_text_tools=True)
    assert out["content"] == ""
    assert [(name, json.loads(args), complete) for name, args, complete in out["calls"]] == [
        ("f", {"a": 1, "b": "x"}, True)]


def test_text_form_section_inside_prose_is_text():
    call = dsml(DeepSeekV41OutputParser, [("f", {"a": 1})], prefix="")
    out = parse_raw(DeepSeekV41OutputParser, "Format: " + call, thinking=False)
    assert out["calls"] == []
    assert out["content"].startswith("Format: <｜DSML｜ calls>")


@pytest.mark.parametrize("lead", ["", "\n", "\n\n"])
def test_text_form_think_start_stays_content(lead):
    """普通 token 拼出的 thinking 标记保持正文，不改变后续标记的识别策略。"""
    text = lead + "<think>\nI should call the tool.\n</think>\n\nLet me look that up."
    out = parse_raw(DeepSeekV41OutputParser, text, thinking=False)
    assert out["reasoning"] == ""
    assert out["content"] == text


def test_text_form_markers_do_not_change_prose_think_markers():
    """自由输出中的普通 thinking 标记与 deepseek-recipe 一样保留为文字。"""
    out = parse_raw(DeepSeekV41OutputParser, "a </think> b", thinking=True)
    assert (out["reasoning"], out["content"]) == ("a </think> b", "")


@pytest.mark.parametrize("spaces", [" ", "  ", "\t"])
def test_parameter_end_markers_tolerate_extra_whitespace(spaces):
    """参数结束标记允许额外空白，且参数值不丢失。"""
    d, block, invoke, param = "｜DSML｜", " calls", " invoke", " parameter"
    text = (f'<{d}{block}>\n<{d}{invoke} name="f">\n'
            f'<{d}{param} name="a" string="true">x</{d}{spaces}{param.strip()}>\n'
            f'<{d}{param} name="b" string="false">1</{d}{spaces}{param.strip()}>\n'
            f'</{d}{invoke}>\n</{d}{block}>')
    out = parse(DeepSeekV41OutputParser, text, thinking=False)
    assert [(name, json.loads(args), complete) for name, args, complete in out["calls"]] == [
        ("f", {"a": "x", "b": 1}, True)]


@pytest.mark.parametrize("step", [1, 7, 1000])
@pytest.mark.parametrize("tag", [" calls", " invoke", " parameter"])
@pytest.mark.parametrize("spaces", ["", "  ", "\t", " " * 80])
def test_dsml_whitespace_markers_are_split_invariant(step, tag, spaces):
    text = dsml(DeepSeekV41OutputParser, [("f", {"a": " x ", "b": 1})], prefix="")
    text = text.replace("｜DSML｜" + tag, "｜DSML｜" + spaces + tag.strip())
    tokenizer = SPELLED_TOKENIZER
    parser = DeepSeekV41OutputParser(False, tokenizer=tokenizer)
    token_ids = tokenizer.encode(text)
    out = fold_events(feed_ids(parser, tokenizer, token_ids, [step] * len(token_ids)))
    assert out == {"reasoning": "", "content": "", "calls": [("f", '{"a": " x ", "b": 1}', True)]}


@pytest.mark.parametrize("step", [1, 7, 1000])
def test_dsml_whitespace_before_parameter_end_gt(step):
    text = dsml(DeepSeekV41OutputParser, [("f", {"a": "x"})], prefix="")
    text = text.replace(" parameter>", " parameter " + " " * 80 + ">")
    token_ids = SPELLED_TOKENIZER.encode(text)
    parser = DeepSeekV41OutputParser(False, tokenizer=SPELLED_TOKENIZER)
    out = fold_events(feed_ids(parser, SPELLED_TOKENIZER, token_ids, [step] * len(token_ids)))
    assert out["calls"] == [("f", '{"a": "x"}', True)]


@pytest.mark.parametrize("step", [1, 7, 1000])
def test_plain_dsml_marker_inside_parameter_is_preserved(step):
    value = 'before </｜DSML｜ parameter> after <｜DSML｜ parameter name="b" string="true">'
    text = dsml(DeepSeekV41OutputParser, [("f", {"a": value})], prefix="")
    begin = text.index(value)
    token_ids = (SPELLED_TOKENIZER.encode(text[:begin]) + spelled(value)
                 + SPELLED_TOKENIZER.encode(text[begin + len(value):]))
    parser = DeepSeekV41OutputParser(False, tokenizer=SPELLED_TOKENIZER)
    out = fold_events(feed_ids(parser, SPELLED_TOKENIZER, token_ids, [step] * len(token_ids)))
    assert json.loads(out["calls"][0][1]) == {"a": value}
    assert out["calls"][0][2] is True


@pytest.mark.parametrize("step", [1, 7, 1000])
def test_native_grammar_accepts_mixed_marker_token_spellings(step):
    text = "Sure.\n\n" + dsml(DeepSeekV41OutputParser, [("f", {"a": "x"})], prefix="")
    # 工具区使用真正 DSML token，调用体使用普通 token，结束标记再次使用真正 token。
    first = text.index("\n<｜DSML｜ invoke")
    last = text.rindex("\n</｜DSML｜ calls>")
    token_ids = (SPELLED_TOKENIZER.encode(text[:first]) + spelled(text[first:last])
                 + SPELLED_TOKENIZER.encode(text[last:]))
    parser = DeepSeekV41OutputParser(False, tokenizer=SPELLED_TOKENIZER, parse_text_tools=True)
    out = fold_events(feed_ids(parser, SPELLED_TOKENIZER, token_ids, [step] * len(token_ids)))
    assert out == {"reasoning": "", "content": "Sure.", "calls": [("f", '{"a": "x"}', True)]}


@pytest.mark.parametrize("step", [1, 7, 1000])
def test_free_output_keeps_plain_tool_example_after_a_call(step):
    real = dsml(DeepSeekV41OutputParser, [("f", {"a": "x"})], prefix="")
    example = "Example: " + dsml(DeepSeekV41OutputParser, [("g", {})], prefix="")
    token_ids = SPELLED_TOKENIZER.encode(real) + spelled(example)
    parser = DeepSeekV41OutputParser(False, tokenizer=SPELLED_TOKENIZER)
    out = fold_events(feed_ids(parser, SPELLED_TOKENIZER, token_ids, [step] * len(token_ids)))
    assert out["calls"] == [("f", '{"a": "x"}', True)]
    assert out["content"] == example


@pytest.mark.parametrize("step", [1, 7, 1000])
@pytest.mark.parametrize("thinking", [True, False])
def test_tool_section_separator_is_split_invariant(step, thinking):
    text = "before\n\n\n" + dsml(DeepSeekV41OutputParser, [("f", {"a": "x"})], prefix="")
    text = text.replace("｜DSML｜ calls", "｜DSML｜  calls")
    token_ids = SPELLED_TOKENIZER.encode(text)
    parser = DeepSeekV41OutputParser(thinking, tokenizer=SPELLED_TOKENIZER)
    out = fold_events(feed_ids(parser, SPELLED_TOKENIZER, token_ids, [step] * len(token_ids)))
    assert out["reasoning"] == ("before" if thinking else "")
    assert out["content"] == ("" if thinking else "before")
    assert out["calls"] == [("f", '{"a": "x"}', True)]
