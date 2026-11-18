# Copyright 2026 Tencent Inc.  All rights reserved.
"""Native structural-tag path: v2 sends v1's grammar to the engine and parses the model-native output.

The XGrammar builders need its pure-Python modules (KSANA_XGRAMMAR_PYTHON_PATH or a build tree);
the DeepSeek cases are skipped without them.
"""

import copy
import json

import pytest
from openaiapi.request_converter import RequestConverter
from openaiapi.tool_parsers.structural_tag import get_model_structural_tag

from .test_serving_chat_v2 import CALL, DSV41, NAMED, TOKENIZER, run
from .utils import WEATHER_TOOL, FakeModel, make_request, make_serving

STRICT_TOOL = copy.deepcopy(WEATHER_TOOL)
STRICT_TOOL["function"]["strict"] = True

# Requests that select the model-native grammar (see uses_model_tool_structural_tag).
NATIVE = {
    "auto_strict": {"tools": [STRICT_TOOL]},
    "auto_no_parallel": {"tools": [WEATHER_TOOL], "parallel_tool_calls": False},
    "required": {"tools": [WEATHER_TOOL], "tool_choice": "required"},
    "named": {"tools": [WEATHER_TOOL], "tool_choice": NAMED},
}
# Requests that do not: plain auto, or a JSON body format that takes priority.
NOT_NATIVE = {
    "auto": {"tools": [WEATHER_TOOL]},
    "auto_json_body": {"tools": [STRICT_TOOL], "response_format": {"type": "json_object"}},
}

needs_xgrammar = pytest.mark.skipif(get_model_structural_tag is None,
                                    reason="XGrammar structural-tag modules unavailable")


def engine_config(serving, **kwargs):
    import asyncio
    asyncio.run(serving.create_chat_completion(make_request(**kwargs)))
    return serving.llm_server.model.requests[-1]["sampling_config"]


@needs_xgrammar
@pytest.mark.parametrize("name", list(NATIVE) + list(NOT_NATIVE))
def test_engine_receives_the_v1_grammar(name):
    kwargs = {**NATIVE, **NOT_NATIVE}[name]
    serving = make_serving(TOKENIZER, FakeModel([[]]), **DSV41)
    v1_config = RequestConverter(serving.config, TOKENIZER).convert_chat_completion(make_request(**kwargs))
    sent = engine_config(serving, **kwargs)
    assert sent.get("structural_tag") == v1_config["sampling_config"].get("structural_tag")
    assert sent.get("json_schema") == v1_config["sampling_config"].get("json_schema")
    assert ("structural_tag" in sent) is (name in NATIVE)
    assert serving.encoding.use_structural_tag(make_request(**kwargs)) is (name in NATIVE)


@needs_xgrammar
@pytest.mark.parametrize("step", [1, 5])
@pytest.mark.parametrize("name", NATIVE)
def test_native_output_is_parsed_by_the_model_format(name, step):
    # Under the native grammar the model writes DSML even for required / named, not guided JSON.
    _, stream, full = run(["Sure." + CALL], NATIVE[name], step=step)
    for choice in (stream[0], full[0]):
        assert choice["content"] == "Sure."
        assert [(c["name"], json.loads(c["arguments"])) for c in choice["calls"].values()] == [
            ("get_weather", {"city": "Paris"})]
        assert choice["finish_reason"] == "tool_calls"
