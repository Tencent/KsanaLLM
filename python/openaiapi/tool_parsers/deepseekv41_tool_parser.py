# Adapted from DeepSeekV4ToolParser for the DeepSeek-V4.1 DSML format.
# V4.1 keeps the V4 body but inserts a space after the DSML marker in every tag
# name: "<｜DSML｜ calls>" / "<｜DSML｜ invoke>" / "<｜DSML｜ parameter>".
from openaiapi.tool_parsers.abstract_tool_parser import ToolParserManager
from openaiapi.tool_parsers.deepseekv4_tool_parser import DeepSeekV4ToolParser


@ToolParserManager.register_module("deepseek_v41")
class DeepSeekV41ToolParser(DeepSeekV4ToolParser):
    """
    Detector for the DeepSeek-V4.1 DSML tool-call format.

    Same shape as V4 except that every tag name carries a leading space:

    ```
    <｜DSML｜ calls>
        <｜DSML｜ invoke name="get_weather">
        <｜DSML｜ parameter name="city" string="true">San Francisco</｜DSML｜ parameter>
        </｜DSML｜ invoke>
    </｜DSML｜ calls>
    ```

    The parsing logic, regexes and tokens are all inherited from V3.2/V4, which
    derive them from the three tag names below.

    TODO(winminkong): structural tag. The XGrammar version this project pins
    (v0.2.5) ships no template for these spaced tag names -- its builtin
    "deepseek_v4" hardcodes the unspaced "<｜DSML｜tool_calls>" spellings -- so
    V4.1 currently runs unconstrained generation plus post-hoc parsing: strict
    and named tool_choice are not schema-constrained. Upstream now registers
    "deepseek_v4_1", which shares the "deepseek_v4" builder behind a ``v4_1``
    flag and emits exactly these spaced tags. Once the pin in
    cmake/external/xgrammar.cmake is bumped it only takes

        structural_tag_model = "deepseek_v4_1"

    below; the inherited registry path in tool_parsers/structural_tag.py picks it
    up with no other change.

    NOTE(winminkong): tool namespaces are NOT supported -- this parser (like the
    whole V3.2/V4 line it inherits from, and like sglang) only ever reads the
    bare invoke name. The V4.1 release reference instead qualifies the name as
    ``search::lookup`` and reports ``namespace`` on the parsed call. So a
    ``search::lookup`` emitted by the model is returned verbatim, never split
    back into name + namespace. Adding namespaces later is a two-sided change:
    split the name here, and qualify it in
    ``encoding_dsv41.tools_from_openai_format`` -- see the NOTE in that module.
    """

    tool_calls_block_name = " calls"
    invoke_tag_name = " invoke"
    parameter_tag_name = " parameter"

    # TODO(winminkong): set to "deepseek_v4_1" after the XGrammar pin is bumped.
    # The pinned v0.2.5 has no such key, and an unknown key would silently drop
    # the constraint, so nothing may be claimed here yet.
    structural_tag_model = None

    think_start_token = "<think>"
    think_end_token = "</think>"
    # The encoder joins an assistant turn's content and its calls block with a
    # blank line, and renders it even when there is no content.
    tool_calls_prefix = "\n\n"
