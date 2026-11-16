# Adapted from sglang:
# https://github.com/sgl-project/sglang/blob/v0.5.6.post1/python/sglang/srt/function_call/deepseekv32_detector.py
import json
import re

from collections.abc import Sequence
from typing import Union

from openaiapi.openai_protocol import (ChatCompletionRequest,
                                       DeltaFunctionCall, DeltaMessage,
                                       DeltaToolCall,
                                       ExtractedToolCallInformation,
                                       FunctionCall, ToolCall)
from openaiapi.tool_parsers.abstract_tool_parser import (
    ToolParser, ToolParserManager)

from openaiapi.transformers_utils.chat_utils import make_tool_call_id

from utilize.logger import get_logger

logger = get_logger(__name__)


@ToolParserManager.register_module("deepseek_v32")
class DeepSeekV32ToolParser(ToolParser):
    """
    Detector for DeepSeek V3.2 model function call format.

    The DeepSeek V3.2 format uses XML-like DSML tags to delimit function calls.
    Supports two parameter formats:

    Format 1 - XML Parameter Tags:
    ```
    <｜DSML｜function_calls>
        <｜DSML｜invoke name="function_name">
        <｜DSML｜parameter name="param_name" string="true">value</｜DSML｜parameter>
        ...
    </｜DSML｜invoke>
    </｜DSML｜function_calls>
    ```

    Format 2 - Direct JSON:
    ```
    <｜DSML｜function_calls>
        <｜DSML｜invoke name="function_name">
        {
            "param_name": "value"
        }
    </｜DSML｜invoke>
    </｜DSML｜function_calls>
    ```

    Examples:
    ```
    <｜DSML｜function_calls>
        <｜DSML｜invoke name="get_favorite_tourist_spot">
        <｜DSML｜parameter name="city" string="true">San Francisco</｜DSML｜parameter>
    </｜DSML｜invoke>
    </｜DSML｜function_calls>

    <｜DSML｜function_calls>
        <｜DSML｜invoke name="get_favorite_tourist_spot">
        { "city": "San Francisco" }
    </｜DSML｜invoke>
    </｜DSML｜function_calls>
    ```

    Key Components:
    - Tool Calls Section: Wrapped between `<｜DSML｜function_calls>` and `</｜DSML｜function_calls>`
    - Individual Tool Call: Wrapped between `<｜DSML｜invoke name="...">` and `</｜DSML｜invoke>`
    - Parameters: Either XML tags or direct JSON format
    - Supports multiple tool calls

    Reference: DeepSeek V3.2 format specification
    """

    structural_tag_model = "deepseek_v3_2"

    # Tag names after the DSML marker; subclasses override them for newer formats
    # (V4 renames the outer block, V4.1 additionally adds a leading space to every
    # name). Everything below -- regexes, start/end tokens and the structural tag --
    # is derived from these in __init__, so a subclass only changes the names.
    dsml_token = "｜DSML｜"
    tool_calls_block_name = "function_calls"
    invoke_tag_name = "invoke"
    parameter_tag_name = "parameter"

    def __init__(self):
        super().__init__()
        dsml = self.dsml_token
        block = f"{dsml}{self.tool_calls_block_name}"
        invoke = f"{dsml}{self.invoke_tag_name}"
        parameter = f"{dsml}{self.parameter_tag_name}"
        self.eos_token = "<｜end▁of▁sentence｜>"
        self.bot_token = f"<{block}>"
        self.eot_token = f"</{block}>"
        self.invoke_start_token = f"<{invoke}"
        self.invoke_end_token = f"</{invoke}>"
        self.function_calls_regex = rf"<{block}>(.*?)</{block}>"
        self.invoke_begin_regex = rf'<{invoke}\s+name="([^"]+)"\s*>'
        # Complete invoke block, used by the one-shot parser.
        self.invoke_regex = rf'<{invoke}\s+name="([^"]+)"\s*>(.*?)</{invoke}>'
        # Same, but tolerating a still-streaming tail (group 3 stays empty until
        # the closing tag arrives), used by the streaming parser.
        self.invoke_streaming_regex = (
            rf'<{invoke}\s+name="([^"]+)"\s*>(.*?)(</{invoke}>|$)'
        )
        self.parameter_regex = rf'<{parameter}\s+name="([^"]+)"\s+string="([^"]+)"\s*>(.*?)</{parameter}>'
        self._last_arguments = ""
        self.current_tool_id = -1
        self._buffer = ""

    def adjust_request(self, request):
        request = super().adjust_request(request)
        if request.tools and request.tool_choice != "none":
            # Ensure tool call tokens
            # (<｜DSML｜function_calls>, </｜DSML｜function_calls>)
            # are not skippedduring decoding.
            # Even though they are not marked as special tokens,
            # setting skip_special_tokens=False ensures proper handling in
            # transformers 5.x where decoding behavior may have changed.
            request.skip_special_tokens = False
        return request


    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a deepseek v32 format tool call."""
        return self.bot_token in text

    def _parse_parameters_from_xml(self, invoke_content: str) -> dict:
        """
        Parse parameters from either XML-like format or JSON format to dict.

        Supports two formats:
        1. XML parameter tags: <｜DSML｜parameter name="..." string="...">value</｜DSML｜parameter>
        2. Direct JSON: { "key": "value" }
        """
        # First, try to parse as direct JSON (new format)
        invoke_content_stripped = invoke_content.strip()

        if invoke_content_stripped.startswith("{") and invoke_content_stripped.endswith(
            "}"
        ):
            try:
                parameters = json.loads(invoke_content_stripped)
                if isinstance(parameters, dict):
                    return parameters
            except (json.JSONDecodeError, ValueError):
                # If JSON parsing fails, fall through to XML parsing
                pass

        # Fall back to XML parameter tag parsing (original format)
        parameters = {}
        param_matches = re.findall(self.parameter_regex, invoke_content, re.DOTALL)
        for param_name, param_type, param_value in param_matches:
            # Convert value based on type
            if param_type == "true":  # string type
                parameters[param_name] = param_value.strip()
            else:
                # Try to parse as JSON for other types
                try:
                    parameters[param_name] = json.loads(param_value.strip())
                except (json.JSONDecodeError, ValueError):
                    parameters[param_name] = param_value.strip()
        return parameters

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        """
        One-time parsing: Detects and parses tool calls in the provided model_output.

        :param model_output: The complete model_output to parse.
        :param request: The chat completion request containing available tools.
        :return: ParseResult indicating success or failure, consumed text, leftover text, and parsed calls.
        """
        logger.debug(f"model_output: {model_output}")
        model_output = model_output.replace(self.eos_token, "")
        idx = model_output.find(self.bot_token)
        normal_text = model_output[:idx].strip() if idx != -1 else model_output
        if self.bot_token not in model_output:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=normal_text
            )

        tool_calls = []
        try:
            # Extract content between function_calls tags
            function_calls_match = re.search(
                self.function_calls_regex,
                model_output,
                re.DOTALL,
            )
            if not function_calls_match:
                return ExtractedToolCallInformation(
                    tools_called=False, tool_calls=[], content=normal_text
                )

            function_calls_content = function_calls_match.group(1)
            # Find all invoke blocks
            invoke_matches = re.findall(
                self.invoke_regex, function_calls_content, re.DOTALL
            )

            for func_name, invoke_content in invoke_matches:
                # Parse parameters from XML format
                func_args = self._parse_parameters_from_xml(invoke_content)
                # TODO(winminkong): Add a switch to control whether to forward unknown tools.
                tool_calls.append(
                    ToolCall(
                        type="function",
                        function=FunctionCall(
                            name=func_name, arguments=json.dumps(func_args, ensure_ascii=False)
                        ),
                    )
                )
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=normal_text if normal_text else None,
            )
        except (IndexError, ValueError, AttributeError, TypeError):
            logger.error("Error in extracting tool call from response")
            # return the normal text if parsing fails
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> Union[DeltaMessage, None]:
        """
        Streaming incremental parsing tool calls for DeepSeekV32 format.
        Supports multiple consecutive invoke blocks.

        Buffer invariants (must hold across all state transitions below):
        - ``self._buffer`` always equals "plain text not yet proven non-DSML
          + tool-call section not yet fully consumed".
        - Before any return, content already emitted must have been removed
          from ``_buffer`` (no duplication, no loss).
        - ``_buffer`` may only be cleared/truncated after its content is
          proven plain text (non-DSML flush / pre-tag split) or consumed by
          tool-call parsing.

        Known trade-off: when the pre-tag text and an invoke name are emitted
        in the same chunk but the model output turns out to be malformed (no
        real tool call follows), the client has already received the plain
        text plus an orphan tool-call name. This is inherent to streaming
        tool-call detection; we choose it over withholding.
        """
        logger.debug(f"previous_text: {previous_text}")
        logger.debug(f"delta_text: {delta_text}")
        delta_text = delta_text.replace(self.eos_token, "")
        self._buffer += delta_text
        current_text = self._buffer

        # Check if we have a tool call or any DSML-related content
        # Key insight: DSML tags contain distinctive markers like "｜DSML｜"
        # If we see these markers anywhere, we should keep buffering
        has_tool_call = (
            self.bot_token in current_text or self.invoke_start_token in current_text
        )
        # Check if buffer contains any DSML markers or ends with potential tag prefix
        # This handles partial/streaming DSML content
        dsml_markers = ["｜DSML｜", "<｜", "</｜"]
        potentially_dsml = any(marker in current_text for marker in dsml_markers)
        # Also check if text ends with start of a tag (to handle "<" arriving separately)
        dsml_prefixes = ["<", "<｜", "</", "</｜"]
        ends_with_prefix = any(
            current_text.rstrip().endswith(prefix) for prefix in dsml_prefixes
        )

        if not has_tool_call and not potentially_dsml and not ends_with_prefix:
            # Hold trailing whitespace: it may be the blank line the template
            # inserts ahead of a DSML block, which must be trimmed with the
            # preamble (or dropped with the block) rather than emitted early.
            stripped = current_text.rstrip()
            if not stripped:
                return None
            self._buffer = current_text[len(stripped):]
            content_to_emit = stripped
            for e_token in [self.eot_token, self.invoke_end_token]:
                if e_token in content_to_emit:
                    content_to_emit = content_to_emit.replace(e_token, "")
            if content_to_emit:
                return DeltaMessage(content=content_to_emit)
            return None

        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(request.tools)

        # If the buffer now contains a real tool-call section, flush the
        # normal text preceding it first (this text may include chunks that
        # were withheld while checking whether "<" began a DSML tag).
        pre_tag_content = None
        if has_tool_call:
            bot_idx = current_text.find(self.bot_token)
            if bot_idx != -1:
                if bot_idx > 0:
                    # The chat template inserts a blank line before a tool block;
                    # it is protocol filler, not content (same as sglang).
                    pre_tag_content = current_text[:bot_idx].removesuffix("\n\n")
                    self._buffer = current_text[bot_idx:]
                    current_text = self._buffer
            else:
                # Only an <invoke> is left: the block opener was consumed with
                # an earlier call. Text before it is the gap between two
                # invokes, which is dropped here as sglang does; before any call
                # has been emitted it is the preamble of a wrapper-less call.
                invoke_idx = current_text.find(self.invoke_start_token)
                if invoke_idx > 0:
                    if self.current_tool_id == -1:
                        pre_tag_content = current_text[:invoke_idx]
                    self._buffer = current_text[invoke_idx:]
                    current_text = self._buffer

        all_calls: list[DeltaToolCall] = []
        try:
            # Loop to handle multiple consecutive invoke blocks
            while True:
                # Try to match an invoke block (may be partial)
                invoke_match = re.search(
                    pattern=self.invoke_streaming_regex,
                    string=current_text,
                    flags=re.DOTALL,
                )

                if not invoke_match:
                    break

                func_name = invoke_match.group(1).strip()
                invoke_content = invoke_match.group(2)
                # group(3) is either "</｜DSML｜invoke>" (complete) or "" (incomplete, matched with $)
                is_tool_end = bool(invoke_match.group(3))

                # Initialize state if this is the first tool call
                if self.current_tool_id == -1:
                    self.current_tool_id = 0
                    self.prev_tool_call_arr = []
                    self.streamed_args_for_tool = [""]

                # Don't pre-allocate arrays until we actually complete a tool call
                # This prevents _check_for_unstreamed_tool_args from sending incomplete calls

                # Parse current parameters from XML/JSON
                current_params = self._parse_parameters_from_xml(invoke_content)
                current_args_json = json.dumps(current_params, ensure_ascii=False)

                if func_name and not self.current_tool_name_sent:
                    calls_for_this_invoke: list[DeltaToolCall] = []
                    # Send tool name
                    calls_for_this_invoke.append(
                        DeltaToolCall(
                            index=self.current_tool_id,
                            type="function",
                            id=make_tool_call_id(),
                            function=DeltaFunctionCall(
                                name=func_name,
                                arguments="",
                            ).model_dump(exclude_none=True),
                        )
                    )
                    self.current_tool_name_sent = True
                    all_calls.extend(calls_for_this_invoke)
                # Check if tool call is complete (has closing tag)
                if is_tool_end:
                    # Only emit the tool call when it's complete (saw </｜DSML｜invoke>)
                    # This ensures each function returns at most once
                    calls_for_this_invoke: list[DeltaToolCall] = []

                    # Note: invoke_content can be empty for functions with no parameters
                    # This is valid and should NOT be skipped

                    # Send parameters as complete JSON
                    # Always send parameters, even if empty, to maintain consistency
                    calls_for_this_invoke.append(
                        DeltaToolCall(
                            index=self.current_tool_id,
                            function=DeltaFunctionCall(
                                arguments=current_args_json
                            ).model_dump(exclude_none=True),
                        )
                    )

                    # Ensure arrays are large enough for current tool
                    while len(self.prev_tool_call_arr) <= self.current_tool_id:
                        self.prev_tool_call_arr.append({})
                    while len(self.streamed_args_for_tool) <= self.current_tool_id:
                        self.streamed_args_for_tool.append("")

                    # Update the stored arguments
                    self.prev_tool_call_arr[self.current_tool_id] = {
                        "name": func_name,
                        "arguments": current_params,
                    }
                    self.streamed_args_for_tool[self.current_tool_id] = (
                        current_args_json
                    )

                    # Remove the completed tool call from buffer
                    self._buffer = current_text[invoke_match.end() :]
                    current_text = self._buffer  # Update for next iteration

                    # Add calls for this invoke to all_calls
                    all_calls.extend(calls_for_this_invoke)

                    # Move to next tool call
                    self.current_tool_id += 1
                    self._last_arguments = ""
                    self.current_tool_name_sent = False

                    # Don't pre-allocate arrays for the next tool
                    # Only allocate when we actually complete a tool call
                    # This prevents _check_for_unstreamed_tool_args from sending incomplete calls

                    # Continue loop to check for more invoke blocks
                    continue
                else:
                    # Tool call not complete yet, don't return anything
                    # Wait for more chunks until we see </｜DSML｜invoke>
                    break

            # All invoke blocks are consumed. If the function_calls end tag
            # is now complete, drop it together with any leftover whitespace
            # inside the tool-call section, so trailing normal text is not
            # mistaken for DSML content and withheld forever.
            eot_idx = current_text.find(self.eot_token)
            if eot_idx != -1 and self.invoke_start_token not in current_text[:eot_idx]:
                self._buffer = current_text[eot_idx + len(self.eot_token):]
                current_text = self._buffer

            # No more invoke blocks found
            if all_calls:
                if pre_tag_content:
                    return DeltaMessage(content=pre_tag_content,
                                        tool_calls=all_calls)
                return DeltaMessage(tool_calls=all_calls)
            elif pre_tag_content:
                return DeltaMessage(content=pre_tag_content)
            else:
                return None

        except (IndexError, ValueError, AttributeError, TypeError, KeyError):
            logger.error("Error trying to handle streaming tool call")
            fallback = (pre_tag_content or "") + current_text
            # Strip complete DSML end tags so the error path does not leak
            # raw tag syntax to the client as plain content.
            for e_token in [self.eot_token, self.invoke_end_token]:
                fallback = fallback.replace(e_token, "")
            return DeltaMessage(content=fallback)

    def flush_streaming(self, current_text: str) -> Union[DeltaMessage, None]:
        """Release whitespace held back at the end of a plain-text stream.

        Only applies when no tool call has started: a held blank line that
        precedes a DSML block is template filler and is dropped with the block.
        """
        if self.current_tool_id != -1 or self.bot_token in self._buffer \
                or self.invoke_start_token in self._buffer:
            return None
        content = self._buffer
        self._buffer = ""
        return DeltaMessage(content=content) if content else None

    # TODO(winminkong): Add structure tags
    # def structure_info(self) -> _GetInfoFunc:
    #     return lambda name: StructureInfo(
    #         begin=f'<｜DSML｜invoke name="{name}">',
    #         end="</｜DSML｜invoke>",
    #         trigger=f'<｜DSML｜invoke name="{name}">',
    #     )
