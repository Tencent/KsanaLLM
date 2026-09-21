# Copyright 2026 Tencent Inc.  All rights reserved.

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional

import orjson

from openaiapi.openai_protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionToolsParam,
)

_OPEN = "<|open|>"
_CLOSE = "<|close|>"
_SEP = "<|sep|>"
_THINK_OPEN = f"{_OPEN}think{_SEP}"
_THINK_CLOSE = f"{_CLOSE}think{_SEP}"
_TOOLS_OPEN = f"{_OPEN}tools{_SEP}"
_TOOLS_CLOSE = f"{_CLOSE}tools{_SEP}"
_ARGUMENT_CLOSE = f"{_CLOSE}argument{_SEP}"
_CALL_OPEN = f"{_OPEN}call"
_CALL_CLOSE = f"{_CLOSE}call{_SEP}"


def _escape_xtml_attr(value: Any) -> str:
    return str(value).replace("&", "&amp;").replace('"', "&quot;")


_JSON_TYPES = (
    "string",
    "number",
    "integer",
    "boolean",
    "array",
    "object",
    "null",
)
_JSON_TO_XTML_TYPE = {
    "string": "string",
    "number": "number",
    "integer": "number",
    "boolean": "boolean",
    "array": "array",
    "object": "object",
    "null": "null",
}
_STRING_KEYWORDS = {"format", "maxLength", "minLength", "pattern"}
_NUMBER_KEYWORDS = {
    "exclusiveMaximum",
    "exclusiveMinimum",
    "maximum",
    "minimum",
    "multipleOf",
}
_ARRAY_KEYWORDS = {
    "contains",
    "items",
    "maxContains",
    "maxItems",
    "minContains",
    "minItems",
    "prefixItems",
    "uniqueItems",
}
_OBJECT_KEYWORDS = {
    "additionalProperties",
    "dependentRequired",
    "dependentSchemas",
    "maxProperties",
    "minProperties",
    "patternProperties",
    "properties",
    "propertyNames",
    "required",
}


def _const(value: str) -> dict[str, Any]:
    return {"type": "const_string", "value": value}


def _json_schema(schema: Any, *, style: str = "json") -> dict[str, Any]:
    return {"type": "json_schema", "json_schema": schema, "style": style}


def _any_text(excludes: Optional[Sequence[str]] = None) -> dict[str, Any]:
    result: dict[str, Any] = {"type": "any_text"}
    if excludes:
        result["excludes"] = list(excludes)
    return result


def _regex(pattern: str) -> dict[str, Any]:
    return {"type": "regex", "pattern": pattern}


def _sequence(elements: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {"type": "sequence", "elements": list(elements)}


def _or(elements: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {"type": "or", "elements": list(elements)}


def _optional(content: dict[str, Any]) -> dict[str, Any]:
    return {"type": "optional", "content": content}


def _star(content: dict[str, Any]) -> dict[str, Any]:
    return {"type": "star", "content": content}


def _tag(begin: Any, content: dict[str, Any], end: Any) -> dict[str, Any]:
    return {"type": "tag", "begin": begin, "content": content, "end": end}


def _tags_with_separator(
    tags: Sequence[dict[str, Any]],
    *,
    separator: str,
    at_least_one: bool = False,
    stop_after_first: bool = False,
) -> dict[str, Any]:
    return {
        "type": "tags_with_separator",
        "tags": list(tags),
        "separator": separator,
        "at_least_one": at_least_one,
        "stop_after_first": stop_after_first,
    }


def _triggered_tags(
    *,
    triggers: Sequence[str],
    tags: Sequence[dict[str, Any]],
    excludes: Optional[Sequence[str]] = None,
    at_least_one: bool = False,
    stop_after_first: bool = False,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "type": "triggered_tags",
        "triggers": list(triggers),
        "tags": list(tags),
        "at_least_one": at_least_one,
        "stop_after_first": stop_after_first,
    }
    if excludes:
        result["excludes"] = list(excludes)
    return result


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _matches_json_type(value: Any, json_type: str) -> bool:
    value_type = _json_type(value)
    return value_type == json_type or (
        json_type == "number" and value_type == "integer"
    )


def _resolve_local_ref(
    ref: str, root_schema: Mapping[str, Any]
) -> Optional[bool | dict[str, Any]]:
    if not ref.startswith("#/"):
        return None
    value: Any = root_schema
    for part in ref[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    if isinstance(value, bool):
        return value
    if isinstance(value, Mapping):
        return dict(value)
    return None


def _schema_types(
    schema: bool | Mapping[str, Any],
    root_schema: Mapping[str, Any],
    seen_refs: Optional[set[str]] = None,
) -> list[str]:
    if schema is False:
        return []
    if schema is True:
        return list(_JSON_TYPES)

    ref = schema.get("$ref")
    if isinstance(ref, str):
        refs = set() if seen_refs is None else set(seen_refs)
        if ref not in refs:
            target = _resolve_local_ref(ref, root_schema)
            if target is not None:
                refs.add(ref)
                return _schema_types(target, root_schema, refs)

    schema_type = schema.get("type")
    if isinstance(schema_type, str):
        return [schema_type] if schema_type in _JSON_TYPES else list(_JSON_TYPES)
    if isinstance(schema_type, list):
        return [item for item in _JSON_TYPES if item in schema_type]

    for keyword in ("anyOf", "oneOf"):
        options = schema.get(keyword)
        if isinstance(options, list):
            option_types = {
                item
                for option in options
                if isinstance(option, (bool, Mapping))
                for item in _schema_types(option, root_schema, seen_refs)
            }
            return [item for item in _JSON_TYPES if item in option_types]

    options = schema.get("allOf")
    if isinstance(options, list):
        type_sets = [
            set(_schema_types(option, root_schema, seen_refs))
            for option in options
            if isinstance(option, (bool, Mapping))
        ]
        constrained = [types for types in type_sets if types != set(_JSON_TYPES)]
        if constrained:
            result = constrained[0] | (
                {"integer"} if "number" in constrained[0] else set()
            )
            for types in constrained[1:]:
                result &= types | ({"integer"} if "number" in types else set())
            if "number" in result and "integer" in result:
                result.remove("integer")
            return [item for item in _JSON_TYPES if item in result]

    if "const" in schema:
        return [_json_type(schema["const"])]
    enum = schema.get("enum")
    if isinstance(enum, list):
        enum_types = {_json_type(value) for value in enum}
        return [item for item in _JSON_TYPES if item in enum_types]
    if _OBJECT_KEYWORDS.intersection(schema):
        return ["object"]
    if _ARRAY_KEYWORDS.intersection(schema):
        return ["array"]
    if _STRING_KEYWORDS.intersection(schema):
        return ["string"]
    if _NUMBER_KEYWORDS.intersection(schema):
        return ["number"]
    return list(_JSON_TYPES)


def _dereference_schema(schema: Mapping[str, Any], root_schema: Mapping[str, Any]):
    """Resolve simple local aliases; reject intersections we cannot preserve."""
    seen = set()
    while "$ref" in schema:
        ref = schema["$ref"]
        siblings = set(schema) - {"$ref", "$defs", "definitions", "$schema", "title", "description", "$comment"}
        if siblings:
            raise ValueError("Kimi-K3 strict schemas do not support constraints beside $ref")
        if not isinstance(ref, str) or ref in seen:
            raise ValueError("Kimi-K3 strict schema has a cyclic or invalid $ref")
        seen.add(ref)
        target = _resolve_local_ref(ref, root_schema)
        if target is None:
            raise ValueError("Kimi-K3 strict schemas require a resolvable local $ref")
        schema = target
        if not isinstance(schema, Mapping):
            return schema
    return schema


def _with_root_definitions(
    schema: bool | Mapping[str, Any], root_schema: Mapping[str, Any]
) -> bool | dict[str, Any]:
    if not isinstance(schema, Mapping):
        return schema
    result = dict(schema)
    for key in ("$defs", "definitions"):
        if key in root_schema and key not in result:
            result[key] = root_schema[key]
    return result


def _restrict_schema_type(
    schema: bool | Mapping[str, Any],
    json_type: str,
    root_schema: Mapping[str, Any],
    seen_refs: Optional[set[str]] = None,
) -> bool | dict[str, Any]:
    if not isinstance(schema, Mapping):
        return {"type": json_type} if schema else False

    if "$ref" in schema:
        refs = set() if seen_refs is None else set(seen_refs)
        ref = schema["$ref"]
        if not isinstance(ref, str) or ref in refs:
            raise ValueError("Kimi-K3 cannot expand a cyclic argument schema")
        refs.add(ref)
        target = _dereference_schema(schema, root_schema)
        return _with_root_definitions(
            _restrict_schema_type(target, json_type, root_schema, refs), root_schema)

    result = dict(schema)
    schema_type = result.get("type")
    if isinstance(schema_type, list):
        if json_type not in schema_type:
            return False
        result["type"] = json_type
    elif isinstance(schema_type, str):
        if schema_type != json_type:
            return False
    else:
        result["type"] = json_type

    for keyword in ("anyOf", "oneOf"):
        options = result.get(keyword)
        if not isinstance(options, list):
            continue
        restricted = [
            _restrict_schema_type(option, json_type, root_schema, seen_refs)
            for option in options
            if isinstance(option, (bool, Mapping))
            and json_type in _schema_types(option, root_schema)
        ]
        if not restricted:
            return False
        result[keyword] = restricted

    enum = result.get("enum")
    if isinstance(enum, list):
        result["enum"] = [
            value for value in enum if _matches_json_type(value, json_type)
        ]
        if not result["enum"]:
            return False
    if "const" in result and not _matches_json_type(result["const"], json_type):
        return False
    return _with_root_definitions(result, root_schema)


def _value_format(
    schema: bool | Mapping[str, Any],
    json_type: str,
    *,
    loose_string: bool = False,
) -> dict[str, Any]:
    if loose_string and json_type == "string":
        return _any_text()
    return _json_schema(schema, style="qwen_xml" if json_type == "string" else "json")


def _argument_value_variants(
    schema: bool | Mapping[str, Any],
    root_schema: Mapping[str, Any],
    *,
    loose_strings: bool = False,
) -> list[tuple[str, dict[str, Any]]]:
    variants: list[tuple[str, dict[str, Any]]] = []
    for json_type in _schema_types(schema, root_schema):
        restricted = _restrict_schema_type(schema, json_type, root_schema)
        if restricted is not False:
            variants.append(
                (
                    json_type,
                    _value_format(restricted, json_type, loose_string=loose_strings),
                )
            )
    return variants


def _known_argument_format(
    key: str,
    schema: bool | Mapping[str, Any],
    root_schema: Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    escaped_key = _escape_xtml_attr(key)
    variants = [
        _tag(
            begin=(
                f'{_OPEN}argument key="{escaped_key}" '
                f'type="{_JSON_TO_XTML_TYPE[json_type]}"{_SEP}'
            ),
            content=value_format,
            end=_ARGUMENT_CLOSE,
        )
        for json_type, value_format in _argument_value_variants(
            schema, root_schema
        )
    ]
    if not variants:
        return None
    if len(variants) == 1:
        return variants[0]
    return _or(variants)


def _dynamic_argument_format(
    schema: bool | Mapping[str, Any],
    root_schema: Mapping[str, Any],
    *,
    loose_strings: bool = False,
) -> dict[str, Any]:
    variants = [
        _sequence(
            [
                _regex(r'[^"& \t\r\n\f\v=<>]+'),
                _const(f'" type="{_JSON_TO_XTML_TYPE[json_type]}"{_SEP}'),
                value_format,
            ]
        )
        for json_type, value_format in _argument_value_variants(
            schema, root_schema, loose_strings=loose_strings
        )
    ]
    if not variants:
        raise ValueError("Kimi-K3 additional parameter schema accepts no values")
    content = variants[0] if len(variants) == 1 else _or(variants)
    return _tag(begin=f'{_OPEN}argument key="', content=content, end=_ARGUMENT_CLOSE)


def _strict_arguments_format(parameters: Mapping[str, Any]) -> dict[str, Any]:
    unsupported = set(parameters) - {
        "type", "properties", "required", "additionalProperties", "$defs", "definitions",
        "$schema", "title", "description", "$comment", "default", "examples",
    }
    if unsupported:
        raise ValueError(f"Kimi-K3 cannot preserve root argument constraints: {sorted(unsupported)}")
    properties = parameters.get("properties", {})
    if not isinstance(properties, Mapping):
        raise ValueError("Kimi-K3 tool parameters 'properties' must be an object")
    required = parameters.get("required", [])
    if not isinstance(required, list) or not all(
        isinstance(item, str) for item in required
    ):
        raise ValueError("Kimi-K3 tool parameters 'required' must be a string list")

    required_set = set(required)
    missing = required_set.difference(properties)
    if missing:
        raise ValueError(
            f"Kimi-K3 required parameters are missing schemas: {sorted(missing)!r}"
        )

    elements: list[dict[str, Any]] = []
    for key, schema in properties.items():
        if not isinstance(key, str) or not isinstance(schema, (bool, Mapping)):
            raise ValueError("Kimi-K3 tool property schemas must be JSON schemas")
        argument = _known_argument_format(key, schema, parameters)
        if argument is None:
            if key in required_set:
                raise ValueError(
                    f"Kimi-K3 required parameter {key!r} accepts no values"
                )
            continue
        elements.append(argument if key in required_set else _optional(argument))

    additional = parameters.get("additionalProperties", True)
    if properties and additional is not False:
        # The dynamic XTML key grammar cannot exclude already declared names.
        # Otherwise an extra argument could overwrite a constrained property.
        raise ValueError("Kimi-K3 strict object properties require additionalProperties=false")
    if additional is True:
        elements.append(_star(_dynamic_argument_format(True, parameters)))
    elif isinstance(additional, Mapping):
        elements.append(_star(_dynamic_argument_format(additional, parameters)))
    elif additional is not False:
        raise ValueError(
            "Kimi-K3 tool parameters 'additionalProperties' must be a schema"
        )
    if not elements:
        return _const("")
    return _sequence(elements)


def _tool_parameters(tool: ChatCompletionToolsParam) -> Optional[Mapping[str, Any]]:
    parameters = tool.function.parameters
    return parameters if isinstance(parameters, Mapping) else None


def _tool_arguments_format(tool: ChatCompletionToolsParam) -> dict[str, Any]:
    parameters = _tool_parameters(tool)
    if not tool.function.strict:
        root_schema = parameters or {}
        return _star(
            _dynamic_argument_format(True, root_schema, loose_strings=True)
        )
    if parameters is None:
        return _const("")
    root_schema = parameters
    parameters = _dereference_schema(parameters, root_schema)
    if not isinstance(parameters, Mapping):
        raise ValueError("Kimi-K3 tool parameters must be an object schema")
    parameters = _with_root_definitions(parameters, root_schema)
    schema_types = _schema_types(parameters, parameters)
    if "object" not in schema_types:
        raise ValueError(
            f"Kimi-K3 tool {tool.function.name!r} parameters must be an object schema"
        )
    return _strict_arguments_format(parameters)


def _tool_call_tag(
    tool: ChatCompletionToolsParam,
    arguments_format: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    name = _escape_xtml_attr(tool.function.name)
    if arguments_format is None:
        arguments_format = _tool_arguments_format(tool)
    return _tag(
        begin=f'{_CALL_OPEN} tool="{name}" index="',
        content=_sequence(
            [
                _regex(r"[1-9][0-9]*"),
                _const(f'"{_SEP}'),
                arguments_format,
            ]
        ),
        end=_CALL_CLOSE,
    )


def _tool_calls_tag(
    call_tags: Sequence[dict[str, Any]], parallel_tool_calls: bool
) -> dict[str, Any]:
    if parallel_tool_calls:
        content = _tags_with_separator(
            call_tags, separator="", at_least_one=True
        )
    elif len(call_tags) == 1:
        content = call_tags[0]
    else:
        content = _or(call_tags)
    return _tag(begin=_TOOLS_OPEN, content=content, end=_TOOLS_CLOSE)


def _auto_suffix(tools_tag: dict[str, Any], parallel_tool_calls: bool) -> dict[str, Any]:
    return _triggered_tags(
        triggers=[_TOOLS_OPEN],
        tags=[tools_tag],
        excludes=[_THINK_OPEN, _THINK_CLOSE, _CALL_OPEN],
        stop_after_first=not parallel_tool_calls,
    )


def _with_reasoning(suffix: dict[str, Any], thinking_mode: bool) -> dict[str, Any]:
    if not thinking_mode:
        return suffix
    return _sequence(
        [
            _tag(begin="", content=_any_text(), end=_THINK_CLOSE),
            suffix,
        ]
    )


def build_kimi_k3_auto_tool_call_structural_tag(
    tools: Sequence[ChatCompletionToolsParam],
    *,
    thinking_mode: bool = True,
    parallel_tool_calls: bool = True,
) -> dict[str, Any]:
    if not tools:
        raise ValueError("Kimi-K3 structural tags require at least one tool")

    call_tags = [
        _tool_call_tag(tool, _tool_arguments_format(tool) if tool.function.strict
                       else _any_text(excludes=[_CALL_OPEN, _CALL_CLOSE])) for tool in tools
    ]
    suffix = _auto_suffix(
        _tool_calls_tag(call_tags, parallel_tool_calls), parallel_tool_calls
    )
    return {"type": "structural_tag", "format": _with_reasoning(suffix, thinking_mode)}


def _select_tools(
    tools: Sequence[ChatCompletionToolsParam],
    tool_choice: str | ChatCompletionNamedToolChoiceParam | None,
) -> tuple[list[ChatCompletionToolsParam], bool]:
    if not isinstance(tool_choice, ChatCompletionNamedToolChoiceParam):
        return list(tools), tool_choice == "required"
    name = tool_choice.function.name
    selected = [tool for tool in tools if tool.function.name == name]
    if not selected:
        raise ValueError(f"Kimi-K3 tool choice {name!r} is not in the tools list")
    return selected, True


def build_kimi_k3_tool_structural_tag(
    tools: Sequence[ChatCompletionToolsParam],
    *,
    tool_choice: str | ChatCompletionNamedToolChoiceParam | None = "auto",
    thinking_mode: bool = True,
    parallel_tool_calls: bool = True,
) -> dict[str, Any]:
    selected_tools, at_least_one = _select_tools(tools, tool_choice)
    if not selected_tools:
        raise ValueError("Kimi-K3 structural tags require at least one tool")

    call_tags = [_tool_call_tag(tool) for tool in selected_tools]
    tools_tag = _tool_calls_tag(call_tags, parallel_tool_calls)
    if at_least_one:
        suffix = _sequence(
            [
                _any_text(excludes=[_TOOLS_OPEN, _THINK_OPEN, _THINK_CLOSE, _CALL_OPEN]),
                tools_tag,
            ]
        )
    else:
        suffix = _auto_suffix(tools_tag, parallel_tool_calls)
    return {"type": "structural_tag", "format": _with_reasoning(suffix, thinking_mode)}


def dumps_structural_tag(structural_tag: Mapping[str, Any]) -> str:
    return orjson.dumps(structural_tag).decode()
