# Copyright 2026 Tencent Inc.  All rights reserved.

"""Audit the sanitized snapshot against a local bad-case corpus checkout."""

import argparse
import json
import logging
import warnings
from dataclasses import asdict
from pathlib import Path

from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.request_converter import RequestConverter

from .cases import BAD_CASES_BY_ID


_ROLE_CODES = {
    "system": "S",
    "user": "U",
    "assistant": "A",
    "tool": "T",
}
_COMPLEX_SCHEMA_KEYS = {
    "$defs",
    "additionalProperties",
    "allOf",
    "anyOf",
    "default",
    "oneOf",
}


def _contains_key(value, wanted):
    if isinstance(value, dict):
        return any(
            key in wanted or _contains_key(item, wanted)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_key(item, wanted) for item in value)
    return False


def _metadata(case_id, entry, request):
    messages = request.get("messages") or []
    tools = request.get("tools") or []
    tool_choice = request.get("tool_choice", "omitted")
    if isinstance(tool_choice, dict):
        tool_choice = "named"

    max_tokens_field = "max_tokens"
    if "max_completion_tokens" in request:
        max_tokens_field = "max_completion_tokens"

    known_fields = set(ChatCompletionRequest.model_fields)
    return {
        "case_id": case_id,
        "roles": "".join(
            _ROLE_CODES[message.get("role")] for message in messages
        ),
        "checks": tuple(entry["checks"]),
        "stream_policy": entry["stream_policy"],
        "tool_count": len(tools),
        "complex_schema": _contains_key(
            [
                tool.get("function", {}).get("parameters", {})
                for tool in tools
            ],
            _COMPLEX_SCHEMA_KEYS,
        ),
        "missing_descriptions": sum(
            "description" not in tool.get("function", {}) for tool in tools
        ),
        "tool_choice": tool_choice,
        "stream": request.get("stream", False),
        "stream_options": bool(request.get("stream_options")),
        "response_format": (
            request.get("response_format") or {}
        ).get("type"),
        "thinking": (
            request.get("chat_template_kwargs") or {}
        ).get("thinking"),
        "enable_thinking": (
            request.get("chat_template_kwargs") or {}
        ).get("enable_thinking"),
        "logprobs": request.get("logprobs", False),
        "top_logprobs": request.get("top_logprobs", 0),
        "max_tokens": request.get(
            "max_completion_tokens", request.get("max_tokens")
        ),
        "max_tokens_field": max_tokens_field,
        "null_content": sum(
            message.get("content", "missing") is None
            for message in messages
        ),
        "list_content": sum(
            isinstance(message.get("content"), list)
            for message in messages
        ),
        "parallel_tool_calls": request.get("parallel_tool_calls"),
        "reasoning_effort": request.get("reasoning_effort"),
        "extra_keys": tuple(sorted(set(request) - known_fields)),
    }


def audit(corpus_root: Path) -> int:
    catalog = json.loads((corpus_root / "suite_catalog.json").read_text())
    catalog_cases = catalog["cases"]
    mismatches = []
    request_errors = []

    logging.getLogger("openaiapi.openai_protocol").setLevel(logging.ERROR)
    logging.getLogger("openaiapi.request_converter").setLevel(logging.ERROR)
    warnings.filterwarnings(
        "ignore",
        message="max_tokens is deprecated in favor of the max_completion_tokens field",
        category=DeprecationWarning,
    )

    if set(catalog_cases) != set(BAD_CASES_BY_ID):
        mismatches.append((
            "case_ids",
            sorted(set(catalog_cases) ^ set(BAD_CASES_BY_ID)),
        ))

    for case_id in sorted(set(catalog_cases) & set(BAD_CASES_BY_ID)):
        entry = catalog_cases[case_id]
        request = json.loads((corpus_root / entry["path"]).read_text())
        actual = _metadata(case_id, entry, request)
        expected = asdict(BAD_CASES_BY_ID[case_id])
        if actual != expected:
            changed = {
                key: (expected[key], actual[key])
                for key in expected
                if expected[key] != actual[key]
            }
            mismatches.append((case_id, changed))
        try:
            parsed = ChatCompletionRequest.model_validate(request)
            RequestConverter().convert_chat_completion(parsed)
        except Exception as error:  # pylint: disable=broad-except
            request_errors.append((case_id, type(error).__name__))

    print(
        f"catalog={len(catalog_cases)} snapshot={len(BAD_CASES_BY_ID)} "
        f"mismatches={len(mismatches)} request_errors={len(request_errors)}"
    )
    for mismatch in mismatches:
        print(mismatch)
    for request_error in request_errors:
        print(request_error)
    return 1 if mismatches or request_errors else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus_root", type=Path)
    args = parser.parse_args()
    raise SystemExit(audit(args.corpus_root))


if __name__ == "__main__":
    main()
