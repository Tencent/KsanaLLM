# Copyright 2026 Tencent Inc.  All rights reserved.
# Adapted from SGLang sglang/srt/parser/jinja_template_utils.py.
"""Template utilities for Jinja template processing.

This module provides utilities for analyzing and processing Jinja chat templates,
including content format detection, tool-result reordering detection, and message
content normalization.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional

import jinja2
import jinja2.nodes
import transformers.utils.chat_template_utils as hf_chat_utils

logger = logging.getLogger(__name__)

MEDIA_URL_PART_TYPES = ("image_url", "input_image", "video_url", "audio_url")

GLM_MEDIA_CONFIG_KEYS = (
    "fps",
    "max_frames",
    "min_frames",
    "do_sample_frames",
)


@dataclass
class ImageData:
    url: str
    detail: str = "auto"
    max_dynamic_patch: Optional[int] = None
    content_hash: Optional[str] = None
    max_long_side_pixel: Optional[int] = None


@dataclass
class VideoData:
    url: str
    preprocess_kwargs: Optional[dict[str, Any]] = None
    max_long_side_pixel: Optional[int] = None


def _is_var_access(node: jinja2.nodes.Node, varname: str) -> bool:
    """Check if node is a variable access like {{ varname }}"""
    if isinstance(node, jinja2.nodes.Name):
        return node.ctx == "load" and node.name == varname
    return False


def _is_attr_access(node: jinja2.nodes.Node, varname: str, key: str) -> bool:
    """Check if node is an attribute access like {{ varname['key'] }} or {{ varname.key }}"""
    if isinstance(node, jinja2.nodes.Getitem):
        return (
            _is_var_access(node.node, varname)
            and isinstance(node.arg, jinja2.nodes.Const)
            and node.arg.value == key
        )

    if isinstance(node, jinja2.nodes.Getattr):
        return _is_var_access(node.node, varname) and node.attr == key

    return False


def _is_var_or_elems_access(
    node: jinja2.nodes.Node,
    varname: str,
    key: Optional[str] = None,
) -> bool:
    """Check if node accesses varname or varname[key] with filters/tests"""
    if isinstance(node, jinja2.nodes.Filter):
        return node.node is not None and _is_var_or_elems_access(
            node.node, varname, key
        )
    if isinstance(node, jinja2.nodes.Test):
        return _is_var_or_elems_access(node.node, varname, key)

    if isinstance(node, jinja2.nodes.Getitem) and isinstance(
        node.arg, jinja2.nodes.Slice
    ):
        return _is_var_or_elems_access(node.node, varname, key)

    return _is_attr_access(node, varname, key) if key else _is_var_access(node, varname)


@lru_cache(maxsize=64)
def _try_extract_ast_cached(chat_template: str):
    try:
        jinja_compiled = hf_chat_utils._compile_jinja_template(chat_template)
        return jinja_compiled.environment.parse(chat_template)
    except Exception as e:  # pylint: disable=broad-except
        logger.debug("Error when compiling Jinja template: %s", e)
        return None


def _try_extract_ast(chat_template: str):
    """Try to parse the Jinja template into an AST"""
    if not isinstance(chat_template, str):
        return None
    return _try_extract_ast_cached(chat_template)


_try_extract_ast.cache_info = _try_extract_ast_cached.cache_info
_try_extract_ast.cache_clear = _try_extract_ast_cached.cache_clear


@lru_cache(maxsize=64)
def _detect_jinja_template_content_format_cached(chat_template: str) -> str:
    if any(
        keyword in chat_template for keyword in ["image", "audio", "video", "vision"]
    ):
        return "openai"

    jinja_ast = _try_extract_ast(chat_template)
    if jinja_ast is None:
        return "string"

    try:
        for loop_ast in jinja_ast.find_all(jinja2.nodes.For):
            loop_iter = loop_ast.iter
            if _is_var_or_elems_access(loop_iter, "message", "content"):
                return "openai"
            if _is_var_or_elems_access(
                loop_iter, "msg", "content"
            ) or _is_var_or_elems_access(loop_iter, "m", "content"):
                return "openai"
        return "string"
    except Exception as e:  # pylint: disable=broad-except
        logger.debug("Error when parsing AST of Jinja template: %s", e)
        return "string"


def detect_jinja_template_content_format(chat_template: str) -> str:
    """Detect whether a chat template expects 'string' or 'openai' content format."""
    if not isinstance(chat_template, str):
        return "string"
    return _detect_jinja_template_content_format_cached(chat_template)


detect_jinja_template_content_format.cache_info = (
    _detect_jinja_template_content_format_cached.cache_info
)
detect_jinja_template_content_format.cache_clear = (
    _detect_jinja_template_content_format_cached.cache_clear
)


@lru_cache(maxsize=64)
def _jinja_template_may_reorder_tool_results_cached(chat_template: str) -> bool:
    jinja_ast = _try_extract_ast(chat_template)
    if jinja_ast is None:
        return False

    def is_tool_call_id(node: jinja2.nodes.Node) -> bool:
        return isinstance(node, jinja2.nodes.Const) and node.value == "tool_call_id"

    if any(
        node.attr == "tool_call_id" for node in jinja_ast.find_all(jinja2.nodes.Getattr)
    ):
        return True

    if any(
        is_tool_call_id(node.arg) for node in jinja_ast.find_all(jinja2.nodes.Getitem)
    ):
        return True

    for call in jinja_ast.find_all(jinja2.nodes.Call):
        if (
            isinstance(call.node, jinja2.nodes.Getattr)
            and call.node.attr == "get"
            and call.args
            and is_tool_call_id(call.args[0])
        ):
            return True

    attribute_filters = {"map", "rejectattr", "selectattr"}
    for filter_node in jinja_ast.find_all(jinja2.nodes.Filter):
        if filter_node.name not in attribute_filters:
            continue
        if filter_node.args and is_tool_call_id(filter_node.args[0]):
            return True
        if any(
            keyword.key == "attribute" and is_tool_call_id(keyword.value)
            for keyword in filter_node.kwargs
        ):
            return True

    return False


def jinja_template_may_reorder_tool_results(chat_template: str) -> bool:
    """Detect templates that associate tool results with tool_calls by tool_call_id."""
    if not isinstance(chat_template, str):
        return False
    return _jinja_template_may_reorder_tool_results_cached(chat_template)


jinja_template_may_reorder_tool_results.cache_info = (
    _jinja_template_may_reorder_tool_results_cached.cache_info
)
jinja_template_may_reorder_tool_results.cache_clear = (
    _jinja_template_may_reorder_tool_results_cached.cache_clear
)


@lru_cache(maxsize=64)
def _jinja_template_reads_reasoning_content_cached(chat_template: str) -> bool:
    jinja_ast = _try_extract_ast(chat_template)
    if jinja_ast is None:
        return False

    def is_reasoning_content(node: jinja2.nodes.Node) -> bool:
        return (
            isinstance(node, jinja2.nodes.Const) and node.value == "reasoning_content"
        )

    return (
        any(
            node.attr == "reasoning_content"
            for node in jinja_ast.find_all(jinja2.nodes.Getattr)
        )
        or any(
            is_reasoning_content(node.arg)
            for node in jinja_ast.find_all(jinja2.nodes.Getitem)
        )
        or any(
            isinstance(call.node, jinja2.nodes.Getattr)
            and call.node.attr == "get"
            and call.args
            and is_reasoning_content(call.args[0])
            for call in jinja_ast.find_all(jinja2.nodes.Call)
        )
    )


def jinja_template_reads_reasoning_content(chat_template: str) -> bool:
    if not isinstance(chat_template, str):
        return False
    return _jinja_template_reads_reasoning_content_cached(chat_template)


jinja_template_reads_reasoning_content.cache_info = (
    _jinja_template_reads_reasoning_content_cached.cache_info
)
jinja_template_reads_reasoning_content.cache_clear = (
    _jinja_template_reads_reasoning_content_cached.cache_clear
)


def process_content_for_template_format(
    msg_dict: dict,
    content_format: str,
    image_data: list,
    video_data: list,
    audio_data: list,
    modalities: list,
    use_dpsk_v32_encoding: bool = False,
) -> dict:
    """Process message content based on detected template format."""
    if not isinstance(msg_dict.get("content"), list):
        return {k: v for k, v in msg_dict.items() if v is not None}

    if content_format == "openai" or use_dpsk_v32_encoding:
        processed_content_parts = []
        text_parts = []
        for chunk in msg_dict["content"]:
            if isinstance(chunk, dict):
                chunk_type = chunk.get("type")

                if chunk_type in ("image_url", "input_image"):
                    image_obj = chunk.get("image_url") or {}
                    if isinstance(image_obj, str):
                        image_obj = {"url": image_obj, "detail": chunk.get("detail")}
                    mdp = image_obj.get("max_dynamic_patch", None)
                    image_data.append(
                        ImageData(
                            url=image_obj["url"],
                            detail=image_obj.get("detail") or "auto",
                            max_dynamic_patch=mdp,
                            content_hash=image_obj.get("content_hash"),
                            max_long_side_pixel=image_obj.get("max_long_side_pixel"),
                        )
                    )
                    if chunk.get("modalities"):
                        modalities.append(chunk.get("modalities"))
                    processed_content_parts.append({"type": "image"})
                elif chunk_type == "video_url":
                    video_obj = chunk.get("video_url") or {}
                    mdp = video_obj.get("max_dynamic_patch", None)
                    preprocess_kwargs = {
                        key: video_obj[key]
                        for key in GLM_MEDIA_CONFIG_KEYS
                        if video_obj.get(key) is not None
                    }
                    if mdp is not None:
                        preprocess_kwargs["max_dynamic_patch"] = mdp
                    max_long_side_pixel = video_obj.get("max_long_side_pixel")
                    if not preprocess_kwargs and max_long_side_pixel is None:
                        video_data.append(video_obj["url"])
                    else:
                        video_data.append(
                            VideoData(
                                url=video_obj["url"],
                                preprocess_kwargs=preprocess_kwargs or None,
                                max_long_side_pixel=max_long_side_pixel,
                            )
                        )
                    if chunk.get("modalities"):
                        modalities.append(chunk.get("modalities"))
                    processed_content_parts.append({"type": "video"})
                elif chunk_type == "audio_url":
                    audio_data.append(chunk["audio_url"]["url"])
                    processed_content_parts.append({"type": "audio"})
                elif chunk_type in ("text", "input_text"):
                    if use_dpsk_v32_encoding:
                        text_parts.append(chunk["text"])
                    else:
                        processed_content_parts.append(
                            {"type": "text", "text": chunk["text"]}
                        )
                elif chunk_type == "tool_reference":
                    processed_content_parts.append(chunk)

        new_msg = {
            k: v for k, v in msg_dict.items() if v is not None and k != "content"
        }
        if use_dpsk_v32_encoding:
            new_msg["content"] = " ".join(text_parts) if text_parts else ""
        else:
            new_msg["content"] = processed_content_parts
        return new_msg

    elif content_format == "string":
        text_parts = []
        for chunk in msg_dict["content"]:
            if isinstance(chunk, dict) and chunk.get("type") in ("text", "input_text"):
                text_parts.append(chunk["text"])

        new_msg = msg_dict.copy()
        new_msg["content"] = " ".join(text_parts) if text_parts else ""
        new_msg = {k: v for k, v in new_msg.items() if v is not None}
        return new_msg

    else:
        raise ValueError(f"Invalid content format: {content_format}")
