# Copyright 2026 Tencent Inc.  All rights reserved.
"""Shared OpenAI serving base aligned with SGLang's OpenAIServingBase."""

from __future__ import annotations

import asyncio
from http import HTTPStatus
from typing import Any, Optional, Sequence, Tuple, Union

import jinja2
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from openaiapi.openai_protocol import (
    ChoiceLogprobs,
    PromptTokensDetails,
    TimesInfo,
    UsageInfo,
)
from openaiapi.request_converter import RequestConverter
from utilize.logger import get_logger

logger = get_logger(__name__)

_CLIENT_PREPROCESS_ERRORS: tuple[type[BaseException], ...] = (
    ValueError,
    TypeError,
    RuntimeError,
    jinja2.TemplateError,
)


def make_openai_error_json(
    message: str,
    error_type: str = "internal_server_error",
    status_code: int = 500,
) -> JSONResponse:
    content = {
        "error": {
            "message": message,
            "type": error_type,
            "code": status_code,
            "param": None,
        }
    }
    return JSONResponse(content=content, status_code=status_code)


class OpenAIServingBase:
    """Common OpenAI serving base providing request lifecycle, validation, error formatting,
    and usage/timing/logprob helpers.
    """

    async def handle_request(
        self, request: Any, raw_request: Optional[Request] = None
    ) -> Union[Any, StreamingResponse, JSONResponse]:
        """Handle an OpenAI API request through validate -> convert (off-loop) -> stream/non-stream."""
        check_model = getattr(self, "_check_model", None)
        if callable(check_model):
            error_check_ret = await check_model(request)
            if error_check_ret is not None:
                return error_check_ret

        try:
            error_msg = self._validate_request(request)
            if error_msg:
                return self.create_error_response(
                    error_msg,
                    err_type="ValidationError",
                    status_code=HTTPStatus.BAD_REQUEST,
                )

            loop = asyncio.get_running_loop()
            adapted_request, processed_request = await loop.run_in_executor(
                None, self._convert_to_internal_request, request, raw_request
            )
        except _CLIENT_PREPROCESS_ERRORS as error:
            logger.exception("Error in converting request")
            return self.create_error_response(
                f"Preprocessing failed: {error}",
                err_type="ValidationError",
                status_code=HTTPStatus.BAD_REQUEST,
            )
        except Exception:  # pylint: disable=broad-except
            logger.exception("Unhandled error in request preparation")
            return self.create_error_response(
                "Internal server error",
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

        if getattr(request, "stream", False):
            return await self._handle_streaming_request(
                adapted_request, processed_request, raw_request
            )
        return await self._handle_non_streaming_request(
            adapted_request, processed_request, raw_request
        )

    def _convert_to_internal_request(
        self, request: Any, raw_request: Optional[Request] = None
    ) -> Tuple[Any, Any]:
        del request, raw_request
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement _convert_to_internal_request"
        )

    async def _handle_streaming_request(
        self,
        adapted_request: Any,
        request: Any,
        raw_request: Optional[Request] = None,
    ) -> Union[StreamingResponse, JSONResponse]:
        del adapted_request, request, raw_request
        return self.create_error_response(
            message=f"{self.__class__.__name__} does not support streaming requests",
            err_type="NotImplementedError",
            status_code=HTTPStatus.NOT_IMPLEMENTED,
        )

    async def _handle_non_streaming_request(
        self,
        adapted_request: Any,
        request: Any,
        raw_request: Optional[Request] = None,
    ) -> Union[Any, JSONResponse]:
        del adapted_request, request, raw_request
        return self.create_error_response(
            message=f"{self.__class__.__name__} does not support non-streaming requests",
            err_type="NotImplementedError",
            status_code=HTTPStatus.NOT_IMPLEMENTED,
        )

    def _validate_request(self, request: Any) -> Optional[str]:
        del request
        return None

    def _top_logprobs_error(self, field: str, value: Optional[int]) -> Optional[str]:
        if value is None:
            return None
        tokenizer = getattr(self, "tokenizer", None)
        vocab_size = getattr(tokenizer, "vocab_size", None)
        engine_args = getattr(getattr(self, "llm_server", None), "engine_args", None)
        if not isinstance(vocab_size, int) or vocab_size <= 0:
            vocab_size = getattr(engine_args, "vocab_size", None)
        if isinstance(vocab_size, int) and vocab_size > 0 and not 0 <= value <= vocab_size:
            return f"{field} must be in [0, {vocab_size}], got {value}."
        if value < 0:
            return f"{field} must be non-negative, got {value}."
        return None

    def create_error_response(
        self,
        message: str,
        err_type: Union[str, Any] = "BadRequestError",
        status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
    ) -> JSONResponse:
        err_value = getattr(err_type, "value", err_type)
        code = int(getattr(status_code, "value", status_code))
        return make_openai_error_json(message, str(err_value), code)

    def create_streaming_error_response(
        self,
        message: str,
        err_type: Union[str, Any] = "BadRequestError",
        status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
    ) -> str:
        err_value = getattr(err_type, "value", err_type)
        code = int(getattr(status_code, "value", status_code))
        converter = RequestConverter()
        return converter.format_streaming_error(
            error_message=message,
            error_type=str(err_value),
            error_code=code,
        )

    @staticmethod
    def _build_usage_info(
        *,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        embedding_cache_hit_count: int = 0,
    ) -> UsageInfo:
        usage = UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        if cached_tokens > 0 or embedding_cache_hit_count > 0:
            usage.prompt_tokens_details = PromptTokensDetails(
                cached_tokens=cached_tokens if cached_tokens > 0 else None,
                embedding_cache_hit_count=(
                    embedding_cache_hit_count if embedding_cache_hit_count > 0 else None
                ),
            )
        return usage

    @staticmethod
    def _build_times_info(timings: Sequence[Any]) -> Optional[TimesInfo]:
        valid = [t for t in timings if t is not None]
        if not valid:
            return None
        preprocess_ms = max(getattr(t, "preprocess_time_ms", 0.0) or 0.0 for t in valid)
        encoder_ms = max(getattr(t, "encoder_time_ms", 0.0) or 0.0 for t in valid)
        if not (preprocess_ms > 0 or encoder_ms > 0):
            return None
        fields = {
            field: round(max(getattr(t, field, 0.0) or 0.0 for t in valid), 2)
            for field in TimesInfo.model_fields
        }
        return TimesInfo(**fields)

    def _convert_choice_logprobs(
        self,
        raw_logprobs: Any,
        token_ids: Sequence[int],
        *,
        top_logprobs: int = 0,
        tokenizer: Optional[Any] = None,
    ) -> Optional[ChoiceLogprobs]:
        if not raw_logprobs or not token_ids:
            return None
        try:
            tok = tokenizer if tokenizer is not None else getattr(self, "tokenizer", None)
            converter = RequestConverter(getattr(self, "config", None), tok)
            return converter._convert_ksana_logprobs_to_openai(
                raw_logprobs,
                token_ids=list(token_ids),
                num_output_top_logprobs=top_logprobs,
            )
        except (IndexError, KeyError, TypeError, ValueError) as error:
            logger.warning(f"Failed to process logprobs: {error}")
            return None


KsanaOpenAIServingBase = OpenAIServingBase
