# Copyright 2025 Tencent Inc.  All rights reserved.
#
# ==============================================================================

import asyncio
import importlib.util
import ipaddress
import logging
import os
import signal
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

import ksana_llm
import orjson
import uvicorn
import uvloop
from fastapi import FastAPI, Request
from fastapi import status as http_status
from fastapi.responses import JSONResponse, Response, StreamingResponse
from ksana_llm.arg_utils import EngineArgs
from ksana_llm.exceptions import KsanaEngineError
from request_id import generate_request_id, try_install_redis_allocator_from_yaml
from transformers import logging as hf_logging
from utilize.xpu_noc_idle_monitor import start_xpu_noc_idle_monitor, stop_xpu_noc_idle_monitor

try:
    from ksana_llm.traffic_forwarder import (
        TrafficForwarder,
        TrafficForwardMiddleware,
    )
except ImportError:
    _TF_PATH = Path(__file__).resolve().with_name("traffic_forwarder.py")
    _TF_SPEC = importlib.util.spec_from_file_location("ksana_llm_traffic_forwarder", _TF_PATH)
    _TF_MOD = importlib.util.module_from_spec(_TF_SPEC)
    _TF_SPEC.loader.exec_module(_TF_MOD)
    TrafficForwarder = _TF_MOD.TrafficForwarder
    TrafficForwardMiddleware = _TF_MOD.TrafficForwardMiddleware

logger = logging.getLogger(__name__)

try:
    from openaiapi.openai_adapter import OpenAIConfig, add_openai_routes
    OPENAI_AVAILABLE = True
except ImportError as error:
    print(f"\033[33m------OpenAI modules not available: {error}--------\033[0m")
    print("OpenAI compatible routes will be disabled.")
    OPENAI_AVAILABLE = False

# 配置常量
CONFIG = {
    "TIMEOUT_KEEP_ALIVE": 200,
    "FIELDS_TO_EXTRACT": [
        "x-remote-ip",
        "kv-comm-group-key",
        "request-id",
        "traceparent",
        'Content-Type'],
    "DEFAULT_LOG_LEVEL": "INFO",
}

# Health check timeout in seconds
HEALTH_CHECK_TIMEOUT = 60

# --- Clear-prefix-cache endpoint ---------------------------------------------
# The endpoint drops every reusable KV prefix block of the engine. It is an
# operational hook, never a client feature, so it is restricted to loopback
# callers. See the security notes in the route handler.
#

# Peer addresses accepted as "local". 127.0.0.0/8 covers the whole loopback
# block (some hosts answer on 127.0.0.2+), ::1 is IPv6 loopback. IPv4-mapped
# IPv6 peers (::ffff:127.0.0.1) are normalised before the check.
CLEAR_CACHE_LOCAL_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
)

# The endpoint is enabled by default (loopback-only). Set
# KSANA_CLEAR_CACHE_ENABLED=0 to unregister it entirely on deployments that do
# not want the hook at all.
CLEAR_CACHE_ENABLE_ENV = "KSANA_CLEAR_CACHE_ENABLED"

# Headers a reverse proxy adds when it forwards a request. Seeing one means the
# caller is not a plain local process, so the request is rejected even when the
# socket peer is loopback.
CLEAR_CACHE_PROXY_HEADERS = ("x-forwarded-for", "x-real-ip", "forwarded")


class LLMService:
    def __init__(self, engine_args: EngineArgs):
        self.app = FastAPI(title="Ksana LLM Server", version="API-1.0.0", lifespan=self._lifespan)
        self.tokenizer = None
        self.pre_post_processor = None
        self.engine_args = engine_args
        # pd_v2 multi-node: install cluster-wide Redis request-id allocator
        # BEFORE building the engine so every InferRequest the engine sees
        # carries an id pulled from the shared counter. Non-pd_v2 / single
        # host deployments are no-ops (the helper returns False and the
        # default shared-memory counter stays active).
        try:
            try_install_redis_allocator_from_yaml(engine_args.config_file)
        except Exception:  # pylint: disable=broad-except
            logging.getLogger(__name__).exception(
                "Redis request-id allocator install failed; falling back to "
                "shared-memory counter. Multi-node PD will produce colliding "
                "ids — fix the Redis config and restart.")
        # pd_v2 Decode node detection, reusing the connector info already
        # parsed into EngineArgs (setting.connector). When this is a pd_v2
        # (connector.backend == "v2") Decode node (connector.group_role ==
        # decode), the /health endpoint additionally gates on Prefill
        # reachability: a Decode node with no healthy Prefill peer reports 503.
        self._is_pd_v2_decode = self._detect_pd_v2_decode(engine_args)
        self.traffic_forwarder = TrafficForwarder()
        self._setup_routes()
        self.app.add_middleware(TrafficForwardMiddleware, forwarder=self.traffic_forwarder)
        self.model = ksana_llm.KsanaLLMEngine.from_engine_args(self.engine_args)

    @asynccontextmanager
    async def _lifespan(self, _app: FastAPI):
        """服务退出时关闭编码器和推理引擎，异常退出也执行关闭。"""
        try:
            await self._warmup_multimodal()
            yield
        finally:
            # 先停内核日志巡检，再走引擎清理：清理期的日志不该再被当成服务期故障。
            stop_xpu_noc_idle_monitor()
            await self.traffic_forwarder.close()
            await self.model.close_engine()

    async def _warmup_multimodal(self):
        args = self.engine_args
        if args.model_type != "deepseek_v41" or args.connector_backend or "DISABLE_WARMUP" in os.environ:
            return
        encoder = self.model._ksana_plugin._native_encoder
        if encoder is None or encoder.process is None:
            return
        from io import BytesIO
        from PIL import Image

        async def warm(index, size, length):
            image = BytesIO()
            Image.new("RGB", size, (index * 17 % 256, 96, 128)).save(image, "JPEG")
            limit = max(0, args.max_token_len - encoder.adapter.config["vision_config"]["max_image_tokens"] - 64)
            status, _, _ = await self.model.generate({
                "input_tokens": [index + 1] * min(length, limit) + [encoder.adapter.image_token_id],
                "multimodal_data": {"images": [{"data": image.getvalue()}]},
                "sampling_config": {"max_new_tokens": 64, "ignore_eos": True, "do_sample": False},
            })
            return None if status.OK() else status.GetMessage()

        short = [((1120, 750), 512)] * encoder.resolved.parallel.replicas
        for profiles in (short, [((648, 7680), 35000), ((719, 1600), 18500)]):
            pending = (asyncio.wait_for(warm(i, *profile), HEALTH_CHECK_TIMEOUT) for i, profile in enumerate(profiles))
            results = await asyncio.gather(*pending, return_exceptions=True)
            if failures := [result for result in results if result is not None]:
                logger.warning("Native multimodal warmup failed: %r", failures[0])

    @staticmethod
    def _detect_pd_v2_decode(engine_args: EngineArgs) -> bool:
        """Return True iff engine_args marks this node as a pd_v2 Decode node.

        Uses the connector fields already parsed by
        ``EngineArgs.from_config_file`` (``connector.backend == "v2"`` and
        ``connector.group_role == "decode"``), so the YAML is not re-read here.
        """
        backend = getattr(engine_args, "connector_backend", None)
        group_role = getattr(engine_args, "connector_group_role", None)
        role = str(group_role).lower() if group_role is not None else ""
        is_decode = backend == "v2" and role == "decode"
        if is_decode:
            logger.info(
                "pd_v2 Decode node detected; /health will gate on Prefill peer "
                "reachability.")
        return is_decode

    def init_ipc(self):
        """Create ipc resource.
        """
        self.model.init_ipc()

    def _get_think_end_token_ids(self) -> list[int]:
        """Resolve the engine-side reasoning boundary from the effective parser."""
        if not self.reasoning_parser:
            return []
        try:
            from openaiapi.parser import ReasoningParser

            parser = ReasoningParser(
                model_type=self.reasoning_parser, tokenizer=self.tokenizer
            )
            token_ids = parser.detector.get_think_end_token_ids(self.tokenizer)
            if not token_ids:
                logger.info(
                    "Reasoning parser %r has no engine think-end token in vocab",
                    self.reasoning_parser,
                )
                return []
            return [int(token_id) for token_id in token_ids]
        except (KeyError, ValueError, AttributeError, TypeError) as error:
            raise RuntimeError(
                f"Failed to get think_end_token_ids: {error}"
            ) from error

    def initialize(self) -> None:
        """初始化模型"""
        self.tokenizer = self.model.tokenizer
        self.pre_post_processor = self.model.pre_post_processor
        self.reasoning_parser = getattr(self.engine_args, "reasoning_parser", None)
        openai_config = self._openai_config() if OPENAI_AVAILABLE else None
        self.model.initialize(
            think_end_token_ids=self._get_think_end_token_ids()
        )

        if OPENAI_AVAILABLE:
            try:
                # 添加路由函数
                chat_template = getattr(self.engine_args, 'chat_template', None)
                chat_template_content_format = getattr(
                    self.engine_args, 'chat_template_content_format', None)

                add_openai_routes(
                    self,
                    openai_config,
                    chat_template=chat_template,
                    chat_template_content_format=chat_template_content_format
                )
                print(
                    "\033[32m======OpenAI compatible routes added successfully========\033[0m\n")
            except AttributeError as error:
                print(
                    f"\033[33m------OpenAI configuration error: {error}--------\033[0m")
                print("OpenAI compatible routes will be disabled.")
        else:
            print(
                "\033[33m------OpenAI modules not available, skipping OpenAI routes--------\033[0m")

    def _openai_config(self) -> "OpenAIConfig":
        """OpenAI 配置：解析器参数与 Chat Completions 实现选择。"""
        return OpenAIConfig(
            tool_call_parser=getattr(self.engine_args, 'tool_call_parser', None),
            reasoning_parser=self.reasoning_parser,
            enable_auto_tool_choice=getattr(self.engine_args, 'enable_auto_tool_choice', False),
            tool_parser_plugin=getattr(self.engine_args, 'tool_parser_plugin', None))

    def _setup_routes(self) -> None:
        """设置路由"""
        self.app.post("/generate")(self.generate)
        self.app.post("/forward")(self.forward)
        self.app.get("/health")(self.health_check)
        # Local-only operational hook; see clear_cache().
        self.app.post("/clear_cache")(self.clear_cache)
        # Local-only operational hooks for one-way traffic forwarding.
        self.app.get("/traffic_forward")(self.get_traffic_forward)
        self.app.post("/traffic_forward")(self.configure_traffic_forward)
        self.app.delete("/traffic_forward")(self.delete_traffic_forward)

    @staticmethod
    def get_trace_context(request: Request) -> Dict[str, str]:
        """获取请求的追踪上下文.

        若上游（例如 simple_router）已下发 ``request-id`` header，则透传；否则
        在此处生成一个与 C++ ``IdGenerator`` 同布局的 ID，注入回 ``req_ctx`` 后
        再交给 C++。这样 Python 接入层与 C++ 引擎可以用同一个 ID 串联 access log。
        """
        req_ctx = {
            field: request.headers.get(field)
            for field in CONFIG["FIELDS_TO_EXTRACT"]
            if request.headers.get(field) is not None
        }
        if "request-id" not in req_ctx:
            req_ctx["request-id"] = str(generate_request_id())
        return req_ctx

    async def format_streaming_output(self, ksana_python_output_iterator,
                                      return_spec_tokens_details: bool = False):
        """Perform streaming generation."""

        async def stream_results():
            try:
                async for ksana_python_output in ksana_python_output_iterator:
                    if ksana_python_output is None:
                        return

                    # Check finish_status for errors from C++ engine
                    if hasattr(ksana_python_output, 'finish_status') and ksana_python_output.finish_status:
                        if hasattr(ksana_python_output.finish_status, 'OK') and \
                                not ksana_python_output.finish_status.OK():
                            error_msg = ""
                            error_code = 500
                            if hasattr(ksana_python_output.finish_status, 'GetMessage'):
                                error_msg = ksana_python_output.finish_status.GetMessage()
                            if hasattr(ksana_python_output.finish_status, 'GetCode'):
                                error_code = ksana_python_output.finish_status.GetCode().value
                            error_ret = {
                                "error": {
                                    "message": error_msg or "Generation failed",
                                    "type": "internal_server_error",
                                    "code": error_code,
                                    "param": None,
                                }
                            }
                            yield orjson.dumps(error_ret) + b"\0"
                            return

                    input_token_ids = ksana_python_output.input_tokens
                    output_texts = []
                    output_token_ids = []
                    for request_output in ksana_python_output.output_tokens:
                        # Decode the output tokens using the tokenizer
                        output_token_ids.append(request_output)
                        try:
                            output_text = self.pre_post_processor.decode(
                                request_output, True)
                        except Exception as error:
                            logger.exception(error)
                            raise ValueError("Invalid token ids!") from error
                        output_texts.append(output_text)
                    ret = {
                        "texts": output_texts,
                        "output_token_ids": output_token_ids,  # the output token IDs
                        "logprobs": ksana_python_output.logprobs,
                        "input_token_ids": input_token_ids,  # the input token IDs
                        "cache_stat": ksana_python_output.cache_stat,
                    }
                    if return_spec_tokens_details:
                        ret["spec_tokens_details"] = {
                            "spec_num_correct_drafts": ksana_python_output.draft_hit_tokens,
                            "spec_num_proposed_drafts": ksana_python_output.draft_tokens,
                            "spec_verify_ct": ksana_python_output.draft_verify_ct,
                        }
                    yield orjson.dumps(ret) + b"\0"
            except Exception as error:  # pylint: disable=broad-except
                if isinstance(error, KsanaEngineError):
                    error_code = error.error_code
                    error_message = str(error)
                else:
                    logger.exception(error)
                    error_code = 500
                    error_message = "Internal server error"
                error_ret = {
                    "error": {
                        "message": error_message,
                        "type": "internal_server_error",
                        "code": error_code,
                        "param": None,
                    }
                }
                yield orjson.dumps(error_ret) + b"\0"
            finally:
                # Whether the generator exits via normal completion, exception,
                # GeneratorExit (client disconnect → Starlette aclose), or
                # CancelledError, force the C++ StreamingIterator to wake up so
                # KV blocks of an abandoned request are released promptly.
                ksana_python_output_iterator.abort()

        # Return the asynchronous generator
        return stream_results()

    def format_output(self, ksana_python_output, return_spec_tokens_details: bool = False):
        # Decode the output tokens into a human-readable text using the
        # tokenizer
        output_text = []
        for tokens in ksana_python_output.output_tokens:
            try:
                output_text.append(
                    self.pre_post_processor.decode(
                        tokens, False))
            except Exception as error:
                logger.exception(error)
                raise ValueError("Invalid token ids!") from error

        # Create a response with the generated text and token IDs
        response = {
            "texts": output_text,  # the generated text
            "output_token_ids": ksana_python_output.output_tokens,  # the generated token IDs
            "logprobs": ksana_python_output.logprobs,
            "input_token_ids": ksana_python_output.input_tokens,  # the input token IDs
            "cache_stat": ksana_python_output.cache_stat,
        }
        if return_spec_tokens_details:
            response["spec_tokens_details"] = {
                "spec_num_correct_drafts": ksana_python_output.draft_hit_tokens,
                "spec_num_proposed_drafts": ksana_python_output.draft_tokens,
                "spec_verify_ct": ksana_python_output.draft_verify_ct,
            }
        return response

    async def generate(self, request: Request) -> Response:
        """Generate completion for the request."""
        try:
            req_ctx = self.get_trace_context(request)
            request_dict = orjson.loads(await request.body())
            enable_streaming = request_dict.get("stream", True)
            return_spec_tokens_details = bool(
                request_dict.pop("return_spec_tokens_details", False))
            status, output, _plugin_timing_metrics = await self.model.generate(
                request_dict=request_dict,
                streamer=enable_streaming,
                req_ctx=req_ctx,
            )
            if not status.OK():
                return JSONResponse(
                    status_code=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
                    content={
                        "error": {
                            "message": status.GetMessage(),
                            "type": "internal_server_error",
                            "code": status.GetCode().value,
                            "param": None,
                        }
                    },
                )

            if enable_streaming:
                response_stream = await self.format_streaming_output(
                    output, return_spec_tokens_details)
                return StreamingResponse(response_stream)
            else:
                response_data = self.format_output(output, return_spec_tokens_details)
                return JSONResponse(response_data)

        except Exception as error:  # pylint: disable=broad-except
            if isinstance(error, KsanaEngineError):
                error_code = error.error_code
                error_message = str(error)
            else:
                logger.exception(error)
                error_code = 500
                error_message = "Internal server error"
            return JSONResponse(
                status_code=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={
                    "error": {
                        "message": error_message,
                        "type": "internal_server_error",
                        "code": error_code,
                        "param": None,
                    }
                },
            )

    async def forward(self, request: Request) -> Response:
        """Generate next token for the request.

        The request should be a JSON object packed by msgpack.
        """
        try:
            req_ctx = self.get_trace_context(request)
            # forward 一次可携带多个子推理请求 (batch)，而 HTTP `request-id` header 是单值。
            # 若透传/自动生成后原样交给 C++，Request ctor 会让 batch 内所有 sub 共享同一 req_id。
            # 此处 pop 掉 request-id，让 C++ IdGenerator 为每个 sub 独立分配。
            req_ctx.pop("request-id", None)
            request_bytes = await request.body()
            status, response_bytes = await self.model.forward(request_bytes, req_ctx)
            if not status.OK() or response_bytes is None:
                return JSONResponse(
                    status_code=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
                    content={
                        "error": {
                            "message": status.GetMessage(),
                            "type": "internal_server_error",
                            "code": status.GetCode().value,
                            "param": None,
                        }
                    },
                )

            return Response(
                content=response_bytes,
                media_type="application/x-msgpack")

        except Exception as error:  # pylint: disable=broad-except
            if isinstance(error, KsanaEngineError):
                error_code = error.error_code
                error_message = str(error)
            else:
                logger.exception(error)
                error_code = 500
                error_message = "Internal server error"
            return JSONResponse(
                status_code=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={
                    "error": {
                        "message": error_message,
                        "type": "internal_server_error",
                        "code": error_code,
                        "param": None,
                    }
                },
            )

    @staticmethod
    def _is_loopback_peer(host: str) -> bool:
        """True when `host` is a loopback address (IPv4-mapped IPv6 included)."""
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            return False
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        return any(addr in net for net in CLEAR_CACHE_LOCAL_NETS)

    def _local_only_denied_reason(self, request: Request) -> str:
        """Return why the caller may not access a local-only hook, "" when allowed.

        Layers, cheapest first:
          1. the TCP peer must be loopback -- an external caller can never pass;
          2. no reverse-proxy forwarding header may be present, otherwise a
             same-host nginx/caddy put in front of the engine would be treated as
             "local" and the endpoint would leak to the public network.
        """
        client = request.client
        peer = getattr(client, "host", "") or ""
        if not self._is_loopback_peer(peer):
            return "source %s is not loopback" % (peer or "unknown")
        for header in CLEAR_CACHE_PROXY_HEADERS:
            if header in request.headers:
                return "request was forwarded (header %s present)" % header
        return ""

    def _clear_cache_denied_reason(self, request: Request) -> str:
        """Return why the caller may not clear the cache, "" when allowed."""
        return self._local_only_denied_reason(request)

    def _check_traffic_forward_access(self, request: Request) -> Optional[JSONResponse]:
        """Enforce loopback-only permissions for /traffic_forward."""
        denied_reason = self._local_only_denied_reason(request)
        if denied_reason:
            logger.warning(
                "rejected /traffic_forward from %s: %s",
                getattr(getattr(request, "client", None), "host", "unknown"),
                denied_reason,
            )
            return JSONResponse(
                status_code=http_status.HTTP_403_FORBIDDEN,
                content={
                    "error": {
                        "message": "traffic forward is restricted to local callers (%s)" % denied_reason,
                        "type": "forbidden",
                        "code": http_status.HTTP_403_FORBIDDEN,
                        "param": None,
                    }
                },
            )
        return None

    async def get_traffic_forward(self, request: Request) -> Response:
        """Return current one-way traffic forwarding config and counters (local-only)."""
        error_resp = self._check_traffic_forward_access(request)
        if error_resp is not None:
            return error_resp
        return JSONResponse(self.traffic_forwarder.snapshot())

    async def configure_traffic_forward(self, request: Request) -> Response:
        """Configure one-way traffic forwarding for incoming requests (local-only)."""
        error_resp = self._check_traffic_forward_access(request)
        if error_resp is not None:
            return error_resp

        raw_body = await request.body()
        if not raw_body:
            return JSONResponse(
                status_code=http_status.HTTP_400_BAD_REQUEST,
                content={
                    "error": {
                        "message": "Request body must be a JSON object",
                        "type": "invalid_request_error",
                        "code": http_status.HTTP_400_BAD_REQUEST,
                        "param": None,
                    }
                },
            )
        try:
            payload = orjson.loads(raw_body)
        except orjson.JSONDecodeError as error:
            return JSONResponse(
                status_code=http_status.HTTP_400_BAD_REQUEST,
                content={
                    "error": {
                        "message": "Invalid JSON body: %s" % error,
                        "type": "invalid_request_error",
                        "code": http_status.HTTP_400_BAD_REQUEST,
                        "param": None,
                    }
                },
            )

        try:
            snapshot = self.traffic_forwarder.configure(payload)
        except ValueError as error:
            return JSONResponse(
                status_code=http_status.HTTP_400_BAD_REQUEST,
                content={
                    "error": {
                        "message": str(error),
                        "type": "invalid_request_error",
                        "code": http_status.HTTP_400_BAD_REQUEST,
                        "param": None,
                    }
                },
            )

        logger.warning(
            "traffic forward updated from %s: enabled=%s targets=%s paths=%s sample_rate=%s",
            getattr(getattr(request, "client", None), "host", "unknown"),
            snapshot["enabled"],
            snapshot["targets"],
            snapshot["paths"],
            snapshot["sample_rate"],
        )
        return JSONResponse(snapshot)

    async def delete_traffic_forward(self, request: Request) -> Response:
        """Disable one-way traffic forwarding and clear targets (local-only)."""
        error_resp = self._check_traffic_forward_access(request)
        if error_resp is not None:
            return error_resp
        snapshot = self.traffic_forwarder.disable_and_clear()
        logger.warning(
            "traffic forward cleared from %s",
            getattr(getattr(request, "client", None), "host", "unknown"),
        )
        return JSONResponse(snapshot)

    async def clear_cache(self, request: Request) -> Response:
        """Drop every reusable KV prefix block of this engine instance.

        Loopback-only operational hook. It replaces the old behaviour of clearing
        on any 2-token request in binaries built with -DWITH_CLEAR_CACHE=ON, where
        every client of /generate held the ability to flush the whole prefix cache
        (a cheap, self-inflicted cache stampede).

        The clear is triggered by the internal ``clear_prefix_cache`` flag, which only this
        route sets. It is not read from the client body, so no client request can set it.
        The request still goes through the scheduler so the clear runs on the scheduler
        thread, under its lock.

        Controlled by KSANA_CLEAR_CACHE_ENABLED (default on; set 0 to disable).
        """
        if os.environ.get(CLEAR_CACHE_ENABLE_ENV, "1") == "0":
            return JSONResponse(
                status_code=http_status.HTTP_404_NOT_FOUND,
                content={
                    "error": {
                        "message": "clear cache endpoint is disabled (%s=0)" % CLEAR_CACHE_ENABLE_ENV,
                        "type": "not_found",
                        "code": http_status.HTTP_404_NOT_FOUND,
                        "param": None,
                    }
                },
            )

        denied_reason = self._clear_cache_denied_reason(request)
        if denied_reason:
            logger.warning(
                "rejected /clear_cache from %s: %s",
                getattr(getattr(request, "client", None), "host", "unknown"),
                denied_reason,
            )
            return JSONResponse(
                status_code=http_status.HTTP_403_FORBIDDEN,
                content={
                    "error": {
                        "message": "clear cache is restricted to local callers (%s)" % denied_reason,
                        "type": "forbidden",
                        "code": http_status.HTTP_403_FORBIDDEN,
                        "param": None,
                    }
                },
            )

        req_ctx = self.get_trace_context(request)
        # 清理由内部 clear_prefix_cache 标记触发（只有本路由会传 True，正常请求无法设置）。
        # 2-token 占位只是为了让请求走一遍调度流程，不参与清理判断。
        clear_request = {
            "input_tokens": [0, 0],
            "sampling_config": {"max_new_tokens": 1},
        }
        try:
            status, output, _plugin_timing_metrics = await self.model.generate(
                request_dict=clear_request,
                streamer=False,
                req_ctx=req_ctx,
                clear_prefix_cache=True,
            )
        except Exception as error:  # pylint: disable=broad-except
            logger.exception(error)
            return JSONResponse(
                status_code=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={
                    "error": {
                        "message": "clear cache failed: %s" % error,
                        "type": "internal_server_error",
                        "code": http_status.HTTP_500_INTERNAL_SERVER_ERROR,
                        "param": None,
                    }
                },
            )

        if not status.OK():
            return JSONResponse(
                status_code=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={
                    "error": {
                        "message": status.GetMessage(),
                        "type": "internal_server_error",
                        "code": status.GetCode().value,
                        "param": None,
                    }
                },
            )

        # The engine reports what the clear actually did (written into req_ctx by the scheduler
        # and surfaced on KsanaPythonOutput). A non-zero skipped count means the clear ran while
        # requests were in flight: their SWA blocks are still mapped, so the cache is not fully
        # empty and the caller may want to retry once the engine is idle.
        metrics = {}
        try:
            engine_stats = getattr(self.model, "get_clear_cache_stats", None)
            if callable(engine_stats):
                raw = engine_stats() or {}
                if raw:
                    metrics = {
                        "freed_fa_blocks": int(raw.get("freed_fa_blocks", 0) or 0),
                        "freed_swa_blocks": int(raw.get("freed_swa_blocks", 0) or 0),
                        "skipped_active_swa_blocks": int(raw.get("skipped_active_swa_blocks", 0) or 0),
                        "sequence": int(raw.get("sequence", 0) or 0),
                    }
            if not metrics:
                metrics = {
                    "freed_fa_blocks": int(getattr(output, "clear_cache_freed_fa_blocks", 0) or 0),
                    "freed_swa_blocks": int(getattr(output, "clear_cache_freed_swa_blocks", 0) or 0),
                    "skipped_active_swa_blocks": int(
                        getattr(output, "clear_cache_skipped_active_swa_blocks", 0) or 0),
                }
        except Exception as error:  # pylint: disable=broad-except
            logger.warning("clear cache metrics unavailable: %s", error)

        cache_fully_cleared = metrics.get("skipped_active_swa_blocks", 0) == 0
        logger.warning("clear cache requested from %s, done: %s",
                       getattr(getattr(request, "client", None), "host", "unknown"), metrics)
        body = {"status": "ok", "cleared": True, "cache_fully_cleared": cache_fully_cleared}
        body.update(metrics)
        return JSONResponse(body)

    async def health_check(self, request: Request) -> Response:
        """Health check endpoint.

        Verifies the server is healthy by sending a minimal generation request
        to the engine. If the engine responds within the timeout,
        the server is considered healthy.

        Similar to sglang's /health endpoint implementation.
        """
        # If the model is not yet initialized, return 503
        if self.tokenizer is None or self.model is None:
            return Response(status_code=503)

        try:
            # Use a small token sequence for the health check.
            health_request_dict = {
                "input_tokens": [1],
                "sampling_config": {
                    "num_beams": 1,
                    "topk": 1,
                    "topp": 0.0,
                    "temperature": 0.0,
                    "max_new_tokens": 1,
                    "repetition_penalty": 1.0,
                    "length_penalty": 1.0,
                },
                "stream": False,
            }
            req_ctx = {"request-id": f"health_check_{int(time.time() * 1000)}"}

            # Use asyncio.wait_for to enforce timeout
            status, _, _ = await asyncio.wait_for(
                self.model.generate(
                    request_dict=health_request_dict,
                    streamer=False,
                    req_ctx=req_ctx,
                ),
                timeout=HEALTH_CHECK_TIMEOUT,
            )

            if not status.OK():
                logger.error(
                    f"Health check failed: engine returned error: {status.GetMessage()}"
                )
                return Response(status_code=503)

            # pd_v2 Decode node: also gate on Prefill reachability. A Decode
            # node with no healthy Prefill peer cannot complete any request, so
            # report 503 in that case.
            if self._is_pd_v2_decode and not self._has_healthy_prefill_peer():
                return Response(status_code=503)

            return Response(status_code=200)

        except asyncio.TimeoutError:
            logger.error(
                f"Health check failed: no response from engine within "
                f"{HEALTH_CHECK_TIMEOUT} seconds."
            )
            return Response(status_code=503)
        except (RuntimeError, OSError) as error:
            logger.error(f"Health check failed with exception: {error}")
            return Response(status_code=503)

    def _has_healthy_prefill_peer(self) -> bool:
        """Whether this pd_v2 Decode node currently sees a healthy Prefill peer.

        Any error querying the engine degrades to True: the engine itself
        already answered the health probe, so we do not fail the node solely
        because the peer-health lookup broke.
        """
        try:
            return self.model.has_healthy_prefill_peer()
        except Exception as error:  # pylint: disable=broad-except
            logger.warning(f"Failed to query pd_v2 Prefill peer health: {error}")
            return True


class KsanaService:
    """ The ksana service.
    """

    def __init__(self, engine_args: EngineArgs):
        """Initialize a KsanaService instance.

        Args:
            engine_args: The serving arguments.
        """
        self._engine_args = engine_args

        # The service instance.
        self._service = LLMService(self._engine_args)

    def init_ipc(self):
        """Create ipc resource.
        """
        self._service.init_ipc()

    def start(self):
        """Start the service process.
        """
        uvloop.install()
        hf_logging.set_verbosity_error()

        self._service.initialize()

        # ModelPerf has completed synchronously. Let serving_server finalize
        # per-executor nsys sessions instead of entering the serving loop.
        if getattr(self._engine_args, "model_perf_profile_tool", "none") == "nsys":
            return

        # P800(昆仑)：服务起来后巡检 KLRM 内核日志。驱动打出
        # "kl3_wait_for_noc_idle() timeout" 说明该卡 NOC 已挂死，业务侧只会看到请求
        # 不再返回；巡检把日志里的 PCI 地址翻译成卡号（与 xpu-smi 一致），故障卡属于
        # 本进程时退出，交给外部 supervisor 重启 ksana。非昆仑平台为 no-op。
        start_xpu_noc_idle_monitor()

        if self._engine_args.endpoint != "python":
            signal.pause()
            sys.exit(0)

        # Set the log level of uvicorn based on KLLM_LOG_LEVEL.
        log_level = os.getenv("KLLM_LOG_LEVEL", "INFO").upper()
        if log_level in ["DEBUG", "INFO", "WARNING", "ERROR"]:
            log_level = log_level.lower()
        else:
            log_level = "info"
            print(
                f"Uvicorn's logging not support env: KLLM_LOG_LEVEL={log_level}, keep it as defalt(info)."
            )

        # distributed config.
        world_size = int(os.environ.get('WORLD_SIZE', "1"))
        node_rank = int(os.environ.get("NODE_RANK", "0"))

        # For standalone or distributed master node, listen on service port.
        # For distributed worker node, wait until cluster destroyed.
        if world_size == 1 or node_rank == 0:
            self._service.app.root_path = self._engine_args.root_path
            uvicorn.run(
                self._service.app,
                host=self._engine_args.host,
                port=self._engine_args.port,
                log_level=log_level,
                access_log=self._engine_args.access_log,
                timeout_keep_alive=CONFIG["TIMEOUT_KEEP_ALIVE"],
                ssl_keyfile=self._engine_args.ssl_keyfile,
                ssl_certfile=self._engine_args.ssl_certfile,
            )
        else:
            # In multi-node cases, non-zero rank nodes launch a dummy health
            # check server (similar to sglang) so that the load balancer /
            # orchestrator can verify the worker is alive.
            self._launch_dummy_health_check_server(
                self._engine_args.host, self._engine_args.port
            )
            print("Uvicorn running on NONE.")
            import threading
            threading.Event().wait()

    @staticmethod
    def _launch_dummy_health_check_server(host: str, port: int):
        """Launch a lightweight HTTP server on worker nodes for health checks.

        Similar to sglang's launch_dummy_health_check_server. Only provides
        /health endpoint that always returns 200.
        """
        import threading

        dummy_app = FastAPI()

        @dummy_app.get("/health")
        async def _health():
            return Response(status_code=200)

        config = uvicorn.Config(
            dummy_app,
            host=host,
            port=port,
            log_level="warning",
            timeout_keep_alive=CONFIG["TIMEOUT_KEEP_ALIVE"],
        )
        server = uvicorn.Server(config=config)

        def run_server():
            try:
                import asyncio
                asyncio.run(server.serve())
            except (RuntimeError, OSError) as error:
                logger.error(f"Dummy health check server failed: {error}")

        thread = threading.Thread(
            target=run_server, daemon=True, name="dummy-health-check"
        )
        thread.start()
        logger.info(
            f"Dummy health check server started at {host}:{port} for worker node"
        )
