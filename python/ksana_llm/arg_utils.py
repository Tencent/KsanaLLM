# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================
import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import yaml
from transformers import AutoConfig
from utilize.logger import get_logger, update_log_config_from_yaml

from .model_perf_args import resolve_model_perf_args

logger = get_logger(__name__)


@dataclass
class EngineArgs:
    config_file: str
    model_dir: str
    tokenizer_path: str
    model_type: str
    endpoint: str
    host: str
    port: int
    access_log: bool
    max_token_len: int = 2048
    plugin_model_enable_trt: bool = True
    plugin_num_threads_per_encoder: int = 1
    ssl_keyfile: Optional[str] = None
    ssl_certfile: Optional[str] = None
    root_path: Optional[str] = None
    tokenization: Optional[Dict[str, Dict[str, bool]]] = None
    multimodal_vit_model_type: Optional[str] = None
    # EPD (Encoder-Prefill-Decode) separation parameters
    encoder_url: Optional[List[str]] = None
    encoder_timeout: int = 30
    embedding_store_bytes: int = 1 << 30
    enable_embedding_cache: bool = True
    # Embedded encoder management (auto-start encoder processes)
    encoder_gpu: Optional[str] = None
    llm_gpu: Optional[str] = None
    encoder_base_port: Optional[int] = None
    # Embedding model parameters
    hidden_size: Optional[int] = None  # Model hidden size (embedding dimension)
    pooling_type: Optional[str] = None  # Pooling strategy: "cls", "last", or None (auto-detect)
    # OpenAI Adapter related parameters
    tool_call_parser: Optional[str] = None
    reasoning_parser: Optional[str] = None
    enable_auto_tool_choice: bool = False
    tool_parser_plugin: Optional[str] = None
    served_model_name: Optional[str] = None
    """Override model name returned by OpenAI API v1/models endpoint."""
    json_model_override_args: Optional[str] = None
    """JSON string to override ModelConfig fields after parsing, e.g. '{"num_layer":32}'."""
    # pd_v2 connector info parsed from setting.connector. Consumed e.g. by the
    # /health endpoint to detect a pd_v2 Decode node without re-reading the YAML.
    connector_backend: Optional[str] = None
    connector_group_role: Optional[str] = None
    # 视觉 prefix cache：前处理据此把图像占位换成 pad id。缺省关闭。
    enable_auto_prefix_cache: bool = False
    # Mooncake master 端口（serving 命令行）；须与 yaml connector 地址对齐（默认 8080/50051）
    mooncake_http_port: int = 8080
    mooncake_rpc_port: int = 50051
    mooncake_metrics_port: int = 9003
    # Standard ModelPerf CLI. Derived fields are populated from the entry JSON
    # and travel with EngineArgs through multiprocessing spawn.
    model_perf_config: Optional[str] = None
    model_perf_output_dir: Optional[str] = None
    model_perf_profile_tool: str = "none"
    model_perf_capture_stat_range: bool = False
    grpc_port: Optional[int] = None
    grpc_host: Optional[str] = None

    @classmethod
    def from_config_file(cls, config_file: str) -> "EngineArgs":
        if not os.path.exists(config_file):
            raise RuntimeError(f"The config file {config_file} does not exist.")

        if not config_file.lower().endswith(".yaml"):
            raise RuntimeError(f"The config file {config_file} must be in YAML format.")

        with open(config_file, "r") as yaml_file:
            yaml_config = yaml.safe_load(yaml_file)

        # Update log configuration from YAML
        update_log_config_from_yaml(yaml_config)

        # Extract configurations from the YAML file
        model_dir = os.path.abspath(
            yaml_config["model_spec"]["base_model"]["model_dir"]
        )
        tokenizer_path = (
            model_dir  # Default tokenizer_path; can be overridden by CLI args
        )

        tokenization = yaml_config["setting"].get("tokenization", None)
        if tokenization is not None and tokenization.get("tokenizer_path", None) is not None:
            tokenizer_path = os.path.abspath(tokenization["tokenizer_path"])

        plugin_model_enable_trt = (
            yaml_config["model_spec"]
            .get("plugin_model", {})
            .get("enable_tensorrt", True)
        )

        plugin_num_threads_per_encoder = (
            yaml_config["model_spec"]
            .get("plugin_model", {})
            .get("num_threads_per_encoder", 4)
        )

        # Embedded encoder management configuration
        from ksana_encoder.config import encoder_values, parse_embedding_store_config
        encoder_config = encoder_values(yaml_config)
        embedding_store_bytes, enable_embedding_cache = parse_embedding_store_config(encoder_config)
        encoder_gpu = encoder_config.get("encoder_gpu", None)
        llm_gpu = encoder_config.get("llm_gpu", None)
        encoder_base_port = encoder_config.get("encoder_base_port", None)
        encoder_url = encoder_config.get("encoder_url", None)

        endpoint = yaml_config["setting"].get("endpoint_type", "python").lower()

        # pd_v2 connector info (may be absent for non-PD deployments).
        connector_config = yaml_config["setting"].get("connector", {}) or {}
        connector_backend = connector_config.get("backend", None)
        connector_group_role = connector_config.get("group_role", None)

        batch_scheduler = yaml_config["setting"]["batch_scheduler"]
        max_token_len = batch_scheduler.get("max_token_len", 2048)
        enable_auto_prefix_cache = bool(batch_scheduler.get("enable_auto_prefix_cache", False))
        # Temporary workaround for DeepSeek-V3.2 compatibility
        # Use the same config class as DeepSeek-V3
        # Can be removed once hf-transformers adds support
        try:
            model_config = AutoConfig.from_pretrained(
                model_dir, trust_remote_code=True
            ).to_dict()
        except ValueError as error:
            if "hy_v3" in str(error) or "glm5_next" in str(error):
                # transformers has no config class for these types and the checkpoint ships no
                # remote code. The C++ engine parses config.json itself; the Python front-end
                # only needs the raw dict to pick the model type and set up the tokenizer.
                with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as model_config_file:
                    model_config = json.load(model_config_file)
            elif "deepseek_v41" in str(error) or "qwen4_exp" in str(error):
                # DeepseekV3Config normalizes model_type to deepseek_v3 and drops the
                # top-level vision fields. Keep the raw V4.1 config so plugin discovery
                # uses deepseek_v41 and the multimodal capability remains visible.
                # qwen4_exp also relies on the raw config because transformers has no config class.
                with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as model_config_file:
                    model_config = json.load(model_config_file)
            elif "deepseek_v32" in str(error) or "deepseek_v4" in str(error):
                from .hf_transformers_model_config import DeepseekV3Config
                model_config = DeepseekV3Config.from_pretrained(
                    model_dir, trust_remote_code=True
                ).to_dict()
            else:
                raise error
        # Parse the model config to determine the model type
        model_type = model_config["model_type"]
        if model_type == "qwen" and "visual" in model_config:
            model_type = "qwen_vl"
        if model_type in ("qwen3_5", "qwen3_5_moe") and ("visual" in model_config or "vision_config" in model_config):
            model_type = "qwen3_5_vl"
        if model_type == "qwen2_5_vl":
            model_type = "qwen2_vl"

        # Adjust model type for internlmxcomposer2 and internvl_chat
        def determine_model_and_vit_model_type(model_type: str, model_config: dict) -> tuple:
            """根据模型配置确定模型类型和视觉模型类型"""
            vit_model_type = None
            if model_type == "internlm2" \
                    and "InternLMXComposer2ForCausalLM" in model_config["architectures"]:
                model_type = "internlmxcomposer2"
            elif model_type == "internvl_chat":
                if model_config['template'] == "internvl2_5":
                    print('current model type is: InternVL2_5')
                    vit_model_type = "InternVL2_5"
                elif model_config['template'] == "internlm2-chat":
                    print('current model type is: InternVL2')
                    vit_model_type = "InternVL2"
                else:
                    raise ValueError(f'current model type is not supported: {model_config["template"]}')
            return model_type, vit_model_type

        model_type, vit_model_type = determine_model_and_vit_model_type(model_type, model_config)
        multimodal_vit_model_type = vit_model_type

        # Extract hidden_size for embedding models
        hidden_size = model_config.get("hidden_size", None)

        # Auto-detect pooling type from sentence-transformers 1_Pooling/config.json.
        # NOTE: C++ model_config_parser.cpp also parses this file with the same
        # detection order (LAST → CLS → MEAN). Keep both implementations in sync.
        def detect_pooling_type(model_dir: str) -> Optional[str]:
            """从模型目录的 1_Pooling/config.json 检测 pooling 策略。
            检测顺序: LAST → CLS → MEAN
            返回 "last" / "cls" / "mean"，未检测到则返回 None。
            """
            pooling_config_path = os.path.join(model_dir, "1_Pooling", "config.json")
            if not os.path.isfile(pooling_config_path):
                return None
            try:
                with open(pooling_config_path, "r") as config_file:
                    pooling_config = json.load(config_file)
            except (json.JSONDecodeError, OSError) as error:
                logger.warning("Failed to parse pooling config %s: %s", pooling_config_path, error)
                return None

            if pooling_config.get("pooling_mode_lasttoken", False):
                return "last"
            elif pooling_config.get("pooling_mode_cls_token", False):
                return "cls"
            elif pooling_config.get("pooling_mode_mean_tokens", False):
                return "mean"
            return None

        pooling_type = detect_pooling_type(model_dir)
        # Initialize EngineArgs with default values from the config file
        return cls(
            config_file=config_file,
            model_dir=model_dir,
            tokenizer_path=tokenizer_path,
            model_type=model_type,
            endpoint=endpoint,
            host="localhost",  # Default host; can be overridden by CLI args
            port=8080,  # Default port; can be overridden by CLI args
            access_log=True,
            max_token_len=max_token_len,
            plugin_model_enable_trt=plugin_model_enable_trt,
            plugin_num_threads_per_encoder=plugin_num_threads_per_encoder,
            multimodal_vit_model_type=multimodal_vit_model_type,
            embedding_store_bytes=embedding_store_bytes,
            enable_embedding_cache=enable_embedding_cache,
            tokenization=tokenization,
            encoder_gpu=encoder_gpu,
            llm_gpu=llm_gpu,
            encoder_base_port=encoder_base_port,
            encoder_url=encoder_url,
            hidden_size=hidden_size,
            pooling_type=pooling_type,
            connector_backend=connector_backend,
            connector_group_role=connector_group_role,
            enable_auto_prefix_cache=enable_auto_prefix_cache,
        )

    @classmethod
    def from_command_line(cls) -> "EngineArgs":
        parser = argparse.ArgumentParser()
        parser.add_argument(
            "--config_file",
            type=str,
            default="examples/ksana_llm.yaml",
            help="Serving config file.",
        )
        parser.add_argument(
            "--model-perf-config",
            type=str,
            default=None,
            help="ModelPerf entry JSON. Activates only together with ENABLE_MODEL_PERF=1.",
        )
        parser.add_argument(
            "--model-perf-output-dir",
            type=str,
            default=None,
            help="ModelPerf artifact directory (required for profile_tool=nsys).",
        )
        parser.add_argument(
            "--tokenizer_path", type=str, default=None, help="Tokenizer directory."
        )
        parser.add_argument(
            "--host", type=str, default=None, help="Server host address."
        )
        parser.add_argument("--port", type=int, default=None, help="Server port.")
        parser.add_argument(
            "--grpc-port", "--grpc_port", type=int, help="Native gRPC port (0 selects an ephemeral port)."
        )
        parser.add_argument("--grpc-host", "--grpc_host", dest="grpc_host", help="Native gRPC bind address.")
        parser.add_argument("--cache-event-dir", help="Local IPC directory for KV events and load.")
        parser.add_argument(
            "--cache-event-request-host", help="Reachable gRPC host announced to the cache event Agent."
        )
        parser.add_argument(
            "--endpoint",
            type=str,
            default=None,
            help="Server endpoint type (e.g., 'python' or 'trpc').",
        )
        parser.add_argument(
            "--access_log",
            action="store_true",
            help="Enable the endpoint access log.",
        )
        parser.add_argument("--ssl_keyfile", type=str, default=None)
        parser.add_argument("--ssl_certfile", type=str, default=None)
        parser.add_argument(
            "--root_path",
            type=str,
            default=None,
            help="FastAPI root_path when app is behind a path-based routing proxy.",
        )
        # OpenAI Adapter related parameters
        parser.add_argument(
            "--tool-call-parser",
            type=str,
            default=None,
            help="Tool call parser to use for parsing tool calls in chat completion. "
                 "Choices: ['deepseekv3', 'deepseekv31', 'deepseekv32', 'deepseekv4', "
                 "'deepseekv41', 'glm', 'glm45', 'glm47', 'hermes', 'hunyuan', "
                 "'kimi_k2', 'kimi_k3', 'qwen', 'qwen25', 'qwen3_coder'] "
                 "(deprecated aliases deepseek_v3, deepseek_v31, deepseek_v32, "
                 "deepseek_v4, deepseek_v41, qwen35 also accepted)",
        )
        parser.add_argument(
            "--reasoning-parser",
            type=str,
            default=None,
            help="Reasoning parser to use for parsing reasoning content. "
                 "Choices: ['arc_hunyuan_video_v1.1', 'arc_hunyuan_video_v2', "
                 "'deepseek-r1', 'deepseek-v3', 'deepseek-v4', 'deepseek-v41', "
                 "'glm45', 'hunyuan', 'kimi', 'kimi_k2', 'kimi_k3', 'qwen3', "
                 "'qwen3-thinking'] "
                 "(deprecated aliases deepseek_r1, deepseek_v3, deepseek_v4, "
                 "deepseek_v41, qwen3_thinking also accepted)",
        )
        parser.add_argument(
            "--enable-auto-tool-choice",
            action="store_true",
            help="Enable automatic tool-call parsing.",
        )
        parser.add_argument(
            "--tool-parser-plugin",
            type=str,
            default=None,
            help="Path to a custom tool parser plugin file.",
        )
        parser.add_argument(
            "--chat-template",
            type=str,
            default=None,
            help="Path to a custom chat template file.",
        )
        parser.add_argument(
            "--chat-template-content-format",
            type=str,
            default=None,
            help="Content format for the chat template. "
        )
        parser.add_argument(
            "--served-model-name",
            type=str,
            default=None,
            help="Override the model name returned by the v1/models endpoint in OpenAI API server. "
                 "If not specified, will extract from model_dir path or use default model name. "
                 "Example: --served-model-name deepseek-v3",
        )
        parser.add_argument(
            "--json-model-override-args",
            type=str,
            default=None,
            help="JSON string to override ModelConfig fields after parsing, "
            'e.g. \'{"num_layer":32,"rope_theta":500000.0}\'. '
            "Aligned with sglang --json-model-override-args.",
        )
        # EPD (Encoder-Prefill-Decode) separation parameters
        parser.add_argument(
            "--encoder-url",
            type=str,
            nargs='+',
            default=None,
            help="URLs of remote Encoder services for EPD separation (e.g., 'tcp://localhost:5555'). "
                 "Multiple URLs can be provided. If not provided, vision encoder will run locally (traditional mode).",
        )
        parser.add_argument(
            "--encoder-timeout",
            type=int,
            default=30,
            help="Timeout for encoder requests in seconds (default: 30).",
        )
        parser.add_argument(
            "--mooncake-http-port",
            type=int,
            default=8080,
            help="Mooncake HTTP metadata server port (default: 8080).",
        )
        parser.add_argument(
            "--mooncake-rpc-port",
            type=int,
            default=50051,
            help="Mooncake master RPC port (default: 50051).",
        )
        parser.add_argument(
            "--mooncake-metrics-port",
            type=int,
            default=9003,
            help="Mooncake master metrics port (default: 9003).",
        )
        # Default values for CLI arguments
        parser.set_defaults(access_log=True)

        args, unknown = parser.parse_known_args()
        print(f"Arguments: {args}")
        if unknown:
            print(f"Unknown arguments: {unknown}")

        # Initialize EngineArgs from the config file
        engine_args = cls.from_config_file(args.config_file)
        (
            engine_args.model_perf_config,
            engine_args.model_perf_output_dir,
            engine_args.model_perf_profile_tool,
            engine_args.model_perf_capture_stat_range,
        ) = resolve_model_perf_args(
            args.model_perf_config,
            args.model_perf_output_dir,
        )

        # Override attributes if provided via CLI arguments
        if args.tokenizer_path is not None:
            engine_args.tokenizer_path = args.tokenizer_path
        if args.host is not None:
            engine_args.host = args.host
        if args.port is not None:
            engine_args.port = args.port
        if args.endpoint is not None:
            engine_args.endpoint = args.endpoint.lower()
        engine_args.grpc_port = args.grpc_port
        engine_args.grpc_host = args.grpc_host
        if args.grpc_port is not None and (
            not 0 <= args.grpc_port <= 65535
            or (args.grpc_port != 0 and args.grpc_port == engine_args.port)
        ):
            parser.error("--grpc-port must be between 0 and 65535 and use a different port from --port")
        if args.grpc_port is not None:
            os.environ["KLLM_GRPC_ENDPOINT_PORT"] = str(args.grpc_port)
        if args.grpc_host is not None:
            os.environ["KLLM_GRPC_ENDPOINT_HOST"] = args.grpc_host
        if args.cache_event_dir is not None:
            os.environ["KLLM_CACHE_EVENT_DIR"] = args.cache_event_dir
        if args.cache_event_request_host is not None:
            os.environ["KLLM_CACHE_EVENT_REQUEST_HOST"] = args.cache_event_request_host
        if args.access_log is not None:
            engine_args.access_log = args.access_log
        if args.ssl_keyfile is not None:
            engine_args.ssl_keyfile = args.ssl_keyfile
        if args.ssl_certfile is not None:
            engine_args.ssl_certfile = args.ssl_certfile
        if args.root_path is not None:
            engine_args.root_path = args.root_path

        # OpenAI Adapter related parameters
        if args.tool_call_parser is not None:
            engine_args.tool_call_parser = args.tool_call_parser
        if args.reasoning_parser is not None:
            engine_args.reasoning_parser = args.reasoning_parser
        engine_args.enable_auto_tool_choice = args.enable_auto_tool_choice
        if args.tool_parser_plugin is not None:
            engine_args.tool_parser_plugin = args.tool_parser_plugin
        if args.chat_template is not None:
            engine_args.chat_template = args.chat_template
        if args.chat_template_content_format is not None:
            engine_args.chat_template_content_format = args.chat_template_content_format
        if args.served_model_name is not None:
            engine_args.served_model_name = args.served_model_name
        if args.json_model_override_args is not None:
            engine_args.json_model_override_args = args.json_model_override_args

        # EPD separation parameters
        if args.encoder_url is not None:
            engine_args.encoder_url = args.encoder_url
        if args.encoder_timeout is not None:
            engine_args.encoder_timeout = args.encoder_timeout

        engine_args.mooncake_http_port = args.mooncake_http_port
        engine_args.mooncake_rpc_port = args.mooncake_rpc_port
        engine_args.mooncake_metrics_port = args.mooncake_metrics_port

        return engine_args
