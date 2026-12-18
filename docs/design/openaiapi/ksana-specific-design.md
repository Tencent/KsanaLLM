# KsanaLLM OpenAIAPI 特有设计与引擎/业务适配说明

> 版本：1.0｜更新日期：2026-12-03｜对应分支：`feat/ksan-954-parsers-align`
> 相关总览：[openaiapi-architecture-design.md](./openaiapi-architecture-design.md) ｜ [python/openaiapi/readme_cn.md](../../../python/openaiapi/readme_cn.md)

本文档专门梳理 `python/openaiapi/` 在整体对齐 SGLang 架构的同时，**为适配 KsanaLLM C++ 推理引擎机制、多模态/硬件后端以及内部业务契约而保留或新增的特有设计**。后续从上游 SGLang 同步修复时，必须确保以下设计不被覆盖丢失。

---

## 1. 引擎输出适配与累加快照转增量流（`engine_output.py`）

- **差异背景**：KsanaLLM C++ 引擎通过 `PythonOutputObject` / `PyAsyncStreamingIterator` 向上层输出**每步累加式完整 `output_token_ids` 快照**（而非仅吐增量 token）。
- **Ksana 实现**（`python/openaiapi/engine_output.py`、`python/openaiapi/chat_encoding/chat_encoding_adapters.py`）：
  - `EngineOutputStream`：维护每个 `choice` 的游标位置，将每一步的累加列表切片为 `EngineOutputDelta(choice_index, token_ids, logprobs, finish_reason, matched_stop)`，在 `finish_status` 异常时抛出 `EngineError`，并在流末尾补发终态 `finish_reason` delta。
  - `select_new_output_ids()`（`chat_encoding_adapters.py`）：统一封装 Route 1（`DeepSeekRecipe`）在流式与非流式下的累加切片入口。
  - `IncrementalDetokenizer`：维护窗口化增量 `tokenizer.decode` 与 `token_markers`（配合未闭合 UTF-8 多字节暂存），避免旧版 V1 每步 `O(N^2)` 从头重解码。

---

## 2. Stop Token 与 `matched_stop` 下沉 C++ 引擎（`KSAN-1042` / `KSAN-1043`）

- **差异背景**：早期在 Python 侧通过 `_TrailingEosFilter` 做文本级尾部 EOS 剥离，容易与流式分片、自定义 `stop` / `stop_token_ids` 及 `no_stop_trim` 冲突。
- **Ksana 实现**：
  - **C++ 引擎侧**（`csrc/utils/stop_checker.cpp`、`csrc/utils/request.cpp`、`csrc/endpoints/streaming/streaming_iterator.cpp`、`csrc/batch_scheduler/request_finish_checker.h`）：统一在停止判定阶段执行 `trim_matched_stop` 并向上回传精确的 `matched_stop`（匹配到的 token ID 或 stop string）。
  - **Python 映射侧**：`request_converter.py` 将 `no_stop_trim`（默认 `False`）透传至引擎 `sampling_config`，在响应构建阶段向 `ChatCompletionResponseChoice` / `CompletionResponseChoice` 回填 `matched_stop`；`engine_output.py` 提供 `extract_matched_stop()` 与 `trim_trailing_stop_token()` 处理流式与非流式尾部单个停用 token 裁剪（`stop_token_ids` 且未启用 `no_stop_trim`）。
  - **Bench 对齐**：`benchmarks/bench.py` 与 `python/tests/entrypoints/openai/test_stop_trim_passthrough.py` 专门守卫 `no_stop_trim` 透传契约。

---

## 3. 首字零冗余反解码（`decode_prompt=False`）

- **差异背景**：当请求输入由 `ChatEncoding` / HF Jinja 编码为 `prompt_token_ids`（例如长上下文 `55.8k` tokens）后，Ksana 引擎只需要 `input_tokens` 列表即可启动推理，无需再保留完整字符串副本。
- **Ksana 实现**（`python/openaiapi/serving_chat.py::_process_messages` & `openai_adapter.py::_normalize_prompt_tokens_to_input`）：
  - 在 `serving_chat.py` 调用 `_normalize_prompt_tokens_to_input(..., decode_prompt=False)` 直接跳过对长输入 token 序列的整段 `tokenizer.decode(input_ids)`，实测使 `55.8k` 长上下文 P50 前端 TTFT 开销从 `154.63 ms` 降至 `45.01 ms`（`-70.9%`）。

---

## 4. 业务强制契约：双 chunk 发射与 DSV4.1 `auto + JSON` 联合文法

### 4.1 流式 `content` 与 `tool_calls` 强制分 chunk 发射
- **业务约定**：上游部分业务消费端要求**单条 SSE chunk 不能同时包含非空 `content` 与 `tool_calls`**。
- **Ksana 实现**（`python/openaiapi/utils.py::split_content_and_tool_calls`、`serving_chat.py::_emit_delta_chunks`）：
  - 若 `_tool_calls_to_delta` 或 `DeepSeekRecipeChatEncodingAdapter.parse_stream_delta` 产出的 `DeltaMessage` 同时携带 `content` 与 `tool_calls`，`_emit_delta_chunks` 自动将其拆分为“**先发文本 `head`（保留 `role` 与同块 `reasoning_content`）、再发 `tail`（仅含 `tool_calls`）**”两个有序 SSE chunk。
  - **与 SGLang `#50615` (`parse_streaming_segments`) 的关系**：两者位于上下游不同层级且严格互补——`parse_streaming_segments` 负责在**解析层**把一个引擎 chunk 内的多段交错文本与完整工具调用按生成顺序切分；`split_content_and_tool_calls` 负责在**发射层**保证每个段对外吐出的 SSE chunk 不会同时混带 `content` 与 `tool_calls`。
  - **测试守卫**：`python/tests/entrypoints/openai/chat_completion/test_serving_chat.py` 与 `test_sglang_sync_fixes.py`。

### 4.2 DeepSeek-V4.1 `tool_choice="auto"` + `response_format` 联合文法（原 `!115`）
- **差异背景**：标准 SGLang 在 `tool_choice="auto"` 且同时提供 JSON `response_format` 时，通常按 JSON 优先约束（直接丢弃原生工具语法）。Ksana 业务场景需要模型仍能按需决定“输出符合 JSON Schema 的文本”或“发起合法原生 DSML 工具调用”。
- **Ksana 实现**（`function_call/base_format_detector.py`、`deepseekv41_detector.py`、`request_converter.py`）：
  - 在 `BaseFormatDetector` 定义策略钩子 `get_auto_json_or_tool_structural_tag(...)`（默认返回 `None`）；
  - `DeepSeekV41Detector` 使用 `openaiapi._xgrammar` 构造 `OrFormat([required_tool_tag, JSONSchemaFormat(answer_schema)])`（当 `thinking_mode=True` 时外层包裹 `SequenceFormat([think_format, OrFormat(...)])`）；
  - 当 `tools` 为空时直接回退纯 JSON 约束；非 `DeepSeekV41` 模型继续保持原有 JSON 优先策略。
  - **测试守卫**：`python/tests/entrypoints/openai/chat_completion/test_auto_json_or_tool.py`、`python/tests/function_call/`。

---

## 5. 基于 `deepseek-recipe==0.2.0` 的纯 Python 增强

- **环境约束**：容器与发布环境固定使用 PyPI `deepseek-recipe==0.2.0`，不强制升级二进制依赖 `sgl-deepseek-recipe`。
- **Ksana 实现**：
  1. **Message 级 `tools` 渲染**（`python/openaiapi/parser/deepseek_recipe_renderer.py`，对齐 SGLang `#49514`）：通过 `_take_message_tools()`（在 `pre_normalize` 前记录原始 `tool_choice`）使用系统标记消息包裹声明工具的 `system`/`developer` 消息，经 `ChatCompletionRequest.convert()` 后再由 `_declare_message_tools()` 设置 `defer_loading=True` 并注入 `recipe.SystemMessage(..., tools=...)`，使 `deepseek-recipe==0.2.0` 也能在首轮或对话中途正确渲染 `### Updated Tool Schemas`。
  2. **未知工具过滤 `callable_names`**（`python/openaiapi/chat_encoding/deepseek_recipe_output.py` & `serving_deepseek_recipe.py`，对等 SGLang `219b6a6b91`）：在纯 Python 输出适配层通过 `DeepSeekRecipeOutputParser(..., callable_names=...)` 过滤模型幻觉调用的未定义函数并重排保留工具的 `index`，同时尊重 `envs.KSANA_FORWARD_UNKNOWN_TOOLS`。

---

## 6. 多模态插件桥接与专有模型扩展

1. **多模态插件数据传递**（`python/openaiapi/multimodal_utils.py`、`openai_adapter.py`、`serving_chat.py`）：
   - `Kimi-K2.5` 通过 `chat_template_options` 保留视觉输入契约；`DeepSeek-V4.1` 通过 `serving_deepseek_recipe.py::format_multimodal_data()` 构造 `multi_modal_data["images"]`；
   - `openai_protocol.py` 扩展支持 `ImageEmbedsPart`、`RefusalPart`、`AnthropicImagePart` 及无 `type` 简写媒体字典归一化。
2. **专有模型支持**：
   - **Kimi-K3**：`chat_encoding/encoding_kimi_k3.py`、`serving_kimi_k3.py`、`kimi_k3_wire.py`（direct-token 编码）、`parser/reasoning_parser.py`（`<|open|>think<|sep|>` 通道归一化）及本地 `function_call/kimik3_structural_tag.py`；
   - **ArcHunyuanVideo / Hunyuan**：`parser/reasoning_parser.py` 保留 `ArcHunyuanVideoV11Detector` / `ArcHunyuanVideoV2Detector`；`function_call/hunyuan_detector.py` 保留列表型 `raw_type`（如 `["string", "null"]`）兼容；
   - **历史下划线别名兼容**：`function_call/parser_names.py` 与 `parser/reasoning_parser_names.py` 平滑映射 `deepseek_v3`..`deepseek_v41`、`qwen35`、`deepseek_r1`、`qwen3_thinking` 等旧参数名并触发 `DeprecationWarning`。

---

## 7. XGrammar 符号隔离与异构硬件后端

- **禁止导入外部 `xgrammar` wheel**：由于 `libtorch_serving.so` 已静态链接 `xgrammar v0.2.8` 并以 `RTLD_GLOBAL` 加载，导入外部原生 `libxgrammar_bindings.so` 会导致符号冲突或内存破坏。所有 Parser/Builder（`base_format_detector.py`、`kimik3_detector.py`、`kimik3_structural_tag.py`、`deepseekv41_detector.py`、`glm47_moe_detector.py`）统一导入纯 Python vendored 模块 `openaiapi._xgrammar`（源自 `python/3rdparty/Xgrammar/`）。
- **CUDA / Kunlun 共享 Grammar 编译与设备算子**：CPU 侧复用 `csrc/utils/grammar_backend.cpp` / `grammar_matcher.cpp`，Kunlun 通过 `infer_ops::apply_token_bitmask_inplace` 在设备端应用 bitmask。
- **已知契约边界**：当 C++ 侧 `GenerationController::CreateGenerators()` 初始化结构化文法失败时，仅记录日志而不中断请求；且外部仅注册 `/models`（非 `/v1/models`）。

---

## 8. 环境变量（`KSANA_*`）、日志与 SSE 热路径定制

- **`python/openaiapi/environ.py`**：将原 SGLang 前缀统一为 Ksana 专有开关，包括 `KSANA_FORWARD_UNKNOWN_TOOLS`、`KSANA_TOOL_STRICT_LEVEL`、`KSANA_DEFAULT_THINKING`、`KSANA_DSV4_REASONING_EFFORT`、`KSANA_DSV41_REASONING_EFFORT`、`KSANA_ENABLE_CHAT_TEMPLATE_CACHE`、`KSANA_CHAT_TEMPLATE_CACHE_MAX_SIZE`、`KSANA_TRUST_REQUEST_CHAT_TEMPLATE`（默认 `True`，设为 `False` 时在 `serving_chat.py` 校验阶段拒绝请求体/kwargs 中的自定义 `chat_template`）。
- **`python/openaiapi/sse_utils.py`**：封装流式 `DeltaMessage` 序列化与 SSE 帧打包，优先使用 `orjson.dumps` 并仅在存在非 JSON 原生类型（如 numpy 标量）时回退 `OPT_SERIALIZE_NUMPY`。
- **引擎诊断扩展字段**：内部通过 `_ksana_log_probs`、`_ksana_extra_tokens`、`_ksana_cache_hit_tokens` 对接引擎 `PythonOutputObject` 统计 `UsageInfo` 与 `ChoiceLogprobs`。
