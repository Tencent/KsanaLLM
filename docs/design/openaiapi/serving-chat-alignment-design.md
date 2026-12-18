# `serving_base` 与 `serving_chat` 输出主链路 SGLang 对齐方案

> 版本：1.1｜更新日期：2026-12-03｜对应任务：KSAN-956（Stage 4）、KSAN-1042/1043/1048、KSAN-1014
> 本文档说明 `serving_base.py`、`engine_output.py`、`sse_utils.py` 与 `serving_chat.py` 输出主链路的最终落地设计与性能优化。

## 1. 模块收敛与职责划分

- **`python/openaiapi/serving_base.py`**：`OpenAIServingBase`（别名 `KsanaOpenAIServingBase`）提供统一请求骨架（`handle_request` -> 模型校验 -> 参数验证 -> 异步转换 -> 流式/非流式分发）、标准错误 JSON 格式化（`make_openai_error_json`），以及 `_build_usage_info`、`_build_times_info`、`_convert_choice_logprobs`。
- **`python/openaiapi/openai_adapter.py`**：`OpenAIAdapter` 与 `KsanaOpenAIServing` 将预处理延迟至异步阶段（`make_async`），移除历史 `_get_trace_headers`、`_legacy_custom_*` 兼容桥及 `KSANA_ENABLE_OPENAI_V2` 分支，全部 `/v1/chat/completions` 请求单一路由至 `KsanaOpenAIServingChat`。
- **`python/openaiapi/sse_utils.py`（`KSAN-1041` / `KSAN-1048`）**：集中封装 `serialize_delta_message()` 与 `format_chat_sse_chunk()`，默认直接走 `orjson.dumps`，仅当内容含非 JSON 原生标量（如 numpy）时回退 `OPT_SERIALIZE_NUMPY`。

## 2. 引擎增量流与 Stop 裁剪下沉（`engine_output.py` & `csrc/`）

- **累加快照转增量**：`EngineOutputStream` 将 Ksana C++ 引擎 `PythonOutputObject` 的累加 `output_token_ids` 转为按 choice 隔离的 `EngineOutputDelta`；`IncrementalDetokenizer` 以窗口方式增量解码，避免 `O(N^2)` 重解码并支持 UTF-8 多字节暂存。
- **Engine-Side `matched_stop` / `trim_matched_stop` 取代 `_TrailingEosFilter`（`KSAN-1042` / `KSAN-1043`）**：
  - 停止词检测与单 token 裁剪下沉至 `csrc/utils/stop_checker.cpp`、`streaming_iterator.cpp`、`request_finish_checker.h`；
  - `engine_output.py` 通过 `extract_matched_stop()` 与 `trim_trailing_stop_token()` 对接 `no_stop_trim`（流式在 `stop_token_ids` 且未设置 `no_stop_trim` 时于增量末尾裁剪，非流式同时保留 `matched_stop` 字段）；旧 `_TrailingEosFilter` 已移除。

## 3. `KsanaOpenAIServingChat` 统一输出流水线（`serving_chat.py`）

1. **Route 1 — Token-level `DeepSeekRecipeOutputParser`（`dsv4` / `dsv41`）**：
   - `serving_deepseek_recipe.py` 通过 `new_output_parser`、`parse_chat_response` 与 `parse_stream_delta` 驱动 `deepseek_recipe_output.py` 基于真实 `token_id` 增量识别思考、DSML 工具调用及 JSON，并应用引擎回传的 `matched_stop` 与 `no_stop_trim` 精确截断停用词；
   - 新增 `callable_names` 过滤（`_reported_call()`）与 `_native_callable_names()`（同步 SGLang `219b6a6b91`），过滤未声明函数调用并重排有效工具索引，遵守 `envs.KSANA_FORWARD_UNKNOWN_TOOLS`；
   - 引入 `_EMPTY_DELTA` 单例与直接推流路径降低热路径开销。
2. **Route 2 — `ReasoningParser` + `FunctionCallParser` / `JsonArrayParser`**：
   - 推理解析后，流式链路在 `_process_tool_call_stream()` 中调用 `FunctionCallParser.parse_stream_segments()` / `JsonArrayParser.parse_streaming_segments()`（同步 SGLang `#50615`），按生成顺序逐段输出，再经 `_emit_delta_chunks()` 结合 `utils.split_content_and_tool_calls()` 确保同一段内的 `content` 与 `tool_calls` 仍分两个 SSE chunk 发出；
   - 保持 `tool_choice="none"` 时置 `tool_call_parser_active=False` 防止标记泄漏、统一过滤 `parallel_tool_calls=False` 超额工具调用及单次末包 `usage` 发送，并跨增量 chunk 复用 `created_time`。
3. **Plain 无解析直通路径**：未配置 Parser 时直接增量解码文本并按需发射，避免无效包装分配。
