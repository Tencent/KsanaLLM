# KsanaLLM OpenAIAPI 架构设计总览与重构总结

> 版本：2.0｜更新日期：2026-12-03｜对应分支：`feat/ksan-954-parsers-align`（`KSAN-953` ~ `KSAN-1048` / `KSAN-1014`）
> 相关文档（按编号与演进依赖阅读）：
> - **维护手册**：[python/openaiapi/readme_cn.md](../../../python/openaiapi/readme_cn.md) ｜ **Ksana 特有设计专篇**：[ksana-specific-design.md](./ksana-specific-design.md)
> - **五篇分层设计细则（【1】→【5】组织关系）**：
>   - **【1】协议与消息体**：[openai-protocol-alignment-design.md](./openai-protocol-alignment-design.md)（`KSAN-953` / `KSAN-981` — 基础输入/输出模型、`top_k=1024` 约束、`RequestConverter` 与 400 校验契约）
>   - **【2】Parser 体系**：[parser-sglang-alignment-design.md](./parser-sglang-alignment-design.md)（`KSAN-954` / `KSAN-1014` — 依赖【1】，对齐 5 大模型族 `FunctionCallParser` / `ReasoningParser`、`parse_stream_segments` 与 `openaiapi._xgrammar`）
>   - **【3】Chat Encoding 与预处理**：[chat-encoding-preprocessing-alignment-design.md](./chat-encoding-preprocessing-alignment-design.md)（`KSAN-955` / `KSAN-1014` — 依赖【1】【2】，收敛 Jinja / `DeepSeekRecipe` / Kimi-K3 编码、模板缓存锁与多模态桥接）
>   - **【4】Serving 主链路**：[serving-chat-alignment-design.md](./serving-chat-alignment-design.md)（`KSAN-956` / `KSAN-1042` — 汇总【1】~【3】，落地 `serving_base` / `engine_output` / `sse_utils`、C++ Stop 下沉与 `serving_chat`）
>   - **【5】清理与收口**：[legacy-cleanup-cli-docs-design.md](./legacy-cleanup-cli-docs-design.md)（收口【1】~【4】，清理 V2 双轨与旧 CLI 参数；原 V2 草案见已归档的 [serving-chat-v2-design.md](./serving-chat-v2-design.md)）

---

## 1. 重构要解决的核心问题

在 `master`（重构前）阶段，`python/openaiapi/` 长期处于 V1 与 V2 并行、历史自研解析器与 SGLang 上游结构割裂的状态，存在四类突出问题：

1. **双轨架构与重复维护成本高**：同时存在 `serving_chat.py`（V1）与 `serving_chat_v2.py`、`chat_stream_processor.py`、`encodings/`、`output_parsers/`、`tool_parsers/`、`reasoning/` 等目录（总计 **65 个 `.py` 文件**），同一模型往往需要维护两套模板渲染与流式解析状态机。
2. **协议语义与流式解析稳定性缺陷**：
   - `openai_protocol.py` 早期基于 `TypedDict` 与 `getattr(...) or default` 映射，`ValidatorIterator` 消耗、`temperature=0.0`/`min_tokens=0` 零值被覆盖、旧版 `response_format.schema` 异常类型返回 500；
   - 自研 Tool/Reasoning 解析在 DSML 缺失 `</think>` 或截断时易将协议标签直接泄漏到正文，且 Tool Schema 嵌套 `$defs`、legacy `definitions` 与结构化约束映射与 SGLang 存在偏差；
   - 无法直接复用 SGLang 上游在 `function_call`、`parser` 与 `deepseek-recipe` 领域持续合入的修复。
3. **长上下文高并发下的主线程 CPU 与流式延迟瓶颈**：
   - 旧版流式链路按步执行全量 `O(N^2)` `tokenizer.decode(current_token_ids)` 与标准库 `json.dumps` 序列化，在 `55.8k` 长输入、`1.0 req/s` 压测下 Python 主线程（EventLoop）单核峰值打满 **`100.0%`**，阻塞并发 SSE 帧发射，将客户端 `Avg ITL` 拖高至引擎原生解码步长（`19.4 ms`）的 `2.4x`（`47.03 ms`）；
   - 输入侧对已编码 `prompt_ids` 同步执行全量 `tokenizer.decode`，给 `55.8k` 长请求带来超过 `150 ms` 的前端额外 TTFT 开销；
   - 跨请求重复渲染/判定 Jinja 模板、重复校验 Tool JSON Schema，且 EOS/Stop 裁剪纯依赖 Python 侧 `_TrailingEosFilter` 过滤。
4. **工程耦合问题**：`DsmlPromptTokenizer`、`DeepSeek V4.1` `auto + JSON` 联合文法、`request_converter` 与 `serving_chat` 之间硬编码了多处模型分支与已废弃桥接代码。

---

## 2. 主要功能升级与总体架构

本次重构将 `python/openaiapi/` 收敛为 **单一路径（59 个 `.py` 文件）**，以 SGLang 模块边界为主骨架组织，并保留和强化 KsanaLLM 引擎/业务侧关键能力。

```mermaid
flowchart TB
  HTTP["FastAPI 入口 (/v1/chat/completions, /v1/completions, /v1/embeddings, /models)"]
  BASE["serving_base.py (OpenAIServingBase) + openai_protocol.py (Pydantic BaseModel)"]
  PREP["openai_adapter.py + chat_encoding/ + parser/template_detection.py<br/>DeepSeekRecipe / Kimi-K3 / Hunyuan / HF Jinja (decode_prompt=False)"]
  CONST["request_converter.py + function_call/ + openaiapi._xgrammar<br/>hoist_json_schema_defs + DSV4.1 auto+JSON + KimiK3/XGrammar StructuralTag"]
  ENG["Ksana C++ Engine (PythonOutputObject)<br/>matched_stop & trim_matched_stop (csrc/utils/stop_checker.cpp)"]
  STREAM["engine_output.py<br/>EngineOutputStream (增量切片) + IncrementalDetokenizer (UTF-8 缓冲)"]
  OUT["serving_chat.py 三路由统一输出流水线<br/>Route 1: DeepSeekRecipeOutputParser (callable_names)<br/>Route 2: ReasoningParser + FunctionCallParser.parse_stream_segments<br/>Plain: 直通正文"]
  SSE["sse_utils.py (orjson) + split_content_and_tool_calls (双 chunk 发射)"]

  HTTP --> BASE --> PREP --> CONST --> ENG --> STREAM --> OUT --> SSE
```

### 2.1 五项核心升级

1. **目录与接口边界收敛**：
   - 将推理/模板检测收敛至 `python/openaiapi/parser/`，将 DeepSeek V3.2/V4/V4.1 与 Kimi-K3 对话编码收敛至 `python/openaiapi/chat_encoding/`，将工具解析统一至 `python/openaiapi/function_call/`；
   - 删除 V2 双轨与全部 `tool_parsers/`、`reasoning/`、`encodings/`、`output_parsers/`、`DsmlPromptTokenizer` 及 `_TrailingEosFilter`。
2. **解析精度与 SGLang 上游能力对齐**：
   - 支持 **DeepSeek、GLM、Kimi、Hunyuan、Qwen（含 Hermes）** 5 大模型族 `FunctionCallParser` / `ReasoningParser`，并持续同步 SGLang 最新修复：
     - `deepseek-recipe==0.2.0` 纯 Python 支持 `system`/`developer` message 级 `tools` 渲染（SGLang `#49514`）与未知工具调用过滤（`callable_names` + `KSANA_FORWARD_UNKNOWN_TOOLS`）；
     - `BaseFormatDetector.parse_streaming_segments()` / `FunctionCallParser.parse_stream_segments()` 单 chunk 多段有序解析（SGLang `#50615`）；
     - `hoist_json_schema_defs()` 提升嵌套 `$defs`、支持 legacy `definitions` 与布尔 schema（SGLang `#46810`）；
     - DeepSeek V3/V3.1 非贪婪 `partial_match`（`#43544`）、Qwen2.5 `finish()` 冲刷残留文本（`#41039`）、legacy `response_format.schema` 400 校验（`#53448`）。
3. **Engine-Frontend 协同 Stop 裁剪下沉**：
   - 将 `matched_stop` 与 `trim_matched_stop` 下沉至 C++ `csrc/utils/stop_checker.cpp` / `csrc/endpoints/streaming/streaming_iterator.cpp`，Python 侧通过 `engine_output.py` 的 `extract_matched_stop`、`trim_trailing_stop_token` 与 `no_stop_trim` 精确联动，消除末尾特殊 token 泄漏。
4. **流式与预处理热路径全面加速**：
   - 流式解码由 `O(N^2)` 全量 `decode` 升级为 `EngineOutputStream` 增量 token 切片 + `IncrementalDetokenizer` / `DeepSeekRecipe` Rust `StreamProcessor`；
   - SSE 与 JSON 热点全面切换 `orjson`（`sse_utils.py` 仅在非 JSON 原生类型存在时按需启用 `OPT_SERIALIZE_NUMPY`）；
   - `serving_chat.py::_process_messages` 使用 `decode_prompt=False` 跳过对已编码 `prompt_ids` 的整段反解码；配合 Jinja AST 缓存、Tool Schema `lru_cache(512)`、`model_dump(include=...)` 裁剪与流式 `created_time` 复用。
5. **Ksana 特有业务与工程保障完整保留**：
   - 保留 `DeepSeekV41Detector` `tool_choice="auto"` + `response_format` 联合文法；
   - 保留流式 `content` 与 `tool_calls` 分开两个 SSE chunk 发射（`split_content_and_tool_calls`），并与 SGLang `#50615` `parse_streaming_segments` 形成上下游互补；
   - 保留 `openaiapi._xgrammar` 纯 Python 隔离（规避与 `libtorch_serving.so` 静态符号冲突）及 Kunlun/CUDA 统一算子边界。

---

## 3. 重构前后对比

### 3.1 架构与模块对照

| 对比维度 | 重构前（`origin/master`） | 重构后（`feat/ksan-954-parsers-align`） |
| --- | --- | --- |
| 代码规模与目录 | V1/V2 双轨并行，**65 个 `.py` 文件**，含 `serving_chat_v2.py`、`encodings/`、`output_parsers/`、`tool_parsers/`、`reasoning/` | 单一主链路，**59 个 `.py` 文件**，模块化为 `parser/`、`chat_encoding/`、`function_call/`、`engine_output.py`、`sse_utils.py` |
| 协议与消息模型 | `TypedDict` 消息 + `ValidatorIterator` 补丁 + 零值被 `or` 覆盖 | SGLang Pydantic `BaseModel` + `resolve_param` 零值安全 + Tool Schema/命名/消息配对/`top_logprobs`/`max_tokens` 与 `serving_base` 统一 400 拦截 |
| Stop / EOS 裁剪 | Python 侧 `_TrailingEosFilter` 二次文本正则过滤 | C++ `stop_checker` 输出 `matched_stop` / `trim_matched_stop` + `no_stop_trim` 联动 |
| 流式解码与序列化 | V1 每步 `O(N^2)` 全量 `decode(current_token_ids)` + `json.dumps` | `EngineOutputStream` + `IncrementalDetokenizer` / `StreamProcessor` + `orjson` SSE |
| 首字 Token 输入处理 | 对已编码 `prompt_ids` 同步全量 `decode` 回字符串 | `_normalize_prompt_tokens_to_input(..., decode_prompt=False)` 零冗余反解码 |
| 单 chunk 多段流式解析 | 每次 `parse_stream_chunk` 仅推进 1 步，后续调用/交错正文易滞留或乱序 | `parse_stream_segments` 按生成顺序切分全部分段，再经 `split_content_and_tool_calls` 双 chunk 发射 |
| DSV4.1 协议与约束 | 硬编码分支、不支持 message 级 `tools`、无 `callable_names` 过滤 | `DeepSeekRecipe`（兼容 `0.2.0`）支持 `system.tools` 与 `callable_names`，OOP `get_auto_json_or_tool_structural_tag` |

### 3.2 端到端正确性与长上下文 Perf 对比

1. **BFCL-v3 全量评测（4,441 样本，同机 8×H20 TP8/EP8 `DeepSeek-V41Flash1017`）**：
   - `1120_ksan954` 经 12/02 rebase（含 H20 MoE 与 `temperature=0.0` 修复）后达到预期可用水平，协议编解码在相同基线下无退化并消除了非思考模式下 `</think>` 与 DSML 标签泄漏；
   - `serving_chat_v2` 彻底移除后，全量回归通过 `python/tests/entrypoints/openai` 与 `python/tests/function_call`（`1081 passed, 114 skipped`，另 `test_error_json_response.py` 因容器内 starlette/httpx 版本不匹配未纳入）。
2. **55.8k 长上下文流式压测（`ksana_marvis_avg57k_num500.csv`，500 条请求，`1.0 req/s`，同份 `build/run.yaml`）**：

| 指标 | 对照组 `master` (`1ebc51a9`) | 重构版 (`db800d2b`) | 对比结论 |
| --- | :---: | :---: | :--- |
| **P50 / Avg TTFT** | 260.17 / 407.16 ms | **150.14 / 292.61 ms** | **-42.3% / -28.1%**（前端 TTFT 开销 P50 `154.63 → 45.01 ms`, **-70.9%**） |
| **Avg / P95 / P99 ITL** | 47.03 / 68.06 / 276.65 ms | **20.44 / 29.77 / 159.65 ms** | **-56.5% / -56.3% / -42.3%**（消除 EventLoop 阻塞攒包，贴合引擎 19.2 ms） |
| **前端额外开销 `ov_ms`（Mean / P99 / Max）** | 32.32 / 128.56 / 180.93 ms | **11.54 / 19.09 / 22.20 ms** | **-64.3% / -85.2% / -87.7%** |
| **调度排队 `wait_ms`（Mean / P99）** | 24.45 / 920.57 ms | **12.65 / 171.17 ms** | **-48.3% / -81.4%** |
| **Python 主线程 CPU / 实时峰值** | 149.46 s / **100.0%** | **~63 s**（全期 72.51 s）/ **20%–27%** | **CPU 降幅 >55%**，解除 `1.0 req/s` 单核饱和死线 |
| **TPOT（GPU 步长，Avg）** | 19.42 ms | 19.17 ms | 持平（两端共用同一 C++ 引擎，前端增量均摊后 <0.03 ms/tok） |
