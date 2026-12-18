# Tool Parser 与 Reasoning Parser 对齐 SGLang 方案设计

> 版本：1.1｜更新日期：2026-12-03｜对应任务：KSAN-954（Stage 2）、KSAN-1041/1048、KSAN-1014（SGLang 上游同步）
> 本文档说明 `python/openaiapi/function_call/` 与 `python/openaiapi/parser/` 对齐最新 SGLang 上游的最终架构与关键修复。

## 1. 总体架构

Stage 2 已完全取代历史自研的 `tool_parsers/` 与 `reasoning/` 目录，收敛为单一 SGLang Parser 体系：

```mermaid
flowchart TB
  SRV["RequestConverter / KsanaOpenAIServingChat"] -->|"resolve_tool_call_parser_name"| FCP["FunctionCallParser<br/>parse_stream_segments / parse_non_stream"]
  SRV -->|"resolve_reasoning_parser_name"| RP["ReasoningParser<br/>(python/openaiapi/parser/)"]
  FCP --> DET["BaseFormatDetector 子类<br/>DeepSeekV3/V31/V32/V4/V41 | Glm4Moe / Glm47Moe<br/>KimiK2 / KimiK3 | Hunyuan | Qwen25 / Qwen3Coder / Hermes"]
  RP --> RDET["BaseReasoningFormatDetector 子类<br/>DeepSeekR1/V3/V4 | Kimi/K2/K3 | Glm45 | Hunyuan | Qwen3 | ArcHunyuanVideo"]
  DET -->|"get_auto_json_or_tool_structural_tag"| JOINT["DeepSeekV41Detector<br/>OrFormat / SequenceFormat / JSONSchemaFormat"]
  DET & JOINT --> XGR["openaiapi._xgrammar (纯 Python 结构化标签)"]
  RDET -->|"get_think_end_token_ids(tokenizer)"| ENGINE["Ksana 引擎 Reasoning Stop Token ID"]
```

## 2. `FunctionCallParser` 与 5 大模型族（`python/openaiapi/function_call/`）

- **权威注册与别名兼容**（`parser_names.py` / `function_call_parser.py`）：
  - `ToolCallParserEnum` 覆盖 DeepSeek、GLM、Kimi、Hunyuan、Qwen 及 Hermes 5 大模型族规范名；`resolve_tool_call_parser_name` 平滑兼容历史下划线别名（`deepseek_v3*`、`deepseek_v4*`、`qwen35`）并输出 `DeprecationWarning`。
- **最新关键流式与正则机制（含 SGLang `#50615` / `#43544` / `#41039` / `#46810`）**：
  - **单 chunk 多段有序解析（`#50615`）**：`BaseFormatDetector.parse_streaming_segments()` 在单次 streamed chunk 内循环推进 `parse_streaming_increment()`（上限 `_MAX_STEPS_PER_CHUNK = 1024`），在保持“先文后调用”生成顺序的前提下产出多段 `StreamingParseResult`；`FunctionCallParser.parse_stream_segments()` 对外暴露 `(normal_text, calls)` 段列表，同时移除冗余的 `JsonArrayParser.finish()`。
  - **DeepSeek（`v3` / `v31` / `v32` / `v4` / `v41`）**：
    - `DeepSeekV3Detector` / `DeepSeekV31Detector` 的 `partial_match` 使用非贪婪 `(.*?)`（`#43544`），避免同一缓冲区存在多条 `<｜tool▁call▁begin｜>` 时跨调用错配；
    - `DeepSeekV32Detector` / `V4` / `V41` 采用 fail-closed DSML 流式解析，未闭合标签不输出半截 JSON，异常时清理缓冲区仅保留前置正文。
  - **Qwen（`qwen25` / `qwen3_coder` / `hermes`）**：`Qwen25Detector.finish()` 在流结束时释放 `_normal_text_buffer` 中暂留的未闭合结束标签前缀（`#41039`）。
  - **GLM / Kimi / Hunyuan**：支持 `Glm47MoeDetector` 全量助手 EBNF、Kimi-K3 逐参数增量流式与 `kimik3_structural_tag.py`、Hunyuan Hy4 无 `<tool_sep>` 格式及列表型 `raw_type` 兼容。
- **Tool Schema 校验与约束增强（`utils.py`，含 `KSAN-1041` / `#46810`）**：
  - `validate_tool_parameters_schema` 结合 `@lru_cache(maxsize=512)` 缓存校验结果并在命中缓存时保持原地规范化与提升；
  - 新增 `hoist_json_schema_defs()` 将子 schema 中可达的嵌套 `$defs`/`definitions` 提升至根层，防止同请求不同工具间的不可达同名定义互相冲突或出现悬空 `$ref`；
  - `_get_tool_schema_defs()`、`get_json_schema_constraint()` 与 `_get_tool_schema()` 同时保留 `$defs` 与 legacy `definitions` 并兼容布尔 schema。

## 3. `ReasoningParser` 与引擎接口（`python/openaiapi/parser/`）

- 模块收口至 `python/openaiapi/parser/reasoning_parser.py`（目录重组自原顶层分散文件）与 `parser/reasoning_parser_names.py`；
- `DeepSeekV4Detector` 同时承接 `deepseek-v4` 与 `deepseek-v41`；`KimiK3Detector` 兼容 skipped-think 与通道头归一化；保留 `ArcHunyuanVideoV11Detector` / `ArcHunyuanVideoV2Detector`；
- `get_think_end_token_ids(tokenizer)` 直接对接 `python/ksana_llm/ksana_service.py` 引擎配置。

## 4. Ksana 专有约束与隔离边界

- `DeepSeekV41Detector.get_auto_json_or_tool_structural_tag()` 支持 `tool_choice="auto"` + JSON `response_format` 联合文法；
- 全部 Structural Tag builder 均从纯 Python `openaiapi._xgrammar` 导入，详见 [ksana-specific-design.md](./ksana-specific-design.md)。
