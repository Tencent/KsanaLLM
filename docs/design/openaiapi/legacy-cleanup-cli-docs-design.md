# 旧版 OpenAI 实现清理、CLI 与文档同步方案

> 版本：1.1｜更新日期：2026-12-03｜对应任务：KSAN-957（Stage 5）、KSAN-1048、KSAN-1014
> 本文档汇总历史模块清理、CLI 参数收口及文档/测试体系的最终状态。

## 1. 清理与目录重整完成情况

Stage 5（`KSAN-957`）及后续重构（`KSAN-1048`）已彻底完成 V1/V2 收口，将 `python/openaiapi/` 从原有的 **65 个 `.py` 文件收敛为 59 个 `.py` 文件**：

| 已移除模块 / 符号 | 原职责 | 现行替代归宿 |
| --- | --- | --- |
| `serving_chat_v2.py`、`chat_stream_processor.py` | V2 双轨 Serving 与流式状态机 | `serving_chat.py` + `engine_output.py` |
| `encodings/`、`output_parsers/` | V2 编码与分段解析包装 | `chat_encoding/` + `parser/` + `function_call/` |
| `tool_parsers/`（20 文件）、`reasoning/` | 历史自研 Tool / Reasoning 解析器 | `function_call/` + `parser/reasoning_parser.py` |
| `DsmlPromptTokenizer`、`kimi_k3_{format,structural_tag}.py` | 顶层 DSML/K3 独立分词与格式文件 | `chat_encoding/` + `function_call/kimik3_*.py` |
| `_legacy_custom_*`、`format_chat_completion_response` | 过渡测试桥与废弃响应转换接口 | `KsanaOpenAIServingChat` 统一路径 |
| `_TrailingEosFilter` | Python 侧尾部文本级 EOS 过滤 | C++ 引擎 `matched_stop` + `engine_output.py` |

（注：历史遗留设计文档 `docs/design/openaiapi/serving-chat-v2-design.md` 仅作为重构前 V2 档案参考，当前架构以 `openaiapi-architecture-design.md` 与 `ksana-specific-design.md` 为准。）

## 2. CLI 与环境配置收口

- `python/ksana_llm/arg_utils.py` & `python/ksana_llm/ksana_service.py`：移除 `--chat-encoding`、`--openai-impl` 及 `KSANA_ENABLE_OPENAI_V2` 分支；`--tool-call-parser` / `--reasoning-parser` CLI `help` 与 SGLang 权威名称表同步，保留 `parser_names.py` / `reasoning_parser_names.py` 兼容下划线历史别名。
- `python/openaiapi/environ.py`：全量切换为 `KSANA_*` 前缀环境变量，清除残留 `SGLANG_*` 环境变量依赖。

## 3. 测试与文档状态

- 测试目录收敛：删除 `python/tests/openaiapi_v2/` 及已下线 parser 测试，由 `python/tests/entrypoints/openai/` 与 `python/tests/function_call/` 承接端到端及单测守卫（含 `test_stage5_cleanup.py`、`test_cpu_hotpath_optimizations.py`、`test_stop_trim_passthrough.py`、`test_auto_json_or_tool.py`、`test_sglang_sync_fixes.py`）。
- 文档同步完成：已更新 `python/openaiapi/readme_cn.md`、5 份阶段方案设计文档，并新增 [openaiapi-architecture-design.md](./openaiapi-architecture-design.md) 与 [ksana-specific-design.md](./ksana-specific-design.md)。
