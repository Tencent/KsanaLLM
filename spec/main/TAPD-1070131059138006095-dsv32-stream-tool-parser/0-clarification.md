---
spec_version: "1"
spec_type: change
id: "1070131059138006095"
status: reviewing
subdomain: main
cross_subdomains: []
complexity: S
work_type: bugfix
---

# DeepSeek V3.2 流式 tool parser 内容丢失修复

### A. 工作类型（work_type）【必填，先于目标】

`bugfix` — bug 修复（纠正 DeepSeek V3.2 流式 tool parser 扣留缓冲内容丢失，使客户端收到的 content 完整）。

### B. 目标（goal）

> [BLOCK] 本需求为已完成修复的追溯补记：TAPD 单在修复完成后补建，澄清基于会话原始日志与修复过程回溯。

DeepSeek V3.2 模型流式输出普通文本（非工具调用）时，serving_chat.py 与 deepseekv32_tool_parser.py 的 DEBUG 日志可见 `delta_text: 渐变配色。\n\n```<` 与 `delta_text: 光之海.png](<` 两个增量，但最终客户端收到的 content 中这两个片段缺失，输出变成 `...深蓝到青白的yyb-product>`、`[极C:\Users\...\极光之海.png>`，Markdown 代码块与图片链接格式不完整。

期望：流式非工具调用的全部 delta 文本完整透传到客户端 content，不因缓冲扣留机制丢失；同时不破坏 DeepSeek V3.2 DSML 工具调用（`<｜DSML｜function_calls>`）的流式解析，包括前置文本、参数流式与工具调用后的尾部文本。

根因已确认：`extract_tool_calls_streaming` 的 `ends_with_prefix` 检测到文本以 `<` 结尾时扣留整个 delta；下一个 delta 证明非 DSML 标签时，清空 `self._buffer` 但只返回当前 `delta_text`，扣留内容被静默丢弃。

验收：以现场日志的真实 delta 序列回放，content 必须完整包含 ```` ```<yyb-product> ````、`](<` 等片段；「前置文本+工具调用」「工具调用+尾部文本」「XML 参数格式工具调用」三场景回归通过。

**结论：非 DSML 分支 flush 整个 buffer 而非仅当前 delta，并补齐前置文本与 eot 残留两个同源丢失点，保持 DSML 工具调用解析行为不变。**
