## 0. Summary Card【必读】

- 检索是否命中：是；命中文档数：3
- 关键结论数：4；待确认缺口数：2
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】

- `ai_docs/code_wiki/2.3. 函数调用与结构化输出.md` — 相关原因：函数调用能力的对外契约与三段能力（Function Calling /
  Reasoning / Structured Output）的边界 — 结论摘要：Python 层负责对外封装与入参解析，运行时只生成约束，两者由请求转换衔接。
- `ai_docs/code_wiki/5.3. 结构化输出与语法约束.md` — 相关原因：约束从「用户传 schema」到「bitmask 施加」的四层链路 —
  结论摘要：约束类型注册 → 后端编译 → bitmask 生成 → 采样 masked，新增模型只需接入既有注册通道。
- `ai_docs/code_wiki/2.2. OpenAI兼容API.md` — 相关原因：`OpenAIAdapter` 与 serving 分工、错误报文统一出口 —
  结论摘要：路由注册时挂接异常处理，新建能力不需要新增 HTTP 入口。
- [design 补充] `csrc/runtime/structured_generation/README.md` §4 — 相关原因：parser 名 ↔ XGrammar 模型键的映射真源 —
  结论摘要：只有当 parser 输出语法与 XGrammar 模板完全一致时才可设置 `structural_tag_model`；表格需同步补行。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】

- 新增 parser 一律走 `@ToolParserManager.register_module("<注册名>")` + 类属性 `structural_tag_model`，
  不要改 `serving_chat.py` 或 C++ 约束通道，参见 `ai_docs/code_wiki/5.3` 的四层结构。
- parser 的对外契约是**注册名**（`--tool-call-parser` 取值），类名不参与路由。
- 上游工具解析状态机保持逐字节一致（例外：3 处宽捕获收窄为具体异常类型，与仓库其余 parser 写法对齐），便于后续对上游 diff 拉修复；本仓库只改外层适配。
- 参数类型还原依赖 tool schema，测试须断言 `arguments` 的具体类型（数字 vs 字符串），不能只看有无 tool_calls。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】

- ai_docs 未说明「冷进程首个挂 structural tag 的请求会漏 trigger 前缀」这一现象 — 假设：与 xgrammar 首次编译路径相关、
  与 ToolParser 无关 — 影响：若假设错，说明 parser 的输入边界还有未覆盖情形，需要重新排查 `content` 残留。
- ai_docs 未记录 Qwen 系 XML 模板与 XGrammar `qwen_3_5` / `qwen_3_coder` 的对应关系 — 假设：两者由同一构建函数生成，
  因此约束与解析同构 — 影响：若假设错，auto tool choice 下会产出「约束允许但解析不了」的输出。

## D. 供 review 核对的约束清单【必填，可为空】

- `qwen35_tool_parser.py` 上游段原则上逐字节不动；已批准的偏离只有 3 处宽捕获收窄（标注于 `0-clarification.md §J R5`），后续同步上游时需一并核对这 3 行。
- 不得在 `serving_chat.py` 增加针对 `qwen35` 的特判分支。
- `prev_tool_call_arr` 只允许被按长度/真值读取，若新增按字段读取的调用方必须同步改本 parser 的写入逻辑。
- README §4 映射表与 `structural_tag_model` 取值必须一致。
