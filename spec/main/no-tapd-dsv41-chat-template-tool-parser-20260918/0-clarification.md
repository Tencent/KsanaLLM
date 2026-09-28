---
spec_version: "1"
spec_type: change
id: "no-tapd-dsv41-chat-template-tool-parser-20260918"
status: draft
subdomain: main
cross_subdomains: []
complexity: XL
work_type: feature
---

# DeepSeek-V4.1 OpenAI-API：chat_template 与 tool parser 支持

> 需求来源：会话口述（本会话未提供 TAPD 单；若有单据需补 `meta.yaml.source` 并重命名目录）。以分支 `support_dsv41_openai-api` 的 commit `e281482b` **add openai-api** 与 `126f6a0a` **rm struct tag** 的实现为素材回溯澄清，基线为 `648c64f2`（dsv41_flash 配置解析/权重加载 MR 合入点）。MR 待建。
>
> 主子域 `main`：改动集中在 `python/openaiapi/`（chat template 编码器 + tool parser）与少量入口/构建配套，不属 `models`（模型结构/权重）、`scheduler`、`cache_manager`、`distributed` 四类，按 `ai_docs/modules.md` 兜底走 `main`；先例 `spec/main/TAPD-1070131059137448861-dsv4-nonstream-reasoning-parser` 同为 openaiapi 解析器工作。
>
> 复杂度说明：影响面覆盖新编码器（1152 行）、tool parser 家族（新增 V4.1 解析器 + v3.2 基类表驱动重构 + V4 适配）、模型类型分发（serving_chat / openai_adapter / utils / reasoning parser 注册）、模型配置兜底（arg_utils）、依赖构建注释（xgrammar）与 4 个测试文件，≥6 个模块 / 15 个文件，按影响面维度就高定为 `XL`；单仓、单子域、无数据迁移。

### A. 工作类型（work_type）【必填，先于目标】

`feature` — 功能实现（为 DeepSeek-V4.1 补齐 OpenAI-API 侧的 chat_template 编码与 tool-call 解析能力）。次要动机：把 v3.2 解析器的 token/regex 抽成表驱动基类，属手段而非主线。

### B. 目标（goal）

一念（KsanaLLM）在 `python/openaiapi/` 侧已支持 DeepSeek-V3.2 / V4 的 DSML 协议（编码 + 解析 + structural tag）。DeepSeek-V4.1 不能复用 V4 的实现，因为提示格式有三处不兼容：**DSML 标签名多一个空格**（`<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>`，V4 无空格）、**reasoning effort 变成 `[1,100]` 的数值预算**（`low/high/max = 50/75/100`，默认 `high`），以及**支持会话中段的 system 消息**（`<｜System｜>`，且渲染 assistant 生成头时视同 user）。同时 V4.1 的图片内容块需要在提示里以占位符呈现、task 快捷指令需要追加到末条 user 消息。

**在不动 V3.2 / V4 既有行为的前提下，让 `tool_call_parser=deepseek_v41` 的服务能按 V4.1 释放格式编码请求（含 tools / thinking / 数值 reasoning effort / task / 图片占位符）并解析模型输出的 tool calls，且编码结果与官方 release 参考的 golden fixture 逐字节一致。**

### C. 非目标（non_goals）

- **不做 structural tag（约束式工具调用）**：仓库 pin 的 XGrammar v0.2.5 没有 V4.1 空格标签的内置模板，因此 V4.1 走「无 native tag + 事后解析」，`strict` / named `tool_choice` 不受 schema 约束；升级路径已在 `cmake/external/xgrammar.cmake` 与 `deepseekv41_tool_parser.py` 的 TODO 里写明（bump pin → 设 `structural_tag_model = "deepseek_v4_1"`），属后续独立需求。
- **不支持 tool namespace**：与 sglang 的编码器一致，工具上的 `namespace` 字段被丢弃，模型输出的 `search::lookup` 原样透传不拆分（模块 docstring 与 parser docstring 均标注为有意偏离）。
- **不改 V4.1 的引擎侧模型适配**：配置解析 / 权重加载 / forward 属 `support_dsv41_flash` 分支（MR !2058）与后续 module 需求，本需求只做 OpenAI-API 层。
- 不改 V3.2 / V4 的提示格式与解析语义（基类重构必须是行为等价的，由既有测试兜底）。
- 不引入新的依赖版本（xgrammar 只是加注释，不加新 pin）。

### D. 影响面（impact_surface）

- 新编码器（新增）：`python/openaiapi/encoding_dsv41.py`
- tool parser 家族：`python/openaiapi/tool_parsers/deepseekv41_tool_parser.py`（新增）、`python/openaiapi/tool_parsers/deepseekv32_tool_parser.py`（表驱动重构）、`python/openaiapi/tool_parsers/deepseekv4_tool_parser.py`（改为只声明块名）、`python/openaiapi/tool_parsers/__init__.py`（导出注册）
- 模型类型分发：`python/openaiapi/serving_chat.py`（`tool_call_parser == 'deepseek_v41'` → `use_deepseek_v41_encoding`）、`python/openaiapi/openai_adapter.py`（开关初始化 + V4.1 提示构建分支）、`python/openaiapi/reasoning/qwen3_reasoning_parser.py`（注册 `deepseek_v41` 复用 `<think>`）、`python/openaiapi/utils.py`（`get_enable_thinking_from_request` 纳入 `deepseek_v41`）
- 模型配置兜底：`python/ksana_llm/arg_utils.py`（AutoConfig 失败时把 `deepseek_v41` 归入 `DeepseekV3Config + trust_remote_code` 分支）
- 依赖构建注释：`cmake/external/xgrammar.cmake`（记录 pin 未提供 V4.1 模板及升级路径）
- 测试：`python/tests/test_deepseekv41_encoding.py`（新增）、`python/tests/test_deepseekv41_tool_parser.py`（新增）、`python/tests/test_deepseekv32_tool_parser.py`、`python/tests/test_xgrammar_request_converter.py`

### E. 行为不变量（invariants）

- V3.2 / V4 解析行为不变：`deepseekv32_tool_parser.py` 的 token / regex / streaming 逻辑改为由 `dsml_token` + `tool_calls_block_name` + `invoke_tag_name` + `parameter_tag_name` 派生后，对 v3.2（`function_calls`/`invoke`/`parameter`）与 V4（`tool_calls`）产生的 `bot_token` / `eot_token` / 各 regex 与重构前逐字符相同。
- DSML 标签名严格匹配空格：V4.1 解析器只认 `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>`；V4 的无空格形式在 V4.1 下不得被解析出 tool call，反之 V3.2 / V4 解析器不得吃掉 V4.1 的空格形式。
- 编码结果与官方参考一致：`encode_messages` 对 V4.1 release 的 5 个 golden fixture 逐字节一致（含 BOS、`<｜System｜>` 中段系统消息、thinking 前缀、tools 渲染、tool 结果合并）。
- reasoning effort 取值域封闭：只接受 `low` / `high` / `max` 或 `[1,100]` 的整数；其余值（含 `bool`）一律回落默认 `high` 并打 warning，不得抛错也不得静默改写为别的档位；effort 前缀只在 `thinking_mode == "thinking"` 且消息序号为 0 时渲染。
- system 消息插入策略：V4.1 只在**确有 tools**时才补一条空 system 消息（因为 V4.1 编码器对空内容也会渲染 `<｜System｜>`），无 tools 的裸对话不得因此多出 system token。
- 内容块处理分叉：V4.1 分支保留 OpenAI parts-list 结构给编码器（图片块 → 占位符），V3.2 / V4 分支继续把 parts-list 拍平成纯字符串；图片占位符不得由客户端手工写入文本（`_validate_no_image_sp_tokens` 拒绝）。
- tool 载荷字段顺序稳定：`tool_payload_for_encoding` 按 OpenAI 字段顺序（`name`/`description`/`parameters`，显式 `strict` 置后）输出并丢弃默认值，编码器将其原样拷进系统提示。
- 无 native structural tag 时不得声称已约束：`DeepSeekV41ToolParser.structural_tag_model` 必须为 `None`，与「XGrammar pin 未升级」这一事实保持一致。
- 模型类型分发只按解析器名触发：只有 `tool_call_parser == 'deepseek_v41'` 时才走 V4.1 编码路径，其它解析器配置下的行为不变。

### F. 功能分支（functional_branches）

- thinking 分支：`chat_template_kwargs.thinking is True` → `thinking_mode="thinking"`（渲染 effort 前缀）；否则 `"chat"`。
- reasoning_effort 分支：合法 `low/high/max` → 映射 `50/75/100`；合法整数 → 直接用；非法值/`bool` → warning + 默认 `high`。
- tools 分支：请求带 tools → 需要时才补空 system 占位并写 `conversation[0]["tools"]`（规范化字段顺序）；无 tools → 不插入任何 system 消息。
- system 消息分支：首条已是 system → 不重复插入；中段 system → 编码器按 `<｜System｜>` 渲染，且追加 assistant 生成头时视同 user。
- task 分支：`request.task` 非空 → 追加 task 特殊 token 到末条 user 消息；为空 → 不动。
- 内容块分支：parts-list 含图片类型（`image` / `image_url`）→ 编码器转占位符 + 记录图片记录；文本中已含 `<｜deepseek_image｜>` → `ValueError`；纯文本 → 原样。
- tool 解析分支：一次性解析（`invoke_regex`）vs 流式解析（`invoke_streaming_regex`，允许 `</invoke>` 尚未到达）；invoke 体是参数标签形式 vs 直接 JSON 对象（v3.2 家族既支持）；`search::lookup` 形式的名字整串透传不拆 namespace。
- 失败分支：其它解析器遇到 V4.1 空格标签必须解析不出 tool call；V4.1 解析器遇到 V4 无空格标签同理。
- 降级分支：`structural_tag_model = None` → `uses_model_tool_structural_tag` 为 false → 不附 native structural tag（见 §J-1 的实际后果）。

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: `python/tests/test_deepseekv41_encoding.py` 全量 21 例：5 个 release golden fixture 逐字节对比、无空格 V4 DSML 被拒、tool 载荷字段顺序与默认值丢弃、namespace 丢弃、`search::lookup` 不拆分、显式 `strict` 置后、drop-thinking 规则、tools 存在时关闭 drop-thinking、tool 结果合并进 user 内容块、task token 追加位置、图片块转占位符且顺序不变、文本内手写占位符被拒。
  expect: 全部通过；golden fixture 逐字节一致。
  covers: 编码一致性不变量、tool 载荷顺序不变量、内容块分叉不变量、thinking/effort/task 分支。
  check_type: unit
- id: T02
  scenario: `python/tests/test_deepseekv41_tool_parser.py` 全量 8 例：注册名与空格标签派生、内层标签同样带空格、一次性解析空格 DSML、忽略无空格 V4 DSML、V3.2/V4 解析器拒绝空格形式、`search::lookup` 整串返回、invoke 体为直接 JSON 时可解析、`structural_tag_model is None`。
  expect: 全部通过；两个方向的错配都解析不出 tool call。
  covers: 标签空格严格匹配不变量、无 native tag 不变量（前半）。
  check_type: unit
- id: T03
  scenario: `python/tests/test_deepseekv32_tool_parser.py` 与 `python/tests/test_xgrammar_request_converter.py`（24 例）回归：v3.2 表驱动重构后的解析与 structural tag 组装。
  expect: 全部通过；v3.2 / v4 的 token 与 regex 与重构前等价。
  covers: V3.2/V4 行为不变不变量。
  check_type: unit
- id: T04
  scenario: 真机起服务，`tool_call_parser=deepseek_v41` 下发一次带 tools 的对话（`tool_choice=auto`）与一次裸对话，比对提示与返回。
  expect: 带 tools 时系统提示含规范化的 tools 与 `<｜System｜>`、返回能解析出 tool_calls；裸对话不出现多余 system token；`thinking=True` 时前缀含 `Reasoning Effort: <budget>`。
  covers: system 消息插入策略不变量、分发只按解析器名触发不变量。
  check_type: sandbox
- id: T05
  scenario: 失败/降级路径：`reasoning_effort` 传 `0` / `101` / `True` / 未知字符串；`tool_choice="required"` 与 named tool 各一次。
  expect: 前四种打 warning 并回落默认 `high`，不报错；`required` / named 的实际约束行为需与 §J-1 的结论一致（见待修复清单 FIX-1）。
  covers: effort 取值域不变量、降级分支。
  check_type: sandbox
  check_id: T05-PARTIAL（effort 分支可单测；structural tag 降级路径需真机确认，见 §J-1）

### H. 资源/硬件约束（resource_constraints）

- 纯 Python 侧改动，无新增显存 / 通信开销；不引入新依赖版本（xgrammar pin 保持 v0.2.5 不变）。
- 目标运行环境：`python/openaiapi/` 服务进程 + 远端引擎（V4.1 权重加载能力依赖 `support_dsv41_flash` 分支已合入）。

### I. 回退方案（rollback）

- 单 commit 整体回退（`git revert e281482b 126f6a0a` 或按分支整体回退）即可移除 V4.1 编码器 / 解析器与全部分发分支；`encoding_dsv41.py`、`deepseekv41_tool_parser.py`、两个新测试文件为纯新增，回退后无残留引用。
- V4.1 能力无运行时开关，由 `tool_call_parser=deepseek_v41` 触发；未配置该解析器的服务完全不受影响（v3.2 基类重构由既有测试兜底）。
- 若只想临时关闭 V4.1 路径：把服务配置的 `tool_call_parser` 改回 `deepseek_v4`（会退回 V4 提示格式，仅作临时规避，不建议长期）。

### J. 风险备注（risk_notes）

1. **`tool_choice="required"` / named tool 在 V4.1 上会落到 legacy generic-JSON 约束，而注释把它描述为 "unconstrained"**：`structural_tag_model = None` 使 `uses_model_tool_structural_tag` 返回 false，随后 `request_converter` 会改用 `_get_guided_json_from_tool`（`required` → `{name, parameters}` 包装、named → 裸参数 schema）并设置 `json_schema`。JSON 硬约束会阻止模型输出 `<｜DSML｜` 起始的 DSML 块，因此期望「按指定工具调用」的请求很可能拿到既不是 DSML、也不被解析器认作 tool call 的输出。**已记为 P1（见 go_only 报告 C-1），需真机确认后修**。
2. **XGrammar 升级是三处联动**：bump `cmake/external/xgrammar.cmake` 的 `GIT_TAG`、确认 `python/openaiapi/_xgrammar` 仍能按路径找到上游三个模块、再把 `DeepSeekV41ToolParser.structural_tag_model` 设为 `deepseek_v4_1` 并同步改测试里的 `is None` 断言。目前只有 cmake 里一段注释承载该计划，无跟踪项，容易漏。
3. **tool namespace 静默丢弃**：客户端在 tool 上给 `namespace` 时请求不会报错，但模型只看到裸函数名、返回里也没有 `namespace` 字段；若将来要补，是「解析侧拆分 + 编码侧限定」的两侧改动（docstring 已写明位置）。
4. **reasoning_effort 与 thinking 的组合**：effort 前缀只在 thinking 模式渲染，客户端传 `reasoning_effort="high"` 但未开 `chat_template_kwargs.thinking=true` 时**无任何提示地失效**（与 V4 既有语义一致，非本改动引入）。
5. **`arg_utils.py` 的新增条件是冗余的**：`"deepseek_v4"` 已是 `"deepseek_v41"` 的子串，前置条件为假时 `or "deepseek_v41" in str(e)` 不可能单独为真（MR !2058 评审也提过同一处）。
6. **未跑真机端到端**：本会话只能读代码与既有单测（4 个测试文件已存在且是「新增/修改」的一部分），没有实际起服务验证 V4.1 的提示拼接与服务行为。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [ ] [BLOCK] 需求来源：本会话未提供 TAPD 单，目录按 `no-tapd-...` 命名且 `meta.yaml.source.type=conversation` — 若实际有单据，请给单号，我会改 `source` 并重命名目录后同步。
- [ ] [BLOCK] §J-1（`tool_choice=required`/named 落 legacy JSON 约束）是否需要在本需求内修掉，还是先记 follow-up 合入 —— 这决定本需求是「可用但不约束」还是「required 不可用」。
- [ ] [?] 图片内容块：编码器会渲染占位符，但 V4.1 引擎侧是文本适配（视觉塔权重已被过滤），线上遇到图片请求的期望行为需确认（当前 `openai_adapter` 对 `image_url`/`video_url`/`audio_url` 的多模态请求在无插件时会直接报错，与编码器内部的 image 块路径不完全重合）。
- [ ] [AUTO?] `cross_subdomains` 为空、单子域 `main` — AI 默认按单子域处理。
- [ ] [AUTO?] complexity=XL（按影响面 ≥6 模块就高定档；单仓单子域）— AI 默认 XL，需人扫一眼。
