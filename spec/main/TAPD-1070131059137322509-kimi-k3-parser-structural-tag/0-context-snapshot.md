## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：2
- 关键结论数：10；待确认缺口数：0
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/2.3. 函数调用与结构化输出.md` - 相关原因：覆盖 OpenAI Function Calling、Reasoning Parser 和流式/非流式 Serving - 结论摘要：模型 Parser 通过统一 manager 注册，Serving 负责拆分 reasoning/content/tool_calls，Python 请求转换连接 C++ 生成约束
- `ai_docs/code_wiki/5.3. 结构化输出与语法约束.md` - 相关原因：覆盖 Structured Generator、XGrammar 和 token bitmask - 结论摘要：结构化约束经统一 factory/compiler/matcher 链路执行，并受后端能力与 matcher 生命周期约束
- `[design 补充] python/openaiapi/encoding_kimi_k3.py`、`openai_adapter.py`、Kimi-K3 Reasoning/Tool Parser 与 `serving_chat.py` - 源码结论：chat template 直接返回 token IDs；Parser 经 manager 注册并由 full/stream Serving 组合，部署入口依赖显式 Parser 参数
- `[design 补充] python/openaiapi/kimi_k3_structural_tag.py`、`tool_parsers/structural_tag.py`、`request_converter.py` - 源码结论：Kimi-K3 使用本地 XTML builder；`auto` 只在 strict tool 存在时启用，`required/named` 始终启用，per-tool strict 只约束对应 arguments Schema
- `[design 补充] csrc/utils/request.cpp`、`runtime/structured_generation/`、`utils/nvidia/grammar_backend_nvidia.cpp` 与 transport 文件 - 源码结论：Structural Tag 经互斥校验、pybind/IPC/PD v2 透传、`CompileStructuralTag()` 和 generator/matcher 生命周期执行，且不叠加 legacy reasoning wrapper
- `[design 补充] Git commits 05b8f8eb..7b9d7abe` - 历史结论：direct-token 规避 special-token 二次编码；早期 Kimi-K3 自动 Parser 配置已被移除，当前契约是显式 CLI 配置
- `[design 补充] graphify probe` - 图谱结论：仓库无既有 `graphify-out/graph.json` 且缺少 `.graphifyignore` scope 真源；未改图谱策略，本轮以当前源码反搜与 Git 历史为证据

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- 新模型 Tool/Reasoning Parser 应通过既有 manager 和 Serving 编排接入，流式与非流式路径都必须覆盖
- Python 层负责解释 OpenAI 请求并生成约束载荷，C++ Structured Generation 只消费统一 constraint config 并约束采样
- 流式 Parser 必须缓冲可能构成协议标记的尾部前缀，只发送已经可以确定语义的增量
- XGrammar matcher 的 accept、bitmask、rollback、reset 和 completed 状态属于同一生命周期，验证不能只停在 tag JSON 构建
- 新约束接入需同时验证硬件/构建开关和既有 Parser、Reasoning、其他 Structured Output 路径的兼容性
- `[design 补充]` 当前核心实现作为正确行为基线，`ai-go` 以补齐验收测试为主；只有新测试证明偏离确认契约时才做最小生产代码修正
- `[design 补充]` Kimi-K3 必须显式配置 `--tool-call-parser kimi_k3 --reasoning-parser kimi_k3 --enable-auto-tool-choice`，不得按模型类型自动启用
- `[design 补充]` 约束矩阵固定为：none 禁用；auto/省略仅 strict tool 存在时启用；required/named 始终启用原生 Structural Tag
- `[design 补充]` per-tool strict、response-format strict 和 XGrammar compiler strict_mode 彼此独立，不能跨层混用
- `[design 补充]` 当前缺口仅为纯文本 encoding/history 直接测试和 Kimi-K3 专属 full/stream Serving 组合测试；多模态、真实模型 E2E 与性能测试不补

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- 无待确认缺口。clarify 阶段标出的 Kimi-K3 专属契约已由当前源码、现有测试与 Git 历史交叉确认；真实模型 E2E、非 NVIDIA 后端和性能结论属于已确认的非目标，不记为待确认项。

## D. 供 review 核对的约束清单【必填，可为空】
- 核对 `none/auto/required/named` 的约束启用矩阵，特别是 required/named 非 strict 仍走原生 Structural Tag
- 核对 mixed-strict 只对 strict tool 的 arguments 施加 Schema，且 `parallel_tool_calls=false` 最多一次调用
- 核对 XTML 标记不进入 OpenAI `reasoning_content`、`content` 或 arguments，流式/非流式结果语义一致
- 核对 Structural Tag 与 JSON Schema/Regex/Grammar 互斥，并绕过 legacy reasoning wrapper
- 核对验收范围排除多模态、真实模型 E2E、非 NVIDIA 后端和性能压测
- `[design 补充]` 核对 Kimi-K3 Parser 仅由显式 CLI 参数启用，没有重新引入 model type/architecture 自动检测
- `[design 补充]` 核对新增 encoding 测试直接断言 token IDs 和历史 tool result 顺序，且不机械恢复历史多模态 cases
- `[design 补充]` 核对新增 Serving fixture 同时配置 Kimi-K3 Reasoning/Tool Parser，覆盖每个 choice 独立状态和 full/stream 最终语义
- `[design 补充]` 核对 `tools[].function.strict`、`response_format.json_schema.strict`、XGrammar `strict_mode` 没有被合并为同一个开关
