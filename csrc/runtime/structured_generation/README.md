# KsanaLLM XGrammar 结构化生成维护说明

本文面向维护 KsanaLLM 结构化生成、OpenAI Function Calling 和 XGrammar
后端的开发者。当前代码固定使用 XGrammar v0.2.8，版本入口位于
`cmake/external/xgrammar.cmake`。

## 1. 支持范围

KsanaLLM 当前通过同一个 XGrammar 后端支持四类约束：

| 类型 | 请求字段 | XGrammar 编译入口 |
| --- | --- | --- |
| JSON Schema | `sampling_config.json_schema` | `CompileJSONSchema` |
| Regex | `sampling_config.regex` | `CompileRegex` |
| EBNF Grammar | `sampling_config.grammar` | `CompileGrammar` |
| Structural Tag | `sampling_config.structural_tag` | `CompileStructuralTag` |

一个请求最多只能设置一种约束。`SamplingConfig::VerifyArgs()` 会拒绝同时设置
多种约束；`ApplyStructuredGeneratorConfig()` 将实际字段转换为统一的
`StructuredGeneratorConfig`。

Structural Tag 与前三类约束有一个重要区别：它描述的是完整输出状态机，可以同时
包含 reasoning、普通文本和 tool call 的协议边界。因此
`StructuredGeneratorFactory::CreateGenerator()` 不会再用旧的
`ReasoningStructuredGenerator` 包装 Structural Tag。JSON、Regex 和 Grammar 仍沿用
旧 reasoning-prefix Wrapper。

compiler/matcher 共用 `csrc/utils/grammar_backend.cpp` 与
`csrc/utils/grammar_matcher.cpp` 中的 XGrammar CPU 实现，通过现有公共工厂创建，
不按设备平台区分。平台差异仅在设备 mask 算子调用处处理。
Kunlun 采样器沿主计算流调用
`XpuApplyTokenBitmaskInplace`，复用 `infer_ops` 的设备算子，零 bit 对应的 logit 置为
负无穷；不将 logits 拷回 CPU。SDK 的可选 indices 只选择 logits 行，bitmask 使用紧凑请求行；
这与 CUDA wrapper 的 indices 同时选择 logits/bitmask 行不同，不可直接互换。
`ModelSampler` 仅在 `RunMode::kMain` 上应用目标词表 mask；CUDA MTP 和 Kunlun draft 均自由生成。
EAGLE3 draft 的裁剪词表
不能使用该 mask 或目标行跨度，且 draft 采样不推进 matcher 的临时前缀。
target verify 通过 `AppendTokenBitmasks` 按本次 forward 的
`SamplingRequest::forwarding_tokens` 逐行生成 mask；正式提交由
`GenerationController` 和 `DefaultFilterDraftTokens` 完成。
回退计数、异常恢复与调用顺序统一见 `StructuredGeneratorInterface`。
当前 `FastPathController::InitializeAtStartup` 在启用 XGrammar 时禁用 executor
build-ahead，默认调度器和 EDS 均如此。结构化请求走慢路径：`HandlePostprocess`
内依次完成 `Sampling`（含 mask 与临时回退）和正式提交，再处理下一步，matcher 不并发写入。
启用 XGrammar 时，设备 mask 缓冲在启动阶段按
`max_batch_size * (1 + mtp_step_num + eagle3_step_num)` 行一次分配并复用，不动态扩容或缩容；
DSpark 使用 `mtp_step_num`，不重复计数。PTP 服务不接结构化输出，其验证/占位行不计入
mask 容量。结构化输出路径的 logits 写入范围与累计上传均使用此行数上界。
每轮只上传实际有效 mask 行。CPU 上传源保留至采样完成，后续复用依赖现有
`FinalizeSampling` 完成同步，销毁前等待设备使用结束。
`logits_custom_length > 0` 的评分/切片行不代表生成链，因此不应用生成 grammar mask。

设备 mask 字节数为
`max_batch_size * (1 + mtp_step_num + eagle3_step_num) * ceil(vocab_size / 32) * sizeof(int32_t)`。
DeepSeekV4 系列词表为 129,280 时，每行 mask 为 16,160 字节（15.78 KiB）。
仓库的 DeepSeekV4.1 昆仑示例配置 `max_batch_size=256`、`mtp_step_num=1`，
每个设备上的 ModelSampler 固定分配 8,273,920 字节，约 **7.89 MiB**；
相同 batch 关闭 MTP 时约 3.95 MiB，使用 3 步 MTP/DSpark 时约 15.78 MiB。
mask 不按 TP 卡数均分；实际服务配置不同需按上述公式换算。
这里仅计算设备 mask buffer，不含 CPU staging、grammar 编译缓存或模型/KV 显存。

Kunlun 当前采样器仅实现 `top_k=1`，该接入不增加随机 top-k 采样能力。
对使用 `thinking` 切换思考模式的 Kimi-K2/K2.5 模板，启动时配置
`--reasoning-parser kimi_k2`：该注册名复用 `deepseek_v3` 的 `<think>`/`</think>`
解析语义，同时 `get_enable_thinking_from_request()` 对 `kimi_k2` 缺省按 thinking
开启处理，并透传 `chat_template_kwargs.thinking=false`。这样 Structural Tag 的
reasoning 前缀与 JSON/Regex/Grammar 的 reasoning wrapper 都和模板状态一致；
不要直接用 `deepseek_r1` 配 Kimi，它在 `thinking=false` 时仍返回 thinking 开启，
reasoning wrapper 会一直等不到 `</think>`，从而跳过约束。

## 2. Strict Function Calling 链路

OpenAI 请求中的 `tools[].function.strict` 在 Python API 层处理，完整链路如下：

```text
ChatCompletionRequest.tools[].function.strict
  -> tool_parsers.structural_tag.build_model_tool_structural_tag()
  -> XGrammar v0.2.8 get_model_structural_tag()
     or the local Kimi-K3 XTML builder
  -> RequestConverter.sampling_config.structural_tag
  -> SamplingConfig / StructuredGeneratorConfig
  -> GrammarBackend::CompileStructuralTag()
  -> GrammarMatcherWrapper
  -> FillNextTokenBitmask() / AcceptToken()
  -> 对应模型的 ToolParser
  -> OpenAI tool_calls 响应
```

`tool_choice` 的处理规则：

- `none`：不创建 tool Structural Tag。
- `auto` 或未显式指定：有 `response_format=json_object/json_schema` 时使用正文
  JSON 文法，不创建原生工具 Structural Tag。未选中 JSON 正文格式或用户
  Structural Tag 时，至少一个函数设置 `strict: true`，或显式设置
  `parallel_tool_calls: false` 时创建；模型仍可选择自由正文、正文后接工具或零次调用。
  原生工具文法中，`false` 最多一次调用，`true`、`null` 和缺省保留多调用语义。
- `required`：使用模型原生 Structural Tag 强制至少一次工具调用。
- 指定函数：Structural Tag 只允许调用指定函数。
- 混合 strict/non-strict tools：strict tool 使用其参数 JSON Schema；显式
  `strict: false` 的 tool 在同一 Structural Tag 内使用不受 Schema 限制的 JSON。

使用原生工具文法时，strict 控制各工具参数 Schema，parallel 控制每个 choice 的调用总数。
直接使用模型 builder 的完整 Structural Tag，保留 reasoning、自由正文和工具协议，
不拆改其内部节点，也不组合正文与工具文法。auto 的 JSON response_format 优先，
此时不叠加工具参数 strict 或调用次数的生成约束，不保证 JSON 正文后接原生工具调用。
auto 用户通过 response_format 提供 Structural Tag 时保留完整文法；通过
structured_outputs.structural_tag 提供时，仅在 response_format 缺省或为 text 时选中。
同时提供 JSON response_format 和 structured_outputs.structural_tag 时，使用正文 JSON 文法，
不合并两者。扩展 structured_outputs 的 JSON、regex、EBNF 及 legacy regex 保持
原生工具文法优先。required/named 仍优先使用工具协议。
四种字段组合及 vLLM/SGLang 的比较见 `python/openaiapi/readme_cn.md` 的
“auto 请求的 JSON 正文与工具约束”。
没有模型映射的 required JSON 数组在 parallel=false 时设置 maxItems=1。
Serving 在非流式保留第一调用，在全部流式出口保留工具 index=0；正文、reasoning、
usage 和结束块继续输出。

模型原生 Structural Tag 的优先级高于旧的通用 JSON tool Wrapper。生成完成后，
`serving_chat.py` 必须继续使用模型自己的 ToolParser，而不能把整段模型协议当成普通
JSON 解析。

## 3. Strict 的三个不同含义

以下概念不能混用：

1. `tools[].function.strict`
   - OpenAI 每个 tool 的参数 Schema 遵循开关。
   - 由 XGrammar 的模型 Structural Tag builder 读取。
2. `response_format.json_schema.strict`
   - OpenAI 协议元数据，当前不向 C++ GrammarBackend 传递。
3. `GrammarCompiler::CompileJSONSchema(..., strict_mode=true)`
   - XGrammar 编译器内部策略。
   - KsanaLLM 固定传 `true`，用于补全 Schema 未明确声明的 object/array 行为。
   - 它不代表某个 OpenAI tool 设置了 `strict: true`。

## 4. 当前模型映射

只有当 KsanaLLM 已有 ToolParser 且其输出语法与 XGrammar 模板完全一致时，才能设置
`ToolParser.structural_tag_model`。

| KsanaLLM ToolParser | XGrammar v0.2.8 模型键 |
| --- | --- |
| `deepseek_v3` | `deepseek_r1` |
| `deepseek_v31` | `deepseek_v3_1` |
| `deepseek_v32` | `deepseek_v3_2` |
| `deepseek_v4` | `deepseek_v4` |
| `deepseek_v41` | `deepseek_v4_1` |
| `qwen35` | `qwen_3_5` |
| `kimi_k2` | `kimi` |
| `kimi_k3` | local `kimi_k3` XTML builder |
| `glm47` | `glm_4_7` |
| `llama3_json` / `llama4_json` | `llama` |

XGrammar 支持但 KsanaLLM 尚无对应 ToolParser 的模板不能只靠增加映射宣称支持；必须
先实现并验证完整、流式两种输出解析。

## 5. XGrammar Python builder 的来源

KsanaLLM C++ 侧直接链接 XGrammar；请求层只需要纯 Python builder，
沿用固定源码加载与 wheel 打包，不额外安装 Python native package。

模型 Structural Tag builder 本身是纯 Python（仅依赖 `pydantic`）：

- 固定版本的 `structural_tag.py`、`openai_tool_call_schema.py` 和
  `builtin_structural_tag.py` vendor 在 `python/3rdparty/Xgrammar/`（文件头
  按仓库惯例注明 Adapted from 的上游 URL 与版权，见该目录 `README.md`），
  `python/openaiapi/_xgrammar/__init__.py` 以 `openaiapi._xgrammar.*` 加载它们，
  源码树与 wheel 走同一条路径，不依赖构建目录或环境变量。
- 升级 `GIT_TAG` 时必须按固定 checkout 重新 vendor；文件头以下逐字节一致是该
  目录的约定，见其 `README.md`。
- 不要在 serving 进程里 `import xgrammar`（上游 wheel）：`libtorch_serving.so`
  以 `RTLD_GLOBAL` 导出同名 C++ 符号，第二份 runtime 会与之混链并破坏堆。

除非固定版本的 XGrammar 尚未提供目标协议，否则不要在 KsanaLLM 中复制或手写模型
模板。Kimi-K3 在 v0.2.5 接入时缺少上游模板，因此使用本地 XTML builder。
v0.2.8 已提供 `kimi_k3`，本轮保持现有 Kimi 行为，替换前需完成协议对照。
本地 builder 生成结果仍交给同一个 `CompileStructuralTag()` 编译。

## 6. Matcher 生命周期

`GrammarStructuredGenerator` 暴露以下 XGrammar matcher 能力：

- `FillNextTokenBitmask()`：获得下一 token 的允许集合。
- `AcceptToken()`：提交生成 token。
- `Rollback()`：回退已接受 token。
- `Reset()`：恢复到初始 matcher 状态。
- `IsCompleted()`：约束是否已完整匹配。
- `IsTerminated()` / `IsValid()`：matcher 异常或可用状态。

### 回退调用约定

现有调用入口是 `req->structured_generator->Rollback(n)`，无需新增请求参数。
XGrammar v0.2.8 保留全部历史；构造参数 `max_rollback_tokens` 已废弃并被忽略，
不能用它开启回退或限制历史内存。

回退计数、异常后状态、调用顺序和调用方恢复责任统一定义在
`StructuredGeneratorInterface` 的 `AcceptToken` / `Rollback` 接口说明中。

`FindJumpForwardTokens()` 当前明确返回 `false`，主生成链路尚未接入 JumpForward。
批量 matcher 也不在当前实现范围内。

## 7. 新增模型的步骤

1. 优先确认固定版本 XGrammar 已存在目标模型模板；缺失时才在中央 Structural Tag
   路由中接入本地 builder，并记录所有权和版本原因。
2. 实现或确认 KsanaLLM ToolParser 能解析该模板的准确输出语法。
3. 在 ToolParser 类上设置 `structural_tag_model`，不要在 `serving_chat.py` 增加
   模型名分支。
4. 如果协议分隔符属于特殊 token，在 `adjust_request()` 中设置
   `skip_special_tokens = False`。
5. 补齐以下测试：
   - `strict: true + tool_choice=auto` 的 Structural Tag 转换；
   - `required` 和指定函数；
   - strict/non-strict 混合 tools；
   - XGrammar 模板输出可被 ToolParser 完整解析；
   - streaming 跨 token 边界；
   - reasoning 开启和关闭。

## 8. 调试日志

启用 debug 日志后，可按以下顺序定位问题：

1. `ApplyStructuredGeneratorConfig`：请求是否启用结构化输出、选择了哪种约束、
   constraint spec 的长度和内容。
2. `GrammarBackend::Compile*`：进入了哪个 XGrammar 编译入口、原始 spec、
   编译后的 grammar 内存大小。
3. `ModelDriver::HandleSchedule`：请求是否携带约束以及是否标记创建 generator。

这些日志可能包含用户提交的 Schema、Regex 或 Grammar，仅应在受控调试环境启用
debug 级别日志。

## 9. 验证命令

```bash
DISABLE_GENERATE_TRITON_KERNEL=1 cmake --build build \
  --target grammar_test xgrammar_generator_test -j

./build/bin/grammar_test --gtest_color=no
./build/bin/xgrammar_generator_test --gtest_color=no

PYTHONPATH=python:python/tests python -m pytest --noconftest -q \
  python/tests/entrypoints/openai/test_xgrammar_request_converter.py
```

Python 测试的目录约定和 `--noconftest` 的使用原因见
[Python 测试说明](../../../python/tests/README.md)。
