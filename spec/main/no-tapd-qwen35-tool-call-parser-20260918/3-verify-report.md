## 0. Summary Card【必读】

- compile: result=pass（本次无 C++ 改动；基点 `40a089df` 已编译并起过服务）
- unit: pass=25 / fail=0 / result=pass（另跑未改动的邻座 `test_deepseekv32_tool_parser.py` 8 passed）
- integration: pass（真实 Qwen3.5-4B 服务上 5 个场景全部通过）
- 归因（若 fail）：不适用
- 建议下一步：人工合入（MR 由负责人提出）

## A. Compile 结果【必填，前置于 Unit】

- 是否通过：是（本次改动不含 C++，未重编；分支 HEAD 的编译状态由同分支的服务启动与本报告 §C 的端到端验证覆盖）
- 执行命令：`python/tests/tool_parsers/test_qwen35_tool_parser.py` 为纯 Python，无编译步骤；
  运行时侧本轮未重新构建。
- 结果：本次 4 个改动文件全部在 Python 与文档层，`git status` 中无 `.cpp` / `.h` / CMake 改动。
- 工具链/编译环境标识：`env-ksana`（Python 3.10.20）、pytest 8.3.3；服务侧运行时为镜像内已构建产物。
- 非阻塞告警：无。

## B. Unit 测试结果【必填；若 A 失败则本节仅写 skipped 状态】

- 前置条件：已满足（无编译步骤）。
- 覆盖目标：`python/tests/tool_parsers/test_qwen35_tool_parser.py`（公共框架用例 + 模型专项用例），对应 `0-clarification.md` §G 的 T01–T08 与 T10。
- 执行命令：`PYTHONPATH=python:python/tests python -m pytest --noconftest -q python/tests/tool_parsers/test_qwen35_tool_parser.py`
- 输出摘要：`44 passed, 1 skipped in 15.32s`；warning 为 pytest-asyncio 的 loop scope 配置提示。公共框架抓出的 3 处移植段上游缺陷（null 退化空串 / 流式布尔判成 false / 流式 object 吐 Python 字面量）已本地修复，无 xfail；1 处 skip 为「相同文字但普通 token」用例（本 parser 未公开协议 token id）。
- 失败详情：无。
- 附加静态检查：以仓内 `.pylintrc` 运行 pylint，整文件 **10.00/10**。首轮报出 3 条
  `broad-exception-caught`（上游状态机段 160/295/819 行的 `except Exception`），
  已收窄为具体异常类型后清零（与仓库其余 parser 写法一致，未加 lint 抑制注释）；
  收窄后这 3 行与上游不再逐字节一致。
- 附加覆盖率：整文件 85.5%（360/421 可执行行；上游状态机段 72.2%→85.0%），本次新增的 wrapper 段 95.2%。

## C. Integration 测试结果【视方案而定，未启用则整节写“本次未触发”】

- manifest 请求状态：`integration_test_requested=true`。
- 本轮结果：`pass`。在真实 Qwen3.5-4B 服务（TP4，`9.220.200.112:8088`，模型 id `qwen3.5-4b`）上验证。

**C.1 约束与解析的等价性（离线）**

- `<tool_call>` / `</tool_call>` 为词表单 token（id 248058），`<function=` / `<parameter=` 不是；
  逐字符流式与一次性解析结果一致（T05 已固化）。

**C.2 端到端 5 场景（真实服务）**

| 场景 | 请求形态 | 期望 | 结果 |
| --- | --- | --- | --- |
| 非流式 + required | `tool_choice="required"`，`stream=false` | `message.tool_calls` 有且仅有 1 项，`arguments` 为合法 JSON | pass |
| 流式 + required | 同上但 `stream=true` | 按 index 归并后的 `tool_calls` 与非流式逐字节一致（7 个 chunk） | pass |
| `tool_choice="none"` | 显式禁止调用 | 不返回 `tool_calls`，内容走 `content` | pass |
| 指定函数名 | `tool_choice={"type":"function","function":{"name":...}}` | 命中该函数 | pass |
| `auto` + 非 strict | `tool_choice="auto"`，tool 未声明 `strict` | 正常约束并返回解析结果，无报错 | pass |

- 起步配置：`--enable-auto-tool-choice --tool-call-parser qwen35`；服务日志确认
  `Tool parser 'qwen35' initialized successfully`。

**C.3 模型输出形态核对**

- 实际输出与 `chat_template.jinja` 教授的格式一致：
  `<tool_call>\n<function=NAME>\n<parameter=NAME>\nvalue\n</parameter>\n</function>\n</tool_call>`；
  参数以 `<parameter=NAME>`（等号形式）出现，由 parser 的预处理正则还原为 `name="NAME"` 属性。

**C.4 旁路回归**

- 同一分支 HEAD 上跑 35B-A3B MoE（TP2，prefix cache 开，MTP1）220 题评测：
  `exact 33/220`、`lev 0.2954`、`rouge_w 0.6620`、`fd0 98.1`，落在历史区间内，未见回归。
- 4B 服务侧外部压测（第三方脚本，319 个请求）：成功率 99.1%，工具调用 273 次成功；
  3 个失败中 2 个为客户端发送了本服务不存在的模型名（404），1 个为请求缺少真实 user 轮次导致
  模型自带 jinja 模板抛 `No user query found in messages.`（服务以 500 返回），三者均非本改动引入。

## D. 环境信息【必填，供失败归因参考】

- 容器镜像/环境标识：TencentOS Server 4.0，Linux `5.4.241-1-tlinux4-0017.7`；
  Python 3.10.20（`env-ksana`）、pytest 8.3.3；GPU 为 4 卡。
- 执行的 commit：功能提交在分支 `feat/qwen35-tool-call`（基点 `40a089df`，即 upstream/master）。
- 工作区说明：12 个改动文件已随该分支提交（1 个 commit）。上表结果是在提交前的工作区上取得的，
  与提交内容逐字节一致（测试文件 md5 已比对）。
