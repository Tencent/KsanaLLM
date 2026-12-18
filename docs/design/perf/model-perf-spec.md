# ModelPerf 功能实现规范

> **受众**：在任意 LLM serving 框架（vLLM、SGLang、本仓及其他）上实现「固定 batch 宏观计时」能力的工程师或 Agent。  
> **性质**：功能契约。约定输入配置、标准启动参数、调度器必须完成的操作、输出 JSON 与可选 profiler 产物语义。
> **不写**：类名、进程拓扑、通信库、具体 kernel / 融合实现。框架内部映射由各实现文档补充，但不得替代 §2.2 的 CLI。

本规范从已落地的 ModelPerf 能力中抽出**可移植的行为**。目标是：同一份 `batch_config.json` 在不同框架上描述同一组可复现负载；产出的结果 JSON **字段与形状对齐**，便于选热点、作为后续 GPU 剖析的宏观入口。墙钟数字（`forward_time_ns`、`ops.*`）**只在同一框架、同一埋点版本内**做回归；禁止把不同框架的纳秒当同一量直接 A/B。

---

## 1. 要解决什么问题

线上 HTTP / 压测流量的 batch 形状不稳定，方差大，无法作为 kernel / 融合优化的回归主键。ModelPerf 提供一条**离线、有界、可复现**的测量通道：

1. 用配置文件钉死一组 batch（请求条数、每条的 prefix 长度、本步要计算的 query 长度、可选的数据并行分组）。
2. 调度器**不接外部推理流量**，按配置顺序构造这批请求，对每个 batch 重复执行同一「引擎步」。
3. 采集调度空隙与 forward 墙钟，以及 forward 内若干算子桶的累积时间，写出一份 JSON 后**结束进程**。

一句话：

> **ModelPerf 测的是「冻结形状下，一次调度步 + 一次（或一类）模型 forward」的墙钟分解，不是 QPS、TTFT、TPOT，也不是生产吞吐。**

### 1.1 非目标

- 不替代线上指标、不跑真实用户请求、不启动对外 RPC/HTTP（跑完即退出）。
- 结果 JSON 不含算子级 GPU kernel 名、SM/DRAM、overlap；那些只出现在可选的 profiler 报告里（§4.6）。
- 不把算子桶墙钟当作生产 SLO；默认同步计时会插入设备同步，数字是「可测算子时间」。
- 不要求各框架内部调度算法一致；只要求**对外可见的负载形状与 JSON 字段语义**一致。墙钟绝对值允许因埋点边界、编译栈、图捕获而不同。

### 1.2 与相邻能力的边界

| 能力 | 输入 | 输出 | 角色 |
| --- | --- | --- | --- |
| ModelPerf（本规范） | 两份 JSON 配置 + 启动参数 | `model_perf_result.json`；`input_tokens.json` 输入快照；产物目录中的配置副本；可选 tensor 产物；若 `profile_tool` 生效则另有 GPU profiler 报告 | 冻结 batch 上的宏观计时；记录实际 forward 输入；可选地保存 forward tensor，并在同一次 run 里出 nsys（或等价） |
| 线上 SLA | 真实流量 | TTFT/TPOT | 晋升前 sanity，不进本循环 |

是否启动外部 profiler 由入口配置的 `profile_tool` 决定，**不是**由 `capture_stat_range` 单独决定。`capture_stat_range` 只在 `profile_tool` 生效时有意义：为 `true` 时按每个已执行 batch 的 **stat 区间**打窗（§4.6.2）；为 `false` 时打**一次**覆盖「首个已执行 batch 的第一轮 warmup/stat（含 warmup）→ 末个请求结束」的窗（§4.6.2b）；若本趟 `generate_input_token_kv_cache=true` 发生了 prefix 实算，该段**不进**窗。`profile_tool` 为 `none` 或缺省时不启动 nsys 一类工具，只采集并写出 §6 的 JSON。`sync_ops` 与上述正交，只改变算子桶是否设备同步（因而改变 profiler 时间线里算子的串行/重叠形态），不决定是否启用 profiler、也不决定 JSON 是否出数。

---

## 2. 激活与生命周期

实现须提供**显式开关**并指向入口配置。开关关闭时，serving 行为与现网完全一致，计时埋点必须零开销（空操作 / 空指针早退）。本模式会**替换** warmup 并在跑完后退出进程，因此不得被单侧标志意外打开。标准激活见 §2.2：必须**同时**满足环境变量 `ENABLE_MODEL_PERF=1` 与 CLI `--model-perf-config`；缺一则视为开关关闭，走原 serving。不引入与框架并列的第二个入口。

开关打开后，引擎启动流程须满足：

1. **替换**正常 warmup / dummy 请求（或在 warmup 之后立即进入本模式，但不得再对外服务）。
2. 阻塞执行完配置中的全部合法 batch。
3. 写出结果文件。
4. **退出进程**，不进入请求服务循环。成功写出后以状态码 **0** 退出；任何启动失败或 run 失败必须以**非 0** 退出，禁止 `_exit(0)` / 等价「假装成功」。

本模式只执行配置中的 batch，拒绝（或忽略）任何前端/API 推理请求。

实现若依赖特定调度器或后端：开关打开而条件不满足时**必须启动失败**，不得回落到普通 serving。

### 2.1 失败语义（不得混用 skip）

| 情况 | 必须行为 |
| --- | --- |
| `query_token_sum` 超单步上限 | **skip** 该 batch，写入 `skipped_batches`（§3.3 / §6.1） |
| 全部 batch 被 skip，或 `batches` 为空 | 启动失败，可以不写结果文件 |
| `dp_id` 越界、缺 `batch_config`、非法 `output_level`、非法 `profile_tool`、非法 `generate_input_token_kv_cache`、非法 `input_token_generator`、非法 `save_tensor_at_n_round` / `save_tensor_format` / `save_tensor_txt_elemt_size`、`save_tensor_at_n_round != 0` 但未执行 prefix 实算、`save_tensor_at_n_round` 超过任一 batch 的总轮数、`input_token_generator=file` 但缺/打不开 `input_token_file` 或文件无有效行、file 某行 token 数 `< total_token_len`、`warmup_rounds + stat_rounds == 0` | 启动失败，不走 skip；**一个 batch 都不执行** |
| KV / 设备内存分配失败（OOM） | **整次 run 失败**；不得缩小形状后仍用该 `batch_id` 出数 |
| 结果文件打不开或写出/关闭失败 | **run 失败**（非 0 退出） |
| `output_dir` 清理、创建或访问失败，或 `config_dir` 与 `output_dir` 相同/`config_dir` 位于 `output_dir` 内 | **启动失败**（非 0 退出）；不得在未清理的产物目录中继续写出 |
| `input_tokens.json` 打不开或写出/关闭失败 | **run 失败**（非 0 退出） |
| 调度器/后端不支持本模式 | **启动失败**，不得对外服务 |
| GPU profiler 已进入「等待 Start API」模式，但本趟 `profile_tool` 为 `none`/缺省（或从未发出 Start） | **run 失败**（空等 / 超时）；禁止当作成功剖析 |
| `profile_tool` 生效且已发出 Start/Stop，但某计算进程缺少对应报告、或段数与 §4.6 约定不符 | **profiler 产物不合格**；`model_perf_result.json` 仍须按 §6 写出（写盘失败除外） |

### 2.2 使用方式

ModelPerf **不替换**各框架原有的 serving 启动命令。模型路径、TP/DP、设备列表、并行策略等仍走该框架既有参数；本模式只追加下列可移植参数，并读取 §3.1 入口配置。

#### 命令行（标准驱动方式）

```text
export ENABLE_MODEL_PERF=1
<framework-launch> [框架原有参数...] \
  --model-perf-config=model_perf_config.json \
  --model-perf-output-dir=<产物目录>
```

| 条件 | 必填 | 含义 |
| --- | --- | --- |
| `ENABLE_MODEL_PERF=1` | 是 | 防误开环境开关。取值必须恰好为字符串 `1`；未设置、空、或其它值均视为关闭。 |
| `--model-perf-config=<path>` | 是 | 入口配置路径。必须作为框架启动 CLI 的一等参数给出。 |
| `--model-perf-output-dir=<dir>` | 推荐；`profile_tool` 生效时必填 | 本次 run 的产物根目录。相对路径相对进程工作目录；默认在本次 run 开始前清理目录内容，不存在则创建。 |

**双开关缺一即关闭**：仅导出 `ENABLE_MODEL_PERF`、或仅给出 `--model-perf-config`、或仅有历史别名 `MODEL_PERF_CONFIG`，均**不得**进入本模式，必须保持原 serving。不得因为「看起来像打开了」而启动失败或回落测量路径。实现可对「给了 CLI 但未设环境变量」打告警，但不得据此激活。

`--model-perf-config` 与 `--model-perf-output-dir` 必须能作为框架启动 CLI 的一等参数解析（`=` 与空格分隔两种写法均可）。不得要求使用者改框架源码、也不得要求必须外包一层与框架无关的包装脚本才能打开本模式。不得把本模式做成与框架并列的第二个入口（`python -m <自有模块>` 之类）。配置路径以 **CLI** 为准；`MODEL_PERF_CONFIG` 不得单独激活。实现须先将 CLI 给出的 `--model-perf-config` 路径解析为绝对路径，并将其所在目录记为 `config_dir`。入口配置中引用的配置文件路径（包括 `batch_config` 和 `input_token_file`）均以 `config_dir` 为基准解析；因此这些字段应使用相对 `config_dir` 的路径，不能要求使用绝对路径。只给出配置路径、未给出产物目录时，见下表缺省规则。`profile_tool=nsys` 时必须能解析出 `output_dir`。

`--model-perf-config` 与 `--model-perf-output-dir` 须沿框架自身的参数传递链到达真正做计算的进程（多进程实现按其既有的参数分发机制）。`ENABLE_MODEL_PERF=1` 必须在计算进程环境中可见（通常由父进程继承；实现也可在 spawn 时显式写入）。子进程不得只凭 CLI 或只凭环境变量自行打开本模式。实现须在清理 `output_dir` 前完成入口配置的读取、解析和必要的全量校验；清理失败视为启动失败。为避免清理产物目录误删入口配置，给出 `--model-perf-output-dir` 时，`config_dir` 与 `output_dir` 必须是不同目录，且 `config_dir` 不得是 `output_dir` 的子目录（包括两者相同的情况）；`output_dir` 位于 `config_dir` 下是允许的。

框架原有参数（`--model-path` / `--tp-size` / 设备可见性等，名称因框架而异）保持原义，本规范不重新定义。

#### 产物目录布局

`--model-perf-output-dir` 解析出的目录记为 `output_dir`。给出 `output_dir` 时，必须先校验 §2.2 规定的 `config_dir`/`output_dir` 路径关系，再在本次 run 开始前清理其已有内容，最后创建/使用该目录；清理范围为该目录下的既有产物，不得清理目录本身之外的路径。未给出时：JSON-only（`profile_tool` 缺省/`none`）仍允许，此时不强制产物根目录，`output_file` 相对路径相对进程工作目录；配置快照若无 `output_dir` 则写到 `output_file` 所在目录（仅文件名则为 cwd）。tensor 始终写入结果 JSON 所在目录下的 `saved_tensors/`。`profile_tool` 生效（非 `none`）且调用方未给出 `--model-perf-output-dir` 时 **启动失败**，避免 nsys 报告散落到不确定位置。

给出了 `output_dir` 时，成功路径必须包含：

| 路径 | 何时存在 | 内容 |
| --- | --- | --- |
| `<output_dir>/model_perf_config.json` | 写出失败则 run 失败 | 本次实际生效的入口配置快照（缺省字段补齐后的 JSON），供事后对照。不要只放符号链接。`batch_config`、`input_token_file` 仍保存为相对 `config_dir` 的原路径字符串。 |
| 结果 JSON | 成功跑完 | §6。给出 `output_dir` 且 `output_file` 为相对路径时，解析到 `output_dir` 下；`output_file` 为绝对路径时仍写该绝对路径。未给出 `output_dir` 时相对路径相对 cwd。 |
| `<output_dir>/input_tokens.json` | 成功构造出至少一个可执行 batch；写出失败则 run 失败 | 每个实际执行 batch 中每个展开后 request 的 prefix `input_tokens` 和 query `query_tokens`。不受 `save_tensor_at_n_round` 开关影响。 |
| `<output_dir>/nsys/` | 仅 `profile_tool=nsys` | 该次 nsys session 的报告（每计算进程独立文件/多段，命名由实现自定）。目录在启动剖析前必须为空，否则启动失败。 |

启用 `save_tensor_at_n_round` 时，tensor 产物目录固定为结果 JSON 所在目录下的 `saved_tensors/`。该目录不存在则创建，无法创建或写入时 run 失败。每个保存的 tensor 独立写一个文件；文件名格式固定为 `batch_round_layer_tensorname`（实际文件可追加格式扩展名），其中 `batch` 为 `batch_id`，`round` 为轮次 `n`，`layer` 为 forward 层标识，`tensorname` 为 forward 过程中 `save_tensor` 函数指定的 tensor 名。多进程实现须通过 rank 专属子目录或等价方式避免文件覆盖。该产物不替代结果 JSON；同步拷贝、序列化和写盘耗时计入命中 forward 的 `forward_time_ns`；保存失败视为 run 失败。

其它 `profile_tool` 取值若将来扩展，报告放在 `<output_dir>/<profile_tool>/`，语义与上表 nsys 行相同。

`profile_tool` 为 `none` 或缺省时 **不得** 创建或要求 nsys 目录，也不得把计算进程置于「等待 Start API」模式。

`input_tokens.json` 是 ModelPerf 的必选输入快照产物，与 `save_tensor_at_n_round` 无关；无论是否启用 tensor 保存，都必须生成。给出 `output_dir` 时固定写入 `<output_dir>/input_tokens.json`。未给出 `output_dir` 时，写入结果 JSON 所在目录下的 `input_tokens.json`（`output_file` 仅文件名时为 cwd）。实现须在第一个 batch forward 前写出该文件，内容来自本次实际送入 forward 的确定性 token；因 query token 上限被 skip 的 batch 不构造 request，也不写入该文件。若所有 batch 都被 skip，则按 §2.1 启动失败，可以不写该文件。

#### 最小示例

只采集 JSON（不跑 nsys）：

```json
{
  "batch_config": "batch_config.json",
  "output_file": "model_perf_result.json",
  "profile_tool": "none"
}
```

```text
export ENABLE_MODEL_PERF=1
<framework-launch> --model-path <model> --tp-size 2 \
  --model-perf-config=model_perf_config.json \
  --model-perf-output-dir=./mp_out
```

GPU 上用 nsys、按 batch 的 stat 窗分段：

```json
{
  "batch_config": "batch_config.json",
  "profile_tool": "nsys",
  "capture_stat_range": true
}
```

产物示例：`mp_out/model_perf_config.json`、`mp_out/model_perf_result.json`、`mp_out/nsys/rank0.sqlite`（及多段文件）。

---

## 3. 输入：两级 JSON 配置

入口文件引用负载文件，便于同一套 batch 被多次实验复用，只改输出路径、种子或计时模式。

### 3.1 入口配置 `model_perf_config.json`

| 字段 | 类型 | 必填 | 默认 | 含义 |
| --- | --- | --- | --- | --- |
| `batch_config` | string | 是 | — | 负载规格文件路径（相对 `config_dir` 解析；`config_dir` 是 CLI 指定的 `model_perf_config.json` 所在目录） |
| `output_file` | string | 否 | `model_perf_result.json` | 结果 JSON 写出路径（相对路径解析规则见 §2.2；它是产物路径，不以 `config_dir` 为基准）。结果 JSON 顶层的 `model_perf_config_path` 记录所使用入口配置的绝对路径 |
| `output_level` | string | 否 | `"detail"` | `"summary"`：仅多轮汇总；`"detail"`：汇总 + 每轮原始值 |
| `token_seed` | uint32 | 否 | `42` | 仅 `input_token_generator=auto` 时用于合成 input token 的全局种子；`file` 模式忽略 |
| `input_token_generator` | string | 否 | `"auto"` | 请求 `input_tokens` 来源。合法值：`"auto"`、`"file"`。其它字符串必须启动失败。见 §3.4 |
| `input_token_file` | string | `file` 时是 | — | token 文件路径（相对 `config_dir` 解析）。仅 `input_token_generator=file` 时使用；`auto` 时忽略。`file` 模式缺此字段、空字符串或无法打开：启动失败 |
| `sync_ops` | bool | 否 | `true` | 是否采集 attn/ffn 等算子桶（采集时桶结束必须设备同步），见 §5.3 |
| `profile_tool` | string | 否 | `"none"`（字段缺省视为 `"none"`） | 外部 GPU profiler。GPU 上的标准/默认工具取值是 `"nsys"`。合法值见下表。 |
| `capture_stat_range` | bool | 否 | `false` | **仅当 `profile_tool` 生效时有效**。为 `true`：按每个已执行 batch 的 stat 区间独立打窗；为 `false`：单窗覆盖首个已执行 batch 的第一轮 warmup/stat（含 warmup）到末个请求结束；若发生了 prefix 实算则该段不进窗。见 §4.6。不关闭 §5 JSON 采集。与 `sync_ops` 独立。 |
| `generate_input_token_kv_cache` | bool | 否 | `false` | 为 `true` 且请求 `input_token_len > 0` 时：warmup 前对 prefix token 做真实 forward，写出 KV（§4.3）。为 `false`（缺省）：只分配 prefix 块并登记已缓存长度，**不**对 prefix 做 forward。非法非 bool 必须启动失败。 |
| `save_tensor_at_n_round` | uint | 否 | `0`（关闭） | 仅在执行 prefix 实算时生效。取值从 **1** 开始，表示在该 batch 的第 `n` 个 warmup/stat 总轮次的 query forward 过程中保存由 `save_tensor` 指定的 tensor；`0` 表示不保存。`n` 超过 `warmup_rounds + stat_rounds` 必须启动失败。prefix 实算的 chunk forward 不计入该轮次。启用时 tensor 写入结果 JSON 所在目录下的 `saved_tensors/`；保存前必须对相关设备同步，且必须关闭 CUDA graph。 |
| `save_tensor_format` | string | 否 | `"txt"` | tensor 保存格式。合法值为 `"txt"`、`"safetensors"`；其它值必须启动失败。未启用 tensor 保存时忽略该字段。 |
| `saved_tensor_txt_elemt_size` | uint | 否 | `10` | `txt` 格式中矩阵四个角各显示的行数和列数 `k`。必须大于 0；`safetensors` 格式忽略该字段。 |
| `metrics_granularity` | string | 否 | `"batch"` | 预留；当前规范只要求 `"batch"`（每个配置 batch 一条结果） |

`profile_tool`：

| 取值 | 行为 |
| --- | --- |
| 字段不出现，或 `"none"` | 不启动 nsys 等外部 profiler；只写 `model_perf_result.json`（及产物目录中的配置快照）。此时 **忽略** `capture_stat_range`（即使为 `true` 也不得 Start/Stop、不得等待 cudaProfilerApi）。 |
| `"nsys"` | GPU 默认 profiler。每个计算进程独立 nsys session；报告写入 `<output_dir>/nsys/`。`capture_stat_range` 按 §4.6 生效。 |
| 其它字符串 | **启动失败**（不得静默当成 `none` 或 `nsys`） |

GPU 实现必须支持 `"nsys"`；不要求 CPU-only 实现支持 nsys，但若收到 `"nsys"` 而无法剖析，必须启动失败，不得假装 JSON-only 成功。

非法 `output_level`、非法 `input_token_generator` 必须启动失败，不得静默回退。未识别的 JSON 字段**忽略**，不得因此失败（便于扩展）。

示例：

```json
{
  "output_file": "model_perf_result.json",
  "output_level": "detail",
  "metrics_granularity": "batch",
  "token_seed": 42,
  "input_token_generator": "auto",
  "sync_ops": true,
  "profile_tool": "none",
  "capture_stat_range": false,
  "generate_input_token_kv_cache": false,
  "save_tensor_at_n_round": 0,
  "save_tensor_format": "txt",
  "saved_tensor_txt_elemt_size": 10,
  "batch_config": "batch_config.json"
}
```

### 3.2 负载配置 `batch_config.json`

顶层为 `batches` 数组，**按数组顺序逐个执行**。`batches` 为空必须启动失败。

```json
{
  "batches": [
    {
      "batch_id": "prefill_2req_dp0",
      "warmup_rounds": 1,
      "stat_rounds": 3,
      "dp_batches": [
        {
          "dp_id": 0,
          "requests": [
            {
              "input_token_len": 512,
              "query_token_num": 512,
              "req_num": 2
            }
          ]
        }
      ]
    }
  ]
}
```

#### batch 对象

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `batch_id` | string | `""` | 本 batch 主键，写入结果；同一文件内建议唯一 |
| `warmup_rounds` | int | `0` | 预热轮数，**不记入**结果统计。建议 ≥ 1 |
| `stat_rounds` | int | `1` | 正式统计轮数；每轮产出一条原始指标 |
| `dp_batches` | array | 必填语义上应非空 | 按数据并行组切分的请求构成 |

总轮数 = `warmup_rounds + stat_rounds`。总和为 **0** 视为该 batch 非法，必须启动失败（不得静默改成跑一轮）。每一轮都是**同一冻结形状上的同一次引擎步**（见 §4），不是「把请求生成到 EOS」。

#### `dp_batches[]`

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `dp_id` | uint | `0` | 注意力数据并行组编号，从 0 起。未启用 DP 时只允许 `0` |
| `requests` | array | — | 该组内的请求规格列表 |

`dp_id` 必须落在运行时实际 DP 宽度之内（`0 .. dp_size-1`）。超出则该 batch 非法。  
未启用 DP 的框架：忽略多组或拒绝 `dp_id > 0`，须在文档中写明；推荐拒绝，避免形状被静默改写。

调度器**不得**再做负载均衡改写分组：请求必须落到配置指定的 `dp_id`。这是可复现的前提。

#### `requests[]`

| 字段 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `input_token_len` | uint | 实现可设下限 | **prefix**：本步 query 开始时已视为在 KV 中的 token 数（上下文长度）。是否对这段 token 做真实 forward 由入口配置 `generate_input_token_kv_cache` 决定（§3.1 / §4.3） |
| `query_token_num` | uint | 缺省等于 `input_token_len` | **本步要计算的 token 数**（prefill chunk 长度；decode 步通常为 `1`）。缺省语义仅此一种，不得另作解释 |
| `req_num` | int | `1` | 相同规格复制条数 |

展开规则：一条 `requests` 项生成 `req_num` 个独立请求，形状相同。`input_token_generator=auto` 时 token 内容按种子偏移互异（§3.4）；`file` 时按构造顺序取文件行，行数不够则按行顺序循环使用（§3.4.2）。

#### 形状语义（框架无关）

每个请求的逻辑序列长度为：

```text
total_token_len = input_token_len + query_token_num
```

- **Prefix**：长度为 `input_token_len`。须先分配 KV，并使「已缓存 token 数」等于 prefix。后续 warmup / stat 轮恢复到这一状态，**不得**让上一轮新算出的 token 残留在「本步 query」里。`generate_input_token_kv_cache=true` 且 `input_token_len > 0` 时，warmup 前须对这段 token 执行 forward（§4.3），使 KV 内容来自真实 token 计算；该开关为 `false` 或 `input_token_len == 0` 时不做 prefix 实算。
- **Query**：长度为 `query_token_num`。warmup / stat 的每一引擎步只对这段做计算（对应一次 context/prefill 规划：从 `prefill_start_offset = input_token_len` 起计算 `query_token_num` 个 token）。prefix 实算不属于 warmup / stat，不记入 §5 / §6。
- **采样**：每步只要求产生 **1** 个新 token 的采样位（用于走完「一步」的执行图）。`ignore_eos` / 等价策略必须打开，避免提前结束。不要按 `max_new_tokens` 把请求跑完整个生成循环。

据此构造典型负载：

| 意图 | `input_token_len` | `query_token_num` | `req_num` |
| --- | --- | --- | --- |
| 中等 prefill | 512 | 512 | batch size |
| 纯 decode 一步 | 4096 | 1 | batch size |
| 混合长度 prefill | 多条不同组合 | 各自 query | 各 1 |

### 3.3 单步 token 上限

实现必须读取运行时「单步最多可调度的 query token 数」（各框架名称不同：max num batched tokens / max_step_tokens 等）。

对每个 batch 计算：

```text
query_token_sum = Σ (query_token_num × req_num)   # 对所有 dp_batches、所有 requests
```

若 `query_token_sum` 超过该上限：该 batch **不得执行**（禁止静默截断形状后仍跑）。**标准策略是 skip**：打明确告警，不进入调度；结果 JSON 的 `skipped_batches` **必须记录**该条（见 §6.1）。若全部 batch 都被 skip，或 `batches` 为空：启动失败，可以不写结果文件。

本上限只约束 warmup / stat 所测的 **query** 步。`input_token_len` 本身可以大于该上限：当 `generate_input_token_kv_cache=true` 时，prefix 实算必须按调度器的 chunked prefill / 单步上限切成多次 forward（§4.3），**不得**因此 skip 该 batch，也不得截断 prefix。开关为 `false` 时不对 prefix 做 forward，同样不得因 prefix 长度超限而 skip。

### 3.4 确定性 token

每个请求的 `input_tokens` 长度为 `token_num = input_token_len + query_token_num`。同一请求在 warmup / stat 多轮中必须复用**同一**序列，不得每轮重采样或重读文件改内容。来源由入口配置 `input_token_generator` 决定：

| `input_token_generator` | 行为 |
| --- | --- |
| 缺省或 `"auto"` | 用 §3.4.1 的 xorshift32 合成，长度恰好为 `token_num`，取值范围 `[0, vocab_size)`。`vocab_size` 取已加载模型词表大小；若为 0 则按 `1` 处理。 |
| `"file"` | 从 `input_token_file` 按行取序列（§3.4.2）。不使用 `token_seed`。 |
| 其它 | **启动失败** |

#### 3.4.1 `auto`：每请求种子与序列生成（Marsaglia xorshift32）

跨框架必须使用下列算法，以便相同配置 + 相同 `vocab_size` 得到相同 token（MoE 路由等可复现）。全部整数为 **uint32**，移位与运算在模 `2^32` 下进行（与 C `uint32_t` 一致）。禁止用语言默认的有符号右移、64 位中间结果直接取模，或调用 `rand` / NumPy 默认 RNG。

##### 每请求种子

对 `batches[batch_idx].dp_batches[dp_j].requests[req_k]` 展开出的第 `n` 个副本（`n ∈ [0, req_num)`）：

```text
offset   = batch_idx * 100000 + dp_id * 10000 + n     # 均按 uint32
req_seed = token_seed XOR offset
```

其中 `batch_idx` 为 `batches` 数组下标（从 0 起），`dp_id` 为该组配置值，`n` 为**该条 `requests[]` 项内**的副本下标（不是整个 batch 的全局序号）。`req_k` 不进入公式：同一 `batch_idx` + `dp_id` + `n` 的不同 `requests[]` 项会得到相同 `req_seed`（与现有实现一致）。

##### 序列生成（Marsaglia xorshift32）

输入：`token_num`、`req_seed`、`vocab_size`。输出：长度为 `token_num` 的整数数组。

```text
V     = vocab_size if vocab_size > 0 else 1
state = req_seed if req_seed != 0 else 0x6D2B79F5

for i in 0 .. token_num-1:
    state = state XOR (state << 13)     # uint32
    state = state XOR (state >> 17)     # 逻辑右移
    state = state XOR (state << 5)
    tokens[i] = state % V
```

参考实现（Python，仅作规范对照）：

```python
def generate_tokens(token_num: int, seed: int, vocab: int) -> list[int]:
    v = vocab if vocab > 0 else 1
    state = (seed & 0xFFFFFFFF) if seed != 0 else 0x6D2B79F5
    out = []
    for _ in range(token_num):
        state ^= (state << 13) & 0xFFFFFFFF
        state &= 0xFFFFFFFF
        state ^= (state >> 17)
        state &= 0xFFFFFFFF
        state ^= (state << 5) & 0xFFFFFFFF
        state &= 0xFFFFFFFF
        out.append(state % v)
    return out
```

黄金向量（实现单测必须通过）：

| `token_num` | `req_seed` | `vocab_size` | `tokens` 前 8 个（不足则全长） |
| --- | --- | --- | --- |
| 8 | 42 | 32000 | `27432, 18348, 13059, 14016, 15556, 30134, 26840, 28334` |
| 8 | 0 | 8 | `7, 1, 0, 5, 4, 7, 4, 7` |
| 4 | `42 XOR 10000`（即 `dp_id=1, n=0, batch_idx=0`） | 1000 | `57, 242, 646, 236` |

`input_token_generator=file` 时不要求实现上述黄金向量路径；`auto` 实现单测必须通过。

#### 3.4.2 `file`：从 `input_token_file` 按行取序列

文本文件，UTF-8。每一**非空行**是一条请求的 token 序列：token id 为十进制整数，以空白分隔（空格或 tab）。空行忽略，不占一条请求。不得引入其它格式（JSON、逗号分隔等）。

相对路径相对 `config_dir` 解析，与 `batch_config` 相同。

**取行顺序**（全局游标，从文件首条有效行起）：按 `batches` 数组顺序；每个**会构造**的 batch 内，按 `dp_batches` → `requests[]` → `req_num` 副本下标 `n` 的嵌套顺序，每条请求取下一行有效行。因 `query_token_sum` 被 skip 的 batch **不构造、不取行**。

记文件有效行数为 `N`（`N >= 1`），将构造的请求按上述顺序编号为 `i = 0, 1, 2, ...`。第 `i` 条请求使用第 `(i mod N)` 行（从 0 起）。**`N` 小于该 batch 或整次 run 的请求数时，按文件行顺序循环复用**，不得因此启动失败。`N == 0`（无有效行）必须启动失败。

对将要构造的每一条请求，记 `total_token_len = input_token_len + query_token_num`，对该请求实际使用的那一行校验：

| 该行 token 个数 `L` | 必须行为 |
| --- | --- |
| `L < total_token_len` | **启动失败**：打明确错误（含 `batch_id`、行号、`L`、`total_token_len`）。**一个 batch 都不执行**，可以不写结果文件。禁止截断形状后仍跑，禁止 skip 该条后继续。 |
| `L >= total_token_len` | 使用该行**前** `total_token_len` 个 id 作为 `input_tokens`；多出的丢弃，不报错。 |

还须启动失败（同样一个 batch 都不执行）的情况：

- `input_token_file` 缺失、空路径、打不开或读失败。
- 文件没有有效行（`N == 0`）。行数少于请求数时**循环使用**，不按此条失败。
- 某 token 字段不是十进制整数（含负号以外的非法字符、空字段）。token id 必须是 **非负**整数。

必须在执行**任何** batch（含其 warmup）之前完成：打开文件、按上表为全部将构造请求取行并做长度校验。禁止先跑完若干 batch 再因后续某行过短失败。

`file` 模式下不要求 token 落在 `[0, vocab_size)`；超出词表的 id 仍按文件原样使用（便于真实 trace）。warmup / stat 多轮复用该次读入的序列，不得每轮重新读文件。

`file` 模式示例（入口配置片段）：

```json
{
  "input_token_generator": "file",
  "input_token_file": "input_tokens.txt",
  "batch_config": "batch_config.json"
}
```

```text
101 102 103 104 105 106
201 202 203 204 205 206 207 208
```

---

## 4. 调度器必须完成的操作

本节描述**行为**，不绑定任何调度框架 API。实现可以把这些步骤接到现有 continuous batching 循环上，但必须关掉超时、abort、抢占、动态合批、前缀缓存命中改写形状等会破坏冻结 batch 的策略。

### 4.1 总控：按 batch 串行

```text
for each batch in batches（按文件顺序）:
    构造该 batch 的全部请求（展开 req_num，写入 dp_id）
    一次性提交
    若 generate_input_token_kv_cache=true 且存在 input_token_len > 0：warmup 前完成 prefix KV 实算（可多次 chunk forward）
    等待「warmup + stat」全部轮次结束
    保存该 batch 的 stat 指标
写出结果 JSON
结束进程
```

batch 之间串行。一个 batch 未完成前不得开始下一个。同一 batch 内所有请求在 **warmup / stat** 中作为**同一个冻结步**一起调度，不得把测量步拆成多次不同形状的引擎步。`generate_input_token_kv_cache=true` 时的 prefix 实算允许按 chunk 拆成多次 forward，且形状可以与随后的 query 测量步不同。

启用张量并行（TP）时：参与该步计算的 **全部 TP rank 必须执行同一冻结步**（同一 `batch_id`、同一轮次、同一形状）。结果 JSON **只由一个进程写出**（惯例为全局 rank 0，或实现文档写明的单一 writer）；禁止每个 rank 各写一份互相覆盖或字段不一致的文件。

### 4.2 请求构造

对每个展开后的请求：

1. 生成长度为 `input_token_len + query_token_num` 的 `input_tokens`（§3.4：`auto` 合成或 `file` 取行）。
2. 标记所属 `dp_id`。
3. 采样配置：贪心 / top-k=1，`max_new_tokens=1`（或等价「只走一步」），忽略 EOS。
4. 初始阶段为 **context / prefill**（不是 decode 续写）。已缓存长度为 0，直到：`generate_input_token_kv_cache=true` 时 prefix 实算完成（无 prefix 则保持 0）；开关为 `false` 时直到 KV 分配并登记「已缓存 = prefix」。

### 4.3 分配 KV、按开关决定是否 prefix 实算，再冻结快照

第一次把该 batch 送进运行队列时，必须先完成 KV 分配；若入口配置 `generate_input_token_kv_cache=true`，还须完成 prefix 实算；**然后**才进入 warmup / stat。

1. **两段 KV 分配**（语义，不规定 cache 实现）：
   - 先按 prefix 长度 `input_token_len` 分配块。
   - 再按总长 `input_token_len + query_token_num` 补齐 query 段所需块。
2. **是否对 prefix 做 forward** 由 `generate_input_token_kv_cache` 决定（整次 run 一份入口配置，对所有 batch 生效）：
   - **`false`（缺省）**：分配后直接登记「已缓存 token 数 = prefix」，**不对** `input_tokens[0 .. input_token_len)` 做 forward。测量步仍从 prefix 末尾起算 `query_token_num`。此时 prefix 对应的 cache 内容不保证来自真实 token。
   - **`true`**：分配完成后「已缓存 token 数」仍为 **0**。若该 batch 存在 `input_token_len > 0` 的请求，必须先做 prefix 实算（下一步）；禁止把「只分配了块、内容未由 token forward 写出」的 cache 登记为已缓存 prefix 再直接测 query。全部请求 `input_token_len == 0` 时跳过实算。
3. **Prefix 实算**（仅 `generate_input_token_kv_cache=true` 且存在 `input_token_len > 0`）：
   - 对每条请求，只对 `input_tokens[0 .. input_token_len)` 做 context / prefill forward，把对应 KV 写入已分配块。不得跳过 attention 去填随机 / 全零 / 未初始化 cache 冒充 prefix。
   - 不得在此阶段把 query 段算进测量形状，也不得靠采样把序列延长到 prefix 之外再当作已缓存。
   - 分块：chunk 长度与切分规则必须使用**调度器已有的 chunked prefill / 单步 token 上限**配置（各框架名称不同：`max_step_tokens`、max num batched tokens、chunked prefill size 等）。不得为 ModelPerf 另设一套 chunk 长度。若某请求的 `input_token_len`（或本步所有请求剩余 prefix 之和）超过该上限，必须多次 forward，直到每条请求的已缓存长度等于其 `input_token_len`。
   - 同一 batch 内各请求一起进入 prefix 实算；剩余 prefix 长度不同时，按调度器 chunked prefill 的既有合批规则推进，已填满 prefix 的请求不再参与后续 chunk。
   - prefix 实算的每一次 forward **不计入** `warmup_rounds` / `stat_rounds`，不采集 §5 指标，不写入 §6。
4. 登记「已缓存 token 数 = prefix」，规划工作量改为「本步只 prefill `query_token_num`，起点为 prefix 末尾；采样 1 个 token」。保存快照：已缓存 token 数、规划工作量；若做了 prefix 实算，快照还对应此时的 KV 逻辑前缀。后续 warmup / stat 只恢复快照，**不再重新分配 KV**；若本趟做过 prefix 实算，也**不得再重算 prefix**（避免分配与 prefix 实算开销污染 stat，并保持块布局与 KV 内容稳定）。
5. 将请求加入 warmup / stat 的 running set，触发测量用的模型执行（第 0 轮若 `warmup_rounds>=1` 则为 warmup，否则为第一个 stat 轮）。

若 `save_tensor_at_n_round != 0`，则在该 batch 的第 `n` 个 warmup/stat 总轮次中、query forward 过程中保存实现指定的 tensor。轮次按 1-based 计数：先计 `warmup_rounds` 轮，再计 `stat_rounds` 轮；只有命中的这一轮保存一次。prefix 实算的每个 chunk forward、KV 分配、采样和其它 batch 均不计入 `n`。保存前必须对相关设备执行一次同步，确保待保存 tensor 的计算已完成；启用 tensor 保存时必须关闭 CUDA graph。保存操作不得改变冻结形状，但设备同步、同步拷贝和序列化耗时**计入**命中轮次的 `forward_time_ns`；保存必须发生在模型 forward 的计时边界内。该规则对每个包含 prefix 实算的 batch 分别生效。

分配失败（OOM 等）或（开关为 `true` 时）prefix 实算失败：**整次 run 失败**（§2.1）。须先结束本 batch 全部请求并唤醒总控等待，再以非 0 退出。禁止跳过单条请求后缩小形状、仍用该 `batch_id` 写出 `batches[]`。禁止因 prefix 超过单步上限而 skip 该 batch。

#### 4.3.1 Tensor 保存

`save_tensor_at_n_round` 只对确实执行了 prefix 实算的 batch 生效；它不改变 prefix 实算的 chunk 规则。保存哪些 tensor 由 forward 过程中调用 `save_tensor` 指定，调用时提供的 tensor 名必须用于文件名中的 `tensorname`。该 tensor 不写入 `model_perf_result.json`，也不属于 §5 的算子桶。

启用 `save_tensor_at_n_round` 时，框架若默认或可选地使用 CUDA graph，必须在本次 ModelPerf run 中关闭 CUDA graph（包括 capture 与 replay），以保证 `save_tensor` 能拿到可验证的实际 tensor。保存前须对产生该 tensor 的相关设备执行同步，再进行设备到主机的拷贝或 SafeTensors 序列化；同步、拷贝和序列化仍计入命中 forward 的 `forward_time_ns`。

- `save_tensor_format="txt"`：一个 tensor 一个 UTF-8 文本文件，至少包含 tensor 的 shape（`<dim1,dim2,...>`）和数据格式/dtype（如 `float`、`bf16`），并输出其矩阵视图四个角的数值：左上、右上、左下、右下各最多 `k` 行 `k` 列，`k = saved_tensor_txt_elemt_size`；不足 `k` 的维度按实际大小输出。对高维 tensor，矩阵视图由实现文档固定说明，不能因轮次或 rank 改变。
- `save_tensor_format="safetensors"`：按标准 SafeTensors 格式写出，包含标准 tensor header、dtype、shape 和数据，不能用自定义二进制格式替代。

文件写入结果 JSON 所在目录下的 `saved_tensors/`。每个保存的 tensor 独立写一个文件，文件名格式固定为 `batch_round_layer_tensorname`（实际文件可追加格式扩展名），其中 `batch` 为 `batch_id`，`round` 为轮次 `n`，`layer` 为 forward 层标识，`tensorname` 为 `save_tensor` 函数指定的 tensor 名。多进程实现须通过 rank 专属子目录或等价方式避免文件覆盖。保存操作不得改变冻结形状；同步拷贝和序列化耗时计入命中轮次的 `forward_time_ns`；保存失败视为 run 失败。

### 4.4 每一轮（warmup / stat）执行完之后

测量用引擎步结束（该冻结 batch 的 query forward + 采样完成）后：

1. 清理 inflight / 中间拷贝状态，按框架需要更新 KV token 追踪。
2. 若本轮是 **stat 轮**：采集一条指标（§5）。warmup 轮丢弃计时。
3. 若还有剩余轮次：把每个请求**恢复到快照**（阶段回到 context/prefill，已缓存长度回到 prefix，工作量回到「只算 query」；若本趟做过 prefix 实算，KV 逻辑内容回到该次实算结果），再次进入 running set。不得带着上一轮新生成的 token 进入下一轮，也不得在轮间重做 prefix forward。
4. 若已完成全部轮次：结束这些请求（成功完成），解除总控等待，进入下一 `batch_id`。

要点：**多轮是「同一形状的重复测量」，不是自回归多步生成。** 第 2 轮的 query 仍是配置里的 `query_token_num`，KV 逻辑前缀仍是 `input_token_len`。`generate_input_token_kv_cache=true` 时，该前缀的 cache 必须仍是 warmup 前那次 prefix 实算写出的内容。

### 4.5 必须关闭或绕过的 serving 行为

在 ModelPerf 模式中，下列行为会破坏可复现性，必须关闭或短路：

- 等待队列超时、客户端断开、max waiting 导致的 abort。
- 动态合入新请求、抢占。chunked prefill：`generate_input_token_kv_cache=true` 时，**prefix 实算**必须按调度器配置分块（§4.3）。**warmup / stat 所测的 query 步**推荐一次算完整 `query_token_num`；若框架必须切碎，计时必须包住拼成完整 query 的全部碎步，且不得改变配置形状。不得把 prefix 实算的 chunk 墙钟并进 query 步的 `forward_time_ns`。
- 自动 DP 负载均衡改写 `dp_id`。
- 前缀缓存 / radix cache 因 token 命中而改变实际计算量（应用确定性 token 后仍须保证计算的 query 长度等于配置）。
- 投机解码：若开启，须把投机路径的耗时记入独立的 `forward_metrics.speculative`，不得与 `main` 相加后冒充单次 forward。默认建议关闭投机，除非负载就是要测它。

### 4.6 可选：外部 GPU profiler（`profile_tool`）

是否启动 nsys 一类工具由 `profile_tool` 决定；`capture_stat_range` **只在 `profile_tool` 生效时**改变打窗范围。§5 / §6 的 JSON 采集与写出始终照常，与是否剖析无关。

| `profile_tool` | `capture_stat_range` | 调度器与采集脚本 |
| --- | --- | --- |
| 缺省 / `"none"` | 任意（忽略） | **不得**发出 Start/Stop，**不得**把计算进程置于「等待 Start API」模式。 |
| `"nsys"` | `true` | 每个计算进程独立 session；对每个已执行且 `stat_rounds>=1` 的 batch 打 **stat 区间**窗（§4.6.2）。 |
| `"nsys"` | `false`（默认） | 每个计算进程独立 session；**一对** Start/Stop 覆盖从第一个实际执行 batch 的第一轮开始（**含 warmup**）到最后一个实际执行 batch 的最后一轮结束（§4.6.2b）。 |

不得用「包住整个 serving 父进程」冒充产物：父进程 spawn/fork 出的计算进程经常进不了同一份报告。必须对**每个计算进程**开独立 profiler session。报告写入 `<output_dir>/nsys/`（§2.2）。

#### 4.6.1 与 `sync_ops`（独立开关）

- `profile_tool` / `capture_stat_range` 与 `sync_ops` **正交**：合法组合见上表 × `sync_ops` true/false。`sync_ops` 只控制算子桶是否采集、以及桶结束是否设备同步（§5.3）。
- `sync_ops=true` 时，profiler 时间线里会看到层间同步，算子更偏串行；`sync_ops=false` 时时间线更接近未插入同步的执行流。这是读 profile 时必须知道的执行形态差异，**不是**打开采集窗的前提。
- skip 的 batch（§3.3）**不产生**独立的 stat 窗，也不占用 `capture_stat_range=true` 时的一段报告。`stat_rounds==0` 的 batch 没有 stat 区间：在 `capture_stat_range=true` 时 **不得**为其发出 start 或 stop；在 `false` 时仍作为「整段请求」的一部分（若该 batch 实际执行了 warmup-only 轮，则计入 §4.6.2b 的单窗）。

#### 4.6.2 `capture_stat_range=true`：每个已执行 batch 的 stat 窗

仅当 `profile_tool` 生效。对配置中按序执行、且未被 skip、且 `stat_rounds>=1` 的每一个 batch，调度器须把下列标志带到**该步全部计算进程**（TP 全 rank 同一冻结步，见 §4.1）：

| 时刻 | 必须行为 |
| --- | --- |
| 该 batch **第一个 stat 轮**、模型 `forward()` **之前** | 在**每个**计算进程上发出 profiler **Start**（与 nsys `--capture-range=cudaProfilerApi` 对齐的 CUDA Profiler API，或框架文档写明的等价 API）。Start / Stop 必须落在持有该进程 CUDA context 的同一执行线程。 |
| 该 batch **最后一个 stat 轮**、`forward()` 返回之后 | 对该步计算所用设备做 **一次**同步（保证已 launch 的 kernel 都进入本窗），再发出 profiler **Stop**。这次同步只为关窗，**不**替代、也不取消 `sync_ops` 在算子桶上的同步策略。 |
| 仅一轮且该轮就是 stat（`warmup_rounds=0` 且 `stat_rounds=1`） | Start 与 Stop 落在**同一轮**：forward 前 Start，该轮 forward 后同步再 Stop。 |

多 stat 轮：中间 stat 轮既不 Start 也不 Stop，全部落在同一段窗内。
下一 `batch_id` 的 warmup 落在上一段 Stop 与下一段 Start 之间，**不得**进入任一段 CUDA/NVTX 报告。模型加载、图捕获、KV 首次分配、以及（若开启）warmup 前的 **prefix 实算**同理。

Start 返回后才允许开始本轮 `schedule_forward_interval_ns` 的计时。首次激活采集后端可能耗数秒，该开销**不得**计入 `schedule_forward_interval_ns` 或 `forward_time_ns`。

允许在 Start～Stop 外包一层名为 `ModelPerf.Stat`（或实现文档写明的同义名）的 NVTX/等价 range，便于在报告内定位窗；有无此层不改变「一段窗 = 一个已执行 batch 的全部 stat 轮」的计数。

#### 4.6.2b `capture_stat_range=false` 且 `profile_tool` 生效：整段请求单窗

对**每一个**计算进程只打 **一对** Start/Stop（不是每个 batch 一对）：

| 时刻 | 必须行为 |
| --- | --- |
| **第一个实际执行**（未被 skip）的 batch、该 batch **第一轮 warmup / stat**（`warmup_rounds>=1` 则为 warmup 轮 0，否则为第一个 stat 轮）、模型 `forward()` **之前**，且该批请求已进入测量用 running set | 每个计算进程 **Start**。模型加载、引擎初始化、在此之前的图捕获 **不得**进入本窗。若 `generate_input_token_kv_cache=true`，该 batch（及之前 batch）的 **prefix 实算**也不得进入本窗；Start 必须在 prefix 实算全部结束后、首个 warmup/stat `forward()` 之前。 |
| **最后一个实际执行**的 batch、其 **最后一轮** `forward()` 返回、且该批请求已按 §4.4 结束之后 | 对该步设备做 **一次**同步，再 **Stop**。 |

中间 batch 的 warmup 与 stat **全部**落在这一对 Start/Stop 之内。skip 的 batch 不执行，也不额外打窗。若没有任何 batch 被实际执行，不得 Start。

本模式仍须使用「等待 Start API」的 session（见 §4.6.3 的 `stop` 行），禁止从进程启动就开始记 CUDA/NVTX（否则会把加载、以及若开启则把 prefix 实算打进报告，与「从第一个 warmup/stat 轮开始」不符）。

Start 返回后的计时开销规则与 §4.6.2 相同。允许外包名为 `ModelPerf.Run`（或实现文档写明的同义名）的 NVTX range。

#### 4.6.3 计算进程上的 profiler session（nsys 参考语义）

仅 `profile_tool=nsys`。采集脚本 / 运行时对每个计算进程启动独立 session，输出前缀位于 `<output_dir>/nsys/`。

`capture_stat_range=true`：

```text
nsys profile
  --trace=cuda,nvtx
  --capture-range=cudaProfilerApi
  --capture-range-end=repeat
  …按进程一份输出前缀，位于 <output_dir>/nsys/ …
```

`capture_stat_range=false`：

```text
nsys profile
  --trace=cuda,nvtx
  --capture-range=cudaProfilerApi
  --capture-range-end=stop
  …按进程一份输出前缀，位于 <output_dir>/nsys/ …
```

| 约定 | 含义 |
| --- | --- |
| `cudaProfilerApi` | session **等待**调度器 Start，而不是从进程启动就开始记 CUDA/NVTX。 |
| `repeat` | 仅 `capture_stat_range=true`。每一对 Start/Stop 写成**单独一段**报告。N 个已执行且 `stat_rounds>=1` 的 batch → 每个计算进程 **N** 段。batch 之间的 warmup / 间隙不进段。 |
| `stop` | 仅 `capture_stat_range=false`。一对 Start/Stop 后结束采集。每个计算进程 **1** 段，覆盖 §4.6.2b 的整段请求（含各 batch warmup）。 |
| 禁止包父进程、禁止只采调度进程 | 缺任一计算进程的 kernel 表则本趟剖析失败。 |
| `profile_tool` 为 `none` / 缺省 | **不要**加 `cudaProfilerApi` 等待，否则会空等 Start。 |

其它 GPU profiler 若提供等价「按 API 开关窗 +（可选）可重复多段」能力，须在实现文档写明映射；语义必须与上表一致。

#### 4.6.4 产物与验收

报告落在 `<output_dir>/nsys/`（nsys 常见为 `rank{R}.sqlite` 与 `rank{R}.{k}.sqlite`，命名由实现自定）。编排或人工验收须能二元判断：

`capture_stat_range=true`：

- 报告份数（或每进程段数）= 实际执行且 `stat_rounds>=1` 的 batch 数；每个计算进程都有。
- 每份报告至少含该进程上的 CUDA kernel 活动；不得用空时间线过关。
- 窗内可见该步 forward 的 NVTX/等价父 range；窗外不应出现该 batch 的 warmup forward。

`capture_stat_range=false`：

- 每个计算进程恰好 **1** 段报告；须含第一个已执行 batch 的 warmup（若有）以及最后一个已执行 batch 的最后一轮。
- 不得包含引擎进程启动到「第一个请求进入第一轮 warmup/stat `forward()` 之前」的模型加载主路径；若本趟做了 prefix 实算，也不得把该段当作合格窗的主体（允许少量不可避免的初始化 kernel，但不得把整段 load weights 或整段 prefix chunk prefill 当作合格窗）。
- 每份报告至少含 CUDA kernel 活动。

`model_perf_result.json` 仍按 §6 写出，字段与未开剖析时相同。GPU 报告是**附加产物**，不替代 JSON，也不得与 `forward_time_ns` 做纳秒相减。成功路径还须在 `output_dir` 留下入口配置快照（§2.2）。

---

## 5. Forward 路径上的计时契约

调度器负责把「本步需要采集」的标志带到执行器。未打开 ModelPerf 时，所有计时点必须编译期或运行期零开销。

### 5.1 必须采集的量

时间单位一律为 **int64 纳秒**。时钟为 **CPU 单调时钟**（`CLOCK_MONOTONIC` 或语言等价，如 `time.perf_counter_ns`）。不要求 CUDA Event。`forward_time_ns` **无论 `sync_ops` 为何**，在出口读时钟前必须对该步计算所用设备做同步。算子桶仅在 `sync_ops=true` 时采集，见 §5.3。

| 指标 | 锚点（必须按此解释，名称因框架而异） |
| --- | --- |
| `schedule_forward_interval_ns` | 本步 running set **已经确定**（不再合入/踢出请求）之后 → **该步模型 `forward()` 入口**（worker/执行器开始跑本步计算图的调用，不是 scheduler 入队、也不是进程启动）。只记一次。 |
| `forward_time_ns` | 该次模型 `forward()` 入口 → 出口。按 forward 种类分桶。 **不含** sampler / 采样后处理；入口前的 prepare-inputs 若与 `forward()` 同一次调用则计入，否则计入 `schedule_forward_interval_ns`。出口读时钟前必须设备同步（CUDA graph replay 也不得把 launch 墙钟当成 kernel 时间）。 |
| `ops.<name>.cumulative_time_ns` | 名为 `<name>` 的算子桶在本轮 forward 中各层累积墙钟。仅 `sync_ops=true` 时出现。 |
| `ops.<name>.count` | 该桶本轮被记录的次数（通常等于层数）。仅 `sync_ops=true` 时出现。 |

Forward 种类：

| JSON key | 何时出现 |
| --- | --- |
| `forward_metrics.main` | 主模型 forward（必须有） |
| `forward_metrics.speculative` | 仅当本步确实跑了投机 / MTP 等第二路 forward |

未跑的种类不要输出空对象。

### 5.2 内置算子桶与扩展

实现**必须**提供两个内置桶，名称固定（跨框架对齐用）：

| 名称 | 包住的范围（语义） |
| --- | --- |
| `attn` | **一层 attention 模块**的一次调用（该层生产路径上的 attention 前后必要 norm/reshape 可计入同一桶）。不要只包单个 kernel，也不要包 embedding、lm_head、sampler。 |
| `ffn` | **一层 MLP 或 MoE 模块**的一次调用（含共享专家、路由、专家计算）。不要拆成通信 vs GEMM，也不要包 embedding / sampler。 |

跨框架对齐的是桶**名字与模块级边界**，不是纳秒绝对值。未启用 tensor 保存时，CUDA graph / `torch.compile` 若会 capture：capture 必须落在 **测量形状的 warmup 轮**，不得占用首个 stat 轮的 `forward_time_ns`；若开启了 prefix 实算，也不得把其 chunk 形状当成测量步去 capture。启用 `save_tensor_at_n_round` 时例外：必须关闭 CUDA graph（包括 capture 与 replay），见 §4.3.1。

允许注册更多桶（小写 + 下划线，如 `shared_expert`）。同名只能注册一次。扩展桶自动出现在结果 JSON 的 `ops` 字典中，无需改输出格式。

`count` 应与层数（或该桶实际执行次数）一致。`count` 与层数对不上或 `stddev` 异常偏大，应先修埋点，不要用该数字做优化结论。

### 5.3 `sync_ops` 与 `timing_mode`

`forward_time_ns` 始终在 forward 出口同步，与 `sync_ops` 无关。`sync_ops` 只控制算子桶：

| `sync_ops` | 结果顶层 `timing_mode` | `forward_time_ns` | 算子桶 `ops.*` | 用途 |
| --- | --- | --- | --- | --- |
| `true`（默认） | `"sync"` | 出口设备同步后读时钟 | 采集；每桶结束时设备同步 | 宏观选点、可加算子时间 |
| `false` | `"unsync"` | 出口仍设备同步后读时钟 | **不采集**（不要写不可信的 launch 墙钟） | 宏观只看 `forward_time_ns`；若同时开了 §4.6，时间线里算子保持未插层间同步的形态 |

不同步的算子墙钟测的是 CPU launch 而非 GPU 工作，**禁止**写入 `ops.*` 冒充可比数据。CUDA graph replay 若跳过 Python 桶钩子：`sync_ops=true` 时允许 `ops` 为空并打日志；`forward_time_ns` 仍须有效。

`MODEL_PERF` 式同步计时**不能**解释为生产 QPS。`ops.*` 之和可以大于 `forward_time_ns`（层间串行被同步拉长，或桶有重叠定义时）；分析时用**占比排序**，不要把各桶相加去还原墙钟。

`profile_tool` 生效时，Stop 前的那一次设备同步只为收齐窗内 kernel（§4.6.2 / §4.6.2b），与 `sync_ops` 无关：`sync_ops=true` 时算子桶照常采集、桶结束仍同步；`sync_ops=false` 时仍不写 `ops.*`。

多 stream 算子：同步应对准该算子提交的 stream；若算子已在内部同步，允许「结束时不再同步」，但仍须写入累积时间。

---

## 6. 输出：`model_perf_result.json`

写出失败视为 run 失败。JSON 使用 UTF-8、缩进可选。汇总中的 `mean` / `stddev` 输出为**四舍五入后的整数**（纳秒或次数）。`stddev` 为总体标准差：

```text
μ = (Σ x_i) / n
σ = sqrt( Σ (x_i - μ)^2 / n )     # 分母为 n，不是 n-1
```

`n` 为参与该字段的 stat 轮数；`n <= 1` 时 `σ = 0`。

### 6.1 顶层

```json
{
  "model_perf_config_path": "/abs/path/to/model_perf_config.json",
  "timing_mode": "sync",
  "skipped_batches": [
    {
      "batch_id": "too_large",
      "json_batch_idx": 0,
      "reason": "query_token_sum_exceeds_max_step_tokens",
      "query_token_sum": 8192,
      "max_step_token_num": 4096
    }
  ],
  "batches": [ ]
}
```

| 字段 | 含义 |
| --- | --- |
| `model_perf_config_path` | 本次运行实际读取的 `model_perf_config.json` 的绝对路径。该路径由 CLI 参数解析得到，必须在结果写出前确定并原样记录，便于横向对比时确认配置来源。 |
| `timing_mode` | `"sync"` 或 `"unsync"`，与本次 `sync_ops` 一致 |
| `skipped_batches` | 因超单步上限未执行的 batch，**按配置文件顺序**；无 skip 时输出空数组 `[]` |
| `batches` | 实际执行的 batch，顺序与执行顺序一致 |

`skipped_batches[]` 字段：

| 字段 | 含义 |
| --- | --- |
| `batch_id` | 配置中的标识 |
| `json_batch_idx` | 该条在配置 `batches` 数组中的下标（与 §3.4 种子公式同一套下标） |
| `reason` | 固定字符串 `query_token_sum_exceeds_max_step_tokens` |
| `query_token_sum` | 该 batch 算出的 query token 总和 |
| `max_step_token_num` | 本次运行时单步上限 |

`dp_id` 越界等配置非法是启动失败，不走 skip、不写入 `skipped_batches`。

### 6.2 `input_tokens.json`

该文件用于在保存 tensor 后复核当次 forward 的输入内容，不替代结果 JSON。文件使用 UTF-8 JSON，缩进可选，顶层结构如下：

```json
{
  "batches": [
    {
      "batch_id": "prefill_2req_dp0",
      "json_batch_idx": 0,
      "requests": [
        {
          "request_index": 0,
          "dp_id": 0,
          "input_token_len": 3,
          "query_token_num": 3,
          "input_tokens": [101, 102, 103],
          "query_tokens": [501, 502, 503]
        }
      ]
    }
  ]
}
```

| 字段 | 含义 |
| --- | --- |
| `batches` | 实际执行的 batch，按 `batch_config.batches` 顺序；skip 的 batch 不出现 |
| `batch_id` | 配置中的 batch 标识 |
| `json_batch_idx` | 该 batch 在配置 `batches` 数组中的下标 |
| `requests` | 该 batch 展开后的全部 request，顺序为 `dp_batches` → `requests[]` → `req_num` 副本下标；不得重新排序或合并 |
| `request_index` | request 在当前 batch 展开结果中的零基连续下标 |
| `dp_id` | 该 request 配置指定的数据并行组编号 |
| `input_token_len` | prefix 长度；必须等于 `input_tokens` 数组长度 |
| `query_token_num` | 本步 query 长度；必须等于 `query_tokens` 数组长度 |
| `input_tokens` | 本次 request 的 prefix token，即原始 `input_tokens[0 .. input_token_len)`；不是完整序列的别名 |
| `query_tokens` | 本次 request 的 query token，即原始 `input_tokens[input_token_len .. input_token_len + query_token_num)` |

`input_tokens` 与 `query_tokens` 必须来自请求构造时同一份完整 token 序列，并在 warmup/stat 多轮中保持不变。`auto` 和 `file` 的生成及校验仍遵循 §3.4；文件只记录实际执行 batch，不能因写快照而为 skip batch 消耗 `file` 模式的行游标。

### 6.3 每个 batch

`output_level=summary` 时只有 `batch_id` + `stat_summary`。  
`output_level=detail` 时额外有 `stat_rounds`（长度应等于成功采集的 stat 轮数）。

```json
{
  "batch_id": "prefill_2req_dp0",
  "stat_summary": {
    "round_count": 3,
    "schedule_forward_interval_ns": { "mean": 50000, "stddev": 1000 },
    "forward_metrics": {
      "main": {
        "forward_time_ns": { "mean": 1200000, "stddev": 100 },
        "ops": {
          "attn": {
            "cumulative_time_ns": { "mean": 400000, "stddev": 0 },
            "count": { "mean": 32, "stddev": 0 }
          },
          "ffn": {
            "cumulative_time_ns": { "mean": 700000, "stddev": 0 },
            "count": { "mean": 32, "stddev": 0 }
          }
        }
      }
    }
  },
  "stat_rounds": [
    {
      "schedule_forward_interval_ns": 50000,
      "forward_metrics": {
        "main": {
          "forward_time_ns": 1200000,
          "ops": {
            "attn": { "cumulative_time_ns": 400000, "count": 32 },
            "ffn": { "cumulative_time_ns": 700000, "count": 32 }
          }
        }
      }
    }
  ]
}
```

某 stat 轮若执行了但未拿到指标：仍应占一条记录（字段可为 0），并打告警，以便 `round_count` 与配置的 `stat_rounds` 对账。

### 6.4 汇总算法

对 `stat_rounds` 中每一数值字段，在参与轮次上计算算术平均与总体标准差。  
`ops` 的 key 取并集：某轮缺失的桶不参与该桶的 mean/stddev。  
`forward_metrics` 的种类同样取并集。

### 6.5 如何读这份 JSON（给优化 Agent）

1. 主键是 `batch_id`，不是时间戳。
2. 先看 `forward_metrics.main.forward_time_ns.mean` 做**同一框架内**回归；不要与另一框架的同名字段比绝对值。
3. 用 `ops.attn` vs `ops.ffn`（及其它扩展桶）的 `cumulative_time_ns.mean` **排序**判断热点桶。
4. `schedule_forward_interval_ns / forward_time_ns` 偏高 → 问题在调度/准备，不在算子。
5. `count.mean` 应对齐层数；对不齐则埋点无效。
6. 不要把 `timing_mode=sync` 的数字与 GPU kernel 纳秒相减。

---

## 7. 跨框架实现清单

下列条目可直接作为 Agent 的验收表。全部为可二元判断。

**配置与启动**

- [ ] 能读取 §3 两级 JSON；缺 `batch_config`、空 `batches`、非法 `output_level`、非法 `profile_tool`、非法 `generate_input_token_kv_cache`、非法 `input_token_generator`、非法 tensor 保存字段时启动失败。`input_token_generator=file` 时必须能解析 `input_token_file`；启用 tensor 保存时必须正确使用结果 JSON 所在目录下的默认 `saved_tensors/`。
- [ ] 框架原有启动命令与参数保持可用；**同时**设置 `ENABLE_MODEL_PERF=1` 与 `--model-perf-config` 才打开本模式（§2.2），不需要新入口。缺一则现网 serving 不变。CLI 参数经框架自身的参数传递链到达计算进程。
- [ ] 功能开关关闭时，现网路径无额外同步、无额外分配。
- [ ] 开关打开后不对外服务，跑完写出 JSON 并以状态码 0 退出；失败非 0。
- [ ] 先解析 CLI 配置路径并完成入口配置校验，再默认清理并创建 `output_dir`；清理、创建或访问失败时非 0 退出。
- [ ] 给出 `output_dir` 时拒绝 `config_dir == output_dir` 以及 `config_dir` 位于 `output_dir` 内的路径关系；允许 `output_dir` 位于 `config_dir` 下。
- [ ] `batch_config`、`input_token_file` 等入口配置引用以 `config_dir`（入口配置所在目录）为基准；快照保留这些字段的相对路径；结果 JSON 顶层记录 `model_perf_config_path` 绝对路径。
- [ ] 给出 `output_dir` 时写出 `<output_dir>/model_perf_config.json` 快照；`profile_tool=nsys` 时报告仅出现在 `<output_dir>/nsys/`。
- [ ] 无论是否启用 `save_tensor_at_n_round`，均在第一个 batch forward 前写出 `<output_dir>/input_tokens.json`；记录每个实际执行 batch 的展开 request、prefix `input_tokens` 和 query `query_tokens`，长度与配置一致。
- [ ] 调度器/后端不支持本模式、OOM、写盘失败、`warmup_rounds + stat_rounds == 0` 均启动或 run 失败，不得回落 serving、不得 skip 充数。
- [ ] TP 全 rank 跑同一冻结步；仅一个进程写结果 JSON。

**负载**

- [ ] `req_num` 展开、`dp_id` 透传、token 长度 = prefix + query。
- [ ] token 生成：`auto` 符合 §3.4.1（xorshift32 + 每请求种子公式），黄金向量单测通过；`file` 符合 §3.4.2（按构造顺序取行，`i mod N` 循环复用；行长 `< total_token_len`、无有效行或文件无法读取时启动失败且一个 batch 都不执行；行长更长则只取前 `total_token_len` 个）。
- [ ] 每步只执行配置的 query 长度，多轮恢复 prefix 快照，不做自回归多步。
- [ ] `generate_input_token_kv_cache=false`（缺省）：只分配 prefix 块并登记已缓存长度，不对 prefix 做 forward。
- [ ] `generate_input_token_kv_cache=true` 且 `input_token_len > 0`：warmup 前对 prefix token 做真实 forward 写出 KV；超过调度器单步上限时按 chunked prefill 多次 forward，不因此 skip，也不截断 prefix。`input_token_len == 0` 时跳过实算。prefix 实算不计入 warmup/stat、不进结果 JSON。
- [ ] 执行 prefix 实算时，`save_tensor_at_n_round` 按 1-based warmup/stat 总轮次在第 `n` 轮 query forward 保存一次由 `save_tensor` 指定名称的 tensor；保存前对相关设备同步，并关闭 CUDA graph；每个 tensor 独立成文件，文件名为 `batch_round_layer_tensorname`；`txt` 输出 shape/dtype 与四角 `k×k` 摘要，`safetensors` 使用标准格式，设备同步、拷贝和序列化计入命中 forward 计时，失败使 run 非 0 退出。
- [ ] `query_token_sum` 超单步上限的 batch 不执行、不静默改形状，并写入结果 `skipped_batches`。

**计时**

- [ ] 内置 `attn` / `ffn` 包一层 attention / MLP-or-MoE 模块调用，不含 embedding 与 sampler；未开启时零开销。
- [ ] `sync_ops` 映射到结果 `timing_mode`。
- [ ] `schedule_forward_interval_ns` 锚在 running set 确定 → 模型 `forward()` 入口；`forward_time_ns` 为该次 `forward()` 墙钟且不含 sampler。
- [ ] 汇总为总体标准差（分母 n），输出四舍五入整数。
- [ ] `profile_tool` 缺省/`none` 时不启动 nsys、不发出 Start/Stop；此时忽略 `capture_stat_range`。
- [ ] `profile_tool=nsys` 与 `sync_ops` 可任意组合；剖析时 §5 JSON 采集仍完整写出。`profile_tool` 生效但未给 `--model-perf-output-dir` 时启动失败。
- [ ] `profile_tool=nsys` 且 `capture_stat_range=true`：每个计算进程、每个已执行且 `stat_rounds>=1` 的 batch 恰好一对 Start/Stop；Start 在首个 stat `forward()` 前，Stop 在末个 stat `forward()` 后一次设备同步之后；warmup / 加载 / skip 的 batch 不进窗。session 使用「等 Start API + 多段 repeat」。
- [ ] `profile_tool=nsys` 且 `capture_stat_range=false`：每个计算进程恰好一对 Start/Stop；Start 在第一个已执行 batch 的第一轮 warmup/stat（含 warmup）`forward()` 前（若开启 prefix 实算则须已结束）；Stop 在最后一个已执行 batch 的最后一轮结束之后。session 使用「等 Start API + `stop`」。
- [ ] 计算进程独立 session；禁止只采调度父进程。
- [ ] profiler 首次激活开销不计入 `schedule_forward_interval_ns` / `forward_time_ns`。

**输出**

- [ ] `output_level` 控制是否写出 `stat_rounds`。
- [ ] `batches[].batch_id` 与配置一致；顺序与执行顺序一致。

**建议的回归**

- 同一框架、同一埋点版本上，同一配置连跑两次，`forward_time_ns.mean` 相对差落在机器噪底内。
- 人为把 `attn` 桶包空：JSON 中 `attn.count` 应为 0 或不出现，以证明埋点接到了结果通道。
- `input_token_generator=file`：两请求、文件两行且均 `>= total_token_len`，各请求 token 与对应行前缀一致；将第二行缩短到 `< total_token_len` 时非 0 退出且一个 batch 都不执行。文件仅一行、请求数为 3：三请求均使用该行前缀（循环复用），不得因行数不足失败。
- `generate_input_token_kv_cache=true` 且 `input_token_len` 大于调度器单步上限、`query_token_num` 不超过上限：batch 必须执行；prefix 经多次 chunk forward 后再进入 warmup/stat；结果 JSON 的 `forward_time_ns` 对应 query 步而非 prefix chunk。同一负载将开关设为 `false` 时不得对 prefix 做 forward。
- `generate_input_token_kv_cache=true` 且启用 `save_tensor_at_n_round`：应在每个含 prefix 的 batch 的第 `n` 个 warmup/stat 总轮次保存一次；prefix chunk 不占用 `n`，每个 tensor 独立成文件，文件名使用 `batch_round_layer_tensorname`，保存目录中不同 batch/layer/tensor/rank 的文件不得互相覆盖。
- 两 batch、各含 warmup+stat、`profile_tool=nsys` 且 `capture_stat_range=true`：每个计算进程两段报告；第一段不含第二 batch 的 warmup。
- 同上负载、`capture_stat_range=false`：每个计算进程一段报告，含第一 batch 的 warmup 与第二 batch 的最后一轮；产物在 `<output_dir>/nsys/`，且 `<output_dir>/model_perf_config.json` 存在。

---

## 8. 参考

本文件是跨框架共享的功能契约，不引用任一实现仓里的路径、脚本或模块。各框架的启动命令、接入点与 profiler 编排写在该框架自己的使用说明里，不得回写进本节。

可选 GPU profiler 的工具语义（例如 Nsight Systems 的 `cudaProfilerApi` 捕获窗）以对应工具的官方文档为准；本规范只约束何时 Start/Stop（§4.6）以及产物目录布局（§2.2）。
