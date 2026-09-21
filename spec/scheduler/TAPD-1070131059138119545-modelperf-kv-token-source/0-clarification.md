---
spec_version: "1"
spec_type: change
id: "1070131059138119545"
status: draft
subdomain: scheduler
cross_subdomains: []
complexity: L
work_type: feature
---

按“新增 ModelPerf 配置分支 + prefix 预计算状态 + 文件输入格式及全量预校验”涉及状态机与外部输入格式，定为 **L**。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增配置、token 来源与 prefix KV 生成行为；已由用户显式确认）

### B. 目标（goal）
当前 ModelPerf 只用 xorshift32 自动生成每条请求的 `input_tokens`；对于 `input_token_len > 0`，实现仅分配 prefix KV 块并把缓存长度登记为 prefix，没有用对应 token 做 forward，KV 内容并非真实 token 的计算结果。

新增两组入口配置并使代码遵循 `docs/design/perf/model-perf-spec.md` 的最终语义：

1. `generate_input_token_kv_cache`：bool，默认 `false`。为 `true` 且 `input_token_len > 0` 时，在任何 warmup/stat 轮之前对 prefix token 做真实 forward；长 prefix 使用调度器既有 chunked prefill / 单步 token 上限拆成多次 forward。prefix forward 不计入 warmup/stat、结果 JSON 或 profiler 窗。
2. `input_token_generator`：string，默认 `"auto"`。`auto` 保留现有 xorshift32 + `token_seed` 行为；`file` 从 `input_token_file` 读取每请求 token 序列。
3. `file` 模式按每个 batch 独立重置行游标；在该 batch 内按 `dp_batches → requests[] → req_num` 展开顺序取行。文件有 `N` 条有效行时，第 `i` 个请求使用第 `i mod N` 行。空行忽略。
4. 所有将执行 batch 的文件 token 必须在执行任何 batch 前预校验：字段为十进制非负整数、`token_id < vocab_size`、所在行长度不少于 `total_token_len = input_token_len + query_token_num`。任一失败则整次启动失败，一个 batch 都不执行；超长行只取前 `total_token_len` 个 token。

**最终目标：在不改变默认 ModelPerf 行为的前提下，可选择用文件提供确定的请求 token，并可选择在测量前用真实 prefix token 生成正确 KV Cache。**

### C. 非目标（non_goals）
- 不改变普通 serving 路径、ModelPerf 激活方式、结果 JSON schema、计时口径或 profiler Start/Stop 契约。
- 不新增 `auto` / `file` 之外的 token generator，不支持 JSON、逗号等其它 token 文件格式。
- 不修改 cache manager 公共接口；prefix KV 生成由 ModelPerf 调度状态机编排现有分配与 forward 链路。
- 不把 `input_token_file` 复制到产物目录；只在生效配置快照中保留配置路径。

### D. 影响面（impact_surface）
- `docs/design/perf/model-perf-spec.md`：将已确认语义对齐为“每个 batch 重置文件行游标”和“token 必须落在词表范围”。
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.h`：新增配置字段、文件 token 缓存及 prefix 实算阶段状态。
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.cpp`：解析/校验新配置，预读文件，构造请求 token，并在 warmup 前调度 prefix chunk forward。
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend_test.cpp`：覆盖默认兼容、文件循环/校验、KV 生成开关和 chunked prefix 状态机。
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_token_utils.h`：现有 `auto` 算法保持不变；仅在需要抽取文件解析辅助函数时改动。

### E. 行为不变量（invariants）
- 缺省 `input_token_generator=auto`、`generate_input_token_kv_cache=false` 时，请求 token、KV 分配、warmup/stat 次数及结果与改动前一致。
- `file` 模式每个 batch 的第一个已构造请求始终使用文件第一条有效行；行数不足时按 `i mod N` 循环，不跨 batch 延续游标。
- 每条请求最终持有的 `input_tokens.size()` 恰好等于其 `input_token_len + query_token_num`，且所有 token 均满足 `0 <= id < vocab_size`。
- 文件缺失、无有效行、解析非法、token 越界或任一实际映射行过短时，在任何 batch forward 前以非 0 失败，不得留下部分 batch 结果。
- `generate_input_token_kv_cache=true` 时，进入首个 warmup/stat 轮前，每条请求的 prefix KV 均由该请求前 `input_token_len` 个 token 的 forward 产生；开关为 `false` 时不得新增 prefix forward。
- prefix 实算不计入 warmup/stat 轮数、性能 JSON 指标或 profiler 窗；后续轮复用同一 token 与 prefix KV 快照，不重算 prefix。
- `query_token_sum` 超限的 batch 维持既有 skip 语义；文件行循环与长度校验只针对实际会构造执行的 batch。

### F. 功能分支（functional_branches）
- `input_token_generator` 缺省/`auto`：走现有 xorshift32；`input_token_file` 即使出现也忽略。
- `input_token_generator=file`：要求非空 `input_token_file`，按 cwd 解析；空行忽略；每 batch 独立从第一条有效行循环映射请求。
- 文件行长等于/大于 `total_token_len`：分别完整使用/截断使用；行长不足：整次失败。
- 文件 token 为非整数、负数或 `>= vocab_size`，以及文件无有效行：整次失败。
- `generate_input_token_kv_cache=false`：只分配 KV 块并登记 prefix 缓存长度；不执行 prefix forward。
- `generate_input_token_kv_cache=true`：零长度 prefix 直接进入测量；非零短 prefix 单次 forward；超单步上限 prefix 按调度器配置多次 chunk forward。
- prefix 分配或 forward 失败：沿既有 run 失败路径结束全部请求并非 0 退出。

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: 两个新字段均缺省
  expect: 使用 auto token 且不做 prefix forward，现有黄金向量和多轮结果不变
  covers: 默认兼容不变量
  check_type: unit
- id: T02
  scenario: file 有 2 条有效行，同一 batch 展开 5 个请求
  expect: 请求依次使用行 1、2、1、2、1；超长行仅取各请求所需前缀
  covers: file 循环分支、每请求长度不变量
  check_type: unit
- id: T03
  scenario: 两个 batch 均使用同一 file
  expect: 两个 batch 的首请求都使用文件第 1 条有效行
  covers: 每 batch 重置游标不变量
  check_type: unit
- id: T04
  scenario: file 含空行、tab/空格分隔的合法 token
  expect: 空行不计数，其余行正确解析
  covers: file 解析兼容分支
  check_type: unit
- id: T05
  scenario: 后续 batch 映射到过短行，或文件含非整数/负数/`>= vocab_size` token
  expect: 构造后端阶段非 0 失败，任何 batch 都未提交执行
  covers: 全量预校验失败不变量
  check_type: unit
- id: T06
  scenario: `generate_input_token_kv_cache=false` 且 prefix 非零
  expect: 不产生额外 forward，首轮仍只测 query
  covers: KV 开关关闭分支
  check_type: unit
- id: T07
  scenario: `generate_input_token_kv_cache=true`，prefix 非零且不超单步上限
  expect: warmup 前完成一次 prefix forward，KV 缓存长度/内容对应 prefix；指标只含 query 轮
  covers: KV 开关开启分支
  check_type: sandbox
- id: T08
  scenario: `generate_input_token_kv_cache=true` 且 prefix 超过单步上限
  expect: 按既有 chunked prefill 配置执行多次 prefix forward，全部 prefix 完成后才进入 warmup/stat
  covers: 长 prefix 分支
  check_type: sandbox

### H. 资源/硬件约束（resource_constraints）
- 真实 prefix KV 会额外消耗 warmup 前计算时间，但不得进入性能指标或 profiler 窗。
- 长 prefix 的单步 token 数不得超过调度器配置；必须复用已有 chunked prefill 预算与调度规则。
- 文件内容须在执行前读入并校验；实现需避免按 warmup/stat 轮重复读取或复制完整 token 文件。

### I. 回退方案（rollback）
- 运行时回退：不配置新字段，或显式设置 `input_token_generator="auto"`、`generate_input_token_kv_cache=false`，恢复旧行为。
- 代码回退：移除新配置解析、file token 预读/映射与 prefix 实算状态分支，保留现有 `GenerateTokens` 与 KV 分配路径。

### J. 风险备注（risk_notes）
- prefix 实算引入“准备阶段 → warmup/stat”状态转换；若与现有 `round_idx_` / `needs_reset_` 混用，可能把 prefix chunk 误计为 warmup/stat 或提前结束请求。
- 每 batch 重置行游标与 skip batch 不取行必须在预校验和实际构造时使用同一映射算法，否则校验行与执行行可能不一致。
- 当前 `docs/design/perf/model-perf-spec.md` 仍写有“全局游标”和“词表外 token 原样使用”，与本轮用户确认冲突，进入设计/实现前必须同步修正。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）
- [x] [BLOCK] 主工作类型为 `feature`，主子域仅 `scheduler`。
- [x] [BLOCK] `generate_input_token_kv_cache` 默认 `false`。
- [x] [BLOCK] file 行游标每个 batch 重置；行数不足按顺序循环复用。
- [x] [BLOCK] 负数或 `token_id >= vocab_size` 在执行任何 batch 前整次失败。
- [x] [?] 超长行只取前 `total_token_len` 个；空行忽略；相对路径按 cwd。
