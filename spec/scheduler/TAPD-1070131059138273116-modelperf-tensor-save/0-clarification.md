---
spec_version: "1"
spec_type: change
id: "1070131059138273116"
status: draft
subdomain: scheduler
cross_subdomains: [models, cache_manager, distributed]
complexity: L
work_type: feature
---

本需求涉及 ModelPerf 调度轮次、模型 forward 层保存点、prefix KV 准备和多 rank 产物隔离，按跨多个模块的功能扩展定为 **L**。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增 ModelPerf forward tensor 保存能力；已由用户显式确认）

### B. 目标（goal）
当前 ModelPerf 缺少在固定 batch 的指定 forward 轮次导出中间 tensor 的能力，难以直接检查模型层级的中间数据。

新增 `save_tensor_at_n_round`、`save_tensor_format` 和 `saved_tensor_txt_elemt_size` 配置：在 `generate_input_token_kv_cache=true` 且执行 prefix 实算的 ModelPerf batch 中，于指定的 warmup/stat 第 `n` 轮 query forward 内，由 forward 中的 `save_tensor` 调用保存指定 tensor。保存采用同步拷贝，因此导出耗时计入 `forward_time_ns`；不改变冻结 batch 形状、KV 语义或已有 JSON 指标结构。

**目标是在不改变 ModelPerf 负载与 KV 语义的前提下，提供可定位到 batch、轮次、层和 tensor 名的中间 tensor 导出能力。**

### C. 非目标（non_goals）
- 不保存 prefix chunk forward 中的 tensor；prefix chunk 不计入 warmup/stat 轮次。
- 不新增 ModelPerf JSON 指标字段，不改变 batch 调度、KV 逻辑语义或 profiler Start/Stop 契约。
- 不改变普通 serving、ModelPerf 激活方式或引入独立入口/额外环境开关。
- 不提供 tensor 输出目录的 CLI/JSON 覆盖配置；固定使用结果 JSON 所在目录下的 `saved_tensors/`。

### D. 影响面（impact_surface）
- `docs/design/perf/model-perf-spec.md`：同步配置、保存格式、默认目录、计时和验收契约。
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.h/.cpp`：解析保存配置、按轮次传递保存上下文、确定结果 JSON 所在目录并创建默认保存目录。
- ModelPerf forward 执行链及模型 layer/算子路径：提供同步 `save_tensor` 调用，携带 layer 与 tensor 名并写出对应 tensor。
- `csrc/cache_manager/` 相关 prefix KV 准备路径：仅保证 tensor 保存功能与 prefix 实算前置条件一致，不修改 cache manager 公共接口。
- TP/多进程产物编排：通过 rank 专属子目录或等价方式隔离同名 tensor 文件。
- ModelPerf 相关单测/沙箱测试：覆盖配置、轮次、格式、目录、文件隔离和失败路径。

### E. 行为不变量（invariants）
- `save_tensor_at_n_round=0` 时功能完全关闭，不创建 `saved_tensors/`，现有 ModelPerf 行为保持不变。
- 只有在执行 prefix 实算的 batch 中，才允许在该 batch 第 `n` 个 warmup/stat 总轮次的 query forward 中触发保存；prefix chunk 不占用 `n`。
- `save_tensor` 调用点传入的 tensor 名用于文件名；每个 tensor 独立一个文件，文件名格式为 `batch_round_layer_tensorname`，可追加格式扩展名。
- tensor 产物固定写入结果 JSON 所在目录下的 `saved_tensors/`；多 rank 之间不得互相覆盖文件。
- `txt` 文件包含 shape、dtype 和四角最多 `saved_tensor_txt_elemt_size × saved_tensor_txt_elemt_size` 的矩阵摘要；`safetensors` 文件符合标准 SafeTensors 格式。
- 保存采用同步拷贝，导出耗时计入对应 query forward 的 `forward_time_ns`，但不改变 query 形状、KV 内容或轮次计数。

### F. 功能分支（functional_branches）
- `save_tensor_at_n_round=0`：不注册/触发保存，不创建保存目录。
- `generate_input_token_kv_cache=true` 且 batch 存在非零 prefix：按 1-based warmup/stat 总轮次命中第 `n` 轮，保存该轮 forward 内所有 `save_tensor` 调用指定的 tensor。
- `save_tensor_at_n_round != 0` 但未执行 prefix 实算、`n` 超过任一 batch 总轮数、保存格式非法或 `saved_tensor_txt_elemt_size` 非法：启动失败，一个 batch 都不执行。
- `txt`：每个 tensor 一个文本文件，输出摘要；`safetensors`：每个 tensor 一个标准格式文件。
- 默认保存目录不存在：创建目录；目录创建、同步拷贝、序列化或写盘失败：本次 run 非 0 失败，不回退为 JSON-only 成功。
- 多 rank 产生相同逻辑 tensor 文件名：使用 rank 专属子目录或等价隔离方式，不能覆盖其他 rank 产物。

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: `save_tensor_at_n_round=0` 或 ModelPerf 默认配置
  expect: 不创建 `saved_tensors/`，现有 JSON、轮次和 timing 行为不变
  covers: 关闭兼容不变量
  check_type: unit
- id: T02
  scenario: warmup/stat 总轮次中第 `n` 轮命中，forward 内调用多个 layer/tensor 的 `save_tensor`
  expect: 仅命中轮次产生文件，每个 tensor 独立文件，文件名包含 batch、round、layer、tensorname
  covers: 轮次与文件命名不变量
  check_type: sandbox
- id: T03
  scenario: prefix chunk forward 先执行，随后第 n 轮 query forward 命中保存
  expect: prefix chunk 不触发保存、不占用 n；query forward 保存成功
  covers: prefix 与测量轮次边界
  check_type: sandbox
- id: T04
  scenario: txt 格式，包含不同 shape/dtype 的 tensor
  expect: 每个 tensor 一个文本文件，包含 shape、dtype 和四角 k×k 摘要，k 使用 `saved_tensor_txt_elemt_size`
  covers: txt 产物契约
  check_type: unit
- id: T05
  scenario: safetensors 格式
  expect: 每个 tensor 文件可由标准 SafeTensors reader 读取，dtype、shape 和数据一致
  covers: safetensors 产物契约
  check_type: unit
- id: T06
  scenario: 非法 n、非法格式、非法 txt 摘要尺寸或无 prefix 实算却启用保存
  expect: 启动失败，任何 batch 都未执行
  covers: 配置失败分支
  check_type: unit
- id: T07
  scenario: 默认 `saved_tensors/` 目录不存在或目录/文件写入失败
  expect: 目录按默认规则创建；无法创建/写入时 run 非 0 退出，不生成 JSON-only 假成功
  covers: 产物失败分支
  check_type: sandbox
- id: T08
  scenario: TP 多 rank 同时保存相同 batch/layer/tensor
  expect: 各 rank 文件隔离且互不覆盖，文件内容可独立读取
  covers: 多 rank 产物隔离不变量
  check_type: sandbox

### H. 资源/硬件约束（resource_constraints）
- 保存采用同步 device-to-host 或等价同步拷贝；导出/序列化耗时计入对应 `forward_time_ns`。
- tensor 保存不改变测量 batch 形状、KV 分配与 prefix/query 轮次；保存失败不通过缩小 tensor 或跳过 tensor 自愈。
- 目标目录固定由结果 JSON 路径推导，需具备创建和写入权限；多 rank 需有可隔离的文件布局。

### I. 回退方案（rollback）
- 运行时回退：设置 `save_tensor_at_n_round=0` 或删除保存字段，恢复原 ModelPerf 行为且不创建保存目录。
- 代码回退：移除保存配置解析、forward `save_tensor` 调用链和产物写出逻辑，保留原有 ModelPerf forward、计时、KV 和 JSON 路径。

### J. 风险备注（risk_notes）
- 同步 tensor 拷贝会增加 `forward_time_ns`，若实现把拷贝放在 forward 计时边界外，将产生与规范不符的回归数字。
- 高维 tensor 的矩阵视图规则尚未指定，若不同 layer 各自解释，会导致 txt 摘要不可比；该点留给 design 阶段统一。
- SafeTensors 库依赖、非连续 tensor 处理和多 rank 目录隔离的具体代码落点尚未确认，错误处理不完整会造成部分产物或文件覆盖。
- `save_tensor` 调用点若运行在异步设备流或错误的线程上下文，可能读取未完成数据；当前共识要求同步拷贝，但具体同步边界需 design 阶段核对。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）
- [x] [BLOCK] 主工作类型为 `feature`，主子域为 `scheduler`，交叉子域为 `models`、`cache_manager`、`distributed`。
- [x] [BLOCK] 保存目标为 prefix 实算开启时的第 n 个 warmup/stat query forward，prefix chunk 不计入 n。
- [x] [BLOCK] 保存采用同步拷贝，导出耗时计入 `forward_time_ns`。
- [x] [BLOCK] 默认目录固定为结果 JSON 所在目录下的 `saved_tensors/`，不提供 CLI/JSON 目录覆盖参数。
- [x] [?] 每个 tensor 独立文件，文件名为 `batch_round_layer_tensorname`，多 rank 使用子目录或等价方式隔离。
- [x] [AUTO?] 保存点采用通用 `save_tensor(tensor, layer_name, tensor_name)` API，由 forward 调用点指定；本需求不预置某个模型的默认 layer/tensor（由 change-plan 查实）。
- [ ] [AUTO?] 高维 tensor 的 txt 矩阵视图具体展开规则由 design 阶段统一。
- [ ] [AUTO?] SafeTensors 依赖引入方式、非连续 tensor 转换策略和具体测试落点由 design 阶段确认。
