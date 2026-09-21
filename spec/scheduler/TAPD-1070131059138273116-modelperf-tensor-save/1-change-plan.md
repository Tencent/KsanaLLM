### A. 问题分析与方案总述【必填】
- 问题分析：ModelPerfBackend 已在 `Schedule()` 中区分 prefix 准备阶段与 query warmup/stat 轮，并在 `ScheduleOutput` 中传递 profiler/profile metrics 标志；但当前没有 tensor 保存上下文、保存 API 或 forward 内文件写出链路。`ModelExecutor::Forward()` 的计时边界已经覆盖 `model_instance_->Forward()`，适合把同步 tensor 拷贝和序列化放在该边界内。
- 方案总体思路：在 ModelPerf 调度侧只为命中的第 n 个 query 轮填充一个可序列化的保存上下文（batch id、round、输出目录、格式、txt 摘要尺寸）；通过 `ScheduleOutput` 的既有 Engine→Executor IPC 链路传递。Executor 在 forward 前把上下文注入 `ForwardingContext`，模型 layer 通过通用 `save_tensor(tensor, layer_name, tensor_name)` API 保存。保存器在调用点同步拷贝并写出单 tensor 文件，默认关闭路径不分配/不创建目录；不在本次需求中臆造具体模型 tensor 保存点。

### B. 代码定位【必填】
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.h/.cpp` — 扩展 `ModelPerfConfig`，校验 `save_tensor_at_n_round`、`save_tensor_format`、`saved_tensor_txt_elemt_size`；从 `config_.output_file` 解析绝对默认目录 `<result_parent>/saved_tensors`；在 `Schedule()` 仅对 prefix 已完成且 `round_idx_ == n-1` 的 query 轮填充保存上下文；涉及 `LoadConfig()`、`WriteEffectiveConfigSnapshot()`、`Schedule()`。
- `csrc/runtime/schedule_output.h/.cpp` — 新增统一的 `ModelPerfScheduleConfig`，封装 profiler capture 边界和 tensor 保存上下文；`ScheduleOutput` 只持有该结构，在 `SerializeScheduleOutput()` / `DeserializeScheduleOutput()` 中整体传输其字段；`Reset()` 清空上下文，普通 serving 发送关闭值。
- `csrc/executor/model_executor.cpp` — 在 `ModelExecutor::Forward()` 的 `model_instance_->Forward()` 前注入当前 `ScheduleOutput` 的保存上下文，在现有 `forward_begin_ns` 之后开始执行；保存操作发生在模型 forward 内，因而同步拷贝/序列化耗时计入 `forward_time_ns`。
- `csrc/runtime/model_instance.h/.cpp`、`csrc/models/base/base_model.h`、`csrc/models/common/common_model.h/.cpp` — 增加保存上下文透传接口，沿 `ModelInstance → CommonModel → ForwardingContext` 设置/清理当前 forward 的保存器，不改变普通模型接口的默认空实现语义。
- `csrc/models/base/forwarding_context.h/.cpp` — 增加通用 `save_tensor(const Tensor&, const std::string& layer_name, const std::string& tensor_name)` 入口；无激活上下文时立即返回，激活时调用保存器。
- `csrc/runtime/model_perf_tensor_saver.h/.cpp` — 新增无模型依赖的保存器：同步 device-to-host/host-to-host 拷贝、默认目录创建、文件名拼接、txt 摘要和标准 SafeTensors 单 tensor 文件写出；失败向调用方返回/抛出明确错误，由 forward/ModelPerf run 失败路径处理。
- `csrc/runtime/CMakeLists.txt` — 依赖 `runtime/*.cpp` glob 自动纳入保存器实现；如实现选择独立测试文件，加入 runtime 测试目标或现有 ModelPerf 测试依赖。
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend_test.cpp` — 增加配置校验、默认目录解析、保存上下文轮次边界和快照字段测试；复用已有 `TempConfigDir`、`WriteModelPerfConfig()` 与 ModelPerfBackend fixture。
- `csrc/runtime/schedule_output_test.cpp` — 增加保存上下文序列化/反序列化 round-trip 测试，验证关闭值和启用值均能跨 IPC 保持一致。
- `csrc/runtime/model_perf_tensor_saver_test.cpp` — 新增保存器单测目标，覆盖 txt 摘要、SafeTensors header/data、文件命名、非法写盘和单 tensor 单文件语义；具体 `cpp_test` 接入方式按现有 runtime 测试组织确认。
- `docs/design/perf/model-perf-spec.md` — 将保存耗时计入 `forward_time_ns`、默认目录和通用 `save_tensor` API 语义与实现一致；当前规范中“保存耗时不计入计时”的旧表述必须修正。

### C. 调用链影响【必填】
- `ModelPerfBackend::LoadConfig()` → `ModelPerfBackend::Schedule()`：配置解析得到的保存策略只在 prefix 已完成的 query 轮命中；prefix chunk 分支不设置保存标志。
- `ModelPerfBackend::Schedule()` → `PlanningBatch` / `ScheduleOutput`：新增上下文跟随同一 frozen step 传给所有 DP/TP rank；普通 batch 的保存字段保持关闭。
- `ScheduleOutput::SerializeScheduleOutput()` → `ScheduleOutput::DeserializeScheduleOutput()` → `ModelExecutor::Forward()`：保存上下文跨 Engine/Executor 进程传递；需要保持序列化字段顺序两端一致。
- `ModelExecutor::Forward()` → `ModelInstance::SetModelPerfTensorSaveContext()` → `CommonModel::SetModelPerfTensorSaveContext()` → `ForwardingContext`：forward 开始前安装上下文，forward 返回后清理，避免下一步/下一请求串用。
- 模型 layer → `ForwardingContext::save_tensor()` → `ModelPerfTensorSaver`：调用点传入 `layer_name` 和 `tensor_name`；当前没有既有调用点，本计划只提供通用接口，不自动选择某个模型层。
- `ModelExecutor::Forward()` 的 timer 与 `DeviceSynchronize()`：保存器同步拷贝发生在 `forward_begin_ns` 与出口同步之间，故写盘前的同步拷贝耗时计入 forward 指标；若文件序列化在该调用内执行，也计入该指标。
- `ModelPerfBackend::Finalize()`：保持结果 JSON schema 不变；tensor 文件是额外产物，写盘失败通过 run 失败路径阻止成功退出。

### D. 数据兼容
- `ScheduleOutput` 新增字段只扩展 ModelPerf 控制面；两端同步升级时按字段默认值 `enabled=false` 处理，普通 serving 和未启用保存的输出行为不变。
- `model_perf_config.json` 的旧配置缺省 `save_tensor_at_n_round=0`、`save_tensor_format="txt"`、`saved_tensor_txt_elemt_size=10`；不迁移历史结果 JSON，不增加结果 JSON 字段。
- 有效配置快照补齐新增入口字段；默认保存目录由解析后的结果 JSON 路径推导，不作为用户配置字段写入。

### E. 测试要点【必填】
- 映射 T01：`save_tensor_at_n_round=0` 和字段缺省时，ModelPerfBackend 不创建 `saved_tensors`，调度字段关闭，结果 JSON 与默认 timing 行为不变。
- 映射 T02：构造 warmup + stat 多轮并在第 n 轮命中，检查 `ScheduleOutput` 仅该 query 轮启用保存上下文，prefix/warmup 未命中轮不启用；多个调用点文件互不覆盖。
- 映射 T03：prefix chunk 完成后再进入 query 轮，检查 prefix ScheduleOutput 不带保存上下文，命中 query 轮带上下文。
- 映射 T04：使用 host/device 的至少一种测试 tensor，验证 txt 文件包含 shape、dtype、四角 k×k 摘要，且每个 tensor 一个文件。
- 映射 T05：验证 SafeTensors 文件的 8-byte header length、JSON header 中 dtype/shape/data_offsets 和实际数据可被标准 reader 读取；未引入可用 writer 依赖时必须在设计/实现阶段明确依赖方案，不能写自定义近似格式冒充标准格式。
- 映射 T06：非法 n、n 超过任一 batch 总轮数、非法格式、`saved_tensor_txt_elemt_size=0`、启用保存但无 prefix 实算时构造失败且不提交 batch。
- 映射 T07：结果 JSON 父目录下默认 `saved_tensors` 创建成功；模拟目录不可创建/文件不可写/拷贝或序列化失败时 run 返回非 0，不生成 JSON-only 假成功。
- 映射 T08：ScheduleOutput round-trip 后各 rank 获得相同上下文；保存器按 rank 专属子目录或等价隔离布局写出，文件不互相覆盖。
- 补充：`ForwardingContext::save_tensor()` 无上下文时为空操作；启用时保存同步拷贝耗时应落在 `forward_time_ns` 计时区间内。

### F. 灰度回滚
- 灰度开关为 `save_tensor_at_n_round`；默认值 `0`，先仅在 ModelPerf 离线运行启用，不影响普通 serving。
- 发现保存器或序列化问题时将字段恢复为 `0` 或移除字段，回到既有 ModelPerf 路径；无需回滚 `ScheduleOutput` 的关闭字段兼容逻辑。

### G. 风险待办【必填，可为空】
- SafeTensors 写出依赖尚未在 C++ 构建依赖中确认；必须在实现前确定可用标准 writer 或实现完整标准格式 writer，避免生成不可读取文件。
- 保存器在模型 layer 调用期间同步拷贝并写盘，可能显著放大 `forward_time_ns`；该数字只能解释为开启保存时的测量值，不能与未保存 run 做直接性能回归。
- 高维 tensor 的 txt 二维矩阵视图尚未确定；在 `ai-go` 前需选定稳定规则，否则 T04 无法形成唯一断言。
- `ScheduleOutput` 为 Engine/Executor 二进制协议，新增字段若只改一端会导致后续字段错位；必须先通过 round-trip 测试再接入执行链。
- 当前未指定任何默认模型 layer/tensor 调用点；本需求完成后只有显式调用 `save_tensor()` 的模型代码会产生文件，需在后续模型变更中补调用点。

### Env 执行环境提示【必填，本项目新增】
- 本次改动能否在编码环境内做语法/类型级自检？能。可在现有 C++ 构建环境中编译 `batch_scheduler`、`runtime`、`executor`、`models` 目标，并运行配置解析、ScheduleOutput codec 和保存器单测；当前会话未执行编译。
- 是否涉及需要容器内才能验证的行为？是。真实 GPU device-to-host 同步拷贝、模型 layer forward、TP 多 rank 文件隔离和标准 SafeTensors reader 需要 CUDA/模型运行环境或等价 sandbox。
- 建议的验证范围（增量单测目标）：`model_perf_backend_test`、`schedule_output_test`、`model_perf_tensor_saver_test`（新增）、必要时 `model_runner_build_ahead_test` 的 forward timing 回归。
- 是否预判需要集成测试：是 + 需要验证真实 ModelPerf prefix→query 轮次、forward 计时包含同步保存和 TP rank 产物；建议自动化程度为“需人工触发 GPU sandbox，结果文件可自动检查”。
