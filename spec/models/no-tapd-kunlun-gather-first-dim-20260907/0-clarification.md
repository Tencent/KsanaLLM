---
spec_version: "1"
spec_type: change
id: "no-tapd-kunlun-gather-first-dim-20260907"
status: draft
subdomain: models
cross_subdomains: []
complexity: M
work_type: feature
---

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（在 KUNLUN 后端补齐 `GatherFirstDimLayer`，使 BatchShared「batch 内前缀共享」能力可在 KUNLUN 上落地）

### B. 目标（goal）
KsanaLLM 已实现 BatchShared（batch 内多请求共享相同前缀，去重计算再展开）。其前缀树构建/查询（`BatchSharedTrie`）和索引映射（`ModelInput::shared_idx_from_full` / `full_idx_from_shared`）与硬件无关，NVIDIA / Ascend 均已支持；唯独 KUNLUN 后端的 `GatherFirstDimLayer::Forward` 目前是 `unsupported_layers_stub.cpp` 里的 `KLLM_THROW` 桩，导致一旦 `IsBatchSharedActive()` 为真就会抛异常。

`GatherFirstDim` 本质是沿第 0 维（token 维）按索引做 gather：既可**缩减**（full → shared，去重前缀）也可**扩展**（shared → full，展开还原），是一个纯 copy/select 操作。**目标是在 KUNLUN 上实现 `GatherFirstDimLayer::Forward`，用已有的 `xpukernel::index_select`（经 `XpuIndexSelect` 封装）落地，使 BatchShared 在 KUNLUN 后端可用，行为与 NVIDIA 实现对齐。**

### C. 非目标（non_goals）
- 不改动 BatchShared 的前缀树构建/查询逻辑（`BatchSharedTrie`）与索引映射计算（`ModelInput::PrepareBatchShared`）——它们与平台无关，已完成。
- 不新增/改动上层模型对 `GatherFirstDimLayer` 的调用点（`common_model.cpp` / `common_attention.cpp` / `bge_reranker_minicpm`）。
- 不做 KUNLUN 上 BatchShared 的端到端调度/精度调优，只补齐算子层能力。

### D. 影响面（impact_surface）
- `csrc/layers/kunlun/unsupported_layers_stub.cpp` — 当前 `GatherFirstDimLayer::Forward` 桩所在处，需迁出并实现。
- `csrc/layers/gather_first_dim_layer.h` — 层接口声明（`Forward` + `ForwardT`）。
- `csrc/kernels/kunlun/basic_kernel_wrapper.h` / `.cpp` — 已封装 `XpuIndexSelect`（对 fp16/bf16/fp32 × int32/int64 均已显式实例化）。
- `csrc/layers/kunlun/assemble_tokens_hiddens_layer.cpp` — 同后端已存在的等价实现（axis=0 的 index_select），作为直接参照。
- `csrc/models/base/model_input.cpp` / `.h` — 索引张量 `shared_idx_from_full_tensor` / `full_idx_from_shared_tensor` 定义（`TYPE_INT32`）。
- `csrc/layers/kunlun/kunlun_layer_test.cpp` — KUNLUN 层单测入口，新增本层用例。

### E. 行为不变量（invariants）
- 缩减场景：`output[i, :] = data[indices[i], :]`，对所有 `i ∈ [0, indices.shape[0])` 成立；`output.shape[0] == indices.shape[0]`。
- 扩展场景：同一 gather 语义（`indices` 可含重复值，允许一行被多次取出），`output.shape[0] == indices.shape[0]` 可大于 `data.shape[0]`。
- `output.shape[1] == data.shape[1]`，`output.dtype == data.dtype`；每行字节数 = `data` 单行字节数，逐行完整拷贝。
- `indices.shape[0] == 0` 时不启动 kernel，`output.shape` 置为 `{0, data.shape[1]}` 并成功返回（与 NVIDIA 实现一致）。
- 结果与 NVIDIA `GatherFirstDimLayer` 在相同输入下逐元素一致（copy 操作，无数值误差）。

### F. 功能分支（functional_branches）
- `gathered_token_num > 0`：调用 `XpuIndexSelect`（axis=0）。
- `gathered_token_num == 0`：早退，仅写 output 元数据。
- dtype 分派：fp16 / bf16 / fp32 经 `DISPATCH_BY_3_DTYPE`。
- 索引类型：索引张量为 `TYPE_INT32`（见 `model_input.cpp`），按 int32 走 `XpuIndexSelect<T, int32_t>`。
- 失败路径：`XpuIndexSelect` 返回非 0 → 返回 `RET_RUNTIME_FAILED`（不抛异常穿透）。

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: KUNLUN 上缩减 gather（indices 无重复，长度 < data.shape[0]），fp16/bf16/fp32
  expect: output 每行等于 data[indices[i]]，max_diff==0；shape=={len, hidden}
  covers: 缩减不变量、dtype 分支
  check_type: unit
- id: T02
  scenario: KUNLUN 上扩展 gather（indices 含重复值，长度 > data.shape[0]）
  expect: 重复索引对应行被正确复制多次；shape[0]==indices 长度
  covers: 扩展不变量、indices 可重复分支
  check_type: unit
- id: T03
  scenario: indices.shape[0] == 0
  expect: Forward 返回 OK，output.shape=={0, hidden}，不崩
  covers: 空索引早退分支
  check_type: unit

### H. 资源/硬件约束（resource_constraints）
- 仅在 `WITH_KUNLUN=ON` 编译；`XpuIndexSelect` 要求 `xpukernel::Context*`（经 `context_->device->ext->GetXpuKernelContext(stream)` 获取）。
- `xpukernel::index_select` 不支持原地（output 不能与 index 别名）；现有调用点 output 与 input/index 均为不同 buffer，满足约束。

### I. 回退方案（rollback）
- 若实现有问题，恢复 `unsupported_layers_stub.cpp` 中的 `KLLM_THROW` 桩即可回到「KUNLUN 不支持 BatchShared」状态；BatchShared 是否启用由上层调度（`IsBatchSharedActive`）决定，不影响非共享路径。

### J. 风险备注（risk_notes）
- 索引 dtype：现有索引张量是 `TYPE_INT32`（`model_input.cpp:231-232`），而同后端 `AssembleTokensHiddenLayer` 用 int64 索引。实现必须按 int32 取指针，若误用 int64 会读到错误偏移。需在 `ForwardT` 显式按 `int32_t` 处理，或读 `indices.dtype` 分派。
- `data.GetTotalBytes()/token_num` 求单行字节数的写法（NVIDIA 版）依赖 `data.shape[0]==token_num`；KUNLUN 版改用 `XpuIndexSelect(xshape={token_num, hidden})` 的语义即可，不必手算字节数，但要保证 `hidden = data.shape[1]` 传对。
- 扩展场景 output buffer 容量：output 行数可大于 data 行数，需确保上层分配的 output tensor 足够大（由上层保证，本层只按 `indices.shape[0]` 写）。

### K. 需要人确认的点（待确认清单，本项目沿用三级标记）
- [ ] [?] 索引 dtype 是否固定为 `TYPE_INT32`？（代码现状是 int32；若未来可能传 int64，是否需要 `DISPATCH` 索引类型？倾向：先只支持 int32，加断言）
- [ ] [AUTO?] 是否需要把实现放进独立文件 `csrc/layers/kunlun/gather_first_dim_layer.cpp`（而非塞回 stub）？倾向：是，与其他 KUNLUN 层同构，stub 里删除对应桩。
- [ ] [AUTO?] KUNLUN 单测能否在当前编码环境跑（需要 XPU 卡）？倾向：编码环境只做编译级自检，实跑在带卡容器。
