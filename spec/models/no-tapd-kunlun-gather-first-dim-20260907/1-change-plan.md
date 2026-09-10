### A. 问题分析与方案总述【必填】
- 问题分析：KUNLUN 后端 `GatherFirstDimLayer::Forward` 目前是 `csrc/layers/kunlun/unsupported_layers_stub.cpp:117-120` 里的 `KLLM_THROW` 桩，一旦 `ModelInput::IsBatchSharedActive()` 为真（batch 内存在可共享前缀），`common_attention.cpp` / `common_model.cpp` 就会调用该层并抛异常。BatchShared 的平台无关部分（`BatchSharedTrie` 前缀树、`shared_idx_from_full` / `full_idx_from_shared` 索引映射）已完成，只差 KUNLUN 的 gather 算子。
- 方案总体思路：`GatherFirstDim` 就是沿第 0 维按索引 gather 行（既能缩减 full→shared，也能扩展 shared→full）。KUNLUN 上已有**完全等价的现成实现** `AssembleTokensHiddenLayer`（`csrc/layers/kunlun/assemble_tokens_hiddens_layer.cpp`），它用 `XpuIndexSelect<T, TID>`（封装 `xpukernel::index_select`，axis=0）在设备上一次性完成同样的操作，且对 fp16/bf16/fp32 × int32/int64 都已显式实例化。因此**照搬该层模式**新建 `csrc/layers/kunlun/gather_first_dim_layer.cpp` 实现 `ForwardT<T>` + `Forward`，并从 stub 中删除对应桩即可。选此方案因为它与既有 KUNLUN 层同构、复用已验证的 kernel 封装、无需写新 XPU kernel。
- **无需在 `model_input` 预构建额外 meta**：`XpuIndexSelect` 只吃 O(1) 标量参数（`xshape={token_num, hidden}`、`index_len`、`axis`），与 CUDA 版一样在 forward 内由张量 shape 直接推出，**无 per-token for 循环**可从热路径下沉。索引张量 `shared_idx_from_full_tensor` / `full_idx_from_shared_tensor` 已在 `PrepareBatchShared`（`model_input.cpp:1296`）一次性构建并 H2D，本层直接消费，不新增/改动任何 model_input meta。
- **索引 dtype：直接用现有 `TYPE_INT32` 张量**（`model_input.cpp:231-232`），以最小改动为导向——`XpuIndexSelect<T, int32_t>` 已实例化，无需改 model_input、无需新建索引张量。与 assemble 层（int64）的唯一差别就是按 int32 取指针。

### B. 代码定位【必填】

**Phase A — 实现层（核心）**

- `csrc/layers/kunlun/gather_first_dim_layer.cpp`（**新建**）— 实现 KUNLUN 版 `GatherFirstDimLayer`：
  - `template <typename T> Status GatherFirstDimLayer::ForwardT(const Tensor& data, const Tensor& indices, Tensor& output)`：
    - `const int64_t token_num = data.shape[0]; const int64_t hidden = data.shape[1]; const int64_t gathered = indices.shape[0];`
    - 先发布 output 元数据：`output.shape = {gathered, hidden}; output.dtype = data.dtype;`（与 NVIDIA 版一致，错误路径也不留脏 shape）。
    - `if (gathered == 0) return Status();`
    - 取 XPU context：`auto* xpuctx = static_cast<xpukernel::Context*>(context_->device->ext->GetXpuKernelContext(context_->device->GetPrimaryComputeStream().Get()));`
    - 索引按 int32 取（对应现有 `model_input.cpp` 的 `TYPE_INT32` 张量，最小改动直接复用）：`const int32_t* idx = indices.GetPtr<int32_t>();`。加防御断言 `KLLM_CHECK_WITH_INFO(indices.dtype == TYPE_INT32, ...)`，上游若改索引类型会立即报错而非静默错算。
    - `int ret = XpuIndexSelect<T, int32_t>(xpuctx, data.GetPtr<T>(), idx, output.GetPtr<T>(), {token_num, hidden}, gathered, /*axis=*/0);`
    - `ret != 0` → `return Status(RET_RUNTIME_FAILED, "XpuIndexSelect failed in GatherFirstDimLayer.");`
  - `Status GatherFirstDimLayer::Forward(const Tensor* data, const Tensor* indices, Tensor* output, const LayerExecContext&)`：`DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *data, *indices, *output);`
  - include：`layers/gather_first_dim_layer.h`、`kernels/kunlun/basic_kernel_wrapper.h`；`namespace xpukernel = xpytorch::xpu::api;`（与 assemble 层一致）。

- `csrc/layers/kunlun/unsupported_layers_stub.cpp` — **删除** `GatherFirstDimLayer::Forward` 桩（第 117-120 行）及顶部对 `layers/gather_first_dim_layer.h` 的 include（第 16 行，若无其他桩使用它）。避免符号重复定义。

**参照物（不改动，仅对照）**
- `csrc/layers/kunlun/assemble_tokens_hiddens_layer.cpp` — 结构模板（Init/ForwardT/Forward + DISPATCH）。
- `csrc/layers/nvidia/gather_first_dim_layer.cpp` — 语义基准（空索引早退、output 元数据设置）。
- `csrc/kernels/kunlun/basic_kernel_wrapper.h:220` — `XpuIndexSelect` 声明；`.cpp:566` 实现 + 显式实例化（fp16/bf16/fp32 × int32/int64 均在）。

**Phase B — 单测（仅 layer 级；kernel 级已覆盖）**

- `csrc/layers/kunlun/kunlun_layer_test.cpp` — 新增 **layer 单测**：
  - `class TestableGatherFirstDimLayer : public GatherFirstDimLayer { void SetupForTest(ctx, dtype){ context_=ctx; rank_=0; inter_data_type_=dtype; } };`（照 `TestableAssembleTokensHiddenLayer`）。
  - include `layers/gather_first_dim_layer.h`。
  - 用例 `GatherFirstDimLayerTest`（覆盖 T01/T02/T03）：索引张量用 `TYPE_INT32`；构造 CPU 参考 `ref[i]=data[idx[i]]`，比对 `max_diff`（copy 操作应 ==0）；含重复索引（扩展）与空索引（early-return）子场景。
- **不新增 kernel 单测**：`XpuIndexSelect`（axis=0 的 2D gather）已由 `csrc/kernels/kunlun/kunlun_kernel_test.cpp:1026 IndexSelectTest` 覆盖（int64 索引）；本层 layer 单测再补 int32 索引路径即闭环，无需重复测 kernel。

### C. 调用链影响【必填】
- `GatherFirstDimLayer::Forward` — 调用方：
  - `csrc/modules/attention/common_attention.cpp:45,85`（attention 前后 restore/remove shared 前缀）；
  - `csrc/models/common/common_model.cpp:654,749`（embedding 后 remove、更新响应前 restore）；
  - `csrc/models/bge_reranker_minicpm/bge_reranker_minicpm_model.cpp:222`；
  - `csrc/modules/basic/gather_first_dim.cpp`（`GatherFirstDim` 模块封装）。
  这些调用点**不改**：接口签名 `Forward(const Tensor*, const Tensor*, Tensor*, const LayerExecContext&)` 不变，只是 KUNLUN 从「抛异常」变为「正确执行」。
- `unsupported_layers_stub.cpp` 删桩 — 需确认删除后无其他翻译单元依赖该处定义；`GatherFirstDimLayer` 的 vtable 由新 .cpp 提供，KUNLUN 编译（`file(GLOB_RECURSE csrc/layers/kunlun/*.cpp)`，`csrc/layers/CMakeLists.txt:54`）会自动纳入新文件，无需改 CMake。

### E. 测试要点【必填】
- T01 缩减：`data[16,32]`，`indices=[0,3,7,15,10]`(int32)，fp32/fp16/bf16 各跑一遍，`output[i]==data[indices[i]]`，`max_diff==0`，`output.shape=={5,32}`。（可二元判断）
- T02 扩展：`data[4,H]`，`indices=[0,1,2,0,1,3,0]`(int32，长度 7 > 4)，验证重复行被复制且顺序正确，`output.shape[0]==7`。
- T03 空索引：`indices.shape[0]==0` → `Forward` 返回 OK，`output.shape=={0,H}`，进程不崩、不调用 kernel。
- 断言：`indices.dtype==TYPE_INT32` 命中（若传非 int32 应触发断言，属防御性，unit 可选覆盖）。
- 编译级：`WITH_KUNLUN=ON` 下 `make torch_serving`（或对应 target）链接通过、无 `GatherFirstDimLayer::Forward` 重复符号。

### G. 风险待办【必填，可为空】
- 索引 dtype 假设：实现按 `TYPE_INT32` 硬取指针。若后续 `model_input` 改用 int64 索引，本层会读错偏移。缓解：加 `KLLM_CHECK_WITH_INFO(indices.dtype==TYPE_INT32,...)`，dtype 变更时会立即报错而非静默错算。（触发条件：上游改索引类型；影响范围：BatchShared 全部 KUNLUN 路径。）
- stub 删除遗漏：若只加新文件未删 stub，会出现 `GatherFirstDimLayer::Forward` 重复定义链接错误。缓解：Phase A 两步必须同 commit。
- output 容量（扩展场景）：本层只按 `indices.shape[0]` 写 output，不校验上层 buffer 是否够大；扩展时若上层 output buffer 小于 full 长度会越界。现有调用点 output 用 `hidden_buffer` / `residual_buffer`（按 max_token_num 分配），由上层保证，本层不额外分配。

### Env 执行环境提示【必填，本项目新增】
- 本次改动能否在编码环境内做语法/类型级自检？**部分能**——可静态审查 C++ 语法、接口匹配、`XpuIndexSelect` 实例化是否覆盖 `<T,int32_t>`（已覆盖）。但**无法在编码环境编译/链接**（需 XPU 工具链 `WITH_KUNLUN=ON`）。
- 是否涉及需要容器内才能验证的行为？**是**——编译（XPU 工具链）与单测执行（需 XPU 卡）都必须在带卡容器 `ai-verify` 阶段完成。
- 建议的验证范围（增量单测目标）：`kunlun_layer_test`（新增 `GatherFirstDimLayerTest`）；编译 target 为承载 KUNLUN 层的库（`torch_serving` / `layers` 目标）。
- 是否预判需要集成测试：**否**（算子层单测足以覆盖 gather 语义）；BatchShared 端到端属既有能力，若需可后续单独排期，本需求不含。
