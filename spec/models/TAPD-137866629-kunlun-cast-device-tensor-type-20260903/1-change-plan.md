### A. 问题分析与方案总述【必填】

- **问题分析（本阶段代码调研发现）**
  - `CastDeviceTensorType` 两处实现（`base_model_weight_loader.cpp:168` 与 `common_model_weight_loader.cpp:386`）**字节级相同**，CUDA 分支各写一份。
  - CUDA 分支并非全 out-of-place，而是**混合**：`fp32↔fp16`、`fp32↔bf16` 新建 `new_tensor` 后 `input_tensor = new_tensor`（out-of-place）；而 `bf16↔fp16` 是**原地**改 `dtype` + in-place kernel（`base:203-212`）。昆仑侧无 in-place cast kernel，故昆仑分支**一律 out-of-place**（含 bf16↔fp16），行为与 CUDA 在该组合上不同（见 §G 风险 2）。
  - 昆仑 `XpuCast<TX,TY>` 已用 **ksana_llm 的 `float16`/`bfloat16` typedef** 实例化（`basic_kernel_wrapper.cpp:122-130`），到 SDK `::float16`/`::bfloat16` 的 reinterpret 在 `XpuCast` 内部经 `xdnn_t`/`xcast` 完成 → **无需**像 `XdnnTranspose` 那样在 `ksana_llm` 命名空间外分派（**修正 `0-context-snapshot.md §B` 早前结论**）。
  - `XpuCast` 形参是 `xpukernel::Context*`（`xpytorch::xpu::api::Context*`），应经 `GetXpuKernelCtxPtr`（`device_context.h:45`）获取；**不是** `GetDeviceCtxPtr` 返回的 `xdnn::Context*`（那是 `Permute` 用的）。
  - deepseek_v3 现状：`PostProcessModelWeights` 中**已有 5 处** `CastDeviceTensorType` 调用（`446/482/541/550/556`），昆仑上现为 no-op；但因 scale 在 Load 阶段已被 host 强转 FP32，`if (dtype != TYPE_FP32)` 守卫跳过 → **当前恰好不出错**。真正的 host 转换散落在 `LoadW4A8KlxWeightScale`（`656-679` 简单 scale 分支、`586-654` kv_b 分支）与 `e_score_correction_bias`（`1242-1268`）。

- **方案总体思路**
  - 在**昆仑 kernel 层**新增一个 out-of-place dtype 分派自由函数（`ksana_llm` 命名空间内即可），按 `(src_dtype, dst_dtype)` switch 到对应 `XpuCast<TX,TY>`；返回 `int`（`0`=成功，`-1`=不支持组合），风格对齐既有 `Xpu*` 系列。
  - `base` 与 `common` 两处 `CastDeviceTensorType` 各加**完全相同**的 `#ifdef ENABLE_KUNLUN` 分支（镜像 CUDA 的两份重复，**不抽共享封装**）：新建目标 tensor → 取 `xpukernel` ctx → 调分派 → 返回非 0 则 `KLLM_THROW`（列出 dtype，不静默返回）→ `input_tensor = new_tensor`。**全部 out-of-place**。
  - deepseek_v3 只收敛 **2 处独立纯 cast**（`e_score` bias、简单 scale 分支）到「raw H2D + `CastDeviceTensorType`」；kv_b gather 融合分支、`*7`/`*127` 缩放与 int8 dequant **全部不动**；5 处已有 `CastDeviceTensorType` 调用随基类修复**自动生效**（这是"统一到单一路径"的主要收益）。

### B. 代码定位【必填】

> 分三阶段落地，依赖关系：**Phase A → Phase B → Phase C**（C 依赖 B 的基类分支真正生效）。

**Phase A — 昆仑 kernel 层 out-of-place 分派函数**
- `csrc/kernels/kunlun/basic_kernel_wrapper.h` — 声明分派函数（在既有 `XpuCast` 声明附近）：
  ```cpp
  // Out-of-place weight-load-time dtype cast. Dispatches (src_dtype, dst_dtype)
  // to XpuCast<TX,TY>. src/dst are device buffers of `len` elements.
  // Returns 0 on success, -1 for an unsupported dtype pair.
  int XpuCastDeviceTensor(xpukernel::Context* ctx, const void* src, DataType src_dtype,
                          void* dst, DataType dst_dtype, int64_t len);
  ```
  （需确认头部已可见 `DataType`；若无，`#include "utils/tensor.h"` 或 `device/device_types.h`。`xpukernel` 别名在本头已存在。）
- `csrc/kernels/kunlun/basic_kernel_wrapper.cpp` — 实现：对 `{TYPE_FP32, TYPE_FP16, TYPE_BF16}` 的有序对做 switch，命中调 `XpuCast<TX,TY>(ctx, static_cast<const TX*>(src), static_cast<TY*>(dst), len)`；`src_dtype==dst_dtype` 也可交由上层早退（上层已有 `dtype==new_dtype` 早退，分派内可不处理同类型或按需覆盖）；default `return -1`。仅覆盖 CUDA 分支支持的 3 组互转（6 个方向）。

**Phase B — base / common 两处 `CastDeviceTensorType` 加昆仑分支（依赖 A）**
- `csrc/models/base/base_model_weight_loader.cpp` — 在 `#ifdef ENABLE_CUDA ... #endif`（`178-216`）之后新增 `#ifdef ENABLE_KUNLUN ... #endif` 分支：
  ```cpp
  #ifdef ENABLE_KUNLUN
    Tensor new_tensor(MemoryLocation::LOCATION_DEVICE, new_dtype, input_tensor.shape);
    xpukernel::Context* ctx = static_cast<xpukernel::Context*>(
        GetXpuKernelCtxPtr(context_->device.get(), context_->device->GetMemoryManageStream()));
    int ret = XpuCastDeviceTensor(ctx, input_tensor.GetPtr<void>(), input_tensor.dtype,
                                  new_tensor.GetPtr<void>(), new_dtype, input_tensor.GetElementNumber());
    if (ret != 0) {
      KLLM_THROW(fmt::format("Unsupported tensor cast from type {} to {}", input_tensor.dtype, new_dtype));
    }
    input_tensor = new_tensor;
  #endif
  ```
- `csrc/models/base/common_model_weight_loader.cpp` — 在 `396-434` 后加**完全相同**分支（两份重复，对齐 CUDA 风格）。
- 两文件头部：新增
  ```cpp
  #ifdef ENABLE_KUNLUN
  #  include "kernels/kunlun/basic_kernel_wrapper.h"
  #endif
  ```
  并确认 `device/device_context.h`（`GetXpuKernelCtxPtr`）已包含（`base` 已 `#include "device/device_types.h"`，需补 `device_context.h`；`common` 同样核对）。

**Phase C — deepseek_v3 收敛（仅纯 cast，依赖 B）**
- `csrc/models/deepseek_v3/deepseek_v3_weight_loader.cpp:1242-1268`（`e_score_correction_bias`）— 删除 `#ifdef ENABLE_KUNLUN` 内的 host 逐元素 bf16/fp16→fp32 块，改为：按源 dtype `raw H2D` 到 device（复用 `1269-1272` 的 else 逻辑），随后 `CastDeviceTensorType(dev_tensor, TYPE_FP32, dev_rank)`。语义等价，去掉 c10 host 循环。
- `csrc/models/deepseek_v3/deepseek_v3_weight_loader.cpp:656-679`（`LoadW4A8KlxWeightScale` 简单 scale 分支）— 同法收敛：raw H2D 源 dtype → `CastDeviceTensorType(dev_tensor, TYPE_FP32, dev_rank)`；`else`（本就 FP32）分支保持不变。
- **明确不动**（写清边界，供 review 核对）：
  - `586-654` kv_b_proj 分支：host fp32 buffer 被 head-interleaved gather/split 复用（产出 full/nope/v_head/combined 4 个张量），cast 与 gather 融合，**非**独立 dtype 转换 → 不收敛。
  - `317-331`（int8 dequant `* old_scale` → bf16）、`370-372`（`*127`）、`456-458`（`*7`）、`494-496`（`*127`）：缩放/反量化，非 cast → 不动。
  - `446/482/541/550/556` 的 `CastDeviceTensorType` 调用：**不改代码**，随基类昆仑分支落地后由 no-op 变真实转换。

### C. 调用链影响【必填】
- `BaseModelWeightLoader::CastDeviceTensorType` — 被 `csrc/models` 下约 15 个模型 loader 直接/间接调用；`CommonModelWeightLoader::CastDeviceTensorType` — 由 qwen 等经 `common_weight_loader_->` 调用。补昆仑分支后，这些模型在昆仑上加载期类型转换由"静默不转"变"真实转换"。
- `csrc/models/qwen/qwen_weight_loader.cpp:320` — `common_weight_loader_->CastDeviceTensorType(...)`，**无 code 改动**；昆仑上由 no-op 变真实转换（修隐患）。
- `csrc/models/qwen3_moe/qwen3_moe_weight_loader.cpp:424` — `CastDeviceTensorType(...)`（FP8 checkpoint 中 FP32 非量化权重转 `weight_data_type`），**无 code 改动**；同上。
- `csrc/models/qwen2_moe/new_qwen2_moe_weight_loader.cpp:181-191` — 仅 gate/up 布局，无 dtype cast，**不在本次范围**。
- 需确认无模型隐性依赖"昆仑上不转换"旧行为（重点：qwen 已移除的 fp32-forcing norm 块——见 §G 风险 1）。

### E. 测试要点【必填】
- `XpuCastDeviceTensor` 单测：`fp32→fp16`、`fp16→fp32`、`fp32→bf16`、`bf16→fp32`、`fp16→bf16`、`bf16→fp16` 六个方向数值正确（与 host golden 对比，容差按 bf16/fp16 精度）；返回 `0`。
- `XpuCastDeviceTensor` 不支持组合（如任一端为 INT8）：返回 `-1`。
- `CastDeviceTensorType`（base/common）昆仑上 `fp32→fp16` 等真实改变 `input_tensor.dtype` 与设备数据；不支持组合触发 `KLLM_THROW`，**不静默返回**。
- deepseek_v3 收敛后：`e_score_correction_bias`、简单 scale 的 device FP32 数值与收敛前 host-cast **逐元素等价**；kv_b 分支、`*7`/`*127`、dequant 输出数值**零变化**。
- 回归：qwen / qwen3_moe 昆仑加载，checkpoint dtype ≠ 目标 dtype 时权重 dtype 被真实转换（不再以错误 dtype 留在设备）。

### G. 风险待办【必填】
- **[风险1] deepseek_v3 PostProcess `446/482` 由 no-op 变真实转换**：现状依赖 scale 在 Load 阶段已是 FP32 从而守卫跳过；收敛后（Phase C 让简单 scale 以源 dtype 落设备再转），或未来某路径 scale 非 FP32 到达 PostProcess，则真实 device cast 生效。若此前存在"scale 非 FP32 却被 `*127` 按 float 解释"的隐藏错误，会在此暴露 → 容器侧需核对被 `*127`/`*7` 处理的 scale 进入时确为 FP32。
- **[风险2] bf16↔fp16 out-of-place 与 CUDA in-place 差异**：昆仑分支对 bf16↔fp16 也新建 tensor 并 `input_tensor = new_tensor`，而 CUDA 是原地改 dtype。若某调用方缓存了旧 `input_tensor` 底层指针（而非使用传入引用被重写后的值），昆仑上会读到旧 buffer。需确认所有调用方均以"函数返回后的 `input_tensor` 引用"为准。
- **[风险3] context 类型误用**：`XpuCast` 需 `xpukernel::Context*`（`GetXpuKernelCtxPtr`）。若误用 `GetDeviceCtxPtr` 的 `xdnn::Context*`，即便能编过也可能 ABI/语义错。分派实现与调用点须统一用 `GetXpuKernelCtxPtr`。
- **[风险4] 收敛改动的编译隔离**：Phase C 收敛的 `e_score`/`scale` 代码须确认整体位于 `#ifdef ENABLE_KUNLUN` 内，不影响 CUDA/FP8 路径；新引入的 `CastDeviceTensorType` 调用在昆仑构建下才编译。

### Env 执行环境提示【必填】
- **本地能否自检**：仅能做语法/类型级人工审查；编码环境**无昆仑 XPU 与 xdnn/xpytorch SDK**，`ENABLE_KUNLUN` 分支**不能本地编译**（`XpuCast`/`xpukernel::Context` 仅在昆仑工具链下可见）。
- **需容器验证的行为**：昆仑构建编译 + 昆仑设备上 cast 数值正确性、deepseek_v3 加载等价性，均需昆仑容器。
- **建议增量单测目标**（供 `2-coding-snapshot.md`）：`XpuCastDeviceTensor` kernel 单测；`CastDeviceTensorType` 昆仑单测（base + common）；deepseek_v3 `e_score`/scale 加载等价性单测（如现有昆仑加载测试可挂载）。
- **是否预判集成测试**：是。建议 deepseek_v2 / qwen 昆仑端到端加载 + 推理 smoke，**需人工触发 + 人工判定结果**（无昆仑 CI 时）。
