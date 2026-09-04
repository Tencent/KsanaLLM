## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：2（另有 3 篇低相关度未列出）
- 关键结论数：4；待确认缺口数：3（design 阶段 3 个全部关闭，见 §C）
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/10.1. 加载流程与多格式.md` §6 — 相关原因：直接描述 Host→Device 复制与类型转换通路 — 结论摘要：`CastDeviceTensorType` 被定位为"设备张量类型互转,FP32/FP16/BF16 在 CUDA 上互转（Ascend/Tops 暂不支持）",昆仑未列入支持矩阵,印证本次即补齐该空白。
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` — 相关原因：描述 kernels 统一 C++ 接口（cast/permute/trans_layout）与"上层只传 Tensor+Stream,按 backend 分派"的架构 — 结论摘要：`cast.h` 定义 `CastInplace`,各 backend（nvidia/ascend/zixiao/kunlun）各自实现;昆仑 `cast.cpp` 的 `CastInplace` 目前是 stub。本次遵循同一"统一接口 + backend 分派"模式。

## B. 关键结论（供 go 编码遵守）【必填】
- 昆仑设备端类型转换应走 kernel 层 `XpuCast<TX,TY>`（`csrc/kernels/kunlun/basic_kernel_wrapper.cpp:118`），它是**out-of-place**（x→y 独立 buffer），已实例化 fp32↔fp16、fp32↔bf16、fp16↔bf16 及同类型/整型组合;不要在 models 层手写逐元素 host 循环。
- `float16` 在 Ksana 里 `typedef` 为 `int16_t`。**`[design 修正]`**：`XpuCast` 已用 ksana `float16`/`bfloat16` typedef 实例化（`basic_kernel_wrapper.cpp:122-130`），到 SDK `::float16` 的 reinterpret 在其内部经 `xdnn_t`/`xcast` 完成 → **无需**像 `XdnnTranspose` 那样在命名空间外分派；分派函数可直接放在 `ksana_llm` 命名空间内，用 ksana 类型调 `XpuCast<TX,TY>`。
- **`[design 修正]`** `XpuCast` 形参是 `xpukernel::Context*`（`xpytorch::xpu::api::Context*`），须用 `GetXpuKernelCtxPtr(device, stream)`（`device_context.h:45`）获取；**不是** `GetDeviceCtxPtr` 的 `xdnn::Context*`（那是 `Permute` 用）。stream 用 `context_->device->GetMemoryManageStream()`。
- CUDA 分支（`#ifdef ENABLE_CUDA` 内的 `llm_kernels::nvidia::FloatToHalf` 等）与最终数值语义**必须保持不变**;本次只新增昆仑分支并收敛昆仑侧 host 转换,不动 CUDA/Ascend/Tops 行为。

## C. 待确认缺口（clarify 起草，design 已全部关闭）【必填】
- ~~缺口：`CastDeviceTensorType` 两处几乎相同的实现是否抽共享封装。~~ **`[design 关闭]`** 用户裁定：**不抽共享封装**，镜像 CUDA 的两份重复；共享的是 kernel 层分派函数 `XpuCastDeviceTensor`（类比 nvidia `FloatToHalf` 系列），非 models 层去重。两处都加**相同**昆仑分支。
- ~~缺口：`XpuCast` out-of-place vs CUDA bf16↔fp16 in-place。~~ **`[design 关闭]`** 昆仑无 in-place cast，**一律 out-of-place**（新建 tensor + `input_tensor=new_tensor`）；CUDA 实为**混合**（fp32↔16bit out-of-place、bf16↔fp16 in-place）。差异记入 change-plan §G 风险 2（调用方须用返回后的引用）。
- ~~缺口：deepseek_v3 host 转换夹带 `*7`/`*127`/dequant。~~ **`[design 关闭]`** 只收敛 2 处**独立纯 cast**（`e_score` 1242-1268、简单 scale 656-679）；kv_b gather 融合分支、`*7`/`*127`、int8 dequant **全部不动**；5 处已有 `CastDeviceTensorType` 调用随基类修复自动生效。

## D. 供 review 核对的约束清单【必填】
- CUDA / Ascend / Tops 三个后端的 `CastDeviceTensorType` 行为零改动（Ascend/Tops 仍 `KLLM_THROW`）。
- 昆仑分支覆盖的 dtype 组合与 CUDA 分支一致（fp32↔fp16、fp32↔bf16、fp16↔bf16）;不支持的组合仍 `KLLM_THROW`,不得静默返回。
- deepseek_v3 收敛后,昆仑上被收敛权重的最终 dtype 与数值与收敛前逐元素 host 转换等价（缩放/dequant 数值不变）。
- qwen / qwen3_moe 在昆仑上,checkpoint dtype ≠ 目标 dtype 时权重被真实转换,不再以错误 dtype 留在设备。
- 不引入 `float16`(int16_t) 与 SDK `::float16` 的隐式误用;分派点位于 `ksana_llm` 命名空间外或经显式 reinterpret_cast。

## E. 代码调研结果摘要【design 补充】
- 分派函数落点：`csrc/kernels/kunlun/basic_kernel_wrapper.{h,cpp}` 新增 `int XpuCastDeviceTensor(xpukernel::Context*, const void* src, DataType, void* dst, DataType, int64_t len)`，switch dtype 对 → `XpuCast<TX,TY>`，default 返回 `-1`（`ksana_llm` 命名空间内，无需 reinterpret）。
- 两处基类分支落点：`base_model_weight_loader.cpp:178-216` 之后、`common_model_weight_loader.cpp:396-434` 之后，各加**相同** `#ifdef ENABLE_KUNLUN` 分支（新建 tensor→取 `xpukernel` ctx→分派→非 0 `KLLM_THROW`→`input_tensor=new_tensor`）；两文件头补 `#ifdef ENABLE_KUNLUN #include "kernels/kunlun/basic_kernel_wrapper.h"` + `device/device_context.h`。
- deepseek_v3 收敛落点：`1242-1268`（e_score）、`656-679`（简单 scale）→ raw H2D + `CastDeviceTensorType`；`586-654`/`317-331`/`370-372`/`456-458`/`494-496` 不动；`446/482/541/550/556` 已有调用自动生效。
- 编码环境无昆仑 SDK → `ENABLE_KUNLUN` 分支不能本地编译，需容器验证（见 change-plan §Env）。
