---
spec_version: "1"
spec_type: change
id: "kunlun-cast-device-tensor-type"
status: draft
subdomain: models
cross_subdomains: []
complexity: M
work_type: refactor
---

> 复杂度：M — 单子域（models）。核心改动集中在 `CastDeviceTensorType`（两处实现）+ 一个昆仑 kernel 封装 + 少量调用点收敛；但被改的 `CastDeviceTensorType` 是被 ~15 个模型复用的基类函数，实际 blast radius 见 §B 末尾与 change-plan 风险节。

### A. 工作类型（work_type）【必填，先于目标】
`refactor` — 架构重构（结构/可维护性，默认行为不变）
（交叉动机只选主类型；本次次要动机——修复 qwen/qwen3_moe 在昆仑上的静默 no-op 隐患——写进 §B，不单独立为 bugfix。）

### B. 目标（goal）

当前 `CastDeviceTensorType`（权重加载期的设备张量类型互转）**没有对昆仑（`ENABLE_KUNLUN`）做适配**：真正的转换逻辑只在 `#ifdef ENABLE_CUDA` 内，昆仑构建下两处实现（`csrc/models/base/base_model_weight_loader.cpp:168` 与 `csrc/models/base/common_model_weight_loader.cpp:386`）都会在 `dtype == new_dtype` 早退后直接 `return Status()`，即**静默 no-op**。由此产生两个互相独立的问题：

- **问题一：各 loader 各自在 host 端手写转换，逻辑分散重复。** 昆仑上唯一做真实转换的 `deepseek_v3`（deepseek_v2 复用其 loader）在 `#ifdef ENABLE_KUNLUN` 下用逐元素 `static_cast<float>` 循环（遍历 `c10::BFloat16`/`c10::Half`）自行做 host 端 bf16/fp16→fp32 转换，散落在 3 处（`LoadW4A8KlxWeightScale` 571–681、`CreateW4A8KlxScales` 124–384、`e_score_correction_bias` 1242–1268），**无共享 helper、每处各写一遍**。
- **问题二：qwen / qwen3_moe 依赖 `CastDeviceTensorType`,在昆仑上是静默 no-op,存在潜在正确性隐患。** `qwen`（`qwen_weight_loader.cpp:320`）与 `qwen3_moe`（`qwen3_moe_weight_loader.cpp:424`，FP8 权重里 FP32 非量化权重本应转成 `weight_data_type`）都直接调用 `CastDeviceTensorType` 且**无 host 端兜底**——当 checkpoint dtype 与目标 dtype 不一致时，昆仑上权重会以错误 dtype 留在设备上（`qwen2_moe` 不做任何 dtype 转换,`#ifdef ENABLE_KUNLUN` 只处理 gate/up 布局顺序,不在本次隐患范围内）。

本次改动利用昆仑 kernel 层已实现的设备端 `XpuCast<TX,TY>`（`csrc/kernels/kunlun/basic_kernel_wrapper.cpp:118`，已覆盖 fp32/fp16/bf16 全部互转组合），为 `CastDeviceTensorType` 补上 `#ifdef ENABLE_KUNLUN` 分支（经一个昆仑 kernel 封装分派，处理 `float16`=`int16_t` 与 SDK `::float16` 的别名问题，模式对齐既有 `Permute`），使昆仑上该函数**真正生效**；随后把 `deepseek_v3` 中散落的 host 端转换收敛到统一的设备端路径，并消除 qwen/qwen3_moe 的静默 no-op 隐患。**统一昆仑权重 dtype 转换到 `CastDeviceTensorType` 单一路径，消除各 loader 各自手写 host 转换的重复与静默 no-op 隐患，且不改变现有 CUDA 行为与最终数值语义。**

blast radius 备注：`CastDeviceTensorType` 是 `BaseModelWeightLoader`/`CommonModelWeightLoader` 基类方法,被 csrc/models 下约 15 个模型 loader 直接或间接调用;补上昆仑分支后,这些模型在昆仑上的加载期类型转换行为都会从"静默不转"变为"真实转换"。收益是修复隐患,风险是需确认没有模型隐性依赖"昆仑上不转换"的旧行为(尤其 qwen 已移除的 fp32-forcing norm 块——见 change-plan)。
