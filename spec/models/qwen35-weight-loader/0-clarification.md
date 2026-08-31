---
spec_version: "1"
spec_type: change
id: "qwen35-weight-loader"
status: draft
subdomain: models
cross_subdomains: []
complexity: M
work_type: feature
---

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增能力/配置/对外行为）

### B. 目标（goal）
现状：Qwen3.5/3.6 dense + MoE（model_type `qwen3_5` / `qwen3_5_moe`）的配置解析与权重加载代码此前只在开发分支（refact/qwen35-cache）上，与 forward / cache 改动交织，master 上没有；master 上只有 GDN triton kernel（!2001）与 GDN 几何结构（`GdnConfig`），缺少能消费 HF checkpoint 的解析与装载通路。

目标：对标 Kimi-K3 接入模式（!1952），把**配置解析 + 权重加载**作为独立 MR 落到 master：`csrc/models/qwen3_5/`（config / config_parser / weight_loader + 测试）与 `csrc/models/qwen3_5_moe/`（同名配置与 loader，继承 dense 侧），加两个工厂注册（config parser factory / weight loader factory）、`model_config.h` 的 `GdnConfig` 结构、双管道 text_config 摊平（engine 启动路径 + model_loader 路径，含 quantization_config / vision_config 回填）、weight_map JSON ×2，以及单测（CPU config parser ×2 + weight loader 接线测试，GPU loader 测试走公开 `ProcessModelWeights` + `PostProcessModelWeights` 入口，无 SM90 门槛）。

**为 Qwen3.5/3.6 建立 config 解析 + 权重加载通路（含 block-FP8），供后续 forward MR 接入。**

### C. 非目标（non_goals）
- 不含模型 forward（`qwen3_5_model` / `qwen3_5_moe_model` / MTP layer——后续 MR）
- 不含 GDN 层基础设施（`gdn_common.h` / `gated_deltanet_layer` / `gdn_block_layout`）与 GDN prefix cache / mamba cache 生命周期（后续 MR；本 MR config 层不依赖 cache/layers）
- 不含 VLM plugin / openaiapi 服务化（后续 MR）
- 不含专家并行（EP）：qwen3.5 无 EP 语义（对比 kimi_k3 有 `dev_rank % expert_para_size`），本 MR 不做

### D. 影响面（impact_surface）
- `csrc/models/qwen3_5/`：`qwen3_5_config.h`（`Qwen3_5Config : QwenConfig` 继承复用 + `PrepareQwen3_5Attributes` 并入，独立 attributes.h 已删）、`qwen3_5_config_parser.{h,cpp}`（legacy + pytorch 双路径）、`qwen3_5_weight_loader.{h,cpp}`（含 StripLanguageModelPrefix / RemapMtpLayers 私有方法、BindFp8WeightScales protected 供 MoE 复用）+ 测试
- `csrc/models/qwen3_5_moe/`：`qwen3_5_moe_config.h`（`Qwen3_5MoeConfig : Qwen3_5Config`）、`qwen3_5_moe_config_parser.{h,cpp}`（继承 `Qwen3_5ConfigParser`，`CreateConfig` 虚工厂消除切片拷贝）、`qwen3_5_moe_weight_loader.{h,cpp}`（继承 `Qwen3_5WeightLoader`，`GetAttnTp` 虚方法统一 dense/MoE attn_tp 差异）+ 测试
- `csrc/configure/model_config.h`：`GdnConfig` 结构、`ModelConfig::norm_weight_shifted` 标记（kernel 侧 (1+w)，loader 直拷偏移权重）
- `csrc/configure/model_config_parser.cpp`、`csrc/model_loader/config_parser/pytorch_config_parser.cpp`：两条管道各自的 text_config 摊平；quantization_config / vision_config 回填；quant_method 缺失保护
- `csrc/models/base/model_arch.{h,cpp}`：`ARCH_QWEN3_5` / `ARCH_QWEN3_5_MOE` 枚举与映射
- `csrc/models/base/utils.h`：新增权重名匹配/替换通用工具（MatchMode / CheckWeightNameMatched / WeightNameReplace 等）
- `csrc/models/qwen/qwen_config.h`：`tie_word_embeddings` / `is_quant` 补 `= false` 默认值（`Qwen3_5Config : QwenConfig` 继承重构的配套）
- `csrc/models/common_moe/moe_config.h`（`PrepareQwen3_5MoeAttributes`）
- kernel 侧 `need_add_one` 批（norm 偏移语义从 loader +1 移到 kernel (1+w)，`norm_weight_shifted` 标记驱动）：
  - `3rdparty/LLM_kernels/csrc/kernels/nvidia/{layernorm,fused_add_norm}/layernorm.h`
  - `csrc/kernels/nvidia/{attention,basic}_kernel_wrapper.{h,cpp}`、`csrc/layers/{add_norm_layer,attention_layer,layernorm_layer}.h`、`csrc/layers/nvidia/{add_norm_layer,layernorm_layer,paged_attention_layer}.cpp`、`csrc/modules/basic/{add_norm,layernorm,paged_attention}.cpp`（`need_add_one = false` 默认参数 + flashinfer Gemma 分支 + layernorm Init 3 参数歧义修复）
- `csrc/model_loader/config_parser/model_config_parser_factory.cpp`、`csrc/model_loader/weight_loader/model_weight_loader_factory.cpp`（工厂注册）
- `csrc/models/CMakeLists.txt`（源 glob + 测试目标）
- `python/weight_map/qwen3_5_weight_map.json`、`python/weight_map/qwen3_5_moe_weight_map.json`

本次**不涉及**：forward 代码、cache/调度、triton kernel（已在 !2001 合入）。

### E. 行为不变量（invariants）
- dense / MoE 两套 config parser 解析同一 HF config schema 时字段语义一致；MoE 侧通过继承链（`Qwen3_5MoeConfig : Qwen3_5Config : QwenConfig`）保全 dense 全部字段，无切片拷贝丢成员
- loader 对 HF checkpoint 所有权重 key 均有处理（`language_model.` 前缀剥离 + MTP key remap + weight_map 重命名），无静默丢弃/未处理 key；未知 `layer_types` 条目与缺失 `quant_method` 显式报错，不静默放行
- 量化判定以权重实际 dtype（`TYPE_FP8_E4M3`）为权威源，不依赖可能被摊平丢弃的 quantization_config
- norm 权重直拷（不 +1 回写），偏移语义由 `norm_weight_shifted` 标记交给 kernel 侧 (1+w)；行为等价于旧 loader +1 路径（测试断言从 2.0 改为 1.0）
- 权重加载不触达 forward（本 MR 边界；`model_arch` 枚举已注册但无 forward 路径消费）

### F. 功能分支（functional_branches）
- VL wrapper 格式（`Qwen3_5MoeForConditionalGeneration`，顶层 `architectures` / `vision_config` / 内嵌 `text_config`）：摊平时回填 `quantization_config` / `vision_config`，`is_visual` 由 `contains("vision_config")` 决定（不再硬编码 false）
- 非 VL 纯文本格式（`Qwen3_5ForConditionalGeneration`，顶层即模型字段）：走原摊平路径，不误判视觉
- 缺失 `quantization_config` 整段：`contains()` 保护，正常解析（默认非量化）
- `quantization_config` 存在但缺 `quant_method`：返回 `RET_INVALID_ARGUMENT`（显式失败）
- 未知 `layer_type` 字符串：legacy 路径 `RET_INVALID_ARGUMENT`；engine 路径 `KLLM_THROW`（对齐 legacy 严格校验）
- MoE `num_shared_experts > 0` gate 控制共享专家启用（默认 1=真实值，真实 35B checkpoint 无此字段）
- 无 GPU / ENABLE_CUDA 未定义：loader 测试走 CPU 公开入口路径，不依赖 SM90

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: dense config parser 解析真实 35B checkpoint 格式（VL wrapper + text_config + quantization_config）
  expect: 字段正确、is_visual=true、quant_method 校验通过
  covers: E-invariant-2 / F-VL-wrapper
  check_type: unit
- id: T02
  scenario: MoE config parser 解析（继承字段保全 + MoE 专属字段 + 共享专家默认）
  expect: dense 字段与 MoE 字段并存，缺省值正确
  covers: E-invariant-1 / F-shared-experts
  check_type: unit
- id: T03
  scenario: quantization_config 缺 quant_method / 未知 layer_type
  expect: 返回错误（RET_INVALID_ARGUMENT / 抛异常），不静默放行
  covers: E-invariant-2 / F-quant-method-missing / F-unknown-layer-type
  check_type: unit
- id: T04
  scenario: weight loader 接线（factory 注册 → flatten → model_arch 映射 → loader 构造）
  expect: 全链路可达，dense/MoE 各自注册正确
  covers: E-invariant-5
  check_type: unit
- id: T05
  scenario: GPU weight loader（dense FA deinterleave + MoE expert 3D merge，公开 ProcessModelWeights 入口）
  expect: 权重装载正确，无 SM90 门槛
  covers: E-invariant-3
  check_type: unit
- id: T06
  scenario: norm 权重直拷后 kernel (1+w) 等价性
  expect: 测试断言 2.0 → 1.0（偏移权重直拷）
  covers: E-invariant-4
  check_type: unit

### H. 资源/硬件约束（resource_constraints）
- GPU loader 测试无 SM90 门槛：走公开 `ProcessModelWeights` + `PostProcessModelWeights` 入口，A10 CI 可跑，不依赖真实 checkpoint
- CPU config parser 测试保证 CI 基础覆盖；权重装载的 CUDA 调用一律走设备抽象层（MemcpyAsync 等），不裸调 CUDA API

### I. 回退方案（rollback）
- MR 级回退：revert 本 MR 即回到现状（master 已有 GDN kernel 不受影响）
- 无运行时开关：配置解析/权重加载为纯新增通路，不改变已有模型（llama/qwen/kimi 等）行为；唯一行为变更面是 `model_config.h` 的 `CountLinearAttnLayers` 字符串版删除（master 上无调用者，行为无回归）

### J. 风险备注（risk_notes）
- HF config schema 变体风险：VL wrapper / 非 wrapper / quantization_config 缺失等形态依赖 `contains()` 保护逐项覆盖，未覆盖的极端 schema（如嵌套多层 wrapper）仍可能解析失败——影响范围限于 Qwen3.5/3.6 加载
- attn_dp 语义假设：attn_dp 是除法关系（tp/attn_dp=attn_tp），dev_rank 恒 < tp_，无 EP 多实例——该假设已由全局上下文代码证实，但 220 实测（多卡真实 checkpoint）尚未跑（forward 未接入），存在残余不确定性
- `norm_weight_shifted` 标记为 ModelConfig 顶层新字段，若后续其它模型误置 true 会导致 norm 语义错位——已限定由 PrepareQwen3_5Attributes 独家设置

### K. 需要人确认的点（待确认清单）
- [x] [BLOCK] work_type=feature、子域=models、需求目录沿用 qwen35-weight-loader —— 已确认（2026-08-27）
- [x] [BLOCK] 需求内容以本 MR（feat/qwen35-weight-loader 分支）最终落地形式为准 —— 已确认（2026-08-27）
- [ ] [?] 是否需要在 ai-design 阶段补 1-change-plan.md（CI 仅检查 0-clarification + 4-reviews，不强制中间产物）—— 默认不补，由 MR 评审流程承担
