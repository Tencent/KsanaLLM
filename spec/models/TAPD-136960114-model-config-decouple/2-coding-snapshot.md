## Summary Card【必读】
- 改动范围（implementation_scope）：`ModelConfig` → `BaseModelConfig` 继承体系 + `WeightInstance` → `BaseWeight` + 方案 C 止血（`= delete` 拷贝 + 判空）+ 死字段/命名/TODO 清理。共 4 笔 commit（`ac961358`/`f83e7cf2`/`a7254b6d`/`8e6e4895`），344 文件，+6028/-7771。受影响模块：`configure/`、`models/`（各模型 config/parser/weight）、`cache_manager/`、`layers/`、`modules/`、`engine/`、`executor/`、`samplers/`、`runtime/`。
- 调用链摘要（call_chain_summary）：`BaseModelConfig`（替代 `ModelConfig`）被 `cache_manager`（`CacheLayoutFactory`）、`engine`（`InferenceEngine`）、`executor`（`InferenceExecutor::LoadWeights`）、`layers`（`LayerCreationContext.base_cfg`）消费；`BaseWeight`（替代 `WeightInstance`）经 `InferenceExecutor::weight_` → `ModelRunner::model_weight_` → `ExecutorRuntime::model_weight_` → `ModelExecutor::model_weight_` → `ModelInstance::Forward` 传递。
- 兼容风险（compat_risks）：纯重构，对外行为/推理结果/精度不变。`BaseModelConfig` 已 `= delete` 拷贝（防子 config 裸指针悬空/切片），4 处裸指针解引用已判空加固（防漏绑崩溃）。
- 测试前置（test_prep）：CUDA 环境（单测需 GPU）；环境变量 `PYTHONPATH=/data/miniconda3/envs/env-3.10/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=0,1 SKIP_TEST_IF_MODEL_NOT_FOUND=1 SKIP_TEST_IF_INVALID_TRITON_VERSION=1`。
- 需回源（needs_reread）：`1-change-plan.md §B`（Phase A/B/C 改动点）、`0-clarification.md §B`（目标与行为不变意图）。

## Verification Handoff【必填】
- 本地自检能力：**有编译条件，已过编译**——`torch_serving`（exit=0）、`moe_layers_test`（exit=0）、`model_input_test`（exit=0）均编译通过；编译日志 `error:/undefined reference` 计数为 0。容器侧仍需独立重新编译（权威验证）。
- 增量单测范围（unit_test_targets）：
  - `moe_layers_test`（含 4 处拷贝重写的 `MoeLayerTest`/`CutlassGroupWint4Afp8MoeLayerOnlyTest`/`HpcPerTensorFp8MoeLayerTest`/`HpcBlockwiseFp8MoeLayerTest`）
  - `model_input_test`（含 `CopyBaseModelConfigFields` 路径）
  - `deepseek_v3_config_parser_test`（MLA/MoE/quant 绑定）
  - `deepseek_v4_config_parser_test`（dsv4_attn/mhc/dspark 绑定）
  - `qwen3_5_config_parser_test`（GDN 绑定）
  - `new_qwen2_moe_config_parser_test`（新增的字段完整性测试）
- 覆盖缺口对照（change-plan §E 逐条）：
  - §E「21 个 config_parser_test」→ 增量范围仅列核心 4 个，其余 17 个可在容器侧按需全量跑（`run_all_test.sh`）；
  - §E「端到端推理一致性（integration）」→ 未覆盖，需真实模型 + GPU，标记 `pending_integration_decision`。
- 是否需要集成测试：**是**（纯重构行为不变需真实模型推理对比），标注 `pending_integration_decision`（是否自动化未决）。
- 已知不确定项（供容器侧失败归因参考）：
  - 端到端推理一致性未验证——**不影响编译/单测**，但影响「纯重构行为不变」的最终证明；
  - 各 `config_parser_test` 依赖模型文件，若模型缺失会跳过（已设 `SKIP_TEST_IF_MODEL_NOT_FOUND=1`）。

## 修复历史
- revision 1（首次交接）：无修复历史。
