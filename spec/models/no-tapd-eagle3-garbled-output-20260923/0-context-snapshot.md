# 0-context-snapshot — Eagle3 乱码修复与 W4AFP8 MoE 算子补生成

## 0. Summary Card【必读】
- 检索是否命中：部分命中；命中文档数：5（均为机制背景，无 Eagle3 专节；`eagle` 关键词 0 命中），另有 5 篇低相关度未列出（5.2 / 8 / 8.2 / 10.2 / 12.2）
- 关键结论数：5；待确认缺口数：3
- 最近一次更新阶段：clarify
- 非 ai_docs 参考（以代码为准）：`docs/design/speculative_decoding/kimi-k2-6-eagle3.md` §5.2/§6、`spec/models/no-tapd-kimi-k2-6-eagle3-20260820/`、`spec/main/no-tapd-dspark-own-logits-row-num-20260918/`

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/5. 执行器与采样解码.md` §3.2 — 相关原因：MtpForward 每步 `BuildModelInput(kNextN)` → Forward → Sampling — 结论摘要：采样用 `frozen_logits_offsets` 覆写 `SamplingRequest.logits_offset`；未提 `own_logits_row_num`。
- `ai_docs/code_wiki/5.1. 执行器流水线.md` L84-86 — 相关原因：`ReorderInferRequests` 与 `logits_offset` 重置 — 结论摘要：重排把多 token 请求排前，`BuildModelInput` 在重排后重置 `logits_offset`；未说明 kNextN 跳过重排的后果。
- `ai_docs/code_wiki/6.1. 缓存管理器与复用.md` L296-298 — 相关原因：唯一描述 `own_logits_row_num` 的文档 — 结论摘要：每请求占 `own_logits_row_num` 行、`logits_offset` 按它累加，`PrepareInputIds` 收尾断言登记行数 == Σ own_logits_row_num。
- `ai_docs/code_wiki/10. 模型权重加载.md` §5.2 — 相关原因：权重加载排查节 — 结论摘要：只覆盖 dtype / 量化配置 / weight_map 前缀 / 正则优先级，**未覆盖多模型共用权重表的同名覆盖**。
- `ai_docs/code_wiki/12.1. 配置体系与部署构建.md` L267 — 相关原因：Triton kernel 部署来源 — 结论摘要：`ksana_llm/triton_kernel_files/` 从 `KSANA_TRITON_KERNEL_PATH` 或 `~/.cache/KsanaLLM/triton_kernel_files` 拷贝。

## B. 关键结论（供 go 编码遵守）【必填】
- Draft 与 Target 共用 Target 的设备权重表：Draft 层权重一律以 `eagle3.model.layers.<kEagle3DraftLocalLayerIdx>.` 发布，不得写入任何 Target 同名键（依据代码与设计文档 §5.2，ai_docs 未覆盖）。
- 三种层号不可合并：逻辑层 `draft_layer_idx`=61 用于 aux 抓取和日志；本地层 `kEagle3DraftLocalLayerIdx`=0 用于模块构造和权重名；物理 Draft KV 层 0 用于单层 MHA pool。
- `own_logits_row_num` 为物理 logits 行数，`logits_offset` 按它紧凑累加，二者须与 Σ 断言（`model_input.cpp:1564-1569`）口径一致；跳过 `ReorderInferRequests` 的路径（kNextN）须自行重建，`MtpStateGuard` 不恢复这两个字段。
- Triton kernel 查找键含 BLOCK_SIZE_K 与 group_size，缺失时首次调用即抛错；creator 生成的 BLOCK_SIZE_K 必须与 `UpdateMoeWna16BlockConfig`（`moe_kernel_wrapper.cpp:107`，fp8 compute 时 `min(128, group_size)`）同式。
- 该 kernel 只在 `HAS_SM90 OR HAS_SM90A` 下生成，脚本 MD5 变化时触发重生成，设置 `DISABLE_GENERATE_TRITON_KERNEL` 则跳过（`fused_moe_gptq_int4_fp8_kernel/CMakeLists.txt`）。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- ② 可达性：!2070 提交说明称 kNextN 跳过重排故 `own_logits_row_num`=1；审查认为 kNextN 之前的 kMain 步已由重排写入主前向行数（带 draft token 的验证步 >1），且不会被复位 — 假设：重建有必要，至少无害 — 影响：若别处已置 1，② 只是防御性改动，design 需确认不与其它赋值冲突。
- 部署侧 kernel 缓存 — 假设：已部署环境需按新 creator 重新生成 group_size=32 的 kernel（MD5 变化会触发 CMake 重生成；也可单独跑 `tools/regen_triton_kernels.sh --only gptq_int4_fp8`） — 影响：缓存目录未刷新时仍会报 not pre-generated。
- 共享权重表同名覆盖无检测 — 假设：本次只靠 `eagle3.` 前缀隔离，不加覆盖断言 — 影响：今后新增 Draft / 辅助模型若复用 `model.layers.N.` 名仍会静默覆盖；建议 reflect 回流 ai_docs 10 §5.2。

## D. 供 review 核对的约束清单【必填，可为空】
- Draft 权重的发布与查找都不得改写 Target 权重表已有条目，关闭 Eagle3 的 Target-only 路径行为不变；单测 `PreservesTargetWeightsInSharedMap` 覆盖指针 / shape / 值不变。
- `Eagle3DraftWeight` 只重定向 `model.layers.<kEagle3DraftLocalLayerIdx>.` 前缀，其余名称原样转发，不复制权重。
- 61 / 0 / 0 层号语义保持：aux 抓取与日志仍用 `draft_layer_idx`，模块构造与权重名用 `kEagle3DraftLocalLayerIdx`，Draft KV 物理层为 0。
- kNextN 分支逐请求 `own_logits_row_num = ComputeExecutionSamplingTokenNum(req)`，`logits_offset` 自 0 紧凑累加，口径与 `ReorderInferRequests` 一致；不改变请求顺序，不影响 kMain / kDSpark 路径。
- creator 的 BLOCK_SIZE_K 公式与 `UpdateMoeWna16BlockConfig` 一致，两处 python 生成调用同时传参。
