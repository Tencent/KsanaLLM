---
spec_version: "1"
spec_type: change
id: "no-tapd-eagle3-garbled-output-20260923"
status: draft
subdomain: models
cross_subdomains: []
complexity: L
work_type: bugfix
---

# Eagle3 Draft 层号映射改动致开启 Eagle3 乱码 + W4AFP8 MoE 算子补生成 — 澄清共识

> 复杂度按「影响面模块/文件数」定为 L：涉及 Eagle3 Draft 权重（loader / 新增 `Eagle3DraftWeight` / runtime）、执行器 kNextN 采样行数（`model_builder.cpp`）、W4AFP8 MoE Triton kernel 生成脚本 3 个模块；子域数、改动性质、协作范围、兼容性均为 M。无 TAPD 关联单；修复代码已在工作区（基于 HEAD `8099bb14`，未提交），本文档记录其澄清共识。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）
（交叉动机只选主类型；次要动机写进 §B）

主动机：纠正 Draft 层号映射改动（61 → 本地 0）引入的「开启 Eagle3 即乱码」回归。次要动机「支持相关算子的生成」同属纠正运行时错误（kernel 未预生成），见 §B 问题③。

### B. 目标（goal）

同批次修三处问题，① 为主，②③ 随附：

**① 【主，已验证修复】开启 Eagle3 输出乱码**
- 修什么：commit `b98bdbb6`（"fix ptr"，2026-09-17，分支 `feature/kimi-k26-eagle3`，随 !1940 squash 合入 master 为 `4b6524a1`）把 Draft 层的构造层号由 `draft_layer_idx`（= Target 层数 61）改为 `kEagle3DraftLocalLayerIdx`（= 0），`Eagle3DraftWeightLoader` 发布权重的前缀随之由 `model.layers.61.` 变为 `model.layers.0.`。Draft 与 Target 共用 Target 的设备权重表，而 `model.layers.0.*` 正是 Target 第 0 层的权重名：Draft 权重写入时覆盖 Target 第 0 层的同名条目（norm / o_proj / MLP 等），Target 第 0 层前向读到的是 Draft 权重。
- 期望 vs 实际：期望开启 Eagle3 时输出与关闭时一样正常，Target 第 0 层权重不被改写，Draft 层绑定自己的权重；实际开启 Eagle3 必现乱码，关闭正常。
- 修复范围：Draft 层权重改存为 `eagle3.model.layers.0.*`（`eagle3_draft_weight_loader.cpp` 的 FuseQkv 名与 `layer_prefix`）；新增 `Eagle3DraftWeight`（`eagle3_draft_weight.{h,cpp}`）包装 Target 的 `BaseWeight`，只把 `model.layers.0.` 前缀的查询转到 `eagle3.` 名下，其余名称原样转发；`Eagle3DraftRuntime` 用该包装初始化 Draft 的 `LayerCreationContext`。不拷贝权重，不改 Target 权重表已有条目；逻辑层 61（aux 抓取 / 日志）、本地层 0、物理 Draft KV 层 0 的语义不变。

**② 【潜在，代码审查发现】kNextN 步 `own_logits_row_num` / `logits_offset` 未随采样行数重建**
- 修什么：`own_logits_row_num`（物理 logits 行数，`logits_offset` 按它累加）由 !2056（`40a089df`，在 Eagle3 合入之后）引入，只在 `ReorderInferRequests` 中重建；`RunMode::kNextN` 跳过该函数，`MtpStateGuard` 也不恢复这两个字段。kNextN 步的 `sampling_token_num` 已为 1，两字段却仍是主前向的行数与偏移。
- 期望 vs 实际：期望 kNextN 步每请求 `own_logits_row_num = ComputeExecutionSamplingTokenNum(req)`，`logits_offset` 按它紧凑累加，与 `model_input.cpp:1564-1569` 的 Σ 断言和 sampler 逐行寻址口径一致；实际未观察到症状，是对照 !2070（dspark 同类 bug）审查发现的。
- 修复范围：`model_builder.cpp` 的 kNextN 分支补上 `ReorderInferRequests` 中重建行数与偏移的那部分（不排序）。是否可达（!2070 提交说明称 kNextN 下该值为 1）留待 design 核实。

**③ 【算子，已重新生成并验证】group_size=32 的 W4AFP8 MoE Triton kernel 未预生成**
- 修什么：K2.6 的 INT4 MoE 权重（group_size=32）走 W4AFP8（fp8 compute）路径，运行时 `UpdateMoeWna16BlockConfig`（`moe_kernel_wrapper.cpp:107`）取 `block_size_k = min(128, group_size)` = 32，而 `fused_moe_gptq_int4_fp8_kernel_creator.sh` 固定生成 `BLOCK_SIZE_K 128`，查找键不命中。
- 期望 vs 实际：期望 group_size=32 能加载 kernel 并完成推理；实际首次调用时 triton_wrapper 抛 `Failed to load triton kernel json file … not pre-generated`（BLOCK_SIZE_K=32）。
- 修复范围：creator 按 `BK=$(( GS < 128 ? GS : 128 ))` 计算，两处 python 生成调用都改传 `--BLOCK_SIZE_K $BK`；候选组合（GROUP_SIZE 32/128 等）不变。

其余工作区改动：`model_builder.cpp` 纯格式调整（`const T &` → `const T&`、折行）；单测 `eagle3_draft_runtime_test.cpp`（断言 Draft 层绑定 `eagle3.*` 权重）与 `eagle3_draft_weight_loader_test.cpp`（新增 `PreservesTargetWeightsInSharedMap`）；设计文档 `docs/design/speculative_decoding/kimi-k2-6-eagle3.md` §5.2 层号契约、§6 状态恢复说明。

**现场依据**：
- 现象摘要：① 开启 Eagle3 输出乱码（结果错误，无 FATAL）；② 无实际症状；③ 运行时报错 `Failed to load triton kernel json file … not pre-generated`（报错原文与堆栈 `[待定]`）。
- 触发条件：Kimi-K2.6 · 8×H20 · TP8（与原 Eagle3 验收环境一致），开启 Eagle3（`eagle3_step_num` 取值 `[待定]`）；③ 另需 INT4 MoE group_size=32 走 W4AFP8 路径。回归引入点见 ①（`b98bdbb6` → !1940 `4b6524a1`）。
- 现场材料：① 开启即必现，打上修复后同环境输出正常；③ group_size=32 必现，按新脚本重新生成后能加载并完成推理。任务 / 实例号、乱码输出样例、③ 的完整日志均 `[待定]`（未归档，可复测补录）。
- 与已知模式的关系：ai_docs 未见同类（Eagle3 关键词 0 命中；共享权重表同名覆盖、kernel 未预生成均无排查条目）；② 与 !2070（dspark 未设置 `own_logits_row_num` 致 logits 越界）同类，都是 `sampling_token_num` 在 `ReorderInferRequests` 之外被改为 1，而 `own_logits_row_num` 没有同步。

**一句结论**：开启 Eagle3 时 Draft 层权重必须与 Target 第 0 层隔离（`eagle3.` 前缀 + 查找重定向，Target 权重表零改写），使输出恢复正常；kNextN 步的采样行数与偏移须与当步 `sampling_token_num` 一致；W4AFP8 MoE kernel 生成时的 BLOCK_SIZE_K 须与运行时 `min(128, group_size)` 一致。
