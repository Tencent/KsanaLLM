# 0-context-snapshot — EAGLE3 draft 词表映射（d2t）

## 0. Summary Card【必读】
- 检索是否命中：是（间接相关）；ai_docs 直接命中 d2t/t2d/EAGLE3 词表映射：**0 篇**
- 关键结论数：14；待确认缺口数：2
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草】

- `ai_docs/code_wiki/5. 执行器与采样解码.md` — 相关原因：draft 多步循环（BuildModelInput(kNextN) → Forward → Sampling → draft_tokens）与 Sampler 管线全景 — 结论摘要：EAGLE3 draft 循环复用 MTP 同一执行器/采样管线，`SelectTopkTokens` 位于该管线内，是映射插入点所在
- `ai_docs/code_wiki/1.2. 核心特性与架构特点.md` — 相关原因：投机解码模块划分 — 结论摘要：speculative 运行时组件在 `csrc/runtime/speculative/`，模型侧在 `csrc/models/eagle3/`，均在 models 子域辐射范围
- （非 ai_docs，仓库设计文档）`docs/design/speculative_decoding/kimi-k2-6-eagle3.md` — 相关原因：前一需求（`no-tapd-kimi-k2-6-eagle3-20260820`，status=done）的完整 EAGLE3 设计 — 结论摘要：EAGLE3 主体（aux capture、draft KV pool、draft runtime、verify）已实现并验收；本需求仅补词表映射缺口，勿重复设计主体

## B. 关键结论（供 go 编码遵守）【必填】

- d2t 是**差值语义**：`hot_token_id[i] = d2t[i] + i`（xsglang `llama_eagle3.py:379-381` 注释 "d2t stores diffs between draft id and target id"）；`t2d` 在 xsglang 中被直接 `continue` 跳过（`:384-385`）
- xsglang 映射调用点：draft 每步 topk 之后 `topk_index = hot_token_id[topk_index]`（`eagle_worker_v2.py:353-354, 399-400`），即「draft 采样出 id → 立即映射回 target 空间」
- kunlun 定制版 draft **无 `embed_tokens` 权重**（复用 target embedding），lm_head 为 32000 行；Ksana 加载器已跳过 `embed_tokens.weight`（`eagle3_draft_weight_loader.cpp:97-99`），复用机制现成
- Ksana 现状两处硬拒绝：d2t/t2d 报错在 `eagle3_draft_weight_loader.cpp:77-81`；vocab 强制相等在 `eagle3_draft_config.h:131-135`（`ParseEagle3DraftConfig`）
- 映射 kernel：`IndexSelect1D` 已有 kunlun 实现（`csrc/kernels/kunlun/index_select_1d.cpp`，包 `XpuIndexSelect`，int32/int64 实例化齐），需补 `uint32_t,uint32_t` 实例化；kernel 为位拷贝语义，uint32 与 int32 值域 < 2^31 可安全 reinterpret；支持 output alias index（in-place）
- draft 采样走共用 `Sampler::SelectTopkTokens`（`sampler.cpp:770-801`）：`topk_sampling_->Forward()` 产出 `uint32_t* dev_out_tokens` → TP 广播（CUDA 路径）→ D2H（`sampler.cpp:919`）。**in-place 映射插入在 topk 之后、广播/D2H 之前**，与 `一念适配方案/kimi-k2.6/EAGLE3/IndexSelect1D.md` 的设计一致
- `SamplingDeviceParameter.vocab_size_padded` 当前固定为 `batch_schedule_config_.max_vocab_size`（`sampler.cpp:704`），draft 维度修复必改此赋值点（draft 分支用 32000）
- draft token 的消费链：`Eagle3Decoder::ExecuteForward`（`eagle3_decoder.cpp:104-125`）从 `sampling_result_tokens.back()`（host `std::vector<int>`）取 draft token 入链；映射若在 device 侧完成，D2H 后 host 侧已是 target 空间 id，该循环无需改动
- [design 补充] `logits_tensor` 由 `ForwardingContext::Init` 以 target `vocab_size_pad_` 单一宽度构建（`forwarding_context.cpp:319-321, 356-357`）；`UpdateAfterForward`（`:463-467`）无条件用 target vocab 组装 cast 形状——draft 紧凑布局改造的核心落点
- [design 补充] topk kernel 按 `[bs, vocab_size_padded]` 紧凑布局从 `device_logits` 基址读取（所有 req 共享同一基址，`sampler.cpp:699-703`）；draft 紧凑写入与此假设吻合
- [design 补充] `run_mode` 已由 `ModelExecutor::Forward` 传播至 `NewModelOutput::run_mode`（`model_executor.cpp:50-52`，注释明示为区分 spec-forward sampling）——采样侧 draft 感知通道现成
- [design 补充] TP>1 时 draft lm_head 分片输出经 `AllGather` 聚合（`common_model.cpp:824-827`），聚合宽度自动跟随权重宽；CUDA 路径 rank0 采样后 `ncclBroadcast`（`sampler.cpp:784-791`）保证一致，映射插在其前即满足 TP 一致（kunlun TP 一致性为既有机制，见 change-plan R2）

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】

- d2t 真实权重语义未实测 — 假设：差值语义（xsglang + IndexSelect1D.md 双源印证）— 影响：若为直接索引语义，加载期单调性校验拦截（fail-fast），修正一行即可，但需真实权重闭环
- ~~非 greedy verify 是否需 t2d~~ **已查实（design）**：Ksana verify 为逐 token 比较（`mtp_decoder_adapter_test.cpp:96-120`），draft 概率不参与，t2d 不需要
- ~~draft logits buffer 分配宽度~~ **已查实（design）**：`logits_tensor` 固定 `[max_logits_num, vocab_size_pad_(target)]` 宽（`forwarding_context.cpp:356`），单一全局宽度；draft 需按 `[bs, draft_vocab_pad]` 紧凑布局写入起始区域（`UpdateAfterForward` 按 run_mode 参数化）
- ~~hot_token_id → Sampler 的传递机制~~ **已定（design）**：`Sampler::SetDraftTokenMap(dev_ptr, len)` + `LaunchSampling` 增加 `RunMode` 参数（`model_output->run_mode` 传播通道现成，`model_executor.cpp:50-52`）
- [design 补充] draft step 的 `logits_offset` 连续性 — 假设：kNextN 每步重建 input，各 req offset 从 0 连续递增 — 影响：非连续则 topk 紧凑布局读错行（见 change-plan R1，go 阶段核对 `BuildModelInput` kNextN 路径）

## D. 供 review 核对的约束清单【必填】

- 映射调用必须在 rank0 采样完成后、采样结果广播 / D2H 拷贝之前（INV6）
- 无 d2t 权重路径不得有任何行为差异：不分配映射 buffer、不执行映射调用、日志不新增（INV1）
- d2t 校验（长度、单调递增、值 < target_vocab_size）失败必须 fail-fast 拒载（INV3）
- 映射 kernel 走 compute stream 异步，禁止 host 同步等待（性能约束 H）
- `XpuIndexSelect` uint32 实例化仅 kunlun 编译目标链接；多平台构建不得破坏（BR7）
- draft 采样 `vocab_size_padded` 必须来自 draft 配置而非 `batch_schedule_config_.max_vocab_size`（INV5）
- [design 补充] `UpdateAfterForward` 以 run_mode 为唯一开关读自身 `draft_vocab_size_/draft_vocab_size_pad_` 成员切换布局（rev2 定稿，签名不变）；参数层与 `nextn_lm_head_` 权重选择解耦，头宽一致性由加载层 lm_head 行数校验 + 回退值相等保证（rev2）
- [design 补充] `forward_shape` draft 语义必须为 `{offset×draft_vocab_pad×4, draft_vocab, draft_vocab_pad}`，`draft_vocab_pad = DivRoundUp(draft_vocab, tp)×tp` ~~与 sampler 侧 `SetDraftVocabPad` 使用同一公式~~ [stale：rev4 起 `SetDraftVocabPad`/`draft_vocab_pad_` 已删除，draft 词表宽度改由 `BatchSchedulerConfig::max_draft_vocab_size` 持有（engine/executor 填值点），sampler 全用未 pad 原始值]
- [design 补充] `SetDraftTokenMap` 注入必须发生在权重加载完成后、首次 forward 之前（装配窗口约束，change-plan R5）
- [design 补充] run_mode 在 Sampler 链路以参数线程化传递（非成员），规避 build-ahead 双槽异步竞态（rev2）
