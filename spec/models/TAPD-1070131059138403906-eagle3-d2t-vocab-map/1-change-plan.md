# 1-change-plan — EAGLE3 draft d2t 词表映射（rev5：增补 Phase D default rope / Phase E draft KV ATB 路由 / Phase F 真机联调批次）

> rev2 变更：① 取消 kernel 新实例化（复用 `IndexSelect1D<int32_t,int32_t>` + reinterpret）；② `Eagle3DraftConfig` 只增 `draft_vocab_size` 单字段，判别式 `draft_vocab_size != vocab_size`；③ d2t/t2d 双存在校验 + embed 复用校验；④ `UpdateAfterForward` 改为成员 + run_mode 唯一开关（签名不变），参数层与 `nextn_lm_head_` 解耦。

### A. 问题分析与方案总述【必填】

- **问题分析**（代码层面细节，业务背景见 `0-clarification.md` §B）：
  1. `logits_tensor = [max_logits_num, vocab_size_pad_(target)]` 单一全局宽度（`forwarding_context.cpp:319-321, 356-357`）；`UpdateAfterForward`（`forwarding_context.cpp:463-467`）无条件用 target vocab 组装 cast 形状——draft lm_head（32000 列）走同一 cast 路径时布局错误
  2. `Sampler::PrepareDeviceLogitsAndParameter` 固定 `vocab_size_padded = batch_schedule_config_.max_vocab_size`（`sampler.cpp:704`）；topk kernel 按 `[bs, vocab_size_padded]` 紧凑布局从 `device_logits` 基址读取（`sampler.cpp:699-703`）
  3. `run_mode` 已传播至 `NewModelOutput::run_mode`（`model_executor.cpp:50-52`）；`UpdateBeforeForward` 本就接收 `RunMode`（`forwarding_context.h:115-116`）——ForwardingContext 感知 run_mode 的通道现成
  4. `ParseEagle3DraftConfig` 在配置解析期调用并绑定 `deepseek_v3_config->eagle3`（`schedule_config_parser.cpp:1201-1210`），先于 `ForwardingContext::Init`；`ModelSampler` 构造期可读 `env_->GetBaseModelConfig()`（`model_sampler.cpp:34`）——两处接线零新增机制
  5. Ksana verify 为逐 token 比较（`mtp_decoder_adapter_test.cpp:96-120`），draft 概率不参与，t2d 无运行时用途（仅加载期存在性校验）
- **方案总体思路**（用户已确认）：
  - **配置层**：`Eagle3DraftConfig` 仅新增 `draft_vocab_size`（uint32_t）。config.json 未读到 → 回退 = target `vocab_size`；判别式统一为 `draft_vocab_size != vocab_size`（不引入 has_token_map 类布尔位）
  - **加载层**：`draft_vocab_size != vocab_size` 时强制要求 d2t 与 t2d **同时存在**（d2t shape == `draft_vocab_size`，t2d shape == `vocab_size`），加载 d2t（差值构建 `hot_token_id[i] = d2t[i]+i`，单调递增 + 值 < vocab_size 校验，device 常驻 `dev_weights_map["eagle3.d2t.hot_token_id"]`），跳过 t2d；同时校验 draft **无 embed_tokens.weight 或其 shape 与主模型一致**（复用成立）；校验 draft lm_head 行数 == `draft_vocab_size`（头宽不变量）。`draft_vocab_size == vocab_size`（nvidia 版）：d2t/t2d 不应出现，出现即报错（保持现状语义，INV1）
  - **前向层**：`ForwardingContext::Init` 经 `base_cfg->eagle3`（非空且 `draft_vocab_size > 0`）初始化成员 `draft_vocab_size_` / `draft_vocab_size_pad_ = DivRoundUp(draft_vocab_size_, tp) × tp`；**禁 0**：eagle3 缺失或未配置时回退 = `vocab_size_`（非 EAGLE3 模型同此回退，行为零差异）。`UpdateBeforeForward` 落 `current_run_mode_` 成员；`UpdateAfterForward` 以 **run_mode 为唯一开关**读自身成员切换布局（`kMain` → target 维度；非 `kMain` → draft 维度），**签名不变、两处调用方零改动**。参数层（cast 布局）与权重层（`nextn_lm_head_` 选择，`common_model.cpp:810-814` 原样）**解耦**，一致性由不变量保证：非 kMain 路径的实际头宽必须 == `draft_vocab_size_`（MTP 复用 target 头 + 回退值相等 ✓；EAGLE3 由加载层 lm_head 行数校验 ✓）
  - **采样层**：`ModelSampler` 构造期从 `env_->GetBaseModelConfig()->eagle3` 读 `draft_vocab_size`（回退 vocab_size），连同 `DivRoundUp×tp` 传给 Sampler（构造参数或紧跟构造的 setter，不用跨组件接线）；`run_mode` 以**参数线程化**（非成员——规避 build-ahead 双槽异步竞态）经 `LaunchSampling → SamplingAndCalcLogprobs → PrepareDeviceLogitsAndParameter / SelectTopkTokens` 传递；draft step 的 `vocab_size_padded = draft_vocab_pad`；`SelectTopkTokens` 在 rank0 topk 后、TP 广播/D2H 前调**现有** `IndexSelect1D<int32_t, int32_t>`（`reinterpret_cast`，hot_token_id 值与 index 均 < 2^31，位模式安全）in-place 映射 `dev_out_tokens`
  - **token map 注入**：权重加载完成后、首次 forward 前，由模型侧 getter（按名查 `base_weight["eagle3.d2t.hot_token_id"]`）取 device tensor → `Sampler::SetDraftTokenMap(ptr, len)`；默认 nullptr = 禁用（无 d2t 时全路径与现状一致）

### B. 代码定位【必填】

**Phase A — 配置与权重加载（无依赖）**

- `csrc/configure/model_structures.h` — `Eagle3DraftConfig`（`:238-248`）新增唯一字段：`uint32_t draft_vocab_size = 0;`（0 = 未配置，语义在 parse 期回退为 vocab_size，之后恒 > 0）
- `csrc/models/eagle3/eagle3_draft_config.h` — `ParseEagle3DraftConfig`（`:112-190`）：新增解析 `draft_vocab_size`（json 缺省 → `parsed_config.vocab_size`）；保留 `vocab_size == target_vocab_size` 校验（embed 复用前提）；新增校验 `draft_vocab_size <= vocab_size`（BR6 前半：`draft_vocab_size != vocab_size` 由加载层结合 d2t 存在性判定）；日志行补 draft_vocab_size
- `csrc/models/eagle3/eagle3_draft_weight_loader.cpp` — `Load()` 重写 `:77-81` 硬拒绝：
  - `draft_vocab_size != vocab_size` 路径：要求 `d2t` 存在且 shape == `{draft_vocab_size}`、`t2d` 存在且 shape == `{vocab_size}`（缺失/形状不符 → 报错拒载 BR3）；`d2t` host 读出（int64）→ `hot_token_id[i] = d2t[i] + i` → 校验严格单调递增、全部值 < `vocab_size` → host uint32 → `MoveToDevice` → `dev_weights_map["eagle3.d2t.hot_token_id"]`；`t2d` 跳过 + INFO（INV7）
  - `draft_vocab_size == vocab_size` 路径：出现 `d2t`/`t2d` → 报错（全词表 draft 不应携带映射表）
  - embed 校验（两路径通用）：`embed_tokens.weight` 存在时 shape 必须 == `{vocab_size, hidden_size}`（与主模型一致 → 复用成立，跳过不加载）；不存在 → 直接跳过；shape 不符 → 报错
  - `lm_head.weight` 行数校验：`host_tensor.shape[0] == draft_vocab_size`（头宽不变量，不符报错）
- `csrc/models/eagle3/eagle3_draft_runtime.h` — 新增 getter `const Tensor* GetHotTokenId() const`（实现按名查 `base_weight`，加载后调用才有效；`Init()` 本身不改——它先于权重加载执行）

**Phase B — 前向布局（依赖 Phase A：draft_vocab_size 已入 config）**

- `csrc/models/base/forwarding_context.h` — 新增私有成员：`size_t draft_vocab_size_ = 0;`、`size_t draft_vocab_size_pad_ = 0;`、`RunMode current_run_mode_ = RunMode::kMain;`
- `csrc/models/base/forwarding_context.cpp` —
  - `Init`（`:312` 起，`vocab_size_pad_` 计算 `:319-321` 之后）：`base_cfg->eagle3 != nullptr && eagle3->draft_vocab_size > 0` → 取之；否则回退 `draft_vocab_size_ = vocab_size_`；`draft_vocab_size_pad_ = DivRoundUp(draft_vocab_size_, tp) × tp`；断言非 0
  - `UpdateBeforeForward`（签名已含 `RunMode`）：存 `current_run_mode_ = run_mode`
  - `UpdateAfterForward`（`:463-467`）：`current_run_mode_ != kMain` → `forward_shape = {logits_offset × draft_vocab_size_pad_ × sizeof(float), draft_vocab_size_, draft_vocab_size_pad_}`；`kMain` → 现状 target 三元组。**签名不变**（`common_model.cpp:315, :837` 两处调用零改动）
- `csrc/models/common/common_model.cpp` — **无改动**（cast 调用点 `:836-842` 透传 `fs`，布局语义由 UpdateAfterForward 内部决定；lm_head 选择 `:810-814` 原样）

**Phase C — 采样映射与注入（依赖 A/B）**

- `csrc/samplers/sampler.h` / `.cpp` —
  - 新增：`void SetDraftTokenMap(const uint32_t* dev_table, int64_t table_len)`（默认 nullptr=禁用）；`void SetDraftVocabPad(size_t draft_vocab_pad)`（默认 = 构造时的 `batch_scheduler_config_.max_vocab_size`，即回退等值）
  - `LaunchSampling` / `SamplingAndCalcLogprobs` / `PrepareDeviceLogitsAndParameter` / `SelectTopkTokens` 全链增加 `RunMode run_mode` **参数**（`sampler.h:29-41` 签名；不落成员，规避 build-ahead 双槽竞态）
  - `PrepareDeviceLogitsAndParameter`：`run_mode != kMain && draft_token_map_ != nullptr` 时 `vocab_size_padded = draft_vocab_pad_`（替换 `:704` 固定值；draft_vocab_pad_ 默认值 == 现值 → 非 d2t 场景零差异）
  - `SelectTopkTokens`（`:776-793`）：rank0 `topk_sampling_->Forward` 成功后，`run_mode != kMain && draft_token_map_ != nullptr` → `IndexSelect1D(reinterpret_cast<const int32_t*>(draft_token_map_), draft_token_map_len_, reinterpret_cast<const int32_t*>(dev_out_tokens), reinterpret_cast<int32_t*>(dev_out_tokens), bs, stream, device_ctx)`（in-place；`device_ctx` 仿 `WriteRing` 的 `GetXpuKernelCtxPtr`（`sampler.cpp:820`）；位于 TP 广播 `:784-791` 与 D2H `:919` 之前，INV6）
- `csrc/executor/model_sampler.cpp` / `.h` — 构造函数（`:16-38`）：读 `env_->GetBaseModelConfig()->eagle3`（非空且 `draft_vocab_size > 0`）→ `sampler_->SetDraftVocabPad(DivRoundUp(draft_vocab_size, tp) × tp)`（无 eagle3 不调用，保持默认）；`LaunchSampling(model_output)` 把 `model_output->run_mode` 传入 `sampler_->LaunchSampling`
- `csrc/models/deepseek_v3/deepseek_v3_model.cpp`（或经 `common_model.h` 基类）— 暴露 `GetEagle3HotTokenId()`：`eagle3_step_num > 0` 时按名查 `base_weight` 返回 tensor 指针（权重加载后有效）
- 装配处（`csrc/executor/model_runner.cpp` 或 Engine 初始化链中「模型权重加载完成」点，go 阶段定位精确函数）— `model_sampler->GetSampler()->SetDraftTokenMap(hot_token_id->GetPtr<uint32_t>(), draft_vocab_size)`；约束：发生在首次 forward 前
- `csrc/kernels/` — **零改动**（复用 `IndexSelect1D<int32_t, int32_t>` 既有实例化，`index_select_1d.cpp:27-28`）

### C. 调用链影响【必填】

- `ForwardingContext::UpdateAfterForward` — **签名不变**；调用方 `common_model.cpp:315, :837` 零改动（已全仓检索确认仅此两处）
- `ForwardingContext::UpdateBeforeForward` — 签名不变（增存成员）；既有调用方无感知
- `Sampler::LaunchSampling / SamplingAndCalcLogprobs / PrepareDeviceLogitsAndParameter / SelectTopkTokens` — 增加 run_mode 参数；调用方仅 `model_sampler.cpp`（`LaunchSampling` 对外签名不变，run_mode 从 `model_output->run_mode` 取），影响面封闭
- `ModelSampler` 构造 — 新增读 base config eagle3（构造期 config 已解析完成，`schedule_config_parser.cpp:1201` 先于 Engine/Executor 装配）
- `SetDraftTokenMap` 注入 — 调用方为模型加载完成后的装配点（唯一）；`GetEagle3HotTokenId` 调用方同点
- `nextn_lm_head_` 路径（`common_model.cpp:810-827`）— 无改动；AllGather 宽度自动跟随 lm_head 权重（32000），TP 部署为 T09 验证重点
- 不受影响：MTP 路径（`nextn_lm_head_ == nullptr` + `draft_vocab_size_` 回退相等，布局与头宽双零差异）；verify（逐 token 比较，输入已映射）；tokenizer/输出解码；CUDA 版 draft（`draft_vocab_size == vocab_size`，全路径现值）

### E. 测试要点【必填】

来自 `0-clarification.md` §G 逐条映射 + 本阶段补充：

- T01（unit）d2t 差值加载：loader_test——`draft_vocab_size=32000` 权重集，断言 `eagle3.d2t.hot_token_id` device 值 = `d2t[i]+i`、dtype=uint32
- T02（unit）d2t 校验拒载：loader_test 五组非法输入（d2t 缺失 / t2d 缺失 / d2t 长度≠draft_vocab_size / 非单调 / 值≥vocab_size）分别断言报错含原因
- T03（unit）t2d 跳过：loader_test d2t+t2d 齐备权重集，加载成功、t2d 不在 dev_weights_map
- T04（unit）零回归 + 等词表拒映射：loader_test vocab 相等权重集产物与改动前一致；该权重集额外塞入 d2t → 报错；config_test 补 `draft_vocab_size` 缺省回退 / 显式解析 / `> vocab_size` 拒绝三态
- T05（unit，rev2 调整）embed 与 lm_head 校验：loader_test——embed shape 与主模型不符 → 拒载；embed 一致 → 跳过且成功；lm_head 行数 ≠ draft_vocab_size → 拒载（复用 `IndexSelect1D<int32_t,int32_t>` 现有 kunlun_kernel_test 覆盖，不新增 kernel 用例）
- T06（unit）draft vocab 维度与映射：sampler 侧单测——注入 token map + run_mode=kNextN 断言 `vocab_size_padded == draft_vocab_pad`、kMain 仍为 max_vocab_size；映射调用点以 mock/int32 kernel 断言 in-place 输出 = hot_token_id[index]
- T07（unit）config 解析：`eagle3_draft_config_test.cpp` 扩展（见 T04 三态；含日志断言可选）
- T08（unit）`UpdateAfterForward` draft 语义：构造 ForwardingContext（eagle3 config 含 draft_vocab_size=32000），run_mode=kNextN forward 后断言 `forward_shape = {offset×draft_vocab_pad×4, 32000, draft_vocab_pad}`；kMain 断言 target 三元组；无 eagle3 config 时两种 run_mode 均为 target 三元组（回退零差异）
- T09（manual）昆仑真机 kimi-k2.6 EAGLE3：服务出 token、draft id ∈ hot_token_id 集合、接受率与基线同量级、TP>1 部署验证 rank 间采样一致；真机前人工 dump d2t 前 10 项复核差值语义
- 延期说明：clarify 版 T08 为 sandbox 端到端，细化为单测（T08）+ 真机（T09），无独立 sandbox 环境可用

### G. 风险待办【必填】

- **R1 draft step 的 `logits_offset` 连续性**：topk 紧凑布局要求 draft step 各 req 的 logits 行从基址 0 连续排布。`BuildModelInput(kNextN)` 每步重建理论上满足，未逐行验证——go 阶段核对；若存在非连续 offset（如与 prefill 混批），draft 采样读错行
- **R2 kunlun TP>1 draft 采样一致性**：CUDA 有 `ncclBroadcast` 保证一致；kunlun TP>1 等价机制为既有架构问题，本需求不扩大不修复，T09 按部署拓扑验证
- **R3 头宽不变量的静态保证**：解耦后「非 kMain 头宽 == `draft_vocab_size_`」不再由代码分支同源保证，靠加载层 lm_head 行数校验 + 回退值相等兜底——review 时核对校验确实覆盖所有非 kMain run_mode（kNextN/kDSpark 等）的模型组合
- **R4 d2t 真实语义未实测**：单调性校验 fail-fast 兜底；真机权重 dump 复核（T09 前置）
- **R5 token map 注入时序**：`GetEagle3HotTokenId` 依赖权重加载完成，注入点必须选在「加载后、首次 forward 前」的装配窗口；go 阶段定位精确 hook，若装配链无该窗口需在 ModelRunner 增补显式调用
- **R6 `SamplingDeviceParameter.vocab_size_padded` 的其它消费方**：`logits_softmax`（`sampler.cpp:765`）/ logprobs 路径共用该字段；draft step 理论上不走 logprobs（`logits_custom_length` 为 0），但 go 阶段需确认 draft 分支不会误触 logprobs/温度路径组合

### Env 执行环境提示【必填】

- 本次改动能否在编码环境内做语法/类型级自检？**不能**——编码侧 macOS 无 XPU 工具链与交叉编译环境，C++ 编译验证需容器
- 是否涉及需要容器内才能验证的行为？**是**——编译、全部单测（XPU runtime + FakeWeight device 语义）、真机 T09
- 建议的验证范围（增量单测目标）：`eagle3_draft_weight_loader_test`、`eagle3_draft_config_test`、`kunlun_kernel_test`（回归确认现有 int32 用例）、sampler draft vocab/映射单测、forwarding_context draft 布局单测（T08）、`forward_test`（回归）
- 是否预判需要集成测试？**是**——T09 真机推理（EAGLE3 端到端依赖 XPU + 真实权重）；自动化程度：**需人工触发、需人工判定结果**（接受率/输出质量无自动断言）

---

## Phase D — draft default rope 支持（rev3 增补，2026-09-20）

> 背景：kunlun 定制 draft 的 `rope_scaling: null`（rope_theta=1e6，max_position_embeddings=262144），与 cuda draft 的 yarn 不同。当前实现按 yarn 假设构建。

### D.0 调研结论（rev3）

- **频率公式无需改**：kunlun generic attention layer 已支持 default（`attention_layer.cpp:186-190` 朴素频率 else 分支；`:194-205` cache_mscale 仅 yarn 计算，default 恒 1.0）。draft 经 `CommonAttention` 走同一 Init 路径
- **attn_scale 无需改**：kunlun 的 draft MHA `attn_scale` 来自 `layer_info.attn_scale`（无人设置=0 → kernel 内默认 `1/√128`），mscale 从不进 attn_scale（只折进 yarn 的 cache_mscale）；default 时两处自然无 mscale。nvidia 路径的 `mscale×attn_factor`（`nvidia/attention_layer.cpp:117-122`）仅在 yarn 分支内。→ 列为 T09 真机验证项，非改动项
- **parse 端已就绪**：`"rope_scaling": null` → `contains` true + `is_object` false → 跳过 rope 块 → `type="default"`（struct 默认）；`rope_theta=1e6`、`max_position_embeddings=262144` 已正确读入
- **关键 bug——cache buffer 尺寸**：`eagle3_draft_runtime.cpp:34-39` `draft_positions = original_max_position_embeddings × factor` 是 yarn 专属公式（4096×64=262144 碰巧正确）；default 下 `original_max_position_embeddings`=8192（struct 默认）、factor=1.0 → **8192**，而 attention layer 按 `max_position_embeddings_`（=draft cfg 262144）填充 → **8192 尺寸 buffer 写 262144 行，越界写**

### D.1 改动点

- `csrc/models/eagle3/eagle3_draft_config.h` — `FillEagle3DraftModelConfig` 的 rope 校验放宽：`type == "yarn"` → `type == "yarn" || type == "default"`（报错文案同步）；其余传播字段（`rope_scaling_factor_config`/`max_position_embeddings`/`rope_theta` 原样，default 值已正确）
- `csrc/models/eagle3/eagle3_draft_runtime.cpp` — `Init` 的 `draft_positions` 按 type 分支：yarn 保持 `original_max_position_embeddings × factor`；default 用 `eagle3_config_.max_position_embeddings`（与 attention layer 填充长度一致）

### D.2 测试要点

- T10（unit）config：`eagle3_draft_config_test` 增 default 用例——rope_scaling 为 null/缺失时 `type=="default"`、`FillEagle3DraftModelConfig` 不抛（原 yarn-only 校验用例改为两态）
- T11（unit）runtime：`eagle3_draft_runtime_test` 增 default 用例——`cos_sin_cache_.shape == {head_dim, max_position_embeddings}`（对照现有 yarn 用例的 `{head_dim, original×factor}`）
- T09 扩展（manual）：default draft 真机出 token + 长序列（>8192 位置）不崩溃 + draft attn logit 尺度正常（验证 attn_scale 默认路径）

### D.3 风险备注

- **R7 kunlun plain-yarn cache_mscale 不读 `yarn_attention_factor`**（既有 gap，非本需求修复）：cuda draft（yarn, mscale=1/mscale_all_dim=1，HF 语义 attention_scaling=1.0）若在 kunlun 部署，cache 会被乘 `0.1·ln(64)+1≈1.4166`（`attention_layer.cpp:202-204` plain 公式），与 HF 不一致；本 Phase D 不触碰，若未来 cuda draft 需上 kunlun 再单独处理
- R8 default 下 `original_max_position_embeddings`=8192 struct 默认值成为死值——确认无其它消费方（`draft_positions` 改后仅 yarn 用它）

---

## Phase E — kunlun 侧 draft KV pool 的 ATB 路由（rev4 增补，2026-09-20）

> 背景：前一需求（4b6524a）的 draft KV 路由只做了 CUDA 段（modules 层 `#ifdef ENABLE_CUDA` 内 `use_draft_kv_pool_` 三路选择）；kunlun 段（ATB 协议）无路由，draft MHA 会读 target MLA 池（数据错乱）。前一需求 integration `not_run` 未暴露。

### E.0 调研结论（已定稿，含 Gate 0 裁决）

- **draft 页号派生**（`executor_infer_request.cpp:331-337`）：`page = (target块id − target池base_id) × 2`——无独立分配轨迹，注释明示 "same convention as ATB layer_num × 2"
- **draft 池布局 = `MhaBlockCacheLayout` 单层**：每块 [K 前半 | V 后半]，`draft_block_size = 2×t×h×d`
- **Gate 0 裁决（通过）**：`attn_backend_config.block_size = GetBlockCacheSize()`（parser:1415）→ ATB 池与 layout 同池；`v_base = base + block_size/2` + page×2 虚拟块号 + kernel 双基址连续寻址（`slot → [s/block_size, h, s%block_size, d]`）经数学推导**完全吻合**（K: pool+2b×t×h×d ✓ V: pool+(2b+1)×t×h×d ✓）——**无需改池布局、无需改 cuda builder**
- **draft 层只在 kNextN 跑**（`deepseek_v3_model.cpp:506-515`）→ ParseFromRequests 末尾按 run_mode 分派成立；kNextN 时 target ATB 值无消费者，draft 用独立 tensor 成员（避免交替复用的时序耦合）
- **判定条件**：`run_mode == kNextN && runtime_config_.eagle3_step_num > 0`（MTP/EAGLE3 互斥，`deepseek_v3_model.h:124`；判据与 cuda 侧 `attention_meta_creator.cpp:38` 一致）

### E.1 改动点

- `csrc/models/base/model_input.h/.cpp`：
  - 公共 helper `BuildAtbKvBaseTensors(...)`——从 `PrepareATBKVCache:946-961` 抽出 k/v base 构建（参数：池 base/块数×multiplier×layer_num/块字节/head 几何/输出 tensor），target 与 draft 共用（**target 行为零变化**，测试签名不动）
  - `PrepareATBDraftKVCache`：draft 版 ATB 输入——
    - `draft_k/v_cache_blocks_base`：ptr = `req->draft_block_base_addr` / `+draft_block_size_/2`，shape `{draft_pool_block_num×2, block_token_num, draft_kv_head_num_, draft_size_per_head_}`
    - `draft_layers_slot_mapping`（独立 tensor）：`slot = page × block_token_num + inner`（multi-token 按 skip_tokens；decode 取末块）
    - `draft_layers_block_table`（独立 tensor）：`[1][batch][max_blocks]`，值 = page id（`eagle3_draft_kv_page_ids` 直拷，无层偏移）
    - seq_len/attr/valid_batch：按需复刻（draft 上下文长度与 target 同一序列）
  - Init（draft layout 分支 `:142-148`）：缓存 `draft_kv_head_num_`（per-attn-tp）与 `draft_size_per_head_`（源自 `base_cfg_->eagle3`）
  - `ParseFromRequests:543-546`：分派 `kNextN && eagle3_step_num>0 → PrepareATBDraftKVCache`，否则原样
- `csrc/modules/basic/flash_attention.cpp` kunlun 段（`:181-182` 等）：`use_draft_kv_pool_` 路由四件（slot_mapping/block_table/k_base/v_base → draft 成员）
- `csrc/modules/basic/paged_attention.cpp` kunlun 段（`:187-190` 等）：同上

### E.2 测试要点

- T12（unit）`model_input_test` 增 draft 用例：kNextN + eagle3 config → draft k/v base shape `{2×draft_blocks, tokens, kv_heads, head_dim}`、slot = page×tokens+inner、block_table = page 直拷；kMain → 走 target（零回归）
- T13（unit）target 零回归：既有 PrepareATBKVCache 全部用例不改（helper 抽取后行为等价）
- T09 扩展（manual）：真机 draft KV 读写正确（draft attention 前后向数值正常 + 接受率）

### E.3 风险备注

- R9：draft 第一次 forward 的 skip_tokens 语义（kv_cached_token_num 基于 target 池状态）与 draft pool 实际写入的匹配——为前一需求实现语义（nvidia 同机制），本 Phase 只对齐 ATB 值；若真机发现 draft prefix KV 缺失，属前一需求问题另行处理
- R10：draft 的 XPU graph 钉宽/inpage addone/sig 增量缓存等 target 优化在 draft 版禁用（每步全量重建，量小）——后续性能优化项

---

## Phase F — 真机联调 bugfix 批次（rev5 增补补录，2026-09-21 ~ 09-30）

> 背景：Phase A-E 代码进入昆仑真机联调（kimi-k2.6 EAGLE3，TP 部署）后暴露一批运行时缺陷，均在计划外以 bugfix 提交闭环（git `c9dca623c..8d288933b`，含遗漏补记的 `e0aa44d01`）。本节为**事后归集的改动地图**，逐提交细节见 `2-coding-snapshot.md` revision 9；不改变 Phase A-E 设计语义，仅修正实现与补充运行时链路。

### F.1 改动归集（按主题）

- **权重加载**：KUNLUN 保持 HF [N,K] layout 不转置（qkv fusion / fc，trans_b=true）；`Eagle3DraftWeightView` 将 draft `model.layers.*` 权重名映射到 `eagle3.*` 命名空间
- **d2t 注入时序**（闭合 R5）：`LoadWeights` 在 weight-load IPC 上早于 `ModelSampler` 构造，直接注入被静默丢弃（接受率 0%）——改 `RegisterPostInitCallback` 延迟注入
- **TP 采样一致性**（闭合 R2）：sampler kunlun broadcast 将主模型采样 token 广播到所有 TP rank
- **logits 行布局**（闭合 R1）：kNextN 分支 `own_logits_row_num` / `logits_offset` 按 `ComputeExecutionSamplingTokenNum` 重建
- **verify 批 KV 写入**：每请求 q_seq_len（= draft_num+1）个 slot 全量重建（原单 slot 越界污染 target KV）；inpage addone 对 multi-token verify 禁用
- **DMA/kernel 竞态**：aux-hidden 三处热路径拷贝改 kernel-launch XpuCopy/XpuCopy2d（kunlun DMA 不与同 stream kernel 队列保序）；后统一提取为跨平台 `copy_layer`
- **draft attention 路由**：q_seq_len>1 走 FlashAttention（PagedAttention 不支持）；`paged_mla_attention_layer` 放开 q_seq_len=1 限制；新增 `concat_layer`（draft 链拼接）
- **aux/meta 隔离**：PD 分 batch forward 的 aux 取值与 meta 互覆问题（`Eagle3DraftRuntime` per-batch 隔离 + gather index builder 修正）
- **配置读取**：`eagle_aux_hidden_state_layer_ids` 接受 `"eagle_config"` 嵌套布局（Kimi-K2.6 实际格式）；plain-yarn `yarn_attention_factor` 覆盖默认公式（闭合 R7）
- **测试**：model_input / kunlun_attention（bs>1 & q_seq_len>1 MLA decode）/ w4a8 / eagle3 loader & runtime 单测批次补齐（T12 兑现）

### F.2 验证结论

真机单请求 draft_hit_rate 0% → ~42%（`f99f8b4ce` 实测记录）；编译与单测已在容器人工验证通过（明细见 `3-verify-report.md`）。
