---
spec_version: "1"
spec_type: change
id: "no-tapd-attn-path-perf-20260909"
status: draft
subdomain: models
cross_subdomains: []
complexity: L
work_type: perf
---

### A. 工作类型（work_type）【必填，先于目标】
`perf` — 性能优化（吞吐/时延/资源，默认不改对外语义）
（交叉动机只选主类型；次要动机写进 §B）

### B. 目标（goal）

> **rev6 范围扩展（2026-09-15 重写）**：本需求原范围为「KUNLUN attention 路径两项优化」（优化项02+03，2026-09-10 施工完成）。用户随后在同一分支 `kunlun-gptmoe-opt-0910` 上继续完成 3 项性能优化（add_norm 融合算子、embedding D2D 消除、lm_head/采样 gather 重构），要求把 spec 文档重写为覆盖分支全部实际改动。原两项保留为下述目标 1，新增目标 2/3/4。

实现 4 项前后向路径内存搬运 / 冗余计算消除的性能优化，全部不改对外语义（输出与改动前逐 token 一致）：

1. **目标 1 — KUNLUN attention 路径内存搬运消除（原优化项02+03）**
   - **优化项02 — FA lod device_ptr 下传**：`XpuFlashAttentionContext`（`attention_kernel_wrapper.cpp` fp16 模板 + bf16 特化）的 `VectorParam` 第三成员传 `nullptr`，导致 xfa kernel 内部 `to_xpu()` 每次 H2D；扩展签名传入 `ModelInput` 已有的设备镜像（`dp_prefill_q_offset_int32_tensor`），**每 prefill step 消除 2×L 次 kernel 内部 H2D（launch + 空泡）**。
   - **优化项03 — KV scatter use_cache 门控**：`FlashAttentionLayer::ForwardT`（KUNLUN）的 `XpuReshapeCachedKV` 无条件执行；接通已有 `flag_tensor` 链路按 `use_cache` 门控（对齐 NVIDIA `AttenVarlen` 行为），**use_cache=false 负载（max_new_tokens==1，如 reranker/embedding）消除 2×tokens×kv_dim×sizeof(T)×L 的无效随机写**。

2. **目标 2 — 引入 add_norm 融合算子（AddNormLayer 支持 LayerNorm，gpt_moe 接入融合路径）**
   gpt_moe 为 GPT 风格 mean-subtracting LayerNorm（pre/post attention 两处 + MoE residual add），原实现为分离的 `Add` + `Layernorm` 模块（TP>1 时 AllReduce 后另有独立 add）。目标：`AddNormLayer` 增加 `norm_type_`（RMSNORM 默认 / LAYERNORM）分派；KUNLUN 新增 `XpuFusedAddLayerNorm` wrapper（`infer_ops::fused_add_layer_norm` 后端）；恢复 LLM_kernels 中被静默的 `InvokeFusedAddLayerNorm` CUDA kernel 并接入 NVIDIA wrapper；`AddNorm` / `FusePreAttentionAddNorm` / `FusePostAttentionAddNorm` / `FusedAllReduceNormAdd` 构造函数透传 `norm_type_str`；gpt_moe 接入融合路径并做**跨层 residual handoff**（非首层把上层 MoE 输出折入 fused pre-attention add+norm，非末层 MoE residual add 延迟到下层），**消除每层 2 次独立 norm kernel + 若干 elementwise add kernel 的访存往返**。

3. **目标 3 — 消除 embedding + batch_shared 带来的 D2D 拷贝**
   `LookupEmbedding` 在 batch_shared 激活时，embedding lookup 先写满 `residual_buffer`（full 布局），再**全量 D2D 拷贝**到 `hidden_buffer_tensors_0`，然后 `GatherFirstDimLayer` 从 scratch dedup-gather 回 `residual_buffer`——中转拷贝纯冗余。目标：`EmbedTokensUseGpu`/`EmbedTokensUseCpu` 增加 `Tensor& emb_output` 出参（调用方持有：batch_shared 时指向 scratch，否则直接指向 `residual_buffer[0]`），embedding 直接写 scratch 再 dedup-gather，**消除一次 full 序列 × hidden_size 的 D2D 拷贝**。

4. **目标 4 — 消除 lm_head 的 D2D 拷贝 + GatherFirstDimLayer，dedup 布局贯穿到采样**
   `LmHead` 前的「恢复共享前缀」块（全量 D2D 拷贝 + `GatherFirstDimLayer(full_idx_from_shared)` 把 dedup 布局还原为 full）使共享前缀 token 在 lm_head_proj/softmax 阶段**每个共享者重复计算一次**。目标：删除该还原块，dedup 布局贯穿 lm_head/softmax（共享前缀只算一次）；共享前缀的概率行**后置到 `Sampler::CopyProbsOutput` 按行 gather**（自有位置读本请求连续行，共享位置从源请求行 gather）；配套执行期 logits 行数收缩（`own_logits_row_num`）与 fail-loud 守卫。**消除 full 序列 D2D 拷贝 + 共享前缀 ×(共享者数-1) 次的 lm_head_proj + softmax 冗余计算**。

**范围边界（历史决策，全部保留）**：
- 优化项01（BatchShared gather 前冗余 D2D 拷贝消除）原定移出本批待后续立项——**rev6 后由目标 3 + 目标 4 一并覆盖**（embed 侧与 lm_head 侧的 D2D 均已消除）。
- MLA use_cache 门控（原 rev4 回退）：CUDA MLA 路径不感知 `use_cache`（`csrc/layers/nvidia/flash_mla_attention_layer.cpp` 与 `csrc/modules/basic/flash_mla_attention.cpp` 均无 `flag_tensor`/`use_cache` 消费），Kunlun 单侧门控会造成平台间行为分叉，按平台对齐原则 MLA 保持无条件写入。若未来 CUDA MLA 接入 use_cache，Kunlun 再同步。
- `flash_attention_layer.cpp:175` 的 `StreamSynchronize` 移除（03 文档声明另行立项）。
- BatchShared 与 flexible cache（`min_flexible_cache_num>0`）互斥：flexible cache 会让 token 下标漂移，与 dedup 布局不自洽（静默显存踩踏），配置期告警并关闭 batch_shared；input-refit 冲突由 `PrepareBatchShared` 运行期断言兜底。
- BatchShared 仅支持 custom-logits 打分（"logits" 目标）；`transformer`/`layernorm` 中间层目标返回全序列 hidden states，与 dedup 布局不兼容，fail-loud 拒绝。
- Ascend 后端 `AddNormLayer` 仅支持 RMSNORM（两步 fallback 只接 ATB RMSNorm 算子），LAYERNORM 显式报错。

**优化对象**：KUNLUN/NVIDIA 前后向路径的内存搬运开销（kernel 内部小 H2D、无效 KV scatter 写、全量 D2D 中转、共享前缀重复 lm_head/softmax）与分离算子的访存往返（add_norm 融合）；**验证以「输出一致性回归 + 新增单测 + profiler 事件计数（H2D -2×L/step、reshape_and_cache 归零、D2D 拷贝归零、lm_head_proj/softmax 行数收缩）」为准**。

**一句话结论：以最小侵入（传参 / 门控 / 融合 / 布局后置四类既有模式复用）消除推理关键路径上六类已定位的冗余内存搬运与冗余计算，不改任何对外语义。**
