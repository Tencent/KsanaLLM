# 0-context-snapshot.md — TAPD-138005386 kunlun in-place cast

## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：3
- 关键结论数：9；待确认缺口数：2（1 项已由 design 调研落定）
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草】
- ai_docs/code_wiki/10.1. 加载流程与多格式.md — 相关原因：记录 `CastDeviceTensorType` 在加载链路中的角色（"FP32/FP16/BF16 在 CUDA 上互转"） — 结论摘要：本次 KUNLUN BF16↔FP16 in-place 落地后，该表述需在 reflect 阶段补 KUNLUN 语义（现描述未覆盖 KUNLUN 已支持的现状）
- ai_docs/code_wiki/8.2. 算子封装与硬件后端.md — 相关原因：XpuCast / XpuCastDeviceTensor 等 Kunlun kernel wrapper 的封装约定 — 结论摘要：wrapper 注释声称 "always out-of-place (Kunlun has no in-place cast kernel)"，与单测结论矛盾，需随本次改动更新
- ai_docs/modules.md — 相关原因：子域划分真源 — 结论摘要：本需求归 models 子域（csrc/models + csrc/layers + csrc/kernels）

## B. 关键结论（供 go 编码遵守）
1. in-place cast 仅限等位宽方向（bf16↔fp16、bf16↔xbf16，均 2 字节）；commit `8bd7c9766` 单测（`kunlun_kernel_test.cpp`、`kunlun_attention_kernel_test.cpp` 的 Xbf16CastInPlaceTest 等）已验证 in-place 与 out-of-place golden **bit-identical**
2. hb0/hb1 容量下界 = `max_step_token_num*H*(qk_nope+v_head)`，Kunlun 分支显式保证（`forwarding_context.cpp:143-146`）；reduce_buffer(shared_buffer) 容量下界 = `max_token_num*H*max(qk_nope+qk_rope, v_head)`（`forwarding_context.cpp:121-136`）——k 放 reduce、o_new+o_prefix 放 hb1 的容量前提成立
3. `XpuDpskPrefillRotaryEmbedding` 的 k/v 是两个独立输出指针（`attention_kernel_wrapper.h:108-112`），可直接调换指向（k→reduce_buffer、v→hb1 头部），kernel 无相邻性/顺序假设
4. q_nope_rope buffer（`mla_buffers.kv_lora_or_q_nope_rope_buffer`）行序为 [context | decode | absorb]：prefill 行 [0, dp_context_tokens)；decode 从 `skip_tokens=dp_context_tokens` 起读（`multihead_latent_attention.cpp:494-496`），absorb 的 w_uk_t bmm 只读尾部行（`:372-374`）——prefill 对 q 前 dp_context_tokens 行 in-place cast 不影响任何后续消费者
5. `XpuAttentionMergeState` 输入不得与输出重叠（用户提供的 kernel 约束）：o_new/o_prefix 必须位于 hb1，merge 输出 hb0
6. RoPE 之后 hb0（Step-1 kv 输入）即为死数据；cast chain 与 attention 全程不得写 hb0，直至最终输出（no-prefix self-attn 直接输出 / prefix merge 输出是仅有的两次写）
7. [design 补充] `XpuDpskPrefillRotaryEmbedding` 的 `kv_head_dim` 形参在调用侧传 `(qk_nope+v_head)/2`（`flash_mla_attention_layer.cpp:246`），kernel 的 k 输出宽 = `kv_head_dim+rot_dim`、v 输出宽 = `kv_head_dim`——该参数化本身要求 `qk_nope == v_head`，故「hb1 承接 o_new+o_prefix（需 `v_head ≤ qk_nope`）」在所有能走此 MLA prefill 路径的模型上恒成立，无需运行时校验（原缺口 C.2 落定）
8. [design 补充] fast path 开关 = YAML `setting.global.enable_fast_xbfp16_attn`（`attention_layer.cpp:114` / `multihead_latent_attention.cpp:87`），Kunlun-only、仅 bf16 模型开启；现网已有回归网 `kunlun_w4a8_layer_test.cpp` 的 `TestableFlashMlaAttentionLayer`（no-prefix Run2 fast 断言 output.dtype==BF16 + prefix Phase A golden 对比），改动后必须保持绿
9. [design 补充] `common_model_weight_loader_test.cpp:480-507`（CUDA 用例 5/6）已有「转换后指针不变」断言范式（`EXPECT_EQ(GetPtr<void>(), original_ptr)`），KUNLUN 新用例照抄该模式；该测试文件整体包在 `#ifdef ENABLE_CUDA` 内，KUNLUN 需放开编译路径或新建用例

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
1. `XpuFlashMlaAttention`/`XpuFlashMlaAttentionWithLse` 的输入（v，hb1 头部）与输出（o_new，hb1 后半）位于**同一 buffer 的不重叠区域**是否存在隐藏限制 — **已确认安全**（design 确认清单时用户明确：同 buffer 不重叠区域安全） — 仍由 `kunlun_w4a8_layer_test.cpp` fast golden 回归兜底
2. `attention_kernel_wrapper.h` 中 `XpuXbf16ToBf16` 注释 "out-of-place; in and out must NOT alias" 与单测结论（in-place bit-identical）矛盾 — **已确认注释过时**（用户确认），随本次改动一并修正
3. SDK init_te 在特定长度/对齐下的 alias 边界 — 用户决定**暂时不管**（已有 bit-identical 单测 + fast golden 覆盖）

## D. 供 review 核对的约束清单
1. 需求 1：仅 (BF16,FP16)/(FP16,BF16) 两个方向走 in-place；FP32 相关 3 个方向保持 `new_tensor` out-of-place；common/base 两处实现同步修改且行为一致
2. 需求 2：`GetWorkspaceSize` 返回值只含 Region A；`ForwardT`/`ForwardMlaChunk` 中不得残留 Region B 偏移引用
3. merge 的输入缓冲（o_new/o_prefix，hb1）与输出（hb0）必须位于不同 buffer；cast→merge 的读写序保持在同一 stream
4. q/k/v in-place cast 后原 buffer 内容即视为 xbf16：后续读取必须按 xbf16 reinterpret，不得残留 bf16 假设（尤其 q_nope_rope buffer 的 prefill 段）
5. self-attn 的 v 输入（hb1 头部）与 o_new 输出（hb1 后半）不得地址重叠；o_prefix（chunk 写 hb1 头部）必须发生在全批 self-attn 消费 v 之后
6. 注释同步：`flash_mla_attention_layer.cpp` 头部排布图、`GetWorkspaceSize` 注释、`attention_kernel_wrapper.h` XpuXbf16ToBf16/XpuBf16ToXbf16 注释、`basic_kernel_wrapper.h/.cpp` XpuCastDeviceTensor 注释、`flash_mla_attention.cpp`（module 层）引用 layer 排布的注释
7. 不改 CUDA/Ascend 路径、不改 kernel wrapper 函数签名（只改调用侧与注释）
8. [design 补充] `ForwardMlaChunk` 签名精简后不得残留 `k_workspace`/`v_workspace`/`o_new_ws` 传递；`chunk_attn_q` 统一从 `q_ptr` 取（fast/non-fast 同址）
9. [design 补充] no-prefix fast 路径把 xbf16 直接写入 hb0（output）前，必须确认 Step-1 kv 输入已被 RoPE 消费（hb0 在 Step 1 后即为死数据）
