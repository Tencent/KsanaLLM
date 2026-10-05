---
spec_version: "1"
spec_type: change
id: "138005386"
status: draft
subdomain: models
cross_subdomains: []
complexity: M
work_type: perf
---

> 复杂度：M — 单子域（models）。改动集中在两个权重加载函数的 KUNLUN 分支 + 一个 MLA attention layer 的 buffer 排布重构；无接口/状态机变更，数值语义不变（等位宽 cast 的 in-place bit 级等价已由单测背书）。

### A. 工作类型（work_type）【必填，先于目标】
`perf` — 性能优化（吞吐/时延/资源，默认不改对外语义）
（交叉动机只选主类型；次要动机——KUNLUN 权重加载路径与 CUDA 行为对齐——写进 §B，不单独立为 refactor。）

### B. 目标（goal）

前置事实：commit `8bd7c9766` 已用单测验证两类**等位宽** cast kernel 的 in-place（输入指针 == 输出指针）正确性——`XpuCast<bfloat16,float16>` / `XpuCast<float16,bfloat16>`（bf16↔fp16）与 `XpuBf16ToXbf16` / `XpuXbf16ToBf16`（bf16↔xbf16），均与 out-of-place golden 结果 bit-identical。本需求把该能力落到两条业务路径：

**需求 1 — 权重加载器 `CastDeviceTensorType`：KUNLUN 分支补 BF16↔FP16 in-place（对齐 CUDA）**
现状：`ENABLE_KUNLUN` 分支（`common_model_weight_loader.cpp:439`、`base_model_weight_loader.cpp:223`）对任何方向都先分配 `new_tensor` 再 `XpuCastDeviceTensor` out-of-place；而 `ENABLE_CUDA` 分支对 BF16↔FP16 早已 in-place（只改 `input_tensor.dtype`，kernel 输入输出同指针）。
目标：KUNLUN 分支同样在「`input_tensor.dtype` 与 `new_dtype` 均为 TYPE_BF16 或 TYPE_FP16」时走 in-place——不创建 `new_tensor`，`XpuCastDeviceTensor` 输入输出传相同指针，随后仅更新 `input_tensor.dtype`；FP32 相关方向（位宽不同，无法 in-place）保持 out-of-place。附带更新 `basic_kernel_wrapper.h/.cpp` 中 "always out-of-place (Kunlun has no in-place cast kernel)" 的过时注释。

**需求 2 — `FlashMlaAttentionLayer`（Kunlun）：xbf16 快速路径全链 in-place cast + 消除 workspace Region B**
现状：cast chain 3 处 `XpuBf16ToXbf16` 是 rotate 式 out-of-place 链（v→Region B back、k→reduce、q→hb1），2 处 `XpuXbf16ToBf16`（no-prefix 输出、deferred merge 输出）亦 out-of-place；o_new/o_prefix 存放 layer_workspace Region B（`2*max_step_token_num*H*v_head` 元素，`GetWorkspaceSize` 无条件计入）。
目标 buffer 排布（约束与方案，容量断言均已在代码验证）：
1. merge 不接受 in-place → o_new/o_prefix 不得占 hidden_buffer_0（hb0，最终 merge 输出位）；
2. hb0/hb1 容量 ≥ `max_step_token_num*H*(qk_nope+v_head)`（`forwarding_context.cpp:143-146` Kunlun 分支显式保证）；`qk_nope_head_dim == v_head_dim` 时单个 hb1 可同时承接 o_new+o_prefix（`2*total_q*H*v_head ≤ 2*max_step*H*v_head`）；
3. **o_new 与 o_prefix 均放 hidden_buffer_1（hb1）**：o_prefix 在前半（hb1 头部）、o_new 在后半，contiguous 相邻，供 fast path 一次 in-place cast；
4. self-attention 输入 q/k/v 尽量避开 hb1（防输出覆盖输入）；
5. 现状 `XpuDpskPrefillRotaryEmbedding` 输出 k→hb1、v→reduce_buffer，k 与 o_new 冲突。**调换 k/v 输出指向**：k→reduce_buffer（容量 ≥ `H*(qk_nope+qk_rope)`/token，`forwarding_context.cpp:121-136`），v→hb1 前半（占一半容量）；
6. 3 处 `XpuBf16ToXbf16` 改 in-place：q（q_nope_rope buffer 原地）、k（reduce_buffer 原地）、v（hb1 前半原地）——rotate 复用链整体消失；
7. no-prefix fast path：self-attention 直接输出 xbf16 到 hb0（output tensor），`XpuXbf16ToBf16` in-place 于 hb0 后返回；
8. prefix 路径：self-attn（with LSE）输出 o_new→hb1 后半；chunk 循环 cross-attn 输出 o_prefix→hb1 前半（v 已被全批 self-attn 消费，覆写安全）；deferred merge 前 `XpuXbf16ToBf16(hb1, hb1, 2*merge_elems)` 一次 in-place cast，随后 `XpuAttentionMergeState<bf16>`（o_new 后半 ⊕ o_prefix 前半）→ hb0；
9. `GetWorkspaceSize` 删除 Region B，workspace 仅保留 Region A（prefix pipeline 临时区）；
10. `ForwardMlaChunk` 的 `chunk_attn_q` 改从 q_nope_rope buffer 取（q_xbf16 因 in-place 原地留存，不再借道 hb1）；文件头部 buffer 排布注释同步重写。

**总结：消除 `FlashMlaAttentionLayer` workspace 的 Region B（每层省 `2*max_step_token_num*H*v_head` 个 2 字节元素），并使权重加载与 MLA xbf16 快速路径的全部等位宽 cast（BF16↔FP16、BF16↔XBF16）以 in-place 执行——省去临时 tensor 分配与 D2D 搬运，不改变最终数值语义。**

范围边界：不改 CUDA/Ascend 路径行为；不改 kernel wrapper 签名与 kernel 本体（只改调用侧与注释）；FP32 相关 cast 保持 out-of-place；decode/paged MLA 路径不在本次范围。
