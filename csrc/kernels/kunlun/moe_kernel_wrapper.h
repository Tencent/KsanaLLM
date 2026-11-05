/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "kernels/kunlun/basic_kernel_wrapper.h"

namespace ksana_llm {

// Template naming convention: see KUNLUN_TEMPLATE_NAMING.md for the shared glossary
// (T, TID, ...). This file additionally uses:
//   TS — score/scale dtype (softmax-topk output)
// (The .cpp also uses TI/TO and TWEIGHT internally; see the glossary.)

// ── MoE element-wise ops ─────────────────────────────────────────────────────

// sigmoid: y[i] = 1 / (1 + exp(-x[i]))
template <typename T>
int XpuSigmoid(xdnn::Context* ctx, const T* x, T* y, int64_t len);

// element-wise mul: z[i] = x[i] * y[i]
template <typename T>
int XpuMul(xdnn::Context* ctx, const T* x, const T* y, T* z, int64_t len);

// broadcast_mul: z = x * y with numpy-style broadcasting
// x_shape and y_shape define the broadcast semantics (e.g., [m,n] * [m,1])
template <typename T>
int XpuBroadcastMul(xdnn::Context* ctx, const T* x, const T* y, T* z, const std::vector<int64_t>& x_shape,
                    const std::vector<int64_t>& y_shape);

// ── MoE routing / dispatch ───────────────────────────────────────────────────

// moe_softmax_topk_norm: 路由 + TopK + 归一化 (Qwen3-MoE 等需要 norm)
// gating [m, expert_num] → topk_score [m, topk], topk_idx [m, topk],
// block_statistic [block_num * expert_num]
// TBIAS: correct_bias 元素类型，与算子新增模板参对齐，默认 float；wrapper 不使用 correct_bias。
template <typename T, typename TS, typename TID, typename TBIAS = float>
int XpuMoeSoftmaxTopkNorm(xdnn::Context* ctx, const T* gating, TS* topk_score, TID* topk_idx, int32_t* block_statistic,
                          int64_t m, int64_t expert_num, int64_t topk, int64_t block_num, bool stable = true);

// moe_softmax_topk: 路由 + TopK 不带归一化 (Qwen2-MoE 等不需要 norm)
template <typename T, typename TS, typename TID>
int XpuMoeSoftmaxTopk(xdnn::Context* ctx, const T* gating, TS* topk_score, TID* topk_idx, int32_t* block_statistic,
                      int64_t m, int64_t expert_num, int64_t topk, int64_t block_num);

// gen_block_statistic: 生成block统计信息
// topk_ids [m, topk] → block_statistic [block_num * expert_num]
template <typename TID>
int XpuGenBlockStatistic(xdnn::Context* ctx, const TID* topk_ids, int32_t* block_statistic, int64_t seq_num,
                         int64_t expert_num, int64_t topk, int64_t block_num);

// moe_ffn_pre_sorted: token排序/分发
// x [m, n], index [m, topk] → sorted_x [m*topk, n], moe_index [m*topk],
// expert_m [expert_num], sorted_tokens_num_lod [expert_num+1]
template <typename T, typename TID>
int XpuMoeFfnPreSorted(xdnn::Context* ctx, const T* x, const TID* index, const int32_t* block_statistic, T* sorted_x,
                       TID* moe_index, TID* expert_m, TID* sorted_tokens_num_lod, int64_t m, int64_t n,
                       int64_t expert_num, int64_t topk, int64_t block_num);

// swiglu: SiLU(gate) * up 融合激活
// x [m, 2*n] → z [m, n]  (turn=true 表示 x 的 layout 是 [gate|up] interleaved)
// `limit` > 0 enables the activation limit; `limit_mode` selects the gate side
// (0: post-silu, 1: gate = min(gate, limit), 2: gate = clamp(gate, -limit, limit)),
// while `up` is always clamped to [-limit, limit]. See infer_ops.h.
template <typename T>
int XpuSwiglu(xdnn::Context* ctx, const T* x, T* z, int64_t m, int64_t n, float limit = 0.0f, int limit_mode = 0);

// fast_swiglu: 使用 xdnn::fast_swiglu 优化版本 (对应 XSGL_FAST_SWIGLU=1)
// x [m, 2*n] → z [m, n]
template <typename T>
int XpuFastSwiglu(xdnn::Context* ctx, const T* x, T* z, int64_t m, int64_t n);

// fast_sigmoid: 快速 Sigmoid (对应 xsglang: sigmoid_sdnn, 用于 MoE gating scoring_func="sigmoid")
// x [len] → y [len]
template <typename T>
int XpuFastSigmoid(xdnn::Context* ctx, const T* x, T* y, int64_t len);

// moe_fused_gate_kimi_k2: Sigmoid + TopK 融合 gate (Kimi-K2.6 专用)
// 对应 xsglang: infer_ops::moe_fused_gate_kimi_k2
// flow: input + bias → sigmoid → topk → normalize (optional)
// input [m, num_experts], bias [num_experts] → topk_score [m, topk], topk_idx [m, topk]
// bias 按 FP32 传入：权重加载器统一把 e_score_correction_bias 存成 FP32，与激活 dtype 无关。
// 上游 moe_fused_gate_kimi_k2 的 TBIAS 是独立模板参数（默认 = TI），所以两者可以不同。
template <typename T, typename TS, typename TID>
int XpuMoeFusedGateKimiK2(xdnn::Context* ctx,
                          const T* input,     // [m, num_experts] gate logits
                          const float* bias,  // [num_experts] e_score_correction_bias (nullable, fp32)
                          TS* topk_score,     // [m, topk] output scores
                          TID* topk_idx,      // [m, topk] output indices
                          int64_t m, int64_t num_experts, int64_t topk, bool renormalize, float routed_scaling_factor,
                          int32_t* block_statistic,  // workspace [ncluster * num_experts] (nullable)
                          int64_t block_num);

// moe_sigmoid_topk_norm_fusion: Sigmoid + Group TopK + Norm (通用版本, 含 group 分组)
// 对应 xsglang: infer_ops::moe_sigmoid_topk_norm_fusion
template <typename T, typename TS, typename TID>
int XpuMoeSigmoidTopkNorm(xdnn::Context* ctx,
                          const T* input,            // [m, num_experts]
                          const float* bias,         // [num_experts] (nullable, fp32)
                          float scale,               // routed_scaling_factor
                          TS* topk_score,            // [m, topk]
                          TID* topk_idx,             // [m, topk]
                          int32_t* block_statistic,  // workspace (nullable)
                          int64_t m, int64_t num_experts, int64_t num_expert_group, int64_t topk_group, int64_t topk,
                          int64_t block_num);

// moe_topk_softplus_sqrt: DeepSeek-V4 的融合 gate（xsglang 走的就是这一个 op）
// 对应 xsglang: xflashinfer_ops.moe_topk_softplus_sqrt
// flow: score = sqrt(softplus(logits)) → topk → 按 topk 之和归一化 → × routed_scaling_factor
// 约束（SDK 头文件）：expert_num <= 512，且必须是 16 的倍数（<32 时除外）。
// correction_bias 在 topk 路径可为 nullptr；input_ids/tid2eid 只有 hash 路径用。
//
// bias_vl / image_mask（DeepSeek-V4.1 多模态）：image_mask 是 [num_rows] 的 int32 标记，
// 为真的行（image span 内的 token）改用 bias_vl 参与专家选择；bias_vl 与 correction_bias
// 同 dtype、同长度。两者都为空时行为与纯文本完全一致。
template <typename TI, typename TO, typename TID, typename TBIAS>
int XpuMoeTopkSoftplusSqrt(xdnn::Context* ctx,
                           const TI* x,                   // [num_rows, expert_num]
                           const TBIAS* correction_bias,  // [expert_num] or nullptr
                           TO* topk_score,                // [num_rows, topk]
                           TID* topk_index,               // [num_rows, topk]
                           int32_t* block_statistic,      // nullptr
                           int64_t num_rows, int64_t expert_num, int64_t topk, bool renormalize,
                           float routed_scaling_factor, int64_t block_num, int64_t shared_num, int64_t vocab_size,
                           const TBIAS* bias_vl = nullptr,        // [expert_num] or nullptr
                           const int32_t* image_mask = nullptr);  // [num_rows] or nullptr

// 逐 token 比较 input_ids 与 image_token_id，把结果写成 int32 标记供 gate 使用。
// 用于把 [num_rows] 的 token id 转成 moe_topk_softplus_sqrt 需要的 image_mask。
int XpuMoeImageMask(xpytorch::xpu::api::Context* xpuctx, xdnn::Context* ctx, const int32_t* input_ids,
                    int32_t* image_mask, int32_t image_token_id, int64_t num_tokens);

// moe_ffn_post_fusion: 加权求和还原
// expert_hidden [m*topk, n], moe_index [m*topk], topk_score [m, topk] → y [m, n]
template <typename T, typename TID>
int XpuMoeFfnPostFusion(xdnn::Context* ctx, const T* expert_hidden, const TID* moe_index, const T* topk_score, T* y,
                        int64_t m, int64_t n, int64_t topk);

// moe_ffn_post_fusion with float topk_score (不要求 score 与 data 类型一致)
// 内部自动处理 float → T 的 cast（对齐 xsglang 的 klx_fused_moe 逻辑）
// With shared_output, reuse the EP post-fusion kernel on the same sorted-row
// index layout, retaining the single-card score cast.
template <typename T, typename TID>
int XpuMoeFfnPostFusionF32Score(xdnn::Context* ctx, const T* expert_hidden, const TID* moe_index,
                                const float* topk_score, T* y, int64_t m, int64_t n, int64_t topk,
                                const T* shared_output = nullptr);

// moe_ffn_post_fusion consuming float topk_score WITHOUT casting it to T. moe_ffn_post_fusion's score
// dtype (TN) is a separate template parameter, so a (T, TID, TD=float, TN=float) instantiation exists
// for float/float16/bfloat16 — verified present in libapiinfer.so.
//
// Deliberately NOT folded into XpuMoeFfnPostFusionF32Score above: that one is shared by every Kunlun
// MoE model, so changing it would alter their numerics too. This entry point exists solely for
// gpt_moe (see KunlunMoeLayer), which keeps the routing weights in float and skips the cast.
template <typename T, typename TID>
int XpuMoeFfnPostFusionFloatScore(xdnn::Context* ctx, const T* expert_hidden, const TID* moe_index,
                                  const float* topk_score, T* y, int64_t m, int64_t n, int64_t topk,
                                  const T* shared_output = nullptr);

// ── xblas MoE FC wrapper ─────────────────────────────────────────────────────

// MoE FC fusion: 批量专家投影 (封装 xblas::moe_fc_fusion deprecated API)
// sorted_x [m*topk, k], weight [num_experts, n, k] (trans_b=true) → out [m*topk, n]
// sorted_tokens_ids = moe_index, sorted_tokens_num_lod 从 pre_sorted 获取
template <typename T, typename TID>
int XpuMoeFcFusion(xdnn::Context* ctx, const T* sorted_x, const T* weight, T* out, int64_t tokens, int64_t topk,
                   int64_t m_total, int64_t n, int64_t k, int64_t num_experts, const TID* sorted_tokens_ids,
                   const TID* sorted_tokens_num_lod);

// Same projection, bound to the current (non-deprecated) MoeDescV5 + MoeEpilogueV2 + NdScaleTensor
// entry that xsglang's MoE impls use — the deprecated MoeDesc + MoeEpilogue overload above has no
// xsglang coverage and mishandles a fused activation on bf16.
//
// apply_gelu: fold GELU into the FC1 epilogue (non-gated GELU only — FC1's output width must already
// be the expert intermediate size n = I). The caller then passes an activation buffer as `out` and
// skips the separate XpuGatedGelu call. Never set this for the gated SwiGLU path or for FC2.
//
// `out` MUST NOT alias `sorted_x` — the GEMM reads A and writes D, so overlapping them is a
// read-after-write hazard that shows up as non-deterministic results.
template <typename T, typename TID>
int XpuMoeFcFusionV5(xdnn::Context* ctx, const T* sorted_x, const T* weight, T* out, int64_t tokens, int64_t topk,
                     int64_t m_total, int64_t n, int64_t k, int64_t num_experts, const TID* sorted_tokens_ids,
                     const TID* sorted_tokens_num_lod, bool apply_gelu);

// ── EP (Expert Parallel) MoE wrappers ───────────────────────────────────────

// moe_ep_ffn_pre_sorted: EP-aware token sorting (BF16 path)
// Same as XpuMoeFfnPreSorted but accepts ep_size/ep_rank for expert-parallel dispatch.
// Wraps infer_ops::moe_ep_ffn_pre_sorted.
template <typename T, typename TID>
int XpuMoeEpFfnPreSorted(xdnn::Context* ctx, const T* x, const TID* index, const int32_t* block_statistic, T* sorted_x,
                         TID* moe_index, TID* expert_m, TID* sorted_tokens_num_lod, int64_t m, int64_t n,
                         int64_t expert_num, int64_t topk, int64_t block_num, int64_t ep_size, int64_t ep_rank);

// moe_ep_pre_sorted_quant2d: EP-aware fused sort + INT8 quantization (W4A8 path)
// Wraps infer_ops::moe_ep_pre_sorted_quant2d.
// x [m, n] + index [m, topk] → quanted_y [m*topk, n, int8] + quant_scale [m*topk]
template <typename T, typename TID>
int XpuMoeEpPreSortedQuant2d(xdnn::Context* ctx, const T* x, const TID* index, const int32_t* block_statistic,
                             int8_t* quanted_y, TID* moe_index, TID* expert_m, TID* sorted_tokens_num_lod,
                             float* quant_scale, int64_t m, int64_t n, int64_t expert_num, int64_t topk,
                             int64_t block_num, int64_t ep_size, int64_t ep_rank);

// W4A8 MoE FC fusion: INT4 weight × INT8 activation expert projection
// Wraps xblas::moe_fc_fusion with int4_wo_int8 GEMM type.
// input [m_total, k, int8], weight [num_experts, n, k, int4] → output [m_total, n, T]
// act_scale [m_total] = per-token activation scale, weight_scale = per-channel weight scale
template <typename T, typename TID>
int XpuMoeW4A8FcFusion(xdnn::Context* ctx, const int8_t* input, const void* weight, T* output, const float* act_scale,
                       const float* weight_scale, int64_t tokens, int64_t topk, int64_t m_total, int64_t n, int64_t k,
                       int64_t num_experts, const TID* sorted_tokens_ids, const TID* sorted_tokens_num_lod);

// INT8 (W8A8) MoE FC fusion — same contract as XpuMoeW4A8FcFusion but the weight is plain int8 rather
// than int4-packed-in-int8, so the GEMM runs int8 x int8.
// input [m_total, k, int8], weight [num_experts, n, k, int8] → output [m_total, n, T]
// act_scale [m_total] = per-token activation scale, weight_scale = per-output-channel weight scale
//
// Unlike XpuMoeW4A8FcFusion this is bound to the current MoeDescV5 + MoeEpilogueV2 + NdScaleTensor
// entry, because the SDK exports no int8 instantiation of the deprecated MoeDesc + MoeEpilogue
// overload (referencing one fails at load time with an undefined symbol). See the .cpp for the
// type choices, which mirror xsglang's use_int8_w8a8 path.
//
// apply_gelu: fold GELU into the FC1 epilogue (non-gated GELU only — FC1's output width must already
// be the expert intermediate size n = I). Same contract as XpuMoeFcFusionV5's flag: the caller passes
// an activation buffer as `output` and skips the separate XpuGatedGelu call. Never set it for FC2.
// Note this is a runtime field of MoeEpilogueV2, not a template argument, so it does not change which
// SDK symbol is requested.
template <typename T, typename TID>
int XpuMoeFcFusionInt8(xdnn::Context* ctx, const int8_t* input, const int8_t* weight, T* output, const float* act_scale,
                       const float* weight_scale, int64_t tokens, int64_t topk, int64_t m_total, int64_t n, int64_t k,
                       int64_t num_experts, const TID* sorted_tokens_ids, const TID* sorted_tokens_num_lod,
                       bool apply_gelu);

// (Per-row INT8 quantization of activations and weights is provided by XpuPerTokenQuantInt8 in
// quant_gemm_wrapper.h — the same infer_ops::quant2d call the INT8 paths here need.)
//
// The INT8 (W8A8) MoE switch itself lives in RuntimeConfig::enable_moe_int8 (yaml
// setting.global.enable_moe_int8, default off); the loader and KunlunMoeLayer read it from the
// runtime config they already hold, so no kernel-level accessor is needed here.)

// silu_and_mul_quant_unt: Fused SwiGLU + per-token INT8 quantization
// x [m, n] (where n = 2*ffn_hidden) → y [m, n/2, int8] + scale [m]
// limit>0 matches xsglang klx_fused_moe swiglu_limit and selects limit_mode=1 inside the wrapper:
// silu(min(gate, limit)) * clamp(up, -limit, limit) (no product clamp). fp16/bf16 both supported.
template <typename T>
int XpuSiluAndMulQuantUnt(xdnn::Context* ctx, const T* x, int8_t* y, float* scale, int64_t m, int64_t n, int64_t max_m,
                          const int32_t* recv_counts, float limit = 0.0f);

// moe_ep_ffn_post_fusion with float topk_score: EP-aware weighted reduce
// Optional shared_output is added in the same pass. The caller must establish
// its stream dependency before launching.
template <typename T, typename TID>
int XpuMoeEpFfnPostFusion(xdnn::Context* ctx, const T* expert_hidden, const TID* moe_index, const float* topk_score,
                          T* y, int64_t m, int64_t n, int64_t topk, const T* shared_output = nullptr);

}  // namespace ksana_llm
