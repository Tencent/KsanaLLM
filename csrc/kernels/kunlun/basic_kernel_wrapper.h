/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <xpu/kernel/cluster3_type.h>
#include <xpu/refactor/util/xtdk_xbf16.h>  // ::xbfloat16 (Kunlun "fast bf16" / InITTE 2-byte type)
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <cstdint>
#include <vector>

#include "device/device_types.h"

// ── Type traits ───────────────────────────────────────────────────────────────

// KsanaLLM: typedef int16_t float16; typedef uint16_t bfloat16.
// xdnn .so: struct ::float16 / ::bfloat16 from cluster3_type.h.
// Both are 2 bytes with identical memory layout → reinterpret_cast is safe.
using xdnn_fp16 = ::float16;
using xdnn_bf16 = ::bfloat16;

// xbfloat16 ("fast bf16" / InITTE): a Kunlun 2-byte type that shares bf16's
// storage size but uses a different value encoding and compute path.
// Unlike float16/bfloat16 — whose KsanaLLM storage types (int16_t / uint16_t)
// differ from the xdnn structs and therefore need an XdnnType mapping — we use
// the SDK struct ::xbfloat16 itself as the template selector. It is a DISTINCT
// C++ type from ksana_llm::bfloat16 (which is uint16_t), so explicit template
// instantiations keyed on it do not collide, and XdnnType's primary template
// already maps it to itself (xdnn_t<xbfloat16_t> == ::xbfloat16) — no
// specialization needed. Wrappers only pass pointers via reinterpret_cast, so
// the struct's host float ctor / operator float() is never invoked on device.
using xbfloat16_t = ::xbfloat16;

template <typename T>
struct XdnnType {
  using type = T;
};
template <>
struct XdnnType<ksana_llm::float16> {
  using type = xdnn_fp16;
};
template <>
struct XdnnType<ksana_llm::bfloat16> {
  using type = xdnn_bf16;
};

template <typename T>
using xdnn_t = typename XdnnType<T>::type;

template <typename T>
const xdnn_t<T>* xcast(const T* p) {
  return reinterpret_cast<const xdnn_t<T>*>(p);
}

template <typename T>
xdnn_t<T>* xcast_m(T* p) {
  return reinterpret_cast<xdnn_t<T>*>(p);
}

// ── XdnnContext ───────────────────────────────────────────────────────────────

// Forward-declare xpytorch::xpu::api::Context for the bridge — avoids leaking
// xpytorch headers to every translation unit that includes this header.
// MUST be at global scope: xpytorch headers define this type in ::xpytorch, not
// ksana_llm::xpytorch.  A forward-decl inside ksana_llm would create a different
// incomplete type and break all callers.
namespace xpytorch {
namespace xpu {
namespace api {
class Context;
}  // namespace api
}  // namespace xpu
}  // namespace xpytorch

namespace ksana_llm {

// Template naming convention: see KUNLUN_TEMPLATE_NAMING.md for the shared glossary.
// This file is the home of the generic GEMM/element-wise vocabulary:
//   T                — main compute/activation dtype (in == out)
//   TW               — weight dtype (often `= float`)
//   TX / TY          — input / output dtype when they differ (cast, quant GEMM)
//   TGEMM            — GEMM internal quant/accum dtype (`= int16_t`)
//   TACC             — accumulator/scalar dtype (`= int64_t`)
//   TID              — index/id dtype (gather/scatter, token id)

// RAII wrapper: should only be used for test fixtures that need isolated context lifetime.
// Production code should use KunlunDeviceContextExtension::GetXdnnContext() instead.
struct XdnnContext {
  xdnn::Context* ctx = nullptr;

  explicit XdnnContext(XPUStream stream) {
    ctx = xdnn::create_context();
    ctx->set_stream(stream);
  }
  ~XdnnContext() {
    if (ctx) {
      xdnn::destroy_context(ctx);
      ctx = nullptr;
    }
  }
  XdnnContext(const XdnnContext&) = delete;
  XdnnContext& operator=(const XdnnContext&) = delete;
};

// ── Elementwise ops ───────────────────────────────────────────────────────────

// element-wise add: z[i] = x[i] + y[i]
template <typename T>
int XpuAdd(xpytorch::xpu::api::Context* ctx, const T* x, const T* y, T* z, int64_t len);

// type cast
template <typename TX, typename TY>
int XpuCast(xpytorch::xpu::api::Context* ctx, const TX* x, TY* y, int64_t len);

// Weight-load-time dtype cast (FP32/FP16/BF16 互转). Dispatches the runtime (src_dtype, dst_dtype) pair to
// the matching XpuCast<TX,TY>. Covers the same 6 directions. Equal-width 2-byte directions (fp16<->bf16)
// support in-place (src == dst); fp32-related directions change element width and must NOT alias.
int XpuCastDeviceTensor(xpytorch::xpu::api::Context* ctx, const void* src, DataType src_dtype, void* dst,
                        DataType dst_dtype, int64_t len);

// silu: y[i] = x[i] * sigmoid(x[i])
template <typename T>
int XpuSilu(xpytorch::xpu::api::Context* ctx, const T* x, T* y, int64_t len);

// gated_silu: output = silu(input) * gate; input [m,n], gate [m,n], output [m,n]
template <typename T>
int XpuSiluMul(xpytorch::xpu::api::Context* ctx, const T* input, const T* gate, T* output, int64_t m, int64_t n);

// gated sigmoid: y[i] = x[i] * sigmoid(gate[i])（elementwise，x/gate/y 同长）。
// y 可与 x 同址 —— infer_ops::sigmoid_gate 的文档明确支持 in-place（y == x1），
// attn_output_gate 的调用点正是这个形态。gate 只读，不会被改写。
// 注：该算子在 x1_len != x2_len 时是 headwise 广播模式，本封装只暴露 elementwise。
template <typename T>
int XpuSigmoidGate(xdnn::Context* ctx, const T* x, const T* gate, T* y, int64_t len);

// row_based gated_silu: input [m, 2n] → output [m, n]; output = silu(left_half) * right_half
template <typename T>
int XpuRowBasedSiluMul(xdnn::Context* ctx, const T* input, T* output, int64_t m, int64_t n);

// gated_gelu: output = gelu(input) * gated_weight (gated_weight may be nullptr)
template <typename T>
int XpuGatedGelu(xpytorch::xpu::api::Context* ctx, const T* input, const T* gated_weight, T* output, int64_t m,
                 int64_t n);

// embedding lookup: output[i] = weight[input_ids[i], :]
template <typename T, typename TID = int32_t>
int XpuEmbeddingLookup(xpytorch::xpu::api::Context* ctx, const TID* input_ids, const T* weight, T* output,
                       int64_t token_num, int64_t hidden_units, int64_t vocab_size);

// 2D strided copy: m rows of n elements; src row stride ldx, dst row stride ldy
template <typename T>
int XpuCopy2d(xpytorch::xpu::api::Context* ctx, const T* src, T* dst, int64_t m, int64_t ldx, int64_t ldy, int64_t n);

// Materialize a broadcast from xshape to yshape into caller-provided storage.
template <typename T>
int XpuBroadcast(xpytorch::xpu::api::Context* ctx, const T* src, T* dst, const std::vector<int64_t>& xshape,
                 const std::vector<int64_t>& yshape);

// ── Linear ops ────────────────────────────────────────────────────────────────

// fc (matmul): y[m,n] = x[m,k] * w[k,n]; x_trans/w_trans control transposition.
// maxptr nullptr means no quantization scaling.
// bf16 path routes through xblas::fc_fusion (xdnn::fc does not export bf16).
template <typename TX, typename TW, typename TY, typename TGEMM = int16_t>
int XpuFc(xpytorch::xpu::api::Context* ctx, const TX* x, const TW* w, TY* y, int64_t m, int64_t n, int64_t k,
          bool x_trans, bool w_trans, const float* x_maxptr, const float* w_maxptr, float* y_maxptr);

// TODO(zhongzhicao): XpuFc / XpuFcFusion 暂时并存，后续验证后只保留功能更强的一个。
// fc_fusion (xblas): higher-performance GEMM via xblas::fc_fusion with FcFusionTensor API.
// Supports fp16/bf16/fp32 with proper internal accumulation types.
template <typename TX, typename TW, typename TY>
int XpuFcFusion(xdnn::Context* ctx, const TX* x, const TW* w, TY* y, int64_t m, int64_t n, int64_t k, bool x_trans,
                bool w_trans, const float* x_maxptr, const float* w_maxptr, float* y_maxptr);

// xsglang USE_FAST_BFP16_FC: IEEE bf16 weight -> xbfloat16 + per-tensor scale (once).
// abs_max_ws must hold at least ctx->ncluster() floats on device. y_xbf16 may alias x.
int XpuInitTeWeight(xdnn::Context* ctx, const ksana_llm::bfloat16* x, void* y_xbf16, float* scale, float* abs_max_ws,
                    int64_t abs_max_len, int64_t len);

// Per-token activation cast: IEEE bf16 [m,k] -> xbfloat16 [m,k] + scale [m].
int XpuInitTePerToken(xdnn::Context* ctx, const ksana_llm::bfloat16* x, void* y_xbf16, float* scale, int64_t m,
                      int64_t k);

// xblas::fc_fusion on NdScaleTensor<xbfloat16> (xsglang klx_initte_per_token_gemm_kernel).
// a is [m,k] xbf16, b is [n,k] xbf16, y is IEEE bf16 [m,n].
// a_scale（来自 XpuInitTePerToken）/ b_scale（来自 XpuInitTeWeight）**都是必填**，
// 传 nullptr 直接返回 -1，不会落到 kernel。
int XpuFcFusionXbf16(xdnn::Context* ctx, const void* a_xbf16, const float* a_scale, const void* b_xbf16,
                     const float* b_scale, ksana_llm::bfloat16* y, int64_t m, int64_t n, int64_t k);

// XpuFcFusionXbf16 的 SwiGLU 融合版本：同一路径，epilogue 换成 SWISH_GLU、输出 [m, n/2]。
// 半区约定：gate 在前（与 fast_swiglu(turn=true) 一致，已设备验证）。n 必须是偶数。
// a_scale / b_scale 同样都是必填。
int XpuFcFusionXbf16Swiglu(xdnn::Context* ctx, const void* a_xbf16, const float* a_scale, const void* b_xbf16,
                           const float* b_scale, ksana_llm::bfloat16* y, int64_t m, int64_t n, int64_t k);

// ── Utility ops (XSGLANG-aligned) ─────────────────────────────────────────────

// arange: fill y with increasing sequence y[i] = begin + i * step
template <typename T, typename TACC = int64_t>
int XpuArange(xpytorch::xpu::api::Context* ctx, T* y, TACC begin, TACC step, int64_t len);

// constant: fill x with a constant value val
template <typename T>
int XpuConstant(xpytorch::xpu::api::Context* ctx, T* x, int64_t len, T val);

// neg: y[i] = -x[i]
template <typename T>
int XpuNeg(xpytorch::xpu::api::Context* ctx, const T* x, T* y, int64_t len);

// clamp: y[i] = clamp(x[i], min_val, max_val)
template <typename T>
int XpuClamp(xpytorch::xpu::api::Context* ctx, const T* x, T* y, int64_t len, T min_val, T max_val);

// add_scalar: y[i] = x[i] + other * alpha
template <typename T>
int XpuAddScalar(xpytorch::xpu::api::Context* ctx, const T* x, T* y, float alpha, float other, int64_t len);

// sub_scalar: y[i] = x[i] - other * alpha
template <typename T>
int XpuSubScalar(xpytorch::xpu::api::Context* ctx, const T* x, T* y, float alpha, float other, int64_t len);

// gather: y = x[..., index[idx], ...] along axis
template <typename T, typename TID>
int XpuGather(xpytorch::xpu::api::Context* ctx, const T* x, const TID* index, T* y, const std::vector<int64_t>& xshape,
              const std::vector<int64_t>& idxshape, int64_t axis);

// gather_nd: gather elements from x according to N-dimensional index
template <typename T, typename TID>
int XpuGatherNd(xpytorch::xpu::api::Context* ctx, const T* x, const TID* index, T* y,
                const std::vector<int64_t>& xshape, const std::vector<int64_t>& index_shape);

// index_select: select along axis by 1D index array of length index_len
template <typename T, typename TID>
int XpuIndexSelect(xpytorch::xpu::api::Context* ctx, const T* x, const TID* index, T* y,
                   const std::vector<int64_t>& xshape, int64_t index_len, int64_t axis);

// scatter_element: scatter updates into y at index positions along axis
template <typename T, typename TID>
int XpuScatterElement(xpytorch::xpu::api::Context* ctx, const T* x, const T* updates, const TID* index, T* y,
                      const std::vector<int64_t>& xyshape, const std::vector<int64_t>& updshape,
                      const std::vector<int64_t>& idxshape, int64_t axis, int64_t reduction = 0);

// scatter_nd: scatter updates into y at N-dimensional index positions
template <typename T, typename TID>
int XpuScatterNd(xpytorch::xpu::api::Context* ctx, const T* x, const T* updates, T* y, const TID* index,
                 const std::vector<int64_t>& xshape, const std::vector<int64_t>& index_shape, bool is_overwrite = true);

// strided_slice: extract a slice from x with strides
template <typename T>
int XpuStridedSlice(xpytorch::xpu::api::Context* ctx, const T* x, T* y, const std::vector<int64_t>& xshape,
                    const std::vector<int64_t>& starts, const std::vector<int64_t>& ends,
                    const std::vector<int64_t>& strides, int64_t offset = 0);

// concat: concatenate a list of tensors along axis
template <typename T>
int XpuConcat(xpytorch::xpu::api::Context* ctx, const std::vector<const T*>& x_list, T* y,
              const std::vector<std::vector<int64_t>>& xshape_list, int64_t axis);

// split: split a tensor into multiple outputs along axis (inverse of concat)
template <typename T>
int XpuSplit(xpytorch::xpu::api::Context* ctx, const T* x, const std::vector<T*>& y_list,
             const std::vector<int64_t>& xshape, const std::vector<int64_t>& split_list, int64_t axis);

// cumsum: prefix sum along axis
template <typename T>
int XpuCumsum(xpytorch::xpu::api::Context* ctx, const T* x, T* y, const std::vector<int64_t>& xshape, bool reverse,
              bool exclusive, int64_t axis);

// sort: sort each row of x[m,n]; y = sorted values, index = sorted indices
template <typename T, typename TID = int64_t>
int XpuSort(xpytorch::xpu::api::Context* ctx, const T* x, T* y, TID* index, int64_t m, int64_t n, bool compare = false);

// compare_*: element-wise comparison with scalar, result is bool mask
template <typename T>
int XpuEqScalar(xpytorch::xpu::api::Context* ctx, const T* x, bool* y, T other, int64_t len);
template <typename T>
int XpuNeScalar(xpytorch::xpu::api::Context* ctx, const T* x, bool* y, T other, int64_t len);
template <typename T>
int XpuGtScalar(xpytorch::xpu::api::Context* ctx, const T* x, bool* y, T other, int64_t len);
template <typename T>
int XpuGeScalar(xpytorch::xpu::api::Context* ctx, const T* x, bool* y, T other, int64_t len);
template <typename T>
int XpuLtScalar(xpytorch::xpu::api::Context* ctx, const T* x, bool* y, T other, int64_t len);
template <typename T>
int XpuLeScalar(xpytorch::xpu::api::Context* ctx, const T* x, bool* y, T other, int64_t len);

// stable_sort: stable sort each row of x[m,n]; y = sorted values, index = sorted indices.
// XHPC in the torch 2.9 xmlir dropped this from xpytorch::xpu::api; the same
// signature now lives on xdnn (baidu::xpu::api).
template <typename T, typename TID = int64_t>
int XpuStableSort(xdnn::Context* ctx, const T* x, T* y, TID* index, int64_t m, int64_t n, bool compare = false);

// unique_count: count unique elements in array
template <typename T, typename TID = int64_t>
int XpuUniqueCount(xpytorch::xpu::api::Context* ctx, const T* x, int64_t* unique_len, int64_t x_len,
                   T* sorted_x = nullptr, TID* sorted_idx = nullptr, T* stage1_y = nullptr, TID* stage1_idx = nullptr,
                   int64_t* count_min_max = nullptr, bool is_ascend_sorted = false);

// copy: 1D device memory copy y[i] = x[i] (memcpy_1d equivalent)
template <typename T>
int XpuCopy(xpytorch::xpu::api::Context* ctx, const T* x, T* y, int64_t len);

// mul_tensor: element-wise multiply z[i] = x[i] * y[i]
template <typename T>
int XpuMulTensor(xpytorch::xpu::api::Context* ctx, const T* x, const T* y, T* z, const std::vector<int64_t>& xshape,
                 bool accumulate = false);

// In-place repetition penalty: negative logits multiply, non-negative logits divide.
// workspace and negative_mask are preallocated device arrays of length vocab_size.
int XpuApplyRepetitionPenalty(xpytorch::xpu::api::Context* ctx, float* logits, const float* penalties, float* workspace,
                              bool* negative_mask, int64_t vocab_size);

// mul_scalar: y[i] = x[i] * other
template <typename T>
int XpuMulScalar(xpytorch::xpu::api::Context* ctx, const T* x, T* y, float other, int64_t len);

// softmax: y = softmax(x) along axis
template <typename T>
int XpuSoftmax(xpytorch::xpu::api::Context* ctx, const T* x, T* y, const std::vector<int64_t>& xshape, int64_t axis);

// Apply top-k first, then sample top-p from the renormalized probabilities.
// workspace holds bs * vocab_size floats; valid holds bs device booleans.
int XpuBatchTopkSampling(xdnn::Context* ctx, const float* probs, float* workspace, uint32_t* output, bool* valid,
                         int64_t bs, int64_t vocab_size, int max_top_k, const int* top_ks, const float* top_ps,
                         uint64_t seed, uint64_t offset);

// Top-k log_softmax of logits[bs, vocab]. Does not write logits. Temperature <= 0
// leaves the row unscaled (greedy). logprobs/token_ids are host buffers of length bs * k.
int XpuCalcLogprobs(xpytorch::xpu::api::Context* ctx, const float* logits, const float* temperatures, int vocab_size,
                    int bs, int logprobs_num, float* logprobs, int64_t* token_ids);

// scatter: scatter updates into y along axis by 1D index
template <typename T, typename TID>
int XpuScatter(xpytorch::xpu::api::Context* ctx, const T* x, const T* updates, T* y, const TID* index,
               int64_t index_len, const std::vector<int64_t>& xshape, int64_t axis, bool is_overwrite = true);

// ── Build-ahead (depth=2 executor pipeline overlap) token-relay kernels ──────
// Phase 1 (dense / MTP-off / TP=1 / concurrency small). Not composed from xdnn
// ops: the semantics are a data-dependent placeholder guard + req_id linear
// scan with early-exit, for which there's no xdnn primitive, and going back to
// the host to do the scan would defeat the point of a device-resident token
// relay. Handwritten XPU kernels instead (custom_kernels.xpu +
// custom_kernels_launcher.cpp).
// See build_ahead_kunlun_phase1_design.md §3 for the full protocol.
//
//   cur_pairs [2*batch_size] int64, interleaved (req_id, last_token_offset) per
//             request, written by ModelInput::PrepareInputIds each step.
//   ring      [1 + 2*ring_capacity] int64, layout
//             [count, req_id_0, token_0, req_id_1, token_1, ...]; count = the
//             batch_size written by the XpuWriteRing call that step.
//
// Replace input_ids[dst_off] == kFastPathPlaceholderTokenId (-1) placeholders
// with the token the *previous* step's sampling wrote into prev_ring for the
// same req_id (linear scan over prev_ring's `count` entries; batch_size/count
// are tiny in Phase 1, so this scan is negligible). On req_id miss (defensive
// only -- should not happen on the fast path) input_ids[dst_off] is left at
// -1. If prev_ring[0] == 0 (cold start), the scan is vacuous: natural no-op.
//   input_ids   [input_ids_len] int32 device buffer, persistent across steps.
//   cur_pairs   [2*batch_size]  int64 device buffer, this step's pairs.
//   prev_ring   [1 + 2*B_prev]  int64 device buffer, the ring slot the
//                               previous step's XpuWriteRing wrote.
int XpuReplaceLastToken(xpytorch::xpu::api::Context* ctx, int32_t* input_ids, const int64_t* cur_pairs,
                        const int64_t* prev_ring, int64_t batch_size, int64_t input_ids_len);

// Build the PERSISTENT per-req union of latest sampled tokens in the destination
// ring slot: carry forward prev_ring's (req_id, token) entries (dropping any in
// evict_ids), then upsert this step's batch. This keeps every active req's last
// token available across steps even when intervening steps ran a different batch
// (continuous batching + build-ahead), which a per-step-snapshot ring could not.
// consuming Sampler::device_output_tokens_ directly (no D2H round trip).
//   ring            [1 + 2*ring_capacity] int64 dst slot; ring[0] = entry count
//                   on return.
//   prev_ring       [1 + 2*ring_capacity] int64 src slot (the OTHER ping-pong
//                   slot, holding the previous step's union). Must not alias ring.
//   cur_pairs       [2*batch_size] int64, this step's (req_id, last_token_offset);
//                   only the req_id half (even indices) is read.
//   sampled_tokens  [batch_size] uint32 device buffer (vocab id, non-negative).
//   evict_ids       [evict_count] int64, req_ids that finished this step and must
//                   be dropped from the carried-forward union (may be nullptr when
//                   evict_count == 0).
//   ring_capacity   max entry count the slot holds (sized 2*max_batch_size).
int XpuWriteRing(xpytorch::xpu::api::Context* ctx, int64_t* ring, const int64_t* prev_ring, const int64_t* cur_pairs,
                 const uint32_t* sampled_tokens, const int64_t* evict_ids, int64_t evict_count, int64_t batch_size,
                 int64_t ring_capacity);

// In-place x[i] += 1. seq_len/slot: PrepareATBKVCache (not in graph). rotary: H2D before launch.
int XpuAddOneI32(void* stream, int32_t* x, int64_t n);
int XpuAddOneI64(void* stream, int64_t* x, int64_t n);

// masked_fill: y[i] = (mask[i] != 0) ? value : x[i]
template <typename T>
int XpuMaskedFill(xpytorch::xpu::api::Context* ctx, const T* x, const bool* mask, T* y, float value, int64_t len);

// where: out = cond ? self : other (torch.where). cond_shape must match self_shape in rank; size-1 dims of cond
// broadcast, e.g. cond [T,1,1] selecting whole [hc,D] rows of self/other. Runs on the stream bound to ctx.
// Returns 0 on success, -1 on a rank mismatch.
template <typename T>
int XpuWhereSelf(xpytorch::xpu::api::Context* ctx, const bool* cond, const std::vector<int64_t>& cond_shape,
                 const T* self, const T* other, T* out, const std::vector<int64_t>& self_shape);

// Apply packed int32 token masks in place: zero bits set logits to -infinity.
// Logits rows are contiguous [vocab_size]; mask rows have bitmask_stride words.
// Optional unique device indices select logits rows only; mask row i always
// corresponds to selected request i (the infer_ops contract).
// Returns -1 for invalid arguments; zero rows or vocabulary is a no-op.
template <typename T>
int XpuApplyTokenBitmaskInplace(xdnn::Context* ctx, T* logits, const int32_t* bitmask, int64_t num_rows,
                                int64_t vocab_size, int64_t bitmask_stride, const int32_t* logits_indices = nullptr);

// multinomial: sample num_samples token indices from probability distribution
template <typename T>
int XpuMultinomial(xpytorch::xpu::api::Context* ctx, const T* probs, int64_t* indices, int64_t m, int64_t n,
                   int64_t num_samples, int64_t seed, bool replacement = true);

// ── Norm ops ──────────────────────────────────────────────────────────────────

// layer_norm: x[m,n] -> y[m,n]; scale/bias [n]; mean/var [m] (may be nullptr)
template <typename T, typename TW = float>
int XpuLayerNorm(xpytorch::xpu::api::Context* ctx, const T* x, T* y, int64_t m, int64_t n, float eps, const TW* scale,
                 const TW* bias, float* mean, float* var);

// rms_layer_norm: bias may be nullptr
template <typename T, typename TW = float, typename TY = T>
int XpuRmsLayerNorm(xdnn::Context* ctx, const T* x, TY* y, int64_t m, int64_t n, float eps, const TW* scale,
                    const TW* bias, float* var);

// y = rms(x) * weight * sigmoid(gate). TW is the weight dtype (float or
// bfloat16), same template shape as XpuRmsLayerNorm above. Matches xsglang
// FusedRMSNormGated(activation="sigmoid"): norm before the gate.
template <typename TW>
int XpuRmsNormGatedSigmoid(xdnn::Context* ctx, const bfloat16* x, bfloat16* y, const bfloat16* gate, int64_t m,
                           int64_t n, float eps, const TW* weight);

// Two independent RMSNorms with separate row strides and widths. Uses the fused SDK
// operator for supported widths, otherwise falls back to two strided RMSNorms.
template <typename T, typename TW = T>
int XpuFusedQKvRmsNorm(xdnn::Context* ctx, const T* input_q, int64_t input_stride_q, T* output_q,
                       int64_t output_stride_q, const T* input_kv, int64_t input_stride_kv, T* output_kv,
                       int64_t output_stride_kv, int64_t m, int64_t n_q, int64_t n_kv, float eps, const TW* weight_q,
                       const TW* weight_kv);

// fused_add_rmsnorm (in-place):
//   residual += input; input = rmsnorm(residual, weight)
template <typename T, typename TW = float>
int XpuFusedAddRmsNorm(xdnn::Context* ctx, T* input, T* residual, const TW* weight, int64_t m, int64_t n, float eps);

// fused_add_layer_norm (in-place):
//   residual += input; input = layer_norm(residual, weight, bias)
// LayerNorm counterpart of XpuFusedAddRmsNorm (mean-subtracting), bias optional.
template <typename T, typename TW = float>
int XpuFusedAddLayerNorm(xdnn::Context* ctx, T* input, T* residual, const TW* weight, const TW* bias, int64_t m,
                         int64_t n, float eps);

}  // namespace ksana_llm

// Custom XPU kernel launchers (defined in custom_kernels_launcher.cpp, compiled with xpu-clang).
// Declared with extern "C" linkage (no name mangling).
extern "C" int launch_replace_last_token_kernel(int32_t* input_ids, const int64_t* cur_pairs, const int64_t* prev_ring,
                                                int64_t batch_size, int64_t input_ids_len, void* stream);
extern "C" int launch_write_ring_kernel(int64_t* ring, const int64_t* prev_ring, const int64_t* cur_pairs,
                                        const uint32_t* sampled_tokens, const int64_t* evict_ids, int64_t evict_count,
                                        int64_t batch_size, int64_t ring_capacity, void* stream);
extern "C" int launch_add_one_i32_kernel(int32_t* x, int n, void* stream);
extern "C" int launch_add_one_i64_kernel(int64_t* x, int n, void* stream);
