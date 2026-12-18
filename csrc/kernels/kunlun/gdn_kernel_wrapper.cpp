/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
//
// Kunlun GDN 算子封装（qwen3.5/3.6 linear-attention 补齐），BF16 / FP16 双 dtype。
//
// 算子来源（与 xSGL klx 路径同源，KsanaLLM 侧直接调 C++ 库而非 torch op）：
//   * gating            : infer_ops::fused_gdn_gating (+ xdnn::sigmoid 出 beta)
//   * conv1d            : xpudnn::causal_conv1d_fn / causal_conv1d_update
//   * prefill delta rule: xfa::gated_delta_net（chunk-wise，varlen）—— 两种 dtype 共用
//   * recurrent decode  : infer_ops::fused_recurrent_gated_delta_rule_packed_decode
//   * rmsnorm gated     : infer_ops::rms_norm_gated
//   * de-interleave     : infer_ops::transpose
//
// dtype 契约见头文件，一句话：**算子侧的 g/beta 与 h0/ht 都是 aux = GdnAuxDtype(激活)**
// （bf16 激活 → FP32，fp16 激活 → FP16），而 **state 池恒 FP32**（decode 的 packed_decode
// 要求 h0_source 为 float*，池是 prefill/decode 共用的唯一 state 载体）。所以
// prefill 的 gather/scatter 是「池 FP32 ↔ 算子侧 aux」的 cast 边界。
// fp16 的算子侧 state 也是 fp16：xfa::gated_delta_net 的 H/G/BETA/GEMM/EW 共用一个
// T_AUX，SDK 只注册 (bf16,float)/(fp32,float)/(fp16,fp16) 三种组合。

#include "kernels/kunlun/gdn_kernel_wrapper.h"

#include <flash_api.h>                 // xfa::gated_delta_net
#include <infer_ops.h>                 // infer_ops::fused_gdn_gating / packed_decode / rms_norm_gated
#include <xpudnn_api.h>                // xpudnn::causal_conv1d_fn / causal_conv1d_update
#include <xpu/kernel/cluster3_type.h>  // ::bfloat16 / ::float16 / ::tfloat32
#include <xpu/xdnn.h>                  // xdnn::sigmoid / xdnn::cast_v2

#include <vector>

#include "kernels/kunlun/basic_kernel_wrapper.h"  // xdnn_t / xcast / xcast_m
#include "utils/logger.h"
#include "utils/ret_code.h"

namespace xpudnn = baidu::xpu::xpudnn;

namespace ksana_llm {

namespace {

using B16 = ::bfloat16;
using F16 = ::float16;

// causal_conv1d 的 GEMM 累加类型：bf16 走 tfloat32，其余 = 自身（与 SDK wrapper 一致）。
template <typename T>
struct GdnConvGemm {
  using type = T;
};
template <>
struct GdnConvGemm<::bfloat16> {
  using type = ::tfloat32;
};
template <typename T>
using gdn_conv_gemm_t = typename GdnConvGemm<T>::type;

inline void GdnCheck(int ret, const char* what) {
  KLLM_CHECK_WITH_INFO(ret == 0, fmt::format("Kunlun GDN op '{}' failed, ret={}", what, ret));
}

// DEV 侧 VectorParam（conv 的 cache_indices / has_initial_state）。
inline baidu::xpu::api::VectorParam<int32_t> DevVp(const int32_t* p, int64_t len) {
  baidu::xpu::api::VectorParam<int32_t> vp;
  vp.cpu = nullptr;
  vp.xpu = const_cast<int32_t*>(p);
  vp.len = len;
  return vp;
}

template <typename T>
void Conv1dFwdT(GdnContext* ctx, void* x, const void* weight, void* conv_state, const int32_t* cache_indices,
                const int32_t* has_initial_state, const int32_t* query_start_loc,
                const int32_t* query_start_loc_host, int64_t dim, int64_t width, int64_t cu_seqlen,
                int64_t batch_size, int64_t state_width, int64_t num_cache_lines, int64_t conv_state_stride0,
                bool silu_activation) {
  using TGEMM = gdn_conv_gemm_t<T>;
  // query_start_loc 需 cpu + xpu 两份（SDK 契约：.cpu 供 host 侧 varlen 切分）。
  baidu::xpu::api::VectorParam<int32_t> qsl;
  qsl.cpu = const_cast<int32_t*>(query_start_loc_host);
  qsl.xpu = const_cast<int32_t*>(query_start_loc);
  qsl.len = batch_size + 1;
  const auto act = silu_activation ? baidu::xpu::api::Activation_t::SWISH : baidu::xpu::api::Activation_t::LINEAR;
  GdnCheck(xpudnn::causal_conv1d_fn<T, T, T, TGEMM>(
               ctx, static_cast<T*>(x), static_cast<T*>(x), dim, cu_seqlen,
               static_cast<T*>(const_cast<void*>(weight)), width, /*bias=*/nullptr, static_cast<T*>(conv_state),
               static_cast<int>(num_cache_lines), state_width, qsl, static_cast<int>(batch_size), nullptr, nullptr,
               nullptr, nullptr, DevVp(cache_indices, batch_size), DevVp(has_initial_state, batch_size), act,
               /*pad_slot_id=*/-1, conv_state_stride0, /*is_ncw=*/false),
           "causal_conv1d_fn");
}

template <typename T>
void Conv1dUpdateT(GdnContext* ctx, void* x, const void* weight, void* conv_state, const int32_t* cache_indices,
                   int64_t dim, int64_t width, int64_t seqlen, int64_t num_cache_lines, int64_t state_len,
                   int64_t batch_size, int64_t conv_state_stride0, bool silu_activation) {
  using TGEMM = gdn_conv_gemm_t<T>;
  const auto act = silu_activation ? baidu::xpu::api::Activation_t::SWISH : baidu::xpu::api::Activation_t::LINEAR;
  GdnCheck(xpudnn::causal_conv1d_update<T, T, T, TGEMM>(
               ctx, static_cast<T*>(x), static_cast<T*>(const_cast<void*>(weight)), static_cast<T*>(x),
               static_cast<T*>(conv_state), /*intermediate_conv_window=*/nullptr, dim, width, seqlen,
               static_cast<int>(num_cache_lines), state_len, static_cast<int>(batch_size), /*bias=*/nullptr, nullptr,
               nullptr, nullptr, DevVp(cache_indices, batch_size), /*num_accepted=*/{}, /*cache_seqlens=*/{}, act,
               /*pad_slot_id=*/-1, conv_state_stride0, /*is_ncw=*/false),
           "causal_conv1d_update");
}

// chunk delta rule：T_H/T_G/T_BETA 随 dtype（BF16→float，FP16→float16）。
template <typename TQKV, typename TAux>
void ChunkDeltaRuleT(GdnContext* ctx, const void* q, const void* k, const void* v, void* h0, const void* g,
                     const void* beta, void* ht, void* o, int64_t num_seqs, int64_t max_seq_len, int64_t H, int64_t K,
                     int64_t HV, int64_t V, const int32_t* cu_seqlens_host, const int32_t* cu_seqlens_dev, float scale,
                     bool use_qk_l2norm) {
  constexpr int64_t kAttnBlhd = 0x0010;  // [B, T, H, D]
  baidu::xpu::api::VectorParam<int32_t> cu;
  cu.cpu = const_cast<int32_t*>(cu_seqlens_host);
  // xpu 必须给真 device 指针：SDK 的 VectorParam::to_xpu() 在 xpu == nullptr 时会自己
  // 分配临时 workspace + 拷一份（每次调用一次 H2D + 一个 xpu_wait）。这里传的是 builder
  // 每步已上传的 shared.cu_seqlens_buf，同流 FIFO 可见。
  cu.xpu = const_cast<int32_t*>(cu_seqlens_dev);
  cu.len = num_seqs + 1;
  GdnCheck(xfa::gated_delta_net<TQKV, TAux, TAux, TAux, TAux, TAux, int32_t>(
               ctx, static_cast<const TQKV*>(q), static_cast<const TQKV*>(k), static_cast<const TQKV*>(v),
               static_cast<const TAux*>(h0), static_cast<const TAux*>(g), static_cast<const TAux*>(beta),
               static_cast<TAux*>(ht), static_cast<TQKV*>(o), /*batch_num=*/num_seqs, max_seq_len, H, K, HV, V, cu,
               kAttnBlhd, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, scale,
               use_qk_l2norm),
           "xfa::gated_delta_net");
}

template <typename T>
void RmsNormGatedT(GdnContext* ctx, const void* x, void* y, const void* z, const void* weight, int64_t m, int64_t n,
                   float eps) {
  // RMSNormGated = rms_norm(x) * silu(z)：对齐 xflashinfer_ops 默认
  //   group_size = x.shape[-1] (= n，非 -1，否则 op 校验失败 ret=1)
  //   norm_before_gate = true → rms_norm(x) * z * sigmoid(z)
  //   is_rms_norm = true, force_sdnn = false, is_act_sigmoid = false (= swish)
  // TW = T：conv/norm 权重与激活同 dtype（loader 契约）。
  GdnCheck(infer_ops::rms_norm_gated<T, T>(ctx, static_cast<const T*>(x), static_cast<T*>(y),
                                           static_cast<const T*>(z), m, n, eps, static_cast<const T*>(weight),
                                           /*bias=*/nullptr, /*group_size=*/n, /*norm_before_gate=*/true,
                                           /*is_rms_norm=*/true, /*force_sdnn=*/false),
           "rms_norm_gated");
}

}  // namespace

DataType GdnAuxDtype(DataType act_dtype) {
  // 激活 FP16 ⇒ T_AUX = FP16；激活 BF16（以及 fp32 兜底）⇒ T_AUX = FP32。
  // 依据见头文件：xfa::gated_delta_net 的 H/G/BETA/GEMM/EW 共用一个 T_AUX，SDK 参考封装
  // 只注册 (bf16,float) / (fp32,float) / (fp16,fp16) 三种组合。
  return (act_dtype == DataType::TYPE_FP16) ? DataType::TYPE_FP16 : DataType::TYPE_FP32;
}

size_t GdnAuxElemSize(DataType dtype) {
  // 与 GdnAuxDtype 保持一致（bf16 → 4，fp16 → 2）。
  return (GdnAuxDtype(dtype) == DataType::TYPE_FP16) ? sizeof(::float16) : sizeof(float);
}

// fused_post_conv_prep 的几何门槛（SDK 契约，全部由 wrapper 侧 INVALID_PARAM 拒绝）。
// 用 max_tokens 判定即可：每次调用的 BT = num_tokens ≤ max_step_token_num。
bool GdnPostConvPrepSupported(int64_t max_tokens, int64_t H, int64_t HV, int64_t K, int64_t V) {
  return max_tokens > 0 && max_tokens <= 65536 && H > 0 && H <= 1024 && HV > 0 && HV <= 1024 && K > 0 && K <= 128 &&
         V > 0 && V <= 128 && (HV % H) == 0 && (K % 32) == 0;
}

// ── 反交错 ───────────────────────────────────────────────────────────────────

void XpuGdnDeinterleaveBa(GdnContext* ctx, const void* ba, void* ab_out, int64_t num_tokens, int64_t HV,
                          DataType dtype) {
  const std::vector<int64_t> shape = {num_tokens, 2, HV};
  const std::vector<int64_t> perm = {1, 0, 2};
  if (dtype == DataType::TYPE_FP16) {
    GdnCheck(infer_ops::transpose<F16>(ctx, static_cast<const F16*>(ba), static_cast<F16*>(ab_out), shape, perm),
             "transpose(ba,fp16)");
  } else {
    GdnCheck(infer_ops::transpose<B16>(ctx, static_cast<const B16*>(ba), static_cast<B16*>(ab_out), shape, perm),
             "transpose(ba,bf16)");
  }
}

// ── g/beta 折叠（元素 = aux）─────────────────────────────────────────────────

void XpuGdnGating(GdnContext* ctx, const void* a, const void* b, const void* A_log, const void* dt_bias, void* g,
                  void* beta, int64_t num_tokens, int64_t HV, DataType dtype) {
  const int64_t len = num_tokens * HV;
  if (dtype == DataType::TYPE_FP16) {
    // g = -exp(A_log)*softplus(a+dt_bias) 输出 fp16；beta = sigmoid(b) fp16。
    GdnCheck(infer_ops::fused_gdn_gating<F16, float, float, F16>(
                 ctx, static_cast<const F16*>(a), static_cast<const float*>(A_log),
                 static_cast<const float*>(dt_bias), static_cast<F16*>(g), 1.0f, 20.0f, num_tokens, HV),
             "fused_gdn_gating(fp16)");
    GdnCheck(xdnn::sigmoid<F16>(ctx, static_cast<const F16*>(b), static_cast<F16*>(beta), len), "sigmoid(beta,fp16)");
  } else {
    // g fp32；beta = sigmoid(b)：b bf16 → fp32 再 sigmoid（xdnn::sigmoid 要求同 dtype）。
    GdnCheck(infer_ops::fused_gdn_gating<B16, float, float, float>(
                 ctx, static_cast<const B16*>(a), static_cast<const float*>(A_log),
                 static_cast<const float*>(dt_bias), static_cast<float*>(g), 1.0f, 20.0f, num_tokens, HV),
             "fused_gdn_gating(bf16)");
    GdnCheck(xdnn::cast_v2<B16, float>(ctx, static_cast<const B16*>(b), static_cast<float*>(beta), len),
             "cast(b->f32)");
    GdnCheck(xdnn::sigmoid<float>(ctx, static_cast<float*>(beta), static_cast<float*>(beta), len), "sigmoid(beta)");
  }
}

// ── conv1d ───────────────────────────────────────────────────────────────────

void XpuGdnConv1dFwd(GdnContext* ctx, void* x, const void* weight, void* conv_state, const int32_t* cache_indices,
                     const int32_t* has_initial_state, const int32_t* query_start_loc,
                     const int32_t* query_start_loc_host, int64_t dim, int64_t width, int64_t cu_seqlen,
                     int64_t batch_size, int64_t state_width, int64_t num_cache_lines, int64_t conv_state_stride0,
                     bool silu_activation, DataType dtype) {
  if (dtype == DataType::TYPE_FP16) {
    Conv1dFwdT<F16>(ctx, x, weight, conv_state, cache_indices, has_initial_state, query_start_loc,
                    query_start_loc_host, dim, width, cu_seqlen, batch_size, state_width, num_cache_lines,
                    conv_state_stride0, silu_activation);
  } else {
    Conv1dFwdT<B16>(ctx, x, weight, conv_state, cache_indices, has_initial_state, query_start_loc,
                    query_start_loc_host, dim, width, cu_seqlen, batch_size, state_width, num_cache_lines,
                    conv_state_stride0, silu_activation);
  }
}

void XpuGdnConv1dUpdate(GdnContext* ctx, void* x, const void* weight, void* conv_state, const int32_t* cache_indices,
                        int64_t dim, int64_t width, int64_t seqlen, int64_t num_cache_lines, int64_t state_len,
                        int64_t batch_size, int64_t conv_state_stride0, bool silu_activation, DataType dtype) {
  if (dtype == DataType::TYPE_FP16) {
    Conv1dUpdateT<F16>(ctx, x, weight, conv_state, cache_indices, dim, width, seqlen, num_cache_lines, state_len,
                       batch_size, conv_state_stride0, silu_activation);
  } else {
    Conv1dUpdateT<B16>(ctx, x, weight, conv_state, cache_indices, dim, width, seqlen, num_cache_lines, state_len,
                       batch_size, conv_state_stride0, silu_activation);
  }
}

// ── chunk-wise gated delta rule（prefill，两种激活 dtype 共用）────────────────────
// 模板类型（TQKV = 激活 dtype，TAux = GdnAuxDtype(激活)）必须与 SDK 注册的组合严格对齐：
// 只有 <bf16, float>、<fp32, float>、<fp16, fp16> 三种，见头文件 GdnAuxDtype 的说明。
// 传错（例如给 fp16 激活配 fp32 state）在设备上不会被拒绝，而是按错误的元素宽度读写
// h0/ht ⇒ 越界 + 数值错乱。
void XpuGdnChunkDeltaRule(GdnContext* ctx, const void* q, const void* k, const void* v, void* h0, const void* g,
                          const void* beta, void* ht, void* o, int64_t num_seqs, int64_t max_seq_len, int64_t H,
                          int64_t K, int64_t HV, int64_t V, const int32_t* cu_seqlens_host,
                          const int32_t* cu_seqlens_dev, float scale, DataType dtype, bool use_qk_l2norm) {
  if (dtype == DataType::TYPE_FP16) {
    ChunkDeltaRuleT<F16, F16>(ctx, q, k, v, h0, g, beta, ht, o, num_seqs, max_seq_len, H, K, HV, V, cu_seqlens_host,
                              cu_seqlens_dev, scale, use_qk_l2norm);
  } else {
    ChunkDeltaRuleT<B16, float>(ctx, q, k, v, h0, g, beta, ht, o, num_seqs, max_seq_len, H, K, HV, V, cu_seqlens_host,
                                cu_seqlens_dev, scale, use_qk_l2norm);
  }
}

// ── recurrent packed decode ──────────────────────────────────────────────────

void XpuGdnPackedDecode(GdnContext* ctx, const void* A_log, const void* a, const void* dt_bias, const void* mixed_qkv,
                        const void* b, void* o, void* h0_source, const int32_t* h0_indices, const int32_t* cu_seqlens,
                        float softplus_beta, float softplus_threshold, float scale, int64_t N, int64_t T, int64_t B,
                        int64_t H, int64_t HV, int64_t K, int64_t V, int64_t num_states, bool use_initial_state,
                        bool use_qk_l2norm, bool is_varlen, bool is_h0_transposed, int64_t stride_h0_token,
                        DataType dtype) {
  // T3 = float：a/b/dt_bias 同 dtype（loader 把 dt_bias 强制 FP32，故调用方已把 a/b cast 成 FP32）。
  // T4 = float：池内 rec state 为 FP32。
  if (dtype == DataType::TYPE_FP16) {
    GdnCheck(infer_ops::fused_recurrent_gated_delta_rule_packed_decode<F16, float, float, float>(
                 ctx, static_cast<const float*>(A_log), static_cast<const float*>(a),
                 static_cast<const float*>(dt_bias), static_cast<const F16*>(mixed_qkv), static_cast<const float*>(b),
                 static_cast<F16*>(o), static_cast<float*>(h0_source), h0_indices, cu_seqlens, softplus_beta,
                 softplus_threshold, scale, N, T, B, H, HV, K, V, num_states, use_initial_state, use_qk_l2norm,
                 is_varlen, is_h0_transposed, stride_h0_token),
             "fused_recurrent_gated_delta_rule_packed_decode(fp16)");
  } else {
    GdnCheck(infer_ops::fused_recurrent_gated_delta_rule_packed_decode<B16, float, float, float>(
                 ctx, static_cast<const float*>(A_log), static_cast<const float*>(a),
                 static_cast<const float*>(dt_bias), static_cast<const B16*>(mixed_qkv), static_cast<const float*>(b),
                 static_cast<B16*>(o), static_cast<float*>(h0_source), h0_indices, cu_seqlens, softplus_beta,
                 softplus_threshold, scale, N, T, B, H, HV, K, V, num_states, use_initial_state, use_qk_l2norm,
                 is_varlen, is_h0_transposed, stride_h0_token),
             "fused_recurrent_gated_delta_rule_packed_decode(bf16)");
  }
}

// ── RMSNormGated ─────────────────────────────────────────────────────────────

void XpuGdnRmsNormGated(GdnContext* ctx, const void* x, void* y, const void* z, const void* weight, int64_t m,
                        int64_t n, float eps, DataType dtype) {
  if (dtype == DataType::TYPE_FP16) {
    RmsNormGatedT<F16>(ctx, x, y, z, weight, m, n, eps);
  } else {
    RmsNormGatedT<B16>(ctx, x, y, z, weight, m, n, eps);
  }
}

// ── 元素级 cast ──────────────────────────────────────────────────────────────

void XpuGdnCast(GdnContext* ctx, const void* src, void* dst, int64_t len, DataType src_dtype, DataType dst_dtype) {
  if (src_dtype == DataType::TYPE_FP16 && dst_dtype == DataType::TYPE_FP32) {
    GdnCheck(xdnn::cast_v2<F16, float>(ctx, static_cast<const F16*>(src), static_cast<float*>(dst), len), "cast");
  } else if (src_dtype == DataType::TYPE_BF16 && dst_dtype == DataType::TYPE_FP32) {
    GdnCheck(xdnn::cast_v2<B16, float>(ctx, static_cast<const B16*>(src), static_cast<float*>(dst), len), "cast");
  } else if (src_dtype == DataType::TYPE_FP32 && dst_dtype == DataType::TYPE_FP16) {
    GdnCheck(xdnn::cast_v2<float, F16>(ctx, static_cast<const float*>(src), static_cast<F16*>(dst), len), "cast");
  } else if (src_dtype == DataType::TYPE_FP32 && dst_dtype == DataType::TYPE_BF16) {
    GdnCheck(xdnn::cast_v2<float, B16>(ctx, static_cast<const float*>(src), static_cast<B16*>(dst), len), "cast");
  } else if (src_dtype == DataType::TYPE_FP16 && dst_dtype == DataType::TYPE_BF16) {
    GdnCheck(xdnn::cast_v2<F16, B16>(ctx, static_cast<const F16*>(src), static_cast<B16*>(dst), len), "cast");
  } else if (src_dtype == DataType::TYPE_BF16 && dst_dtype == DataType::TYPE_FP16) {
    GdnCheck(xdnn::cast_v2<B16, F16>(ctx, static_cast<const B16*>(src), static_cast<F16*>(dst), len), "cast");
  } else {
    KLLM_THROW(fmt::format("Kunlun GDN cast unsupported: {} -> {}", static_cast<int>(src_dtype),
                           static_cast<int>(dst_dtype)));
  }
}

// ── packed mixed_qkv → 连续 q/k/v（prefill）───────────────────────────────────

void XpuGdnSplitQKV(xpytorch::xpu::api::Context* xpukernel_ctx, const void* mixed_qkv, void* q_out, void* k_out,
                    void* v_out, int64_t num_tokens, int64_t num_key_heads, int64_t head_k, int64_t num_value_heads,
                    int64_t head_v, DataType dtype) {
  // 沿 axis=1 把 [T, 2*H*K + HV*V] 切成 [T, H*K] / [T, H*K] / [T, HV*V] 三块连续输出，
  // 顺序与 in_proj_qkv 的 packing 一致（q | k | v）。
  //
  // ⚠ 模板实参必须用 **KsanaLLM 存储类型**（ksana_llm::float16 = int16_t、
  // ksana_llm::bfloat16 = uint16_t）：XpuSplit 的显式实例化只对存储类型存在，
  // 传 SDK 结构体（::float16 / ::bfloat16）能编过但链接期 undefined reference。
  const int64_t q_dim = num_key_heads * head_k;
  const int64_t v_dim = num_value_heads * head_v;
  const std::vector<int64_t> xshape = {num_tokens, 2 * q_dim + v_dim};
  const std::vector<int64_t> split_list = {q_dim, q_dim, v_dim};
  if (dtype == DataType::TYPE_FP16) {
    GdnCheck(XpuSplit<ksana_llm::float16>(xpukernel_ctx, static_cast<const ksana_llm::float16*>(mixed_qkv),
                                          {static_cast<ksana_llm::float16*>(q_out),
                                           static_cast<ksana_llm::float16*>(k_out),
                                           static_cast<ksana_llm::float16*>(v_out)},
                                          xshape, split_list, /*axis=*/1),
             "split(mixed_qkv,fp16)");
  } else {
    GdnCheck(XpuSplit<ksana_llm::bfloat16>(xpukernel_ctx, static_cast<const ksana_llm::bfloat16*>(mixed_qkv),
                                           {static_cast<ksana_llm::bfloat16*>(q_out),
                                            static_cast<ksana_llm::bfloat16*>(k_out),
                                            static_cast<ksana_llm::bfloat16*>(v_out)},
                                           xshape, split_list, /*axis=*/1),
             "split(mixed_qkv,bf16)");
  }
}

// ── XpuGdnSplitQKV 的融合替代（prefill 默认路径）────────────────────────────────
// infer_ops::fused_qkv_split_and_qk_norm，裸 device 指针、无 VectorParam ⇒ 不产生
// 每层一次的 H2D + ctx_guard 回收等待。
//
// use_qk_l2norm 传 false：本调用点只要 split。l2norm 由 delta rule 的
// use_qk_l2norm_in_kernel=true 完成；这里再做一次就是重复归一化（数值会变）。
void XpuGdnSplitQKVFused(GdnContext* ctx, const void* mixed_qkv, void* q_out, void* k_out, void* v_out,
                         int64_t num_tokens, int64_t num_key_heads, int64_t head_k, int64_t num_value_heads,
                         int64_t head_v, DataType dtype) {
  if (dtype == DataType::TYPE_FP16) {
    GdnCheck(infer_ops::fused_qkv_split_and_qk_norm<F16>(
                 ctx, static_cast<const F16*>(mixed_qkv), static_cast<F16*>(q_out), static_cast<F16*>(k_out),
                 static_cast<F16*>(v_out), num_tokens, num_key_heads, num_value_heads, head_k, head_v,
                 /*use_qk_l2norm=*/false),
             "fused_qkv_split_and_qk_norm(fp16)");
  } else {
    GdnCheck(infer_ops::fused_qkv_split_and_qk_norm<B16>(
                 ctx, static_cast<const B16*>(mixed_qkv), static_cast<B16*>(q_out), static_cast<B16*>(k_out),
                 static_cast<B16*>(v_out), num_tokens, num_key_heads, num_value_heads, head_k, head_v,
                 /*use_qk_l2norm=*/false),
             "fused_qkv_split_and_qk_norm(bf16)");
  }
}

// ── XpuGdnSplitQKV + XpuGdnGating 的合并替代（prefill 首选路径）───────────────────
// infer_ops::fused_post_conv_prep：split + q/k in-LM L2 norm + g/beta 折叠，一次完成。
//
// TG（g/beta 的元素类型）必须与 chunk_gated_delta_rule 的 T_AUX 一致：
//   bf16 激活 → float；fp16 激活 → float16。与 GdnAuxDtype() 同源，
//   所以调用方可以直接传 workspace 的 w.g / w.beta。
// TLOG/TBIAS 恒为 float（loader 把 A_log/dt_bias 强制 FP32）。
//
// apply_l2norm 固定传 false（精度原因，见头文件）：归一化交给 delta rule 的
// use_qk_l2norm_in_kernel 在 kernel 内部做，避免归一化结果被写回 16-bit 再读回的
// 额外 round-trip。
void XpuGdnFusedPostConvPrep(GdnContext* ctx, const void* mixed_qkv, const void* a, const void* b, const void* A_log,
                             const void* dt_bias, void* q_out, void* k_out, void* v_out, void* g, void* beta,
                             int64_t BT, int64_t H, int64_t HV, int64_t K, int64_t V, bool apply_l2norm,
                             DataType dtype) {
  if (dtype == DataType::TYPE_FP16) {
    GdnCheck(infer_ops::fused_post_conv_prep<F16, float, float, F16>(
                 ctx, static_cast<const F16*>(mixed_qkv), static_cast<const F16*>(a), static_cast<const F16*>(b),
                 static_cast<const float*>(A_log), static_cast<const float*>(dt_bias), static_cast<F16*>(q_out),
                 static_cast<F16*>(k_out), static_cast<F16*>(v_out), static_cast<F16*>(g), static_cast<F16*>(beta),
                 BT, H, HV, K, V, apply_l2norm, /*output_g_exp=*/false),
             "fused_post_conv_prep(fp16)");
  } else {
    GdnCheck(infer_ops::fused_post_conv_prep<B16, float, float, float>(
                 ctx, static_cast<const B16*>(mixed_qkv), static_cast<const B16*>(a), static_cast<const B16*>(b),
                 static_cast<const float*>(A_log), static_cast<const float*>(dt_bias), static_cast<B16*>(q_out),
                 static_cast<B16*>(k_out), static_cast<B16*>(v_out), static_cast<float*>(g), static_cast<float*>(beta),
                 BT, H, HV, K, V, apply_l2norm, /*output_g_exp=*/false),
             "fused_post_conv_prep(bf16)");
  }
}

// ── rec state 池 gather/scatter（prefill）────────────────────────────────────
void XpuGdnRecGather(GdnContext* ctx, const float* rec_pool, const int32_t* slots_host, int64_t num_seqs, int64_t HV,
                     int64_t K, int64_t V, int64_t rec_row_stride_elems, void* out, void* tmp_f32, DataType dtype) {
  const size_t per = static_cast<size_t>(HV) * K * V;
  const std::vector<int64_t> src_shape = {HV, V, K};  // 池内 [HV, V, K]
  const std::vector<int64_t> perm = {0, 2, 1};        // → [HV, K, V]
  const DataType aux = GdnAuxDtype(dtype);
  const size_t out_elem = GdnAuxElemSize(dtype);
  // 逐 seq 从池里 transpose(+cast) 出来。池是 FP32、算子侧 h0 是 aux ⇒ 这里是 state 的
  // dtype 转换边界：
  //   * bf16（aux = FP32）：池与 out 同类型，逐 seq 直接 transpose。
  //   * fp16（aux = FP16）：先 transpose 到 tmp_f32（fp32 [HV,K,V]，一次只放一个 seq），再
  //     cast 成 fp16 写进 out。infer_ops::transpose<T> 是逐元素同类型拷贝，不能跨 dtype。
  // 池恒 FP32 是刻意的：decode 的 packed_decode 要求 h0_source 为 float*（T4=float），
  // 池是 prefill/decode 共用的唯一 state 载体。
  auto* dst = static_cast<uint8_t*>(out);
  for (int64_t s = 0; s < num_seqs; ++s) {
    const float* slot = rec_pool + static_cast<size_t>(slots_host[s]) * static_cast<size_t>(rec_row_stride_elems);
    uint8_t* dst_s = dst + static_cast<size_t>(s) * per * out_elem;
    if (aux == DataType::TYPE_FP32) {
      GdnCheck(infer_ops::transpose<float>(ctx, slot, reinterpret_cast<float*>(dst_s), src_shape, perm),
               "rec gather transpose");
    } else {
      KLLM_CHECK_WITH_INFO(tmp_f32 != nullptr, "XpuGdnRecGather: the FP16 path needs a tmp_f32 scratch buffer.");
      auto* tmp = static_cast<float*>(tmp_f32);
      GdnCheck(infer_ops::transpose<float>(ctx, slot, tmp, src_shape, perm), "rec gather transpose(f32 tmp)");
      XpuGdnCast(ctx, tmp, dst_s, static_cast<int64_t>(per), DataType::TYPE_FP32, DataType::TYPE_FP16);
    }
  }
}

void XpuGdnRecScatter(GdnContext* ctx, const float* rec_pool, const int32_t* slots_host, int64_t num_seqs, int64_t HV,
                      int64_t K, int64_t V, int64_t rec_row_stride_elems, const void* in, void* tmp_f32,
                      DataType dtype, const uint8_t* terminal_host) {
  const size_t per = static_cast<size_t>(HV) * K * V;
  const std::vector<int64_t> src_shape = {HV, K, V};  // op 侧 [HV, K, V]
  const std::vector<int64_t> perm = {0, 2, 1};        // → 池内 [HV, V, K]
  const DataType aux = GdnAuxDtype(dtype);
  const size_t in_elem = GdnAuxElemSize(dtype);
  // terminal_host 为 1 的 seq 不回写（请求本步之后结束，池里那一行不会再被读；见头文件说明）。
  const auto skip = [&](int64_t s) { return terminal_host != nullptr && terminal_host[s] != 0; };
  // 全是 terminal ⇒ 整段无事可做，直接返回。
  bool any = false;
  for (int64_t s = 0; s < num_seqs; ++s) {
    if (!skip(s)) {
      any = true;
      break;
    }
  }
  if (!any) return;
  // 与 XpuGdnRecGather 对称：aux → FP32 池。fp16 先把该 seq cast 到 tmp_f32 再 transpose。
  const auto* src = static_cast<const uint8_t*>(in);
  for (int64_t s = 0; s < num_seqs; ++s) {
    if (skip(s)) continue;
    float* slot = const_cast<float*>(rec_pool) +
                  static_cast<size_t>(slots_host[s]) * static_cast<size_t>(rec_row_stride_elems);
    const uint8_t* src_s = src + static_cast<size_t>(s) * per * in_elem;
    if (aux == DataType::TYPE_FP32) {
      GdnCheck(infer_ops::transpose<float>(ctx, reinterpret_cast<const float*>(src_s), slot, src_shape, perm),
               "rec scatter transpose");
    } else {
      KLLM_CHECK_WITH_INFO(tmp_f32 != nullptr, "XpuGdnRecScatter: the FP16 path needs a tmp_f32 scratch buffer.");
      auto* tmp = static_cast<float*>(tmp_f32);
      XpuGdnCast(ctx, src_s, tmp, static_cast<int64_t>(per), DataType::TYPE_FP16, DataType::TYPE_FP32);
      GdnCheck(infer_ops::transpose<float>(ctx, tmp, slot, src_shape, perm), "rec scatter transpose(f32 tmp)");
    }
  }
}

}  // namespace ksana_llm
