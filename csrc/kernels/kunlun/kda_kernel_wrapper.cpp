/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/kda_kernel_wrapper.h"

#include <xpu/runtime.h>
#include <xpu/xdnn.h>
#include <xpudnn.h>

#include <flash_api.h>
#include <infer_ops.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "utils/logger.h"

namespace xfa = baidu::xpu::xfa;

namespace ksana_llm {
// Grown for the life of the process. Freeing it at the end of each layer forced
// an xpu_wait, and the next layer can reuse the same bytes once its kernels are
// queued behind this one on the compute stream.
struct KdaScratch {
  void* g{nullptr};
  void* beta{nullptr};
  void* h0{nullptr};
  void* ht{nullptr};
  void* h{nullptr};
  size_t g_cap{0};
  size_t beta_cap{0};
  size_t h0_cap{0};
  size_t ht_cap{0};
  size_t h_cap{0};
};

int EnsureScratch(void** ptr, size_t* cap, size_t bytes, XPUStream stream, XPUStream sync_stream = nullptr) {
  if (bytes == 0) {
    return 0;
  }
  if (*ptr != nullptr && *cap >= bytes) {
    return 0;
  }
  if (*ptr != nullptr) {
    if (xpu_wait(stream) != 0) {
      return -1;
    }
    if (sync_stream != nullptr && sync_stream != stream && xpu_wait(sync_stream) != 0) {
      return -1;
    }
    xpu_free(*ptr);
    *ptr = nullptr;
    *cap = 0;
  }
  if (xpu_malloc(ptr, bytes) != 0 || *ptr == nullptr) {
    *ptr = nullptr;
    *cap = 0;
    return -1;
  }
  *cap = bytes;
  return 0;
}

// Prefill / extend. xsglang calls xfa::kimi_delta_attention here; fused_recurrent_kda
// traps when any sequence is longer than one token. q/k/v stay bf16 [T, H, K].
// g is the raw forget gate in fp32, beta is sigmoid(logits), and the state is
// gathered to [N, H, V, K] because this kernel does not take a pool index.
int VendorKdaPrefill(const XpuKdaRecurrentParams& params, int64_t n_chunks) {
  static bool logged = false;
  if (!logged) {
    KLLM_LOG_INFO << "KDA prefill is running on xfa::kimi_delta_attention";
    logged = true;
  }
  auto* ctx = static_cast<baidu::xpu::api::Context*>(params.ctx);
  const int64_t heads = params.num_heads;
  const int64_t dim = params.head_dim;
  const int64_t tokens = params.num_tokens;
  const int64_t sequences = params.num_sequences;
  const int64_t state_elems = heads * dim * dim;
  const int64_t state_stride = params.state_stride > 0 ? params.state_stride : state_elems;
  KLLM_CHECK_WITH_INFO(ctx != nullptr && params.q != nullptr && params.k != nullptr && params.v != nullptr &&
                           params.raw_g != nullptr && params.raw_beta != nullptr && params.output != nullptr &&
                           params.state != nullptr && n_chunks > 0,
                       "KDA prefill is missing a device pointer or a positive chunk count");

  static KdaScratch scratch;
  const XPUStream stream = static_cast<XPUStream>(params.stream);
  if (EnsureScratch(&scratch.g, &scratch.g_cap, static_cast<size_t>(tokens * heads * dim) * sizeof(float), stream) !=
          0 ||
      EnsureScratch(&scratch.beta, &scratch.beta_cap, static_cast<size_t>(tokens * heads) * sizeof(float), stream) !=
          0 ||
      EnsureScratch(&scratch.h0, &scratch.h0_cap, static_cast<size_t>(sequences * state_elems) * sizeof(float),
                    stream) != 0 ||
      EnsureScratch(&scratch.ht, &scratch.ht_cap, static_cast<size_t>(sequences * state_elems) * sizeof(float),
                    stream) != 0 ||
      EnsureScratch(&scratch.h, &scratch.h_cap, static_cast<size_t>(n_chunks * state_elems) * sizeof(float), stream) !=
          0) {
    return -1;
  }

  auto* g = static_cast<float*>(scratch.g);
  auto* beta_sig = static_cast<float*>(scratch.beta);
  auto* h0_ptr = static_cast<float*>(scratch.h0);
  auto* ht_ptr = static_cast<float*>(scratch.ht);
  if (baidu::xpu::api::cast<::bfloat16, float>(ctx, reinterpret_cast<const ::bfloat16*>(params.raw_g), g,
                                               tokens * heads * dim) != 0 ||
      baidu::xpu::api::sigmoid<float>(ctx, params.raw_beta, beta_sig, tokens * heads) != 0) {
    return -1;
  }

  // The layer builds both host arrays from request metadata; xsglang does the
  // same (gdn_backend.py builds cu_seqlens_cpu from extend_seq_lens_cpu). There
  // is no device readback to fall back to.
  KLLM_CHECK_WITH_INFO(params.slots_host != nullptr,
                       "KDA prefill is missing state_indices on the host");
  const int32_t* slots = params.slots_host;
  auto* pool = static_cast<float*>(params.state);
  // Zero only sequences without an initial state, avoiding redundant 1MB+ writes per active sequence.
  for (int64_t seq = 0; seq < sequences; ++seq) {
    const int32_t slot = slots[seq];
    const bool use_initial =
        params.has_initial_state != nullptr && params.has_initial_state[static_cast<size_t>(seq)] != 0;
    if (use_initial && slot >= 0) {
      if (baidu::xpu::api::copy<float>(ctx, pool + static_cast<int64_t>(slot) * state_stride,
                                       h0_ptr + seq * state_elems, state_elems) != 0) {
        return -1;
      }
    } else {
      if (baidu::xpu::api::constant<float>(ctx, h0_ptr + seq * state_elems, state_elems, 0.f) != 0) {
        return -1;
      }
    }
  }

  // Device cu was uploaded on this stream. Passing it keeps the launch from
  // reading the host vector after this function returns.
  baidu::xpu::api::VectorParam<int> cu_param{const_cast<int*>(params.cu_host), sequences + 1,
                                            const_cast<int*>(params.cu_seqlens)};
  baidu::xpu::api::VectorParam<int> no_indices{nullptr, 0, nullptr};
  const float* a_log = params.has_dt_bias ? params.a_log : nullptr;
  const float* dt_bias = params.has_dt_bias ? params.dt_bias : nullptr;
  const float lower_bound = params.has_lower_bound ? params.lower_bound : 0.f;
  const int launched = xfa::kimi_delta_attention<::bfloat16, float, float, float, float, float, int>(
      ctx, reinterpret_cast<const ::bfloat16*>(params.q), reinterpret_cast<const ::bfloat16*>(params.k),
      reinterpret_cast<const ::bfloat16*>(params.v), g, beta_sig, h0_ptr, ht_ptr,
      reinterpret_cast<::bfloat16*>(params.output), sequences, tokens, heads, dim, heads, dim, cu_param, ATTN_BLHD,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, params.scale, true, no_indices, sequences,
      static_cast<float*>(scratch.h), nullptr, a_log, dt_bias, lower_bound);
  if (launched != 0) {
    return launched;
  }

  const int64_t row_bytes = state_elems * static_cast<int64_t>(sizeof(float));
  const int64_t pool_stride_bytes = state_stride * static_cast<int64_t>(sizeof(float));
  // Batch writeback requires row_bytes to be 512-byte aligned (tile requirement of kda_row_copy_kernel);
  // kda_row_copy_kernel skips negative dst_rows (matching slots[seq] < 0) while writing active slots.
  if (sequences > 1 && params.state_indices != nullptr && row_bytes % 512 == 0) {
    if (XpuKdaRowCopy(reinterpret_cast<uint8_t*>(pool), reinterpret_cast<const uint8_t*>(ht_ptr),
                      params.state_indices, nullptr, sequences, row_bytes, row_bytes, pool_stride_bytes,
                      params.stream) != 0) {
      return -1;
    }
    for (int64_t seq = 0; seq < sequences; ++seq) {
      if (slots[seq] < 0) {
        const int32_t begin = params.cu_host[static_cast<size_t>(seq)];
        const int32_t end = params.cu_host[static_cast<size_t>(seq) + 1];
        const int64_t rows = static_cast<int64_t>(end - begin) * heads * dim;
        auto* out_ptr = reinterpret_cast<::bfloat16*>(params.output) + static_cast<int64_t>(begin) * heads * dim;
        if (rows > 0 && baidu::xpu::api::constant<::bfloat16>(ctx, out_ptr, rows, ::bfloat16(0.f)) != 0) {
          return -1;
        }
      }
    }
  } else {
    for (int64_t seq = 0; seq < sequences; ++seq) {
      const int32_t slot = slots[seq];
      const int32_t begin = params.cu_host[static_cast<size_t>(seq)];
      const int32_t end = params.cu_host[static_cast<size_t>(seq) + 1];
      if (slot < 0) {
        const int64_t rows = static_cast<int64_t>(end - begin) * heads * dim;
        auto* out_ptr = reinterpret_cast<::bfloat16*>(params.output) + static_cast<int64_t>(begin) * heads * dim;
        if (rows > 0 && baidu::xpu::api::constant<::bfloat16>(ctx, out_ptr, rows, ::bfloat16(0.f)) != 0) {
          return -1;
        }
        continue;
      }
      if (baidu::xpu::api::copy<float>(ctx, ht_ptr + seq * state_elems,
                                       pool + static_cast<int64_t>(slot) * state_stride, state_elems) != 0) {
        return -1;
      }
    }
  }
  // Scratch stays allocated, and the state copies are queued on this stream.
  return 0;
}

int VendorKdaDecode(const XpuKdaRecurrentParams& params) {
  KLLM_CHECK_WITH_INFO(params.ctx != nullptr, "VendorKdaDecode requires a context");
  const int64_t state_stride =
      params.state_stride > 0 ? params.state_stride : params.num_heads * params.head_dim * params.head_dim;
  return infer_ops::fused_recurrent_kda<::bfloat16, float, float>(
      static_cast<xdnn::Context*>(params.ctx), reinterpret_cast<const ::bfloat16*>(params.q),
      reinterpret_cast<const ::bfloat16*>(params.k), reinterpret_cast<const ::bfloat16*>(params.v),
      reinterpret_cast<const ::bfloat16*>(params.raw_g), params.raw_beta, params.a_log, params.dt_bias,
      static_cast<const float*>(params.state), params.state_indices, reinterpret_cast<::bfloat16*>(params.output),
      static_cast<float*>(params.state), params.cu_seqlens, nullptr, params.scale, params.lower_bound,
      /*softplus_threshold=*/20.f, params.num_sequences, params.num_tokens, /*batch=*/1, params.num_heads,
      params.head_dim, params.head_dim, params.num_states, state_stride, state_stride,
      /*stride_indices_seq=*/1, /*stride_indices_tok=*/1, params.has_dt_bias, params.has_lower_bound,
      /*use_qk_l2norm_in_kernel=*/true, /*is_spec_decoding=*/false);
}

int XpuFusedRecurrentKda(const XpuKdaRecurrentParams& params) {
  // Dispatch straight into the vendor kernels. The host delta-rule fallback was
  // only a default while an older D20261008 kernel faulted in xpu_launch_async
  // on XRE 5.0.21; the recurrence now runs on xfa::kimi_delta_attention
  // (multi-token) and infer_ops::fused_recurrent_kda (single-token), so the
  // default no longer routes KDA through the CPU.
  KLLM_CHECK_WITH_INFO(params.num_sequences >= 0 && params.cu_seqlens != nullptr && params.cu_host != nullptr,
                       "KDA recurrence requires cu_seqlens on the device and on the host");
  // The caller classifies the step once per forward, like xsglang's separate
  // extend/decode entry points and NVIDIA's num_chunks from the builder. The
  // wrapper no longer copies or scans cu_seqlens: on the decode path that was a
  // per-layer, per-step host pass that only re-derived what the caller knew.
  if (params.num_sequences == 0 || params.num_chunks == 0) {
    return 0;
  }
  return params.multi_token ? VendorKdaPrefill(params, params.num_chunks) : VendorKdaDecode(params);
}

extern "C" int launch_kda_row_copy_kernel(uint8_t* dst, const uint8_t* src, const int32_t* dst_rows,
                                          const int32_t* src_rows, int64_t num_rows, int64_t row_bytes,
                                          int64_t src_row_stride, int64_t dst_row_stride, void* stream);
extern "C" int launch_kda_split_fused_a_kernel(const uint16_t* src, uint16_t* qkv, uint16_t* beta, uint16_t* f_a,
                                               uint16_t* g_a, int64_t num_tokens, int64_t src_stride,
                                               int64_t qkv_cols, int64_t beta_cols, int64_t gate_dim, void* stream);
extern "C" int launch_kda_split_qkv_kernel(const uint16_t* qkv, uint16_t* q, uint16_t* k, uint16_t* v,
                                           int64_t num_tokens, int64_t qkv_stride, int64_t channels, void* stream);

namespace {
struct KdaVerifyScratch {
  void* conv_in{nullptr};
  void* conv_win{nullptr};
  void* rec_cache{nullptr};
  size_t conv_in_cap{0};
  size_t conv_win_cap{0};
  size_t rec_cap{0};
};
}  // namespace

int XpuKdaRowCopy(uint8_t* dst, const uint8_t* src, const int32_t* dst_rows, const int32_t* src_rows, int64_t num_rows,
                  int64_t row_bytes, int64_t src_row_stride, int64_t dst_row_stride, void* stream) {
  return launch_kda_row_copy_kernel(dst, src, dst_rows, src_rows, num_rows, row_bytes, src_row_stride, dst_row_stride,
                                    stream);
}

int XpuKdaSplitFusedA(const bfloat16* src, bfloat16* qkv, bfloat16* beta, bfloat16* f_a, bfloat16* g_a,
                      int64_t num_tokens, int64_t src_stride, int64_t qkv_cols, int64_t beta_cols, int64_t gate_dim,
                      void* stream) {
  return launch_kda_split_fused_a_kernel(reinterpret_cast<const uint16_t*>(src), reinterpret_cast<uint16_t*>(qkv),
                                         reinterpret_cast<uint16_t*>(beta), reinterpret_cast<uint16_t*>(f_a),
                                         reinterpret_cast<uint16_t*>(g_a), num_tokens, src_stride, qkv_cols, beta_cols,
                                         gate_dim, stream);
}

int XpuKdaSplitQkv(const bfloat16* qkv, bfloat16* q, bfloat16* k, bfloat16* v, int64_t num_tokens, int64_t qkv_stride,
                   int64_t channels, void* stream) {
  return launch_kda_split_qkv_kernel(reinterpret_cast<const uint16_t*>(qkv), reinterpret_cast<uint16_t*>(q),
                                     reinterpret_cast<uint16_t*>(k), reinterpret_cast<uint16_t*>(v), num_tokens,
                                     qkv_stride, channels, stream);
}

int XpuKdaPrepareVerifyScratch(int64_t conv_rows, int64_t conv_steps, int64_t conv_row_bytes, int64_t rec_rows,
                               int64_t rec_row_bytes, void* stream_raw, XpuKdaVerifyScratchView* out,
                               void* sync_stream) {
  // Static verify scratch can be accessed by both the prefetch side stream and the verify compute stream;
  // growth waits on both streams before freeing the previous allocation.
  static KdaVerifyScratch scratch;
  const XPUStream stream = static_cast<XPUStream>(stream_raw);
  const XPUStream other = static_cast<XPUStream>(sync_stream);
  const size_t conv_in_bytes = static_cast<size_t>(conv_rows * conv_row_bytes);
  const size_t conv_win_bytes = static_cast<size_t>(conv_rows * conv_steps * conv_row_bytes);
  const size_t rec_bytes = static_cast<size_t>(rec_rows * rec_row_bytes);
  if (EnsureScratch(&scratch.conv_in, &scratch.conv_in_cap, conv_in_bytes, stream, other) != 0 ||
      EnsureScratch(&scratch.conv_win, &scratch.conv_win_cap, conv_win_bytes, stream, other) != 0 ||
      EnsureScratch(&scratch.rec_cache, &scratch.rec_cap, rec_bytes, stream, other) != 0) {
    return -1;
  }
  out->conv_in = scratch.conv_in;
  out->conv_win = scratch.conv_win;
  out->rec_cache = scratch.rec_cache;
  return 0;
}

int XpuKdaConvVerify(const XpuKdaVerifyParams& p, void* scratch_conv_in, void* scratch_conv_win, void* scratch_ids) {
  auto* ctx = static_cast<xdnn::Context*>(p.ctx);
  const int64_t rows = p.num_sequences;
  const int64_t conv_row_bytes = p.state_len * p.conv_dim * static_cast<int64_t>(sizeof(bfloat16));
  if (!p.skip_conv_gather) {
    int rc = XpuKdaRowCopy(static_cast<uint8_t*>(scratch_conv_in), static_cast<const uint8_t*>(p.conv_state),
                           static_cast<const int32_t*>(scratch_ids), p.state_indices, rows, conv_row_bytes,
                           p.conv_row_stride_bytes, conv_row_bytes, p.stream);
    if (rc != 0) return rc;
  }
  baidu::xpu::api::VectorParam<int> cache_indices{nullptr, rows, static_cast<int*>(scratch_ids)};
  baidu::xpu::api::VectorParam<int> window_indices{nullptr, 0, nullptr};
  // Packed qkv is overwritten in-place; every intermediate conv window goes to compact [N, S] scratch.
  return baidu::xpu::xpudnn::causal_conv1d_update<::bfloat16, ::bfloat16, ::bfloat16, tfloat32>(
      ctx, reinterpret_cast<::bfloat16*>(const_cast<bfloat16*>(p.qkv)), reinterpret_cast<::bfloat16*>(p.conv_weight_wd),
      reinterpret_cast<::bfloat16*>(const_cast<bfloat16*>(p.qkv)), reinterpret_cast<::bfloat16*>(scratch_conv_in),
      reinterpret_cast<::bfloat16*>(scratch_conv_win), p.conv_dim, /*width=*/4,
      /*seqlen=*/static_cast<int>(p.tokens_per_sequence), /*num_cache_lines=*/static_cast<int>(rows),
      /*state_len=*/static_cast<int>(p.state_len), /*n=*/static_cast<int>(rows), /*bias=*/nullptr, nullptr, nullptr,
      nullptr, cache_indices, /*num_accepted_tokens=*/{}, /*cache_seqlens=*/{}, baidu::xpu::api::Activation_t::SWISH,
      /*pad_slot_id=*/-1, /*state_seq_stride=*/conv_row_bytes / 2,
      /*is_ncw=*/false, window_indices, /*trans_weight=*/true, /*conv_window_dedup=*/false);
}

int XpuKdaRecurrentVerify(const XpuKdaVerifyParams& p, void* scratch_rec_cache) {
  const int64_t steps = p.tokens_per_sequence;
  return infer_ops::fused_recurrent_kda_mtp<::bfloat16, float, float>(
      static_cast<xdnn::Context*>(p.ctx), reinterpret_cast<const ::bfloat16*>(p.q),
      reinterpret_cast<const ::bfloat16*>(p.k), reinterpret_cast<const ::bfloat16*>(p.v),
      reinterpret_cast<const ::bfloat16*>(p.raw_g), p.raw_beta, p.a_log, p.dt_bias, static_cast<const float*>(p.state),
      reinterpret_cast<::bfloat16*>(p.output), static_cast<float*>(p.state), static_cast<float*>(scratch_rec_cache),
      p.state_indices, /*hcache_indices=*/p.compact_group_indices, p.cu_seqlens,
      /*retrieve_parent_token=*/nullptr, /*stride_retrieve_seq=*/0, /*stride_retrieve_tok=*/0, p.scale, p.lower_bound,
      /*softplus_threshold=*/20.f, /*cache_steps=*/steps, /*N=*/p.num_sequences, /*T=*/p.num_sequences * steps,
      /*B=*/1, p.num_heads, p.head_dim, p.head_dim, /*num_states=*/p.num_states,
      /*stride_init_state_token=*/p.state_row_stride_elems, /*stride_final_state_token=*/p.state_row_stride_elems,
      p.has_dt_bias, p.has_lower_bound, /*use_qk_l2norm_in_kernel=*/true, /*use_initial_state=*/true,
      /*disable_state_update=*/true, /*cache_intermediate_states=*/true,
      /*has_eagle_tree_custom_attn_mask=*/false, /*beta_pre_sigmoided=*/false, /*zero_output_on_invalid_state=*/true);
}

}  // namespace ksana_llm
