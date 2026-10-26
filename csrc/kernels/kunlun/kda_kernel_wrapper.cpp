/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/kda_kernel_wrapper.h"

#include <xpu/runtime.h>
#include <xpu/xdnn.h>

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

int EnsureScratch(void** ptr, size_t* cap, size_t bytes, XPUStream stream) {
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
      baidu::xpu::api::sigmoid<float>(ctx, params.raw_beta, beta_sig, tokens * heads) != 0 ||
      baidu::xpu::api::constant<float>(ctx, h0_ptr, sequences * state_elems, 0.f) != 0) {
    return -1;
  }

  // The layer builds both host arrays from request metadata; xsglang does the
  // same (gdn_backend.py builds cu_seqlens_cpu from extend_seq_lens_cpu). There
  // is no device readback to fall back to.
  KLLM_CHECK_WITH_INFO(params.slots_host != nullptr,
                       "KDA prefill is missing state_indices on the host");
  const int32_t* slots = params.slots_host;
  auto* pool = static_cast<float*>(params.state);
  for (int64_t seq = 0; seq < sequences; ++seq) {
    const int32_t slot = slots[seq];
    const bool use_initial =
        params.has_initial_state != nullptr && params.has_initial_state[static_cast<size_t>(seq)] != 0;
    if (!use_initial || slot < 0) {
      continue;
    }
    if (baidu::xpu::api::copy<float>(ctx, pool + static_cast<int64_t>(slot) * state_stride, h0_ptr + seq * state_elems,
                                     state_elems) != 0) {
      return -1;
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

  for (int64_t seq = 0; seq < sequences; ++seq) {
    const int32_t slot = slots[seq];
    const int32_t begin = params.cu_host[static_cast<size_t>(seq)];
    const int32_t end = params.cu_host[static_cast<size_t>(seq) + 1];
    if (slot < 0) {
      const int64_t rows = static_cast<int64_t>(end - begin) * heads * dim;
      if (rows > 0 && baidu::xpu::api::constant<::bfloat16>(
                          ctx, reinterpret_cast<::bfloat16*>(params.output) + static_cast<int64_t>(begin) * heads * dim,
                          rows, ::bfloat16(0.f)) != 0) {
        return -1;
      }
      continue;
    }
    if (baidu::xpu::api::copy<float>(ctx, ht_ptr + seq * state_elems, pool + static_cast<int64_t>(slot) * state_stride,
                                     state_elems) != 0) {
      return -1;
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

}  // namespace ksana_llm
