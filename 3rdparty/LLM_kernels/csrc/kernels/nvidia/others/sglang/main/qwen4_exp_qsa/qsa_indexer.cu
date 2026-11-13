/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

// Fused QSA (Qwen4-Exp sparse attention) indexer-prep kernels.
//
// Adapted from sglang PR #36497
// `python/sglang/kernels/jit/csrc/attention/qsa_indexer.cuh`
// (Copyright 2023-2024 SGLang Team, Apache-2.0).
//
// Modifications w.r.t. the original:
//   * tvm-ffi TensorMatcher host wrappers -> plain C++ launchers taking raw
//     device pointers + cudaStream_t (Ksana LLM_kernels convention, shared
//     with the sibling topk / qwen4_exp_ple ports); shape checks become
//     KLLM_KERNEL_CHECK_WITH_INFO calls;
//   * `sgl_kernel/*` includes resolve to this tree's compatibility headers
//     (`others/sglang/main/include/sgl_kernel/*`); those headers keep the
//     helpers in the global namespace (`device::AlignedVector`,
//     `device::warp::reduce_sum`, `device::math::rsqrt`, `dtype_trait<T>`),
//     so the upstream `using namespace device` shorthand is spelled out;
//   * PDL wait/trigger resolve to the global pdl_compat templates; the
//     PDL launch uses cudaLaunchKernelEx with programmatic stream
//     serialization (same pattern as topk_softplus_sqrt/moe_fused_gate.cu);
//   * head_dim joins the launcher signature explicitly (upstream read it off
//     the weight tensor shape); the compile-time specialisation matrix
//     (dtype x {64,128,256} x neox x pdl) is otherwise identical.
//   The device kernel bodies are kept semantically identical to upstream.
//
// qsa_index_q_prep_kernel replaces, per token, the eager chain
//   split -> GemmaRMSNorm(index q) -> MRoPE(index q)
//   -> set_qsa_key_state_buffer(raw token k) -> set_qsa_rope_position_buffer
// with a single kernel launch. q rows are normalised per (token, head) and
// rotated with the model's (multimodal) RoPE; the raw k row and the RoPE
// coordinates are written to the indexer state buffers.
//
// qsa_index_k_compress_kernel replaces, per completed compress group,
//   gather group -> fp32 mean -> round to storage dtype -> GemmaRMSNorm
//   -> MRoPE(group-start position) -> set_qsa_compressed_k_buffer
// with one warp per group.
//
// Numerics follow the eager chain step by step so results are bit-identical:
//   - norm: fp32 sum of squares, rsqrt(mean + eps), x * nf * (1 + w) rounded
//     once to the storage dtype (matches sgl_kernel gemma_rmsnorm);
//   - rope: cos/sin are rounded to the storage dtype first, every elementary
//     multiply/add is rounded to the storage dtype, matching PyTorch's
//     opmath (fp32) + per-op rounding on 2-byte tensors;
//   - mean: fp32 sequential accumulation over the group, scaled by 1/ratio,
//     rounded to the storage dtype before the norm reads it.

#include "csrc/kernels/nvidia/others/sglang/main/qwen4_exp_qsa/qsa_indexer.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/math.cuh"
#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/pdl_compat.cuh"
#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/type.cuh"
#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/utils.cuh"
#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/vec.cuh"
#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/warp.cuh"
#include "csrc/utils/nvidia/assert.h"

namespace llm_kernels {
namespace nvidia {
namespace qsa {

namespace {

/// \brief Round a float to the storage dtype and back (one eager aten step).
/// The inline cvt keeps nvcc from folding the round-trip away: every eager
/// bf16/fp16 aten op rounds its result, and this kernel must round likewise.
template <typename T>
SGL_DEVICE float eager_round(float x) {
  return static_cast<float>(dtype_trait<T>::from(x));
}

template <>
SGL_DEVICE float eager_round<bf16_t>(float x) {
  uint16_t u;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(u) : "f"(x));
  return __bfloat162float(__ushort_as_bfloat16(u));
}

template <>
SGL_DEVICE float eager_round<fp16_t>(float x) {
  uint16_t u;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(u) : "f"(x));
  return __ushort_as_half(u);
}

/**
 * \brief Apply (M)RoPE to a normed row staged in shared memory.
 *
 * Reproduces the eager `get_cos_sin_with_position` + `apply_rotary_emb` chain:
 * `axis_map[i]` selects which position axis feeds pair index i (plain RoPE
 * uses all-zero maps; Qwen interleaved/sectioned MRoPE maps are built on the
 * host). The cos/sin cache row is [cos(half), sin(half)] of width rotary_dim.
 *
 * \tparam T          Storage element type: bf16_t | fp16_t.
 * \tparam kHeadDim   Compile-time head dimension (multiple of 32).
 * \tparam kIsNeox    true -> NeoX pairing (d, d+half); false -> GPT-J (2i, 2i+1).
 * \param smem_row    Normed row [kHeadDim], one warp cooperates.
 * \param out_row     Destination row [kHeadDim].
 * \param cos_sin_cache [num_positions, rotary_dim] fp32 cache.
 * \param axis_map    [rotary_dim/2] int32 position-axis selector per pair.
 * \param pos         Resolved per-axis positions for this token (>= 3 entries).
 * \param rotary_dim  Rotated prefix length; tail dims pass through.
 */
template <typename T, int kHeadDim, bool kIsNeox>
SGL_DEVICE void qsa_mrope_apply(const T* __restrict__ smem_row, T* __restrict__ out_row,
                                const float* __restrict__ cos_sin_cache, const int32_t* __restrict__ axis_map,
                                const int64_t* pos, const int32_t rotary_dim) {
  using namespace device;
  constexpr int kPerLane = kHeadDim / kWarpThreads;
  using vec_t = AlignedVector<T, kPerLane>;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const int32_t half = rotary_dim / 2;

  vec_t ov;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int32_t d = static_cast<int32_t>(lane * kPerLane) + i;
    T o;
    if constexpr (kIsNeox) {
      if (d < half) {
        const int32_t p = d + half;
        const float* row = cos_sin_cache + pos[axis_map[d]] * rotary_dim;
        const float c = eager_round<T>(row[d]);
        const float s = eager_round<T>(row[half + d]);
        const float nd = static_cast<float>(smem_row[d]);
        const float np = static_cast<float>(smem_row[p]);
        o = dtype_trait<T>::from(eager_round<T>(nd * c) - eager_round<T>(np * s));
      } else if (d < rotary_dim) {
        const int32_t p = d - half;
        const float* row = cos_sin_cache + pos[axis_map[p]] * rotary_dim;
        const float c = eager_round<T>(row[p]);
        const float s = eager_round<T>(row[half + p]);
        const float nd = static_cast<float>(smem_row[d]);
        const float np = static_cast<float>(smem_row[p]);
        o = dtype_trait<T>::from(eager_round<T>(nd * c) + eager_round<T>(np * s));
      } else {
        o = smem_row[d];
      }
    } else {
      if (d < rotary_dim) {
        const int32_t p = d / 2;
        const float* row = cos_sin_cache + pos[axis_map[p]] * rotary_dim;
        const float c = eager_round<T>(row[p]);
        const float s = eager_round<T>(row[half + p]);
        const int32_t q = (d % 2 == 0) ? d + 1 : d - 1;
        const float nd = static_cast<float>(smem_row[d]);
        const float nq = static_cast<float>(smem_row[q]);
        const float t1 = eager_round<T>(nd * c);
        const float t2 = eager_round<T>(nq * s);
        o = dtype_trait<T>::from((d % 2 == 0) ? t1 - t2 : t1 + t2);
      } else {
        o = smem_row[d];
      }
    }
    ov[i] = o;
  }
  ov.store(out_row, lane);  // offset is in vector units
}

/**
 * \brief Gemma RMSNorm of one row into shared memory (warp-cooperative).
 *
 * out = x * rsqrt(mean(x^2) + eps) * (1 + w), fp32 math with one rounding.
 * The sum-of-squares uses flashinfer RMSNormKernel's exact partial layout
 * (vec_size = 8 for 2-byte dtypes, thread t sums elements [8t, 8t+8), inactive
 * lanes contribute 0, xor butterfly over the warp) so results stay bit-equal
 * to the eager sgl_kernel gemma_rmsnorm this replaces.
 */
template <typename T, int kHeadDim>
SGL_DEVICE void qsa_gemma_norm_row(const T* __restrict__ x_row, const T* __restrict__ weight, const float eps,
                                   T* __restrict__ smem_row) {
  using namespace device;
  constexpr int kPerLane = kHeadDim / kWarpThreads;
  using vec_t = AlignedVector<T, kPerLane>;
  const uint32_t lane = threadIdx.x % kWarpThreads;

  vec_t xv, wv;
  xv.load(x_row, lane);  // offset is in vector units
  wv.load(weight, lane);

  float xf[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    xf[i] = static_cast<float>(xv[i]);
  }

  static_assert(kHeadDim % 8 == 0);
  constexpr uint32_t kNormThreads = kHeadDim / 8;
  float ss = 0.0f;
  if (lane < kNormThreads) {
    AlignedVector<T, 4> va, vb;
    va.load(x_row, lane * 2);      // elements [8*lane, 8*lane+4)
    vb.load(x_row, lane * 2 + 1);  // elements [8*lane+4, 8*lane+8)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float f = static_cast<float>(va[i]);
      ss += f * f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float f = static_cast<float>(vb[i]);
      ss += f * f;
    }
  }
  ss = device::warp::reduce_sum(ss);
  const float nf = device::math::rsqrt(ss / kHeadDim + eps);

#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const float wf = static_cast<float>(wv[i]);
    smem_row[lane * kPerLane + i] = dtype_trait<T>::from(xf[i] * nf * (1.0f + wf));
  }
  __syncwarp();
}

struct QsaIndexQPrepParams {
  const void* qk;                 // [tokens, (num_q_heads + 1) * kHeadDim]
  void* q_out;                    // [tokens, q_heads_padded, kHeadDim]
  const void* weight;             // [kHeadDim]
  const float* cos_sin_cache;     // [positions_capacity, rotary_dim]
  const int32_t* axis_map;        // [rotary_dim / 2]
  const int64_t* positions;       // [num_axes, tokens] (row stride may exceed tokens)
  const int64_t* cache_loc;       // [tokens]
  void* key_state_buffer;         // [slots, kHeadDim]
  int64_t* rope_position_buffer;  // [slots, 3]
  int64_t positions_stride;
  int32_t num_axes;
  int32_t num_q_heads;
  int32_t q_heads_padded;
  int32_t rotary_dim;
  float eps;
};

/**
 * \brief Per-token fused index-Q prep: gemma norm + MRoPE for every query
 * head, zero-fill of padded heads, raw token-K store and RoPE-position store.
 * One CTA (4 warps) per token; one warp per query head.
 */
template <typename T, int kHeadDim, bool kIsNeox, bool kUsePDL>
__global__ __launch_bounds__(128) void qsa_index_q_prep_kernel(const QsaIndexQPrepParams __grid_constant__ params) {
  using namespace device;
  constexpr int kPerLane = kHeadDim / kWarpThreads;
  using vec_t = AlignedVector<T, kPerLane>;
  const uint32_t token = blockIdx.x;
  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  __shared__ T smem_rows[4][kHeadDim];

  PDLWaitPrimary<kUsePDL>();

  const int64_t qk_row = static_cast<int64_t>(token) * (params.num_q_heads + 1) * kHeadDim;
  const int64_t loc = params.cache_loc[token];
  int64_t pos[3];
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    const int64_t ax = a < params.num_axes ? a : 0;
    pos[a] = params.positions[ax * params.positions_stride + token];
  }

  for (int32_t h = static_cast<int32_t>(warp); h < params.q_heads_padded; h += 4) {
    T* out_row =
        static_cast<T*>(params.q_out) + (static_cast<int64_t>(token) * params.q_heads_padded + h) * kHeadDim;
    if (h < params.num_q_heads) {
      const T* x_row = static_cast<const T*>(params.qk) + qk_row + h * kHeadDim;
      qsa_gemma_norm_row<T, kHeadDim>(x_row, static_cast<const T*>(params.weight), params.eps, smem_rows[warp]);
      qsa_mrope_apply<T, kHeadDim, kIsNeox>(smem_rows[warp], out_row, params.cos_sin_cache, params.axis_map, pos,
                                            params.rotary_dim);
    } else {
      vec_t zv;
      zv.fill(dtype_trait<T>::from(0.0f));
      zv.store(out_row, lane);  // offset is in vector units
    }
  }

  // Raw token-K and RoPE coordinates are stored for every token, whether or
  // not the token completes a compression group.
  if (warp == 0) {
    vec_t kv;
    kv.load(static_cast<const T*>(params.qk) + qk_row + params.num_q_heads * kHeadDim, lane);  // vector units
    kv.store(static_cast<T*>(params.key_state_buffer) + loc * kHeadDim, lane);
  }
  if (warp == 1 && lane < 3) {
    params.rope_position_buffer[loc * 3 + lane] = pos[lane];
  }

  PDLTriggerSecondary<kUsePDL>();
}

struct QsaIndexKCompressParams {
  const void* key_state_buffer;         // [slots, kHeadDim]
  const int32_t* group_locs;            // [groups, compress_ratio]
  const int64_t* rope_position_buffer;  // [slots, 3]
  const float* cos_sin_cache;           // [positions_capacity, rotary_dim]
  const int32_t* axis_map;              // [rotary_dim / 2]
  const void* weight;                   // [kHeadDim]
  const int32_t* write_locs;            // [groups]
  void* compressed_k_buffer;            // [compressed_slots, kHeadDim]
  int32_t compress_ratio;
  int32_t rotary_dim;
  int32_t num_groups;
  float eps;
};

/**
 * \brief Per-group compressed-K prep: fp32 mean over the group, gemma norm,
 * MRoPE at the group-start position, store into the compressed cache.
 * One warp per group.
 */
template <typename T, int kHeadDim, bool kIsNeox, bool kUsePDL>
__global__ __launch_bounds__(128) void
qsa_index_k_compress_kernel(const QsaIndexKCompressParams __grid_constant__ params) {
  using namespace device;
  constexpr int kPerLane = kHeadDim / kWarpThreads;
  using vec_t = AlignedVector<T, kPerLane>;
  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t group = blockIdx.x * 4 + warp;
  if (group >= static_cast<uint32_t>(params.num_groups)) {
    return;
  }
  __shared__ T smem_rows[4][kHeadDim];

  PDLWaitPrimary<kUsePDL>();

  const int32_t* locs = params.group_locs + group * params.compress_ratio;
  const int32_t loc0 = locs[0];

  // fp32 mean over the group, rounded to the storage dtype exactly like
  // average_pool_qsa_keys (float().mean(dim=1).to(dtype)).
  float mf[kPerLane];
  {
    float acc[kPerLane];
    for (int32_t r = 0; r < params.compress_ratio; ++r) {
      vec_t v;
      v.load(static_cast<const T*>(params.key_state_buffer) + static_cast<int64_t>(locs[r]) * kHeadDim,
             lane);  // offset is in vector units
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        const float f = static_cast<float>(v[i]);
        acc[i] = (r == 0) ? f : acc[i] + f;
      }
    }
    const float inv_ratio = 1.0f / static_cast<float>(params.compress_ratio);
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const T m = dtype_trait<T>::from(acc[i] * inv_ratio);
      mf[i] = static_cast<float>(m);
      smem_rows[warp][lane * kPerLane + i] = m;
    }
    __syncwarp();
    // Sum of squares in flashinfer RMSNormKernel's exact partial layout
    // (thread t sums elements [8t, 8t+8), inactive lanes contribute 0), so
    // the result stays bit-equal to the eager k_layernorm this replaces.
    static_assert(kHeadDim % 8 == 0);
    float ss = 0.0f;
    if (lane < kHeadDim / 8) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float f = static_cast<float>(smem_rows[warp][lane * 8 + j]);
        ss += f * f;
      }
    }
    ss = device::warp::reduce_sum(ss);
    const float nf = device::math::rsqrt(ss / kHeadDim + params.eps);
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const float wf = static_cast<float>(static_cast<const T*>(params.weight)[lane * kPerLane + i]);
      smem_rows[warp][lane * kPerLane + i] = dtype_trait<T>::from(mf[i] * nf * (1.0f + wf));
    }
    __syncwarp();
  }

  int64_t pos[3];
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    pos[a] = params.rope_position_buffer[static_cast<int64_t>(loc0) * 3 + a];
  }

  T* out_row =
      static_cast<T*>(params.compressed_k_buffer) + static_cast<int64_t>(params.write_locs[group]) * kHeadDim;
  qsa_mrope_apply<T, kHeadDim, kIsNeox>(smem_rows[warp], out_row, params.cos_sin_cache, params.axis_map, pos,
                                        params.rotary_dim);

  PDLTriggerSecondary<kUsePDL>();
}

/// \brief Launch a 128-thread indexer kernel, with or without PDL
/// (cudaLaunchAttributeProgrammaticStreamSerialization when enabled —
/// same pattern as topk_softplus_sqrt/moe_fused_gate.cu).
template <typename KernelT, typename ParamsT>
void launch_indexer_kernel(KernelT kernel, uint32_t grid, const ParamsT& params, bool use_pdl, cudaStream_t stream) {
  if (use_pdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, params);
  } else {
    kernel<<<grid, 128, 0, stream>>>(params);
  }
}

// Host-side dispatch over the compile-time (head_dim, is_neox, pdl) matrix,
// mirroring upstream's JIT specialisation keys (dtype rides the template `T`).
template <typename T, int kHeadDim, bool kIsNeox>
void launch_q_prep(const QsaIndexQPrepParams& params, int64_t num_tokens, bool use_pdl, cudaStream_t stream) {
  const uint32_t grid = static_cast<uint32_t>(num_tokens);
  if (use_pdl) {
    launch_indexer_kernel(qsa_index_q_prep_kernel<T, kHeadDim, kIsNeox, true>, grid, params, true, stream);
  } else {
    launch_indexer_kernel(qsa_index_q_prep_kernel<T, kHeadDim, kIsNeox, false>, grid, params, false, stream);
  }
}

template <typename T, int kHeadDim>
void launch_q_prep_neox(const QsaIndexQPrepParams& params, int64_t num_tokens, bool is_neox, bool use_pdl,
                        cudaStream_t stream) {
  if (is_neox) {
    launch_q_prep<T, kHeadDim, true>(params, num_tokens, use_pdl, stream);
  } else {
    launch_q_prep<T, kHeadDim, false>(params, num_tokens, use_pdl, stream);
  }
}

template <typename T>
void launch_q_prep_head_dim(const QsaIndexQPrepParams& params, int64_t num_tokens, int64_t head_dim, bool is_neox,
                            bool use_pdl, cudaStream_t stream) {
  switch (head_dim) {
    case 64:
      launch_q_prep_neox<T, 64>(params, num_tokens, is_neox, use_pdl, stream);
      break;
    case 128:
      launch_q_prep_neox<T, 128>(params, num_tokens, is_neox, use_pdl, stream);
      break;
    case 256:
      launch_q_prep_neox<T, 256>(params, num_tokens, is_neox, use_pdl, stream);
      break;
    default:
      break;  // Callers validate head_dim; unreachable.
  }
}

template <typename T, int kHeadDim, bool kIsNeox>
void launch_k_compress(const QsaIndexKCompressParams& params, int64_t num_groups, bool use_pdl, cudaStream_t stream) {
  const uint32_t grid = static_cast<uint32_t>((num_groups + 3) / 4);
  if (use_pdl) {
    launch_indexer_kernel(qsa_index_k_compress_kernel<T, kHeadDim, kIsNeox, true>, grid, params, true, stream);
  } else {
    launch_indexer_kernel(qsa_index_k_compress_kernel<T, kHeadDim, kIsNeox, false>, grid, params, false, stream);
  }
}

template <typename T, int kHeadDim>
void launch_k_compress_neox(const QsaIndexKCompressParams& params, int64_t num_groups, bool is_neox, bool use_pdl,
                            cudaStream_t stream) {
  if (is_neox) {
    launch_k_compress<T, kHeadDim, true>(params, num_groups, use_pdl, stream);
  } else {
    launch_k_compress<T, kHeadDim, false>(params, num_groups, use_pdl, stream);
  }
}

template <typename T>
void launch_k_compress_head_dim(const QsaIndexKCompressParams& params, int64_t num_groups, int64_t head_dim,
                                bool is_neox, bool use_pdl, cudaStream_t stream) {
  switch (head_dim) {
    case 64:
      launch_k_compress_neox<T, 64>(params, num_groups, is_neox, use_pdl, stream);
      break;
    case 128:
      launch_k_compress_neox<T, 128>(params, num_groups, is_neox, use_pdl, stream);
      break;
    case 256:
      launch_k_compress_neox<T, 256>(params, num_groups, is_neox, use_pdl, stream);
      break;
    default:
      break;  // Callers validate head_dim; unreachable.
  }
}

}  // namespace

void launch_qsa_index_q_prep(const void* qk, void* q_out, const void* weight, const float* cos_sin_cache,
                             const int32_t* axis_map, const int64_t* positions, int64_t positions_stride,
                             int32_t num_axes, const int64_t* cache_loc, void* key_state_buffer,
                             int64_t* rope_position_buffer, int64_t num_tokens, int64_t num_q_heads,
                             int64_t q_heads_padded, int64_t head_dim, int64_t rotary_dim, float eps, bool is_neox,
                             bool dtype_is_bf16, bool use_pdl, cudaStream_t stream) {
  KLLM_KERNEL_CHECK_WITH_INFO(num_tokens > 0, "qsa_index_q_prep: no tokens");
  KLLM_KERNEL_CHECK_WITH_INFO(num_axes == 1 || num_axes == 3,
                              "qsa_index_q_prep: positions must have 1 or 3 axes, got %d", num_axes);
  KLLM_KERNEL_CHECK_WITH_INFO(q_heads_padded >= num_q_heads, "qsa_index_q_prep: padded heads %ld < num_q_heads %ld",
                              static_cast<long>(q_heads_padded), static_cast<long>(num_q_heads));
  KLLM_KERNEL_CHECK_WITH_INFO(head_dim == 64 || head_dim == 128 || head_dim == 256,
                              "qsa_index_q_prep: head_dim must be 64, 128 or 256, got %ld",
                              static_cast<long>(head_dim));
  KLLM_KERNEL_CHECK_WITH_INFO(rotary_dim > 0 && rotary_dim % 2 == 0 && rotary_dim <= head_dim,
                              "qsa_index_q_prep: invalid rotary_dim %ld for head_dim %ld",
                              static_cast<long>(rotary_dim), static_cast<long>(head_dim));

  const auto params = QsaIndexQPrepParams{
      .qk = qk,
      .q_out = q_out,
      .weight = weight,
      .cos_sin_cache = cos_sin_cache,
      .axis_map = axis_map,
      .positions = positions,
      .cache_loc = cache_loc,
      .key_state_buffer = key_state_buffer,
      .rope_position_buffer = rope_position_buffer,
      .positions_stride = positions_stride,
      .num_axes = num_axes,
      .num_q_heads = static_cast<int32_t>(num_q_heads),
      .q_heads_padded = static_cast<int32_t>(q_heads_padded),
      .rotary_dim = static_cast<int32_t>(rotary_dim),
      .eps = eps,
  };
  if (dtype_is_bf16) {
    launch_q_prep_head_dim<bf16_t>(params, num_tokens, head_dim, is_neox, use_pdl, stream);
  } else {
    launch_q_prep_head_dim<fp16_t>(params, num_tokens, head_dim, is_neox, use_pdl, stream);
  }
}

void launch_qsa_index_k_compress(const void* key_state_buffer, const int32_t* group_locs,
                                 const int64_t* rope_position_buffer, const float* cos_sin_cache,
                                 const int32_t* axis_map, const void* weight, const int32_t* write_locs,
                                 void* compressed_k_buffer, int64_t num_groups, int64_t compress_ratio,
                                 int64_t head_dim, int64_t rotary_dim, float eps, bool is_neox, bool dtype_is_bf16,
                                 bool use_pdl, cudaStream_t stream) {
  KLLM_KERNEL_CHECK_WITH_INFO(num_groups > 0, "qsa_index_k_compress: no groups");
  KLLM_KERNEL_CHECK_WITH_INFO(compress_ratio > 0 && compress_ratio <= 16,
                              "qsa_index_k_compress: invalid compress_ratio %ld", static_cast<long>(compress_ratio));
  KLLM_KERNEL_CHECK_WITH_INFO(head_dim == 64 || head_dim == 128 || head_dim == 256,
                              "qsa_index_k_compress: head_dim must be 64, 128 or 256, got %ld",
                              static_cast<long>(head_dim));
  KLLM_KERNEL_CHECK_WITH_INFO(rotary_dim > 0 && rotary_dim % 2 == 0 && rotary_dim <= head_dim,
                              "qsa_index_k_compress: invalid rotary_dim %ld for head_dim %ld",
                              static_cast<long>(rotary_dim), static_cast<long>(head_dim));

  const auto params = QsaIndexKCompressParams{
      .key_state_buffer = key_state_buffer,
      .group_locs = group_locs,
      .rope_position_buffer = rope_position_buffer,
      .cos_sin_cache = cos_sin_cache,
      .axis_map = axis_map,
      .weight = weight,
      .write_locs = write_locs,
      .compressed_k_buffer = compressed_k_buffer,
      .compress_ratio = static_cast<int32_t>(compress_ratio),
      .rotary_dim = static_cast<int32_t>(rotary_dim),
      .num_groups = static_cast<int32_t>(num_groups),
      .eps = eps,
  };
  if (dtype_is_bf16) {
    launch_k_compress_head_dim<bf16_t>(params, num_groups, head_dim, is_neox, use_pdl, stream);
  } else {
    launch_k_compress_head_dim<fp16_t>(params, num_groups, head_dim, is_neox, use_pdl, stream);
  }
}

}  // namespace qsa
}  // namespace nvidia
}  // namespace llm_kernels
