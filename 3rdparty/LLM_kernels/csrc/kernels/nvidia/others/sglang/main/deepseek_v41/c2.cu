/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v41/c2.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/tile.cuh"
#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/type.cuh"
#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/utils.cuh"
#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/vec.cuh"
#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/warp.cuh"
#include "csrc/utils/nvidia/cuda_utils.h"

namespace llm_kernels {
namespace nvidia {

using namespace llm_kernels::utils;

/// \brief Need to improve register usage to reduce latency
#define C2_KERNEL __global__ __launch_bounds__(128, 4)

struct Compress2DecodeParams {
  /** \brief Shape: `[num_req_slots * ring_size, head_dim * 2]` in the kv_score_input dtype, row | kv | score | */
  void* __restrict__ kv_score_buffer;
  /** \brief Shape: `[batch_size, head_dim * 2]`, row | kv | score | */
  const void* __restrict__ kv_score_input;
  /** \brief Shape: `[batch_size, head_dim]` bf16 out: post-norm pre-RoPE latent (odd rows) */
  void* __restrict__ kv_compressed_output;
  /** \brief Shape: `[batch_size, ]` cumulative token position of each token */
  const int32_t* __restrict__ positions;
  /** \brief Shape: `[batch_size, ]` state-ring slot index of each token's request */
  const int32_t* __restrict__ indices;
  /** \brief Shape: `[head_dim]` bf16 RMSNorm weight */
  const void* __restrict__ norm_weight;
  /** \brief RMSNorm epsilon */
  float eps;
  /** \brief Parking ring width per request, >= 2 */
  uint32_t ring_size;
  /** \NOTE: `batch_size` == number of decode tokens (one per request) */
  uint32_t batch_size;
};

struct Compress2PrefillParams {
  /** \brief Shape: `[num_req_slots * ring_size, head_dim * 2]` in the kv_score_input dtype, row | kv | score | */
  void* __restrict__ kv_score_buffer;
  /** \brief Shape: `[num_q_tokens, head_dim * 2]`, row | kv | score | */
  const void* __restrict__ kv_score_input;
  /** \brief Shape: `[num_q_tokens, head_dim]` bf16 out: post-norm pre-RoPE latent on odd rows; even rows stay
   *          unwritten (row validity is derivable from (positions, ratio)) */
  void* __restrict__ kv_compressed_output;
  /** \brief Shape: `[num_q_tokens, ]` cumulative token position of each token */
  const int32_t* __restrict__ positions;
  /** \brief Shape: `[num_q_tokens, ]` state-ring slot index of each token's request */
  const int32_t* __restrict__ indices;
  /** \brief Shape: `[head_dim]` bf16 RMSNorm weight */
  const void* __restrict__ norm_weight;
  /** \brief RMSNorm epsilon */
  float eps;
  /** \brief Parking ring width per request, >= 2 */
  uint32_t ring_size;
  uint32_t num_q_tokens;
};

// -----------------------------------------------------------------------------
// Device helpers
// -----------------------------------------------------------------------------

/// \brief Elements each lane owns within one head_dim half: 16 at head_dim 512.
/// A bf16 16B vector (8 elements) does not tile like an fp32 one (4), so
/// helpers use explicit addressing: lane `l` owns `[l * 16, (l + 1) * 16)`.
constexpr int kC2LaneElems = 16;

/// \brief Park one token's kv + score into its state ring slot (dtype-preserving 16B vector copy).
template <typename InFloat>
SGL_DEVICE void c2_write(InFloat* kv_score_buf, const InFloat* kv_score_src, const int64_t head_dim) {
  using namespace device;

  constexpr int kVec = sizeof(InFloat) == 2 ? 8 : 4;
  using Storage = AlignedVector<InFloat, kVec>;
  const int32_t lane = threadIdx.x % kWarpThreads;
  const int32_t vec_per_lane = kC2LaneElems / kVec;
  // Lane `l` owns [l * kC2LaneElems, (l + 1) * kC2LaneElems) of each half.
  const InFloat* src = kv_score_src + lane * kC2LaneElems;
  InFloat* dst = kv_score_buf + lane * kC2LaneElems;

  /// NOTE: Layout | [0, head_dim) = kv | [head_dim, 2 * head_dim) = score |
#pragma unroll
  for (int32_t i = 0; i < vec_per_lane; ++i) {
    const Storage kv = *reinterpret_cast<const Storage*>(src + head_dim * 0 + i * kVec);
    const Storage score = *reinterpret_cast<const Storage*>(src + head_dim * 1 + i * kVec);
    *reinterpret_cast<Storage*>(dst + head_dim * 0 + i * kVec) = kv;
    *reinterpret_cast<Storage*>(dst + head_dim * 1 + i * kVec) = score;
  }
}

/// \brief Load one kv + score half-row as fp32 (bf16 widens on load).
template <typename InFloat>
SGL_DEVICE void c2_load_fp32(const InFloat* kv_score_src, const int64_t head_dim, float* kv, float* score) {
  using namespace device;

  constexpr int kVec = sizeof(InFloat) == 2 ? 8 : 4;
  using Storage = AlignedVector<InFloat, kVec>;
  const int32_t lane = threadIdx.x % kWarpThreads;
  const int32_t vec_per_lane = kC2LaneElems / kVec;
  const InFloat* src = kv_score_src + lane * kC2LaneElems;

#pragma unroll
  for (int32_t i = 0; i < vec_per_lane; ++i) {
    const Storage kv_vec = *reinterpret_cast<const Storage*>(src + head_dim * 0 + i * kVec);
    const Storage score_vec = *reinterpret_cast<const Storage*>(src + head_dim * 1 + i * kVec);
    const int32_t e = i * kVec;
#pragma unroll
    for (int32_t j = 0; j < kVec; ++j) {
      kv[e + j] = cast<float>(kv_vec[j]);
      score[e + j] = cast<float>(score_vec[j]);
    }
  }
}

/// \brief expf that survives --use_fast_math (double-precision exp is not remapped).
SGL_DEVICE float c2_accurate_expf(float d) {
  return d == 0.0f ? 1.0f : static_cast<float>(exp(static_cast<double>(d)));
}

/// \brief Per-dimension 2-way softmax pooling with the even partner, sglang c2.cuh's
/// closed form: with two scores, `exp(-|s0 - s1|)` is the whole softmax -- one exp,
/// argument always <= 0, no max-subtraction and no overflow.
SGL_DEVICE void c2_forward(const float* kv, const float* score, const float* partner_kv, const float* partner_score,
                           float* pooled) {
#pragma unroll
  for (int32_t e = 0; e < kC2LaneElems; ++e) {
    const float delta = partner_score[e] - score[e];
    const float scale = c2_accurate_expf(-fabsf(delta));
    const float scale_0 = delta > 0.0f ? 1.0f : scale;
    const float scale_1 = delta > 0.0f ? scale : 1.0f;
    pooled[e] = __fdiv_rn(partner_kv[e] * scale_0 + kv[e] * scale_1, 1.0f + scale);
  }
}

/// \brief finish() for one pooling row: round to bf16 BEFORE the norm statistic
/// (`finish` casts to bf16 first, so the sum of squares must see the rounded
/// values), RMSNorm in fp32 with the bf16 weight, publish the pre-RoPE bf16
/// latent (the RoPE + store tail lives in c1.cu's flash_c1_norm_rope_store
/// with norm_weight = nullptr).
template <int64_t kHeadDim>
SGL_DEVICE void c2_finish_norm(const float* pooled, __nv_bfloat16* kv_out, const void* norm_weight_v, float eps) {
  using namespace device;

  const int32_t lane = threadIdx.x % kWarpThreads;
  const auto* norm_weight = static_cast<const __nv_bfloat16*>(norm_weight_v);

  float data[kC2LaneElems];
  float local_sqrsum = 0.0f;
#pragma unroll
  for (int32_t e = 0; e < kC2LaneElems; ++e) {
    data[e] = cast<float>(cast<__nv_bfloat16>(pooled[e]));
    local_sqrsum += data[e] * data[e];
  }
  const float sqrsum = warp::reduce_sum(local_sqrsum);
  constexpr float kInvScale = 1.0f / static_cast<float>(kHeadDim);
  const float norm_factor = math::rsqrt(sqrsum * kInvScale + eps);

  using StorageOut = AlignedVector<__nv_bfloat16, 8>;
  const auto* weight = norm_weight + lane * kC2LaneElems;
  auto* out = kv_out + lane * kC2LaneElems;
#pragma unroll
  for (int32_t i = 0; i < kC2LaneElems / 8; ++i) {
    StorageOut vec;
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      const int32_t e = i * 8 + j;
      vec[j] = cast<__nv_bfloat16>(data[e] * norm_factor * cast<float>(weight[e]));
    }
    *reinterpret_cast<StorageOut*>(out + i * 8) = vec;
  }
}

// -----------------------------------------------------------------------------
// Kernels
// -----------------------------------------------------------------------------
// One warp per token, each lane owning kC2LaneElems consecutive elements of
// each half (kC2LaneElems = kHeadDim / kWarpThreads = 16). Unlike sglang's
// CTA-per-token c2 (whose 256-thread layout serves the per-64 ue8m0 amax
// reduction of its fp8 store), this port stops at the published latent -- the
// only reduction is the RMSNorm statistic, warp-held, no shared memory -- and
// decode and prefill share one helper set.

/// \brief Decode: one token per request, pooling + parking + RMSNorm fused. An
/// odd position pools with its partner at (pos-1)%ring and parks nothing (ring
/// reads only ever target even slots); an even position only parks at pos%ring.
template <int64_t kHeadDim, typename InFloat>
C2_KERNEL void flash_c2_decode_kernel(const __grid_constant__ Compress2DecodeParams params) {
  using namespace device;

  constexpr int64_t kElementSize = kHeadDim * 2;
  static_assert(kHeadDim == kC2LaneElems * kWarpThreads, "One warp must cover the whole head");

  const uint32_t global_bid = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpThreads;

  if (global_bid >= params.batch_size) return;

  const int32_t slot = params.indices[global_bid];
  const int32_t pos = params.positions[global_bid];

  auto* kv_score_buffer = static_cast<InFloat*>(params.kv_score_buffer);
  const auto* kv_src = static_cast<const InFloat*>(params.kv_score_input) + global_bid * kElementSize;
  auto* kv_out = static_cast<__nv_bfloat16*>(params.kv_compressed_output) + global_bid * kHeadDim;

  const InFloat* partner =
      kv_score_buffer + (static_cast<int64_t>(slot) * params.ring_size + (pos - 1) % params.ring_size) * kElementSize;
  InFloat* state_row =
      kv_score_buffer + (static_cast<int64_t>(slot) * params.ring_size + pos % params.ring_size) * kElementSize;

  PDLWaitPrimary</*kUsePDL=*/true>();

  if ((pos & 1) == 0) {
    // Even position: park -- the partner of the request's next odd position.
    c2_write<InFloat>(state_row, kv_src, kHeadDim);
    PDLTriggerSecondary</*kUsePDL=*/true>();
    return;
  }

  // Odd position: pool with the parked partner, then finish(). No park: the
  // row is dead once folded into the latent (its slot is odd, never read).
  float kv[kC2LaneElems], score[kC2LaneElems], partner_kv[kC2LaneElems], partner_score[kC2LaneElems];
  c2_load_fp32<InFloat>(kv_src, kHeadDim, kv, score);
  c2_load_fp32<InFloat>(partner, kHeadDim, partner_kv, partner_score);
  float pooled[kC2LaneElems];
  c2_forward(kv, score, partner_kv, partner_score, pooled);

  c2_finish_norm<kHeadDim>(pooled, kv_out, params.norm_weight, params.eps);
  PDLTriggerSecondary</*kUsePDL=*/true>();
}

/// \brief Prefill / extend (also the MTP-verify entry): pooling pass (kWrite =
/// false) then parking pass, two launches. Reads must precede ring writes
/// across the batch (a request's first row reads the slot a later same-slot
/// row would overwrite), so parking cannot fuse into pooling; the parking
/// pass's PDLWaitPrimary orders its ring writes after the pooling grid.
///
/// The pooling pass fuses the decode epilogue on each odd row: finish(). Even
/// rows write nothing (their output row stays unwritten, like decode).
template <int64_t kHeadDim, typename InFloat, bool kWrite>
C2_KERNEL void flash_c2_prefill_kernel(const __grid_constant__ Compress2PrefillParams params) {
  using namespace device;

  constexpr int64_t kElementSize = kHeadDim * 2;
  static_assert(kHeadDim == kC2LaneElems * kWarpThreads, "One warp must cover the whole head");

  const uint32_t global_pid = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpThreads;

  if (global_pid >= params.num_q_tokens) return;

  const int32_t slot = params.indices[global_pid];
  const int32_t pos = params.positions[global_pid];

  auto* kv_score_buffer = static_cast<InFloat*>(params.kv_score_buffer);
  const auto* kv_score_input = static_cast<const InFloat*>(params.kv_score_input);
  const auto* kv_src = kv_score_input + global_pid * kElementSize;
  auto* kv_out = static_cast<__nv_bfloat16*>(params.kv_compressed_output) + global_pid * kHeadDim;

  InFloat* state_row =
      kv_score_buffer + (static_cast<int64_t>(slot) * params.ring_size + pos % params.ring_size) * kElementSize;

  PDLWaitPrimary</*kUsePDL=*/true>();

  if constexpr (!kWrite) {
    if ((pos & 1) == 0) {
      // Even position: completes no group; its output row stays unwritten
      // (like decode), the caller derives row validity from (positions, ratio).
      PDLTriggerSecondary</*kUsePDL=*/true>();
    } else {
      // Odd position: pool with the partner at pos - 1 -- the previous batch
      // row when it is the same request one position behind, else the ring
      // (a cross-chunk or pre-rejection partner).
      const bool in_batch =
          global_pid > 0 && params.indices[global_pid - 1] == slot && params.positions[global_pid - 1] == pos - 1;
      float kv[kC2LaneElems], score[kC2LaneElems], partner_kv[kC2LaneElems], partner_score[kC2LaneElems];
      c2_load_fp32<InFloat>(kv_src, kHeadDim, kv, score);
      if (in_batch) {
        c2_load_fp32<InFloat>(kv_score_input + static_cast<int64_t>(global_pid - 1) * kElementSize, kHeadDim,
                              partner_kv, partner_score);
      } else {
        const InFloat* partner =
            kv_score_buffer +
            (static_cast<int64_t>(slot) * params.ring_size + (pos - 1) % params.ring_size) * kElementSize;
        c2_load_fp32<InFloat>(partner, kHeadDim, partner_kv, partner_score);
      }
      float pooled[kC2LaneElems];
      c2_forward(kv, score, partner_kv, partner_score, pooled);
      c2_finish_norm<kHeadDim>(pooled, kv_out, params.norm_weight, params.eps);
      // Trigger before returning: the parking pass's ring writes wait for the
      // full pooling grid (the ring reads above precede this on every path).
      PDLTriggerSecondary</*kUsePDL=*/true>();
    }
  } else {
    // Parking pass: park the last `ring_size` rows of each request's run.
    // ring_size consecutive positions are distinct mod ring_size, so each
    // parked row owns a distinct slot and a regenerated (rejected) suffix
    // overwrites exactly its own slot while earlier rows are superseded.
    uint32_t trailing = 0;
    for (uint32_t k = 1; k <= params.ring_size; ++k) {
      const uint32_t j = global_pid + k;
      if (j >= params.num_q_tokens || params.indices[j] != slot) {
        break;
      }
      ++trailing;
    }
    if (trailing < params.ring_size) {
      c2_write<InFloat>(state_row, kv_src, kHeadDim);
    }
    PDLTriggerSecondary</*kUsePDL=*/true>();
  }
}

// -----------------------------------------------------------------------------
// Host launcher helpers
// -----------------------------------------------------------------------------

namespace {

constexpr uint32_t kBlockSize = 128;
constexpr uint32_t kWarpsPerBlock = kBlockSize / device::kWarpThreads;  // 4

inline uint32_t div_ceil(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

template <int64_t kHeadDim, typename InFloat>
inline void launch_decode(const Compress2DecodeParams& params, cudaStream_t stream) {
  const uint32_t num_blocks = div_ceil(params.batch_size, kWarpsPerBlock);

  constexpr auto kernel = flash_c2_decode_kernel<kHeadDim, InFloat>;
  LAUNCH_KERNEL_WITH_PDL(kernel, num_blocks, kBlockSize, 0, stream, params);
}

template <int64_t kHeadDim, typename InFloat>
inline void launch_prefill(const Compress2PrefillParams& params, cudaStream_t stream) {
  if (const uint32_t num_c_blocks = div_ceil(params.num_q_tokens, kWarpsPerBlock)) {
    constexpr auto kernel = flash_c2_prefill_kernel<kHeadDim, InFloat, /*kWrite=*/false>;
    LAUNCH_KERNEL_WITH_PDL(kernel, num_c_blocks, kBlockSize, 0, stream, params);
  }
  if (const uint32_t num_w_blocks = div_ceil(params.num_q_tokens, kWarpsPerBlock)) {
    constexpr auto kernel = flash_c2_prefill_kernel<kHeadDim, InFloat, /*kWrite=*/true>;
    LAUNCH_KERNEL_WITH_PDL(kernel, num_w_blocks, kBlockSize, 0, stream, params);
  }
}

}  // namespace

// -----------------------------------------------------------------------------
// Public API (declarations and tensor contract in c2.h)
// -----------------------------------------------------------------------------

template <typename InFloat, int64_t kHeadDim>
void flash_c2_decode(void* kv_score_buffer, const void* kv_score_input, void* kv_compressed_output,
                     const int32_t* positions, const int32_t* indices, const void* norm_weight, float eps,
                     uint32_t ring_size, uint32_t batch_size, cudaStream_t stream) {
  const Compress2DecodeParams params{
      kv_score_buffer, kv_score_input, kv_compressed_output, positions, indices, norm_weight, eps,
      ring_size,       batch_size};

  launch_decode<kHeadDim, InFloat>(params, stream);
}

template <typename InFloat, int64_t kHeadDim>
void flash_c2_prefill(void* kv_score_buffer, const void* kv_score_input, void* kv_compressed_output,
                      const int32_t* positions, const int32_t* indices, const void* norm_weight, float eps,
                      uint32_t ring_size, uint32_t num_q_tokens, cudaStream_t stream) {
  const Compress2PrefillParams params{
      kv_score_buffer, kv_score_input, kv_compressed_output, positions, indices, norm_weight, eps,
      ring_size,       num_q_tokens};

  launch_prefill<kHeadDim, InFloat>(params, stream);
}

#define INSTANTIATE_C2(InT, kHeadDim)                                                                                  \
  template void flash_c2_decode<InT, kHeadDim>(void*, const void*, void*, const int32_t*, const int32_t*, const void*, \
                                               float, uint32_t, uint32_t, cudaStream_t);                               \
  template void flash_c2_prefill<InT, kHeadDim>(void*, const void*, void*, const int32_t*, const int32_t*,             \
                                                const void*, float, uint32_t, uint32_t, cudaStream_t);
INSTANTIATE_C2(float, 512)
INSTANTIATE_C2(__nv_bfloat16, 512)

}  // namespace nvidia
}  // namespace llm_kernels
