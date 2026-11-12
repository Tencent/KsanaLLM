/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 * Kernel launch implementation for humming MoE GEMM.
 */

#include "csrc/kernels/nvidia/others/humming/launcher/launcher.h"
#include "csrc/kernels/nvidia/others/humming/launcher/tma.h"
#include "csrc/utils/nvidia/assert.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstring>

namespace llm_kernels {
namespace nvidia {
namespace humming {

namespace {

/// Get the number of SMs on the current device.
int32_t GetSmCount() {
  int device = 0;
  cudaGetDevice(&device);
  int sm_count = 0;
  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
  return sm_count;
}

/// Helper: identity cast to void* for arg packing.
inline void* ToVoidPtr(void* ptr) { return ptr; }

/// Build TMA descriptor for weight B.
/// Matches humming 0.1.13 make_tma_desc_b (csrc/launcher/tensor.h).
/// The kernel TMA B loader (g2s_loader/loader_b.cuh) issues
/// tma_load_3d(tmap, smem, mbar, 0, col_offset, row_offset) with
/// col_offset = n_block*(block_n*b_num_bits/32) and
/// row_offset = expert*(K/pack) + k_block*(block_k/pack): the middle gmem dim must be in
/// units of pack_size_k uint32 (stride pack*4 bytes) — a
/// [E*K/pack, N/32, b_num_bits*pack] split would step n_block 4x too far and stage the tile
/// with the wrong intra-tile arrangement.
/// Matches humming 0.1.13 make_tma_desc_b (csrc/launcher/tensor.h): the
/// repacked weight tensor is viewed as [E*K/pack_size_k, N*b_num_bits/32,
/// pack_size_k] in UINT32 units (flattened first, then reshaped with
/// pack_size_k as the innermost dimension).
///   - pack_size_k = 256 / a_num_bits (32 for FP8, 16 for BF16 activation).
///   - smem box (innermost-first): [pack_size_k, block_n*b_num_bits/32,
///     block_k/pack_size_k], swizzle=0.
/// 0.1.5 used innermost = b_num_bits*pack_size_k (=128 for FP4/FP8) with
/// middle = block_n/32; 0.1.13 switched to a finer pack_size_k granularity
/// (smem tile layout of B changed accordingly in g2s/s2r loaders).
void BuildTmaB(CUtensorMap* tmap, const void* b_ptr, int64_t num_experts, int64_t size_n, int64_t size_k,
               int32_t block_n, int32_t block_k, uint32_t a_num_bits, uint32_t b_num_bits) {
  // 0.1.13 adds use_packed_k_layout (pack_size_k=64 override, upstream
  // csrc/launcher/tensor.h); KsanaLLM has no such field in KernelMeta and
  // always takes this branch (use_packed_k_layout is false). Enabling it
  // requires adding the field + adjusting pack_size_k here.
  const uint32_t pack_size_k = 256 / a_num_bits;                        // 32 for FP8, 16 for BF16
  // Guard against silent truncation: upstream uses torch_view_shape which
  // errors on non-divisible shapes; integer division here would silently
  // produce a descriptor misaligned with the repacked weight layout.
  KLLM_KERNEL_CHECK_WITH_INFO(size_k % pack_size_k == 0,
      "BuildTmaB: size_k=%ld not divisible by pack_size_k=%u", size_k, pack_size_k);
  KLLM_KERNEL_CHECK_WITH_INFO((size_n * b_num_bits) % 32 == 0,
      "BuildTmaB: size_n*b_num_bits not divisible by 32");
  const int64_t k_packed = size_k / pack_size_k;                        // K/pack
  const int64_t n_inner = size_n * pack_size_k * b_num_bits / 32;       // in UINT32 units
  const int64_t middle_dim = n_inner / pack_size_k;                     // N*b_num_bits/32

  // 3D dimensions (outermost first): [E * k_packed, middle_dim, pack_size_k]
  uint64_t gmem_dims[3] = {static_cast<uint64_t>(num_experts * k_packed), static_cast<uint64_t>(middle_dim),
                           static_cast<uint64_t>(pack_size_k)};

  // Strides in bytes (outermost first):
  // stride[0] = n_inner * sizeof(uint32) = N*pack*b_bits/32 * 4
  // stride[1] = pack_size_k * sizeof(uint32)
  uint64_t gmem_strides[2] = {static_cast<uint64_t>(n_inner * 4), static_cast<uint64_t>(pack_size_k * 4)};

  // Smem box (outermost first, BuildTmaDescriptor will reverse to innermost-first):
  // After reversal: [pack_size_k, block_n*b_num_bits/32, block_k/pack_size_k] (innermost first)
  uint32_t smem_box[3] = {
      static_cast<uint32_t>(block_k / pack_size_k),              // outermost: block_k/pack
      static_cast<uint32_t>(block_n * b_num_bits / 32),          // middle: block_n*b_bits/32
      pack_size_k                                                 // innermost: pack_size_k
  };

  BuildTmaDescriptor(tmap, b_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, gmem_dims, gmem_strides, smem_box, 0);
}

/// Build TMA descriptor for weight scale BS.
/// Matches original humming make_tma_desc_bs: the scale tensor is
/// [E, K/gs, N] as UINT8, flattened to [E*K/gs, N] and reshaped to
/// [E*K/gs, N/16, 16] as UINT8.
/// Smem box: [16, block_n/16, block_k/gs], swizzle=0.
void BuildTmaBs(CUtensorMap* tmap, const void* bs_ptr, int64_t num_experts, int64_t size_n, int64_t size_k,
                int32_t block_n, int32_t block_k, int32_t weight_scale_group_size) {
  const int64_t num_groups =
      weight_scale_group_size > 0 ? (size_k + weight_scale_group_size - 1) / weight_scale_group_size : 1;

  // 3D dimensions (outermost first): [E * num_groups, N/16, 16]
  uint64_t gmem_dims[3] = {static_cast<uint64_t>(num_experts * num_groups), static_cast<uint64_t>(size_n / 16), 16};

  // Strides in bytes (outermost first):
  // stride[0] = N * 1 = N (bytes, since UINT8)
  // stride[1] = 16 * 1 = 16
  uint64_t gmem_strides[2] = {static_cast<uint64_t>(size_n), 16};

  // Smem box (outermost first, BuildTmaDescriptor will reverse to innermost-first):
  // After reversal: [16, block_n/16, groups_per_block] (innermost first)
  uint32_t groups_per_block =
      weight_scale_group_size > 0
          ? static_cast<uint32_t>((block_k + weight_scale_group_size - 1) / weight_scale_group_size)
          : 1;
  uint32_t smem_box[3] = {
      groups_per_block,                     // outermost: block_k/gs
      static_cast<uint32_t>(block_n / 16),  // middle: block_n/16
      16                                    // innermost: 16
  };

  BuildTmaDescriptor(tmap, bs_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, gmem_dims, gmem_strides, smem_box, 0);
}

/// Build TMA descriptor for activation A: [M, K]
/// Used only for GROUPED_CONTIGUOUS gemm type.
void BuildTmaA(CUtensorMap* tmap, const void* a_ptr, int64_t size_m, int64_t size_k, int32_t block_m, int32_t block_k,
               ComputeDtype compute_dtype) {
  // FP8 = 1 byte, BF16 = 2 bytes
  const uint32_t element_size = (compute_dtype == ComputeDtype::FP8) ? 1 : 2;
  CUtensorMapDataType dtype =
      (compute_dtype == ComputeDtype::FP8) ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;

  // Logical: [M, K]
  uint64_t gmem_dims[2] = {static_cast<uint64_t>(size_m), static_cast<uint64_t>(size_k)};

  // Strides in bytes: stride[0] = M stride = K * element_size
  uint64_t gmem_strides[1] = {static_cast<uint64_t>(size_k * element_size)};

  // Shared memory box: [block_m, block_k]
  uint32_t smem_box[2] = {static_cast<uint32_t>(block_m), static_cast<uint32_t>(block_k)};

  BuildTmaDescriptor(tmap, a_ptr, dtype, 2, gmem_dims, gmem_strides, smem_box, 128);
}

#if (defined(HAS_SM120) || defined(HAS_SM120A))
// ---- TMA descriptor cache ---------------------------------------------------
// cuTensorMapEncodeTiled is a ~1 us driver call; rebuilding the B/BS
// descriptors on every launch_kernel adds ~4 us of host latency per MoE
// forward (2 GEMMs x 2 descriptors), which surfaces as GPU stream bubbles
// (+8% Total at M<=4 in the layer benchmark). A CUtensorMap encodes only
// (data pointer, tensor geometry, box shape, dtype) — never tensor contents —
// so a cache keyed on exactly the Build* inputs is always semantically safe:
// same key => byte-identical descriptor. Weights are immutable per layer, so
// in steady state every launch hits the cache. thread_local: no locking, and
// per-thread rings stay correct if multiple host threads launch kernels.
struct TmaBDescKey {
  const void* ptr;
  int64_t num_experts, size_n, size_k;
  int32_t block_n, block_k;
  uint32_t a_num_bits, b_num_bits;
  bool operator==(const TmaBDescKey& o) const {
    return ptr == o.ptr && num_experts == o.num_experts && size_n == o.size_n && size_k == o.size_k &&
           block_n == o.block_n && block_k == o.block_k && a_num_bits == o.a_num_bits && b_num_bits == o.b_num_bits;
  }
};

struct TmaBsDescKey {
  const void* ptr;
  int64_t num_experts, size_n, size_k;
  int32_t block_n, block_k, group_size;
  bool operator==(const TmaBsDescKey& o) const {
    return ptr == o.ptr && num_experts == o.num_experts && size_n == o.size_n && size_k == o.size_k &&
           block_n == o.block_n && block_k == o.block_k && group_size == o.group_size;
  }
};

template <typename Key>
struct TmaDescCache {
  static constexpr int kCapacity = 64;  // ~64 layers x 4 weight descriptors
  struct Entry {
    Key key{};
    CUtensorMap tmap{};
    bool valid = false;
    uint32_t clock = 0;
  };
  Entry entries[kCapacity];
  uint32_t clock = 0;

  const CUtensorMap* Lookup(const Key& key) {
    for (Entry& e : entries) {
      if (e.valid && e.key == key) {
        e.clock = ++clock;
        return &e.tmap;
      }
    }
    return nullptr;
  }

  void Store(const Key& key, const CUtensorMap& tmap) {
    Entry* victim = &entries[0];
    for (Entry& e : entries) {
      if (!e.valid) {
        victim = &e;
        break;
      }
      if (e.clock < victim->clock) victim = &e;
    }
    victim->key = key;
    victim->tmap = tmap;
    victim->valid = true;
    victim->clock = ++clock;
  }
};

thread_local TmaDescCache<TmaBDescKey> t_tma_b_cache;
thread_local TmaDescCache<TmaBsDescKey> t_tma_bs_cache;

#endif
/// Build TMA descriptor for output C: [M, N]
/// Used only for GROUPED_CONTIGUOUS gemm type.
void BuildTmaC(CUtensorMap* tmap, void* c_ptr, int64_t size_m, int64_t size_n, int32_t block_m, int32_t block_n) {
  const uint32_t element_size = 2;  // BF16

  // Logical: [M, N]
  uint64_t gmem_dims[2] = {static_cast<uint64_t>(size_m), static_cast<uint64_t>(size_n)};

  // Strides: stride[0] = M stride = N * element_size
  uint64_t gmem_strides[1] = {static_cast<uint64_t>(size_n * element_size)};

  // Shared memory box: [block_m, block_n]
  uint32_t smem_box[2] = {static_cast<uint32_t>(block_m), static_cast<uint32_t>(block_n)};

  BuildTmaDescriptor(tmap, c_ptr, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, gmem_dims, gmem_strides, smem_box, 0);
}

}  // anonymous namespace

void launch_kernel(const KernelMeta* meta, const void* a, const void* b, void* c, const void* a_scale,
                   const void* b_scale, const void* global_scale, const void* b_zero_point, const void* bias,
                   const int32_t* sorted_ids, const int32_t* expert_ids, const int32_t* num_tokens_padded,
                   const void* expert_layout, int32_t* locks, void* workspace, int64_t size_m, int64_t size_n,
                   int64_t size_k, int64_t num_experts, int64_t top_k, bool use_int64_expert_layout,
                   cudaStream_t stream) {
  KLLM_KERNEL_CHECK_WITH_INFO(meta != nullptr, "KernelMeta must not be null");
  KLLM_KERNEL_CHECK_WITH_INFO(meta->func != nullptr, "Kernel CUfunction is null");

  // ------- Grid configuration (stream-K) -------
  const int32_t sm_count = GetSmCount();
  const uint32_t num_ctas = static_cast<uint32_t>(meta->num_ctas_per_sm * sm_count);

  // ------- Build TMA descriptors -------
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // FP4 (MXMMA W4A4) note: only the B descriptor below is FP4-correct
  // (pack_size_k = 256/4 = 64).  The A (packed e2m1), AS (m_major mx-pack) and
  // BS (packed [E, K/128, N] uint32 MXMMA layout) descriptors are NOT
  // implemented for FP4 yet — all FP4 kernel configs are generated with TMA
  // off, and any config that turns these on fails loudly here instead of
  // launching with a mis-built tensor map.
  if (meta->compute_dtype == ComputeDtype::FP4 &&
      (meta->use_tma_a || meta->use_tma_c || meta->use_tma_bs)) {
    KLLM_KERNEL_CHECK_WITH_INFO(false,
                                "FP4 (MXMMA) kernels do not support use_tma_a/use_tma_c/use_tma_bs yet "
                                "(A/AS/BS TMA descriptors not implemented for the FP4 layouts); "
                                "got tma(a=%d c=%d bs=%d)",
                                static_cast<int>(meta->use_tma_a), static_cast<int>(meta->use_tma_c),
                                static_cast<int>(meta->use_tma_bs));
  }

#endif
  // B (weight) uses TMA when enabled by kernel config
  CUtensorMap tensor_map_b = {};
  if (meta->use_tma_b && b != nullptr) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    // a_num_bits: 4 for FP4, 8 for FP8, 16 for BF16; b_num_bits: 4 for FP4
    uint32_t a_num_bits = (meta->compute_dtype == ComputeDtype::FP8)  ? 8
                          : (meta->compute_dtype == ComputeDtype::FP4) ? 4
                                                                       : 16;
#else
    // a_num_bits: 8 for FP8, 16 for BF16; b_num_bits: 4 for FP4
    uint32_t a_num_bits = (meta->compute_dtype == ComputeDtype::FP8) ? 8 : 16;
#endif
    uint32_t b_num_bits = 4;  // FP4 weight
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    TmaBDescKey key{b, num_experts, size_n, size_k, meta->block_n, meta->block_k, a_num_bits, b_num_bits};
    const CUtensorMap* cached = t_tma_b_cache.Lookup(key);
    if (cached != nullptr) {
      tensor_map_b = *cached;
    } else {
      BuildTmaB(&tensor_map_b, b, num_experts, size_n, size_k, meta->block_n, meta->block_k, a_num_bits, b_num_bits);
      t_tma_b_cache.Store(key, tensor_map_b);
    }
#else
    BuildTmaB(&tensor_map_b, b, num_experts, size_n, size_k, meta->block_n, meta->block_k, a_num_bits, b_num_bits);
#endif
  }

  // BS (weight scale) uses TMA when enabled
  CUtensorMap tensor_map_bs = {};
  if (meta->use_tma_bs && b_scale != nullptr) {
    // weight_scale_group_size is always 32 (E8M0 group quantization)
    int32_t weight_scale_group_size = 32;
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    TmaBsDescKey key{b_scale, num_experts, size_n, size_k, meta->block_n, meta->block_k, weight_scale_group_size};
    const CUtensorMap* cached = t_tma_bs_cache.Lookup(key);
    if (cached != nullptr) {
      tensor_map_bs = *cached;
    } else {
      BuildTmaBs(&tensor_map_bs, b_scale, num_experts, size_n, size_k, meta->block_n, meta->block_k,
                 weight_scale_group_size);
      t_tma_bs_cache.Store(key, tensor_map_bs);
    }
#else
    BuildTmaBs(&tensor_map_bs, b_scale, num_experts, size_n, size_k, meta->block_n, meta->block_k,
               weight_scale_group_size);
#endif
  }

  // A (activation) uses TMA only for GROUPED_CONTIGUOUS
  CUtensorMap tensor_map_a = {};
  if (meta->use_tma_a && a != nullptr) {
    BuildTmaA(&tensor_map_a, a, size_m, size_k, meta->block_m, meta->block_k, meta->compute_dtype);
  }

  // C (output) uses TMA only for GROUPED_CONTIGUOUS
  CUtensorMap tensor_map_c = {};
  if (meta->use_tma_c && c != nullptr) {
    BuildTmaC(&tensor_map_c, c, size_m, size_n, meta->block_m, meta->block_n);
  }

  // BZP (zero point) — currently not building TMA, pass pointer directly
  CUtensorMap tensor_map_bzp = {};
  // Bias — currently not building TMA, pass pointer directly
  CUtensorMap tensor_map_bias = {};

  // ------- Prepare raw pointers for arg packing -------
  void* a_ptr = const_cast<void*>(a);
  void* b_ptr = const_cast<void*>(b);
  void* c_ptr = c;
  void* as_ptr = const_cast<void*>(a_scale);
  void* bs_ptr = const_cast<void*>(b_scale);
  void* bzp_ptr = const_cast<void*>(b_zero_point);
  void* bias_ptr = const_cast<void*>(bias);
  void* gs_ptr = const_cast<void*>(global_scale);
  void* sorted_ids_ptr = const_cast<void*>(static_cast<const void*>(sorted_ids));
  void* expert_ids_ptr = const_cast<void*>(static_cast<const void*>(expert_ids));
  void* num_tokens_padded_ptr = const_cast<void*>(static_cast<const void*>(num_tokens_padded));
  void* expert_layout_ptr = const_cast<void*>(expert_layout);
  void* tensor_map_buffer_ptr = workspace;  // device-side TMA storage
  void* locks_void_ptr = static_cast<void*>(locks);

  // ------- Locks for stream-K -------
  // NOTE: Locks buffer is zeroed by the caller (HummingFp4MoeLayer) before each GEMM.
  // The layer-level memset covers the full locks buffer, which is always >= num_ctas * sizeof(int32_t).
  // Do NOT add a memset here — it would be redundant with the caller's zero.

  // ------- Shape scalars -------
  uint32_t shape_m_u32 = static_cast<uint32_t>(size_m);
  uint32_t top_k_u32 = static_cast<uint32_t>(top_k);
  KLLM_KERNEL_CHECK_WITH_INFO(static_cast<int64_t>(shape_m_u32) == size_m, "size_m=%ld overflows uint32_t",
                              static_cast<long>(size_m));
  KLLM_KERNEL_CHECK_WITH_INFO(static_cast<int64_t>(top_k_u32) == top_k, "top_k=%ld overflows uint32_t",
                              static_cast<long>(top_k));

  // ------- Pack 17 kernel arguments (matching humming reference) -------
  void* kernel_args[] = {
      meta->use_tma_a ? ToVoidPtr(&tensor_map_a) : ToVoidPtr(&a_ptr),     // 0: A
      meta->use_tma_b ? ToVoidPtr(&tensor_map_b) : ToVoidPtr(&b_ptr),     // 1: B
      meta->use_tma_c ? ToVoidPtr(&tensor_map_c) : ToVoidPtr(&c_ptr),     // 2: C
      &as_ptr,  // 3: AS. 0.1.13 TMA-ified (kUseTmaAS); host packs non-TMA void* only (no use_tma_as field)
      meta->use_tma_bs ? ToVoidPtr(&tensor_map_bs) : ToVoidPtr(&bs_ptr),  // 4: BS
      ToVoidPtr(&bzp_ptr),                                                // 5: BZP
      ToVoidPtr(&bias_ptr),                                               // 6: Bias
      &gs_ptr,  // 7: BS2 (0.1.5: GS/global scale; 0.1.13 renamed BS2, TMA-ified via kUseTmaBS2); host packs non-TMA void* only
      &sorted_ids_ptr,                                                    // 8: sorted_ids
      &expert_ids_ptr,                                                    // 9: expert_ids
      &num_tokens_padded_ptr,                                             // 10: num_tokens_padded
      &expert_layout_ptr,                                                 // 11: expert_layout
      &tensor_map_buffer_ptr,                                             // 12: tensor_map_buffer
      &locks_void_ptr,                                                    // 13: locks
      &shape_m_u32,                                                       // 14: shape_m (uint32_t)
      &top_k_u32,                                                         // 15: top_k (uint32_t)
      &use_int64_expert_layout                                            // 16: bool
  };

  // ------- Launch configuration -------
  CUlaunchConfig config = {};
  config.gridDimX = num_ctas;
  config.gridDimY = 1;
  config.gridDimZ = 1;
  config.blockDimX = static_cast<unsigned int>(meta->num_threads);
  config.blockDimY = 1;
  config.blockDimZ = 1;
  config.sharedMemBytes = static_cast<unsigned int>(meta->smem_size);
  config.hStream = stream;

  // Cluster launch attributes (for multi-cast / multi-CTA cooperation)
  CUlaunchAttribute attrs[1];
  config.attrs = nullptr;
  config.numAttrs = 0;
  // Note: multi_cast is not exposed in current KernelMeta. If needed, add cluster config here.
  (void)attrs;

  // ------- Set shared memory size and launch -------
  CUfunction func = meta->func;
  CUresult res;

  res = cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, meta->smem_size);
  if (res != CUDA_SUCCESS) {
    const char* err_str = nullptr;
    cuGetErrorString(res, &err_str);
    KLLM_KERNEL_CHECK_WITH_INFO(false, "cuFuncSetAttribute(smem=%d) failed: %s", meta->smem_size,
                                err_str ? err_str : "unknown");
  }

  res = cuLaunchKernelEx(&config, func, kernel_args, nullptr);
  if (res != CUDA_SUCCESS) {
    const char* err_str = nullptr;
    cuGetErrorString(res, &err_str);
    KLLM_KERNEL_CHECK_WITH_INFO(false, "cuLaunchKernelEx failed: %s (grid=%u, threads=%d, smem=%d)",
                                err_str ? err_str : "unknown", num_ctas, meta->num_threads, meta->smem_size);
  }
}

}  // namespace humming
}  // namespace nvidia
}  // namespace llm_kernels
