/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <cuda_runtime.h>

namespace ksana_llm {

// Write-tail cubins bake N into the artifact name (kpool_write_tail_creator.sh):
// P in [2, 6], N in [2, P], TS = pool_size - 1 + P. N=1 uses decode-update.
constexpr int kKpoolWriteTailMinNumTokens = 2;
constexpr int kKpoolWriteTailMaxNumTokens = 6;

// DSA kpool kernels wrapping the AOT Triton artifacts of
// 3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/dsa/.
//
// pool_size consecutive indexer K tokens are pooled into one FP8 cache entry:
// slot scores are softmaxed over the pool window, the weighted K is quantized
// to FP8 and written to the indexer cache. Tokens not yet in a full pool live
// in a per-request tail ring.

// Structural shape baked into the AOT artifact names (generate_kpool_*.py).
// buf_numel_per_page is the runtime page pitch.
struct KpoolGeometry {
  int pool_size{0};       // PS: tokens per pool (index_kpool)
  int tail_size{0};       // TS: tail ring width
  int head_dim{0};        // HD: indexer head dim
  int slots_per_page{0};  // SPP: pool slots per cache page
  int buf_numel_per_page{0};
};

// Per-request tail ring [request, tail_size, head_dim]. Multi-token paged writes
// retain all raw candidates so a rejected suffix can be overwritten and pooled again.
// k and score are BF16; both strides are in BF16 elements, including other layers
// in stride_req. These dtypes are fixed in the AOT artifacts, not encoded in the key.
struct KpoolTailBuffer {
  void* k{nullptr};
  void* score{nullptr};
  int stride_req{0};
  int stride_slot{0};
};

// Contiguous BF16 K and BF16 gate-score rows [tokens, head_dim].
struct KpoolChunkBuffer {
  void* k{nullptr};
  void* score{nullptr};
};

// One-token-per-request decode: softmax the key/score against the tail
// window, write the FP8 cache page when the pool closes, and always store the
// new token into its tail slot.
struct KpoolDecodeUpdateParams {
  void* buf{nullptr};  // FP8 indexer cache page buffer (uint8)
  KpoolTailBuffer tail{};

  // This step's key / gate score / pool-slot position embedding, all
  // contiguous [rows, head_dim].
  void* key{nullptr};
  void* slot_score{nullptr};
  void* ape{nullptr};  // FP32, [pool_size, head_dim]

  // Token block table [batch, block_table_cols] (int32); pools are written at
  // the position they are read from.
  void* block_tables{nullptr};
  void* req_pool_indices{nullptr};
  void* seq_lens{nullptr};

  int block_tables_stride0{0};
  int block_tables_stride1{1};
  int req_pool_size{0};
  int block_table_cols{0};
  int batch{0};

  KpoolGeometry pool{};
};

// Fixed-length multi-token paged bucket: write all raw K/score rows first, then
// compress closed pools from the ring. tail_size >= pool_size - 1 + num_tokens.
struct KpoolWriteTailParams {
  void* buf{nullptr};
  KpoolChunkBuffer chunk{};
  KpoolTailBuffer tail{};
  void* ape{nullptr};               // FP32, [pool_size, head_dim]
  void* req_pool_indices{nullptr};  // INT32, [batch]
  void* write_start{nullptr};       // INT32, [batch], absolute logical token position within each request
  void* write_loc{nullptr};         // INT32, [batch, write_loc_stride]
  int write_loc_stride{0};          // INT32 elements per row, at least ceil(num_tokens / pool_size)
  int batch{0};
  int num_tokens{0};  // N: uniform input length in this bucket
  KpoolGeometry pool{};
};

// Per-pool assemble for extend: softmax over tail slots plus fresh chunk
// tokens, FP8-quantize and write the cache page at the precomputed location.
struct KpoolAssembleScatterParams {
  void* buf{nullptr};  // FP8 indexer cache page buffer (uint8)
  KpoolChunkBuffer chunk{};
  KpoolTailBuffer tail{};
  void* ape{nullptr};

  // Per-pool plan rows [n_pools] (int32); empty plan (n_pools == 0) skips the
  // launch.
  void* req_pool_idx{nullptr};
  void* n_from_tail{nullptr};        // tail slots already carrying this pool
  void* chunk_src_start{nullptr};    // first chunk row of this pool
  void* tail_logical_base{nullptr};  // logical tail start of the pool window
  void* loc{nullptr};                // flattened cache write location
  void* write_mask{nullptr};         // always null: HWM=0 artifact only

  int n_pools{0};

  KpoolGeometry pool{};
};

// Scatter a pool's residual chunk tokens into the tail ring.
struct KpoolScatterTailUpdatesParams {
  KpoolChunkBuffer chunk{};
  KpoolTailBuffer tail{};

  // Per-row plan rows [n_rows] (int32); empty plan (n_rows == 0) skips the
  // launch.
  void* req_pool_idx{nullptr};
  void* dst_logical_start{nullptr};  // first tail slot each row writes
  void* chunk_src_start{nullptr};    // first chunk row each row scatters
  void* n_write{nullptr};            // slot count each row writes

  int n_rows{0};

  KpoolGeometry pool{};
};

void InvokeKpoolDecodeUpdate(KpoolDecodeUpdateParams& params, cudaStream_t stream);
void InvokeKpoolWriteTailAndMaybeCompress(KpoolWriteTailParams& params, cudaStream_t stream);
void InvokeKpoolAssembleScatter(KpoolAssembleScatterParams& params, cudaStream_t stream);
void InvokeScatterKpoolTailUpdates(KpoolScatterTailUpdatesParams& params, cudaStream_t stream);

}  // namespace ksana_llm
