/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "kernels/nvidia/kpool_kernel_wrapper.h"

#include "kernels/nvidia/triton_args.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {
constexpr bool kKpoolAllowPdl = false;
constexpr int kPreshuffleTile = 0;
constexpr int kRoundScale = 1;
constexpr int kHasWriteMask = 0;
constexpr int kPageSize = 64;  // PGS: BLOCK_SIZE_K baked into the AOT artifact name.
}  // namespace

// NOTE: `buf` is passed twice (FP8 K + FP32 scale views of one allocation),
// tail.k/tail.score share one stride pair, and the contiguous [rows, head_dim]
// tensors (key/slot_score/ape/chunk rows) take pool.head_dim as their row
// stride. Arg order must match the cubin's runtime param layout.

void InvokeKpoolDecodeUpdate(KpoolDecodeUpdateParams& params, cudaStream_t stream) {
  if (params.batch == 0) {
    return;
  }

  auto args = TritonArgs(&params.buf, &params.buf, &params.tail.k, &params.tail.score, &params.key, &params.slot_score,
                         &params.ape, &params.block_tables, &params.req_pool_indices, &params.seq_lens,
                         &params.tail.stride_req, &params.tail.stride_slot, &params.tail.stride_req,
                         &params.tail.stride_slot, &params.pool.head_dim, &params.pool.head_dim, &params.pool.head_dim,
                         &params.block_tables_stride0, &params.block_tables_stride1, &params.req_pool_size,
                         &params.pool.buf_numel_per_page, &params.block_table_cols);

  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("_kpool_decode_update_and_maybe_write_cache_kernel",
                                                              args.data(),
                                                              {{"PS", std::to_string(params.pool.pool_size)},
                                                               {"TS", std::to_string(params.pool.tail_size)},
                                                               {"SPP", std::to_string(params.pool.slots_per_page)},
                                                               {"PGS", std::to_string(kPageSize)},
                                                               {"HD", std::to_string(params.pool.head_dim)},
                                                               {"PT", std::to_string(kPreshuffleTile)},
                                                               {"RS", std::to_string(kRoundScale)}},
                                                              params.batch, 1, 1, stream, kKpoolAllowPdl);
}

void InvokeKpoolWriteTailAndMaybeCompress(KpoolWriteTailParams& params, cudaStream_t stream) {
  if (params.batch == 0) {
    return;
  }
  auto args = TritonArgs(&params.buf, &params.buf, &params.chunk.k, &params.chunk.score, &params.tail.k,
                         &params.tail.score, &params.req_pool_indices, &params.write_start, &params.write_loc,
                         &params.ape, &params.pool.head_dim, &params.tail.stride_req, &params.tail.stride_slot,
                         &params.pool.head_dim, &params.write_loc_stride, &params.pool.buf_numel_per_page);
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("_kpool_write_tail_and_maybe_compress_kernel",
                                                              args.data(),
                                                              {{"N", std::to_string(params.num_tokens)},
                                                               {"PS", std::to_string(params.pool.pool_size)},
                                                               {"TS", std::to_string(params.pool.tail_size)},
                                                               {"SPP", std::to_string(params.pool.slots_per_page)},
                                                               {"HD", std::to_string(params.pool.head_dim)},
                                                               {"RS", std::to_string(kRoundScale)}},
                                                              params.batch, 1, 1, stream, kKpoolAllowPdl);
}

void InvokeKpoolAssembleScatter(KpoolAssembleScatterParams& params, cudaStream_t stream) {
  if (params.n_pools == 0) {
    return;
  }

  auto args =
      TritonArgs(&params.buf, &params.buf, &params.chunk.k, &params.chunk.score, &params.tail.k, &params.tail.score,
                 &params.req_pool_idx, &params.n_from_tail, &params.chunk_src_start, &params.tail_logical_base,
                 &params.ape, &params.loc, &params.write_mask, &params.pool.head_dim, &params.tail.stride_req,
                 &params.tail.stride_slot, &params.pool.head_dim, &params.pool.buf_numel_per_page);

  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("_kpool_assemble_softmax_rotate_write_cache_kernel",
                                                              args.data(),
                                                              {{"PS", std::to_string(params.pool.pool_size)},
                                                               {"TS", std::to_string(params.pool.tail_size)},
                                                               {"SPP", std::to_string(params.pool.slots_per_page)},
                                                               {"HD", std::to_string(params.pool.head_dim)},
                                                               {"PT", std::to_string(kPreshuffleTile)},
                                                               {"RS", std::to_string(kRoundScale)},
                                                               {"HWM", std::to_string(kHasWriteMask)}},
                                                              params.n_pools, 1, 1, stream, kKpoolAllowPdl);
}

void InvokeScatterKpoolTailUpdates(KpoolScatterTailUpdatesParams& params, cudaStream_t stream) {
  if (params.n_rows == 0) {
    return;
  }

  auto args = TritonArgs(&params.chunk.k, &params.chunk.score, &params.tail.k, &params.tail.score, &params.req_pool_idx,
                         &params.dst_logical_start, &params.chunk_src_start, &params.n_write, &params.pool.head_dim,
                         &params.tail.stride_req, &params.tail.stride_slot);

  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("_scatter_kpool_tail_updates_kernel", args.data(),
                                                              {{"PS", std::to_string(params.pool.pool_size)},
                                                               {"TS", std::to_string(params.pool.tail_size)},
                                                               {"HD", std::to_string(params.pool.head_dim)}},
                                                              params.n_rows, params.pool.pool_size, 1, stream,
                                                              kKpoolAllowPdl);
}

}  // namespace ksana_llm
