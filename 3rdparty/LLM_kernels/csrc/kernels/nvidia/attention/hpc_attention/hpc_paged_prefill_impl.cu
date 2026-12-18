/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * hpc-ops paged prefill attention implementation (bf16, reads K/V from the paged KV cache).
 * Source: https://github.com/Tencent/hpc-ops (submodule pinned to 1cd3329)
 * ==============================================================================*/

#include "csrc/kernels/nvidia/attention/hpc_attention/hpc_attention.h"
#include "csrc/kernels/nvidia/attention/hpc_attention/hpc_attention_scratch.h"
#include "csrc/kernels/nvidia/attention/hpc_attention/hpc_attention_trace.h"

#include <cuda_runtime_api.h>

#include "csrc/utils/nvidia/assert.h"
#include "src/attention/prefill/prefill.h"

namespace llm_kernels {
namespace nvidia {

namespace {

// Scratch for the batched TMA descriptors updated per launch. Only the per-batch q/y descriptors
// (2 * TmaDescriptor, 128 bytes each) are staged through this buffer; k/v descriptors are passed by
// value. Sized as hpc-ops sizes it in entry.cc:209-210 — {2 * num_batch, 64} bf16, i.e.
// num_batch * 256 bytes == 4 * batch * 64. The 64 is a TMA descriptor's fixed row width
// (128 bytes / 2 bytes per bf16), NOT anything that scales with sequence length or head count:
// update_batched_tma_with_kvcache (kernels.cuh:206-214) launches one thread block per batch entry.
// See HpcAttnScratchBuffer for why this is process-lifetime. Like the decode scratch, it holds
// per-call state and so assumes one stream per host thread (see hpc_decode_impl.cu).
thread_local HpcAttnScratchBuffer g_paged_prefill_tmas;

}  // namespace

void HpcPagedPrefillAttention(void* out, const void* q, void* kcache, void* vcache, const int* block_table,
                              const int* seqlens_kvcache, const int* cu_seqlens_q, int batch, int total_seq_q,
                              int max_seq_q, int num_heads, int num_kv_heads, int head_size, int block_size,
                              int num_kvcache_blocks, int max_blocks_per_seq, int ldq, int rank,
                              cudaStream_t stream) {
  if (batch <= 0 || total_seq_q <= 0) return;

  static HpcAttentionPathMarker marker;
  marker.Announce(rank, "bf16 paged prefill");

  // The prefill entries return void, so an unsupported block_size cannot be detected after the
  // fact: warp_spec_with_kvcache_dim128.cu:101-108 dispatches 32 and 64 and falls through silently
  // otherwise, leaving `out` untouched. ResolveUseHpcAttention rejects it at startup; checked here
  // too because this is where the constraint lives.
  KLLM_KERNEL_CHECK_WITH_INFO(block_size == 32 || block_size == 64,
                              "hpc-ops bf16 paged prefill supports block_size 32 or 64, got %d", block_size);

  void* tmas = g_paged_prefill_tmas.Ensure(4 * batch * 64, "bf16 prefill tma descriptors");

  const int ldY = num_heads * head_size;  // output is packed [total_seq_q, num_heads, head_size]
  const int ldQ = ldq;                     // q is a view into the fused QKV buffer (caller-supplied stride)
  // Paged KV cache layout [num_blocks, block_size, num_kv_heads, head_size] (NHD, contiguous):
  // ldK/ldV = stride(0) (block), ldK1/ldV1 = stride(1) (token), ldK2/ldV2 = stride(2) (kv head).
  const int ldK = block_size * num_kv_heads * head_size;
  const int ldK1 = num_kv_heads * head_size;
  const int ldK2 = head_size;
  const int ldV = ldK;
  const int ldV1 = ldK1;
  const int ldV2 = ldK2;

  hpc::attention::attention_with_kvcache_prefill_bf16_async(
      out, q, kcache, vcache, cu_seqlens_q, block_table, seqlens_kvcache, tmas, batch,
      total_seq_q, max_seq_q, /*num_dim_qk=*/head_size, /*num_dim_v=*/head_size, /*num_head_q=*/num_heads,
      /*num_head_kv=*/num_kv_heads, num_kvcache_blocks, block_size, /*num_seq_max_blocks=*/max_blocks_per_seq, ldY, ldQ,
      ldK, ldK1, ldK2, ldV, ldV1, ldV2, stream);
}

}  // namespace nvidia
}  // namespace llm_kernels
