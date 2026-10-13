/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * hpc-ops FP8 (E4M3) paged prefill implementation (per-tensor K/V scale, quant_type=1).
 * Source: https://github.com/Tencent/hpc-ops (submodule pinned to 1cd3329)
 *
 * Mirrors attention_with_kvcache_prefill_fp8_entry (entry.cc) quant_type==1 path. Reads fp8 K/V
 * from the paged cache; Q pre-quantized to fp8 with a [batch, num_heads, max_seq_q_pad] qscale.
 *
 * Differs from the bf16 sibling (hpc_paged_prefill_impl.cu) only in: the entry symbol called, the
 * extra qscale/kscale/vscale + max_seq_q_pad arguments, and the marker string. Everything else --
 * the ldK/ldV stride derivation and the TMA scratch sizing -- is identical, so a fix to one belongs
 * in the other.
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

// TMA descriptor scratch, sized exactly as the bf16 path sizes it: hpc-ops' entry.cc:209-210
// allocates {2 * num_batch, 64} bf16 == num_batch * 256 bytes == 4 * batch * 64, where 64 is a TMA
// descriptor's fixed row width and not a per-sequence quantity. See HpcAttnScratchBuffer for why
// this is process-lifetime. Like the decode scratch, it holds per-call state and so assumes one
// stream per host thread (see hpc_decode_impl.cu).
thread_local HpcAttnScratchBuffer g_prefill_fp8_tmas;

}  // namespace

void HpcPagedPrefillAttentionFp8(void* out, const void* q_fp8, const float* qscale, const float* kscale,
                                 const float* vscale, void* kcache, void* vcache, const int* block_table,
                                 const int* seqlens_kvcache, const int* cu_seqlens_q, int batch, int total_seq_q,
                                 int max_seq_q, int max_seq_q_pad, int num_heads, int num_kv_heads, int head_size,
                                 int block_size, int num_kvcache_blocks, int max_blocks_per_seq, int ldq, int rank,
                                 cudaStream_t stream) {
  if (batch <= 0 || total_seq_q <= 0) return;

  static HpcAttentionPathMarker marker;
  marker.Announce(rank, "fp8 paged prefill");

  // The entry returns void, so an unsupported block_size cannot be detected after the fact:
  // warp_spec_with_kvcache_fp8_dim128.cu:204-211 dispatches 32 and 64 and falls through silently
  // otherwise, leaving `out` untouched. Note fp8 prefill and fp8 decode accept the same pair here,
  // so a config valid for one is valid for the other.
  KLLM_KERNEL_CHECK_WITH_INFO(block_size == 32 || block_size == 64,
                              "hpc-ops fp8 paged prefill supports block_size 32 or 64, got %d", block_size);

  void* tmas = g_prefill_fp8_tmas.Ensure(4 * batch * 64, "fp8 prefill tma descriptors");

  const int ldY = num_heads * head_size;
  const int ldQ = ldq;
  // Paged KV cache layout [num_blocks, block_size, num_kv_heads, head_size] (NHD, contiguous):
  // ldK/ldV = stride(0) (block), ldK1/ldV1 = stride(1) (token), ldK2/ldV2 = stride(2) (kv head).
  const int ldK = block_size * num_kv_heads * head_size;
  const int ldK1 = num_kv_heads * head_size;
  const int ldK2 = head_size;
  const int ldV = ldK;
  const int ldV1 = ldK1;
  const int ldV2 = ldK2;

  hpc::attention::attention_with_kvcache_prefill_qpertoken_perhead_kvpertensor_fp8_async(
      out, q_fp8, kcache, vcache, qscale, kscale, vscale, cu_seqlens_q, block_table, seqlens_kvcache,
      tmas, batch, total_seq_q, max_seq_q, max_seq_q_pad, /*num_dim_qk=*/head_size,
      /*num_dim_v=*/head_size, /*num_head_q=*/num_heads, /*num_head_kv=*/num_kv_heads, num_kvcache_blocks, block_size,
      /*num_seq_max_blocks=*/max_blocks_per_seq, ldY, ldQ, ldK, ldK1, ldK2, ldV, ldV1, ldV2, stream);
}

}  // namespace nvidia
}  // namespace llm_kernels
