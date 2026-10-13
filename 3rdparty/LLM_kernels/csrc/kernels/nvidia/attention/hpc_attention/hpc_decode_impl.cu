/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * hpc-ops decode attention implementation (bf16, sm90 static split-k).
 * Source: https://github.com/Tencent/hpc-ops (submodule pinned to 1cd3329)
 *
 * Calls smallm_bf16_dim128_static_async directly, following decode.cc's positional
 * convention (2nd arg = lse, 3rd = split_out).
 * ==============================================================================*/

#include "csrc/kernels/nvidia/attention/hpc_attention/hpc_attention.h"
#include "csrc/kernels/nvidia/attention/hpc_attention/hpc_attention_scratch.h"
#include "csrc/kernels/nvidia/attention/hpc_attention/hpc_attention_trace.h"

#include <cuda_runtime_api.h>

#include <cstdlib>

#include "csrc/utils/nvidia/assert.h"
#include "src/attention/decode/smallm_dim128.h"

namespace llm_kernels {
namespace nvidia {

namespace {

// Split-k accumulation buffers. See HpcAttnScratchBuffer for why these are process-lifetime.
struct DecodeScratch {
  HpcAttnScratchBuffer lse;
  HpcAttnScratchBuffer split_out;
  HpcAttnScratchBuffer split_flag;
};

// thread_local, but what actually has to hold is one stream: these buffers carry per-call state, so
// two streams running decode concurrently on the same host thread would share them and corrupt each
// other silently. Every caller today is GetPrimaryComputeStream() (paged_attention_layer.cpp), which
// makes that true by construction; thread_local is not what enforces it.
thread_local DecodeScratch g_decode_scratch;

int GetSplitkOverride() {
  static int v = []() {
    const char* s = std::getenv("KLLM_HPC_DECODE_SPLITK");
    return s ? atoi(s) : 0;
  }();
  return v;
}

}  // namespace

void HpcPagedDecodeAttention(void* out, const void* q, void* kcache, void* vcache, const int* block_table,
                             const int* context_lens, int batch, int q_seq_len, int num_heads, int num_kv_heads,
                             int head_size, int block_size, int max_blocks_per_seq, int num_kvcache_blocks, int ldq,
                             int rank, cudaStream_t stream) {
  if (batch <= 0 || q_seq_len <= 0) return;

  static HpcAttentionPathMarker marker;
  marker.Announce(rank, "bf16 paged decode (static split-k)");

  // The static kernel's dispatch_mtp covers num_seq_q 1..3 and then returns true regardless
  // (smallm_bf16_dim128_static.cu:193-200), so a deeper MTP step silently computes nothing. One
  // step shallower than the fp8 kernel, which reaches 4. ResolveUseHpcAttention rejects this at
  // startup; repeated here because the bound belongs next to the kernel that has it.
  KLLM_KERNEL_CHECK_WITH_INFO(q_seq_len <= 3,
                              "hpc-ops bf16 paged decode supports q_seq_len<=3 (mtp_step_num<=2), got %d", q_seq_len);

  const int heads_per_group = num_heads / num_kv_heads;
  int splitk = (batch <= 32) ? 16 : 4;
  if (int o = GetSplitkOverride()) splitk = o;

  const int pad_hpg = ((heads_per_group + 7) / 8) * 8;
  const size_t lse_count = (size_t)batch * splitk * num_kv_heads * q_seq_len * pad_hpg;
  const size_t so_count = (size_t)batch * splitk * q_seq_len * num_heads * head_size;
  const size_t flag_count = (size_t)batch * num_kv_heads;

  void* lse = g_decode_scratch.lse.Ensure(lse_count * sizeof(float), "bf16 decode lse");
  void* split_out = g_decode_scratch.split_out.Ensure(so_count * sizeof(float), "bf16 decode split_out");
  void* split_flag = g_decode_scratch.split_flag.Ensure(flag_count * sizeof(int), "bf16 decode split_flag");
  HpcAttnCudaOrDie(cudaMemsetAsync(split_flag, 0, flag_count * sizeof(int), stream), "bf16 decode split_flag reset");

  const int ldY = num_heads * head_size;
  // Paged KV cache layout [num_blocks, block_size, num_kv_heads, head_size] (NHD, contiguous):
  // block_stride = kcache.stride(0), token_stride = kcache.stride(1), head_stride = kcache.stride(2).
  const int64_t kcache_block_stride = static_cast<int64_t>(block_size) * num_kv_heads * head_size;
  const int64_t kcache_token_stride = static_cast<int64_t>(num_kv_heads) * head_size;
  const int64_t kcache_head_stride = static_cast<int64_t>(head_size);
  const int64_t vcache_block_stride = kcache_block_stride;
  const int64_t vcache_token_stride = kcache_token_stride;
  const int64_t vcache_head_stride = kcache_head_stride;

  // Positional convention (matches decode.cc and the pre-bump bridge): 2nd arg = lse, 3rd arg = split_out.
  const bool launched = hpc::attention::decode::smallm_bf16_dim128_static_async(
      out, lse, split_out, q, kcache, vcache, block_table, context_lens, reinterpret_cast<int*>(split_flag),
      /*new_kv_included=*/true, splitk, batch, q_seq_len, num_heads, num_kv_heads, num_kv_heads, head_size, head_size,
      num_kvcache_blocks, block_size, max_blocks_per_seq, ldY, ldq, kcache_block_stride, kcache_token_stride,
      kcache_head_stride, vcache_block_stride, vcache_token_stride, vcache_head_stride, stream);
  // false means the kernel rejected the geometry and wrote nothing at all — block_size outside
  // {32, 64}, head_dim != 128, or a splitk the kernel is not instantiated for (the env override
  // above can produce that). Dropping it would leave `out` holding the previous step's values.
  KLLM_KERNEL_CHECK_WITH_INFO(launched,
                              "hpc-ops bf16 paged decode did not launch: block_size=%d (needs 32 or 64), "
                              "head_size=%d (needs 128), splitk=%d (needs 1, 4 or 16)",
                              block_size, head_size, splitk);
}

}  // namespace nvidia
}  // namespace llm_kernels
