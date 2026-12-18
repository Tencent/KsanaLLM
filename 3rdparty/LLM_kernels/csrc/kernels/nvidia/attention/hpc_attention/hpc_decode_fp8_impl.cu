/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * hpc-ops FP8 (E4M3) paged decode implementation (per-tensor K/V scale, quant_type=1, sm90).
 * Source: https://github.com/Tencent/hpc-ops (submodule pinned to 1cd3329)
 *
 * Schedule: dynamic (the only one). A device task_map is assigned ONCE per decode step
 * (is_first_layer) by assign_attention_decode_task_async and reused across every layer, then
 * consumed by smallm_..._dynamic_async. Mirrors the task_map branch of
 * attention_decode_fp8_entry + assign_attention_decode_task_cuda_entry. The per-step-once
 * assignment is the key: the task_map depends only on KV lengths (constant within a step), so
 * re-assigning per layer would add ~num_layers extra kernel launches per token for no benefit.
 * Multi-bucket decode is the exception and does re-assign per layer — see is_first_layer in
 * hpc_attention.h.
 * ==============================================================================*/

#include "csrc/kernels/nvidia/attention/hpc_attention/hpc_attention.h"
#include "csrc/kernels/nvidia/attention/hpc_attention/hpc_attention_scratch.h"
#include "csrc/kernels/nvidia/attention/hpc_attention/hpc_attention_trace.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstring>

#include "csrc/utils/nvidia/assert.h"
#include "src/attention/decode/decode.h"
#include "src/attention/decode/sched_task_info.h"
#include "src/attention/decode/smallm_dim128.h"
#include "src/utils/utils.h"

namespace llm_kernels {
namespace nvidia {

namespace {

// Split-k accumulation buffers plus the dynamic scheduler's task_map. See HpcAttnScratchBuffer for
// why these are process-lifetime rather than per-call.
struct DecodeFp8Scratch {
  HpcAttnScratchBuffer lse;
  HpcAttnScratchBuffer split_out;
  HpcAttnScratchBuffer split_flag;
  HpcAttnScratchBuffer task_map;
};

// thread_local, but what actually has to hold is one stream: split_out/lse/split_flag carry per-call
// state and the task_map is reused across layers within a step, so two streams running decode
// concurrently on the same host thread would share all four and corrupt each other silently. Every
// caller today is GetPrimaryComputeStream() (paged_attention_layer.cpp), which makes that true by
// construction; thread_local is not what enforces it.
thread_local DecodeFp8Scratch g_decode_fp8_scratch;

// hpc-ops kCtaPerSmMap.at(9) = {4,3,3,2,2}; indexed by (num_seq_q - 1), clamped to the table.
int CtaPerSmSm90(int num_seq_q) {
  static const int kMap[5] = {4, 3, 3, 2, 2};
  int idx = num_seq_q - 1;
  if (idx < 0) idx = 0;
  if (idx > 4) idx = 4;
  return kMap[idx];
}

// task_map workspace size in bytes, mirroring hpc/attention.py: get_attention_decode_task_workspace.
// Must be paired with the SAME min_process_len passed to assign_attention_decode_task_async.
size_t TaskMapBytes(int max_num_batch, int max_seqlen, int num_head_kv, int min_process_len, int num_sm) {
  constexpr int kTaskInfoByteSize = 48;
  constexpr int kMaxCtaPerSm = 4;
  constexpr int kMinTileN = 64;
  constexpr int kIntSize = 4;
  constexpr int kTaskStrideInts = kTaskInfoByteSize / kIntSize;  // 12

  const int max_num_cta_count = num_sm * kMaxCtaPerSm;
  const long long total_tiles =
      static_cast<long long>(max_num_batch) * num_head_kv * ((max_seqlen + kMinTileN - 1) / kMinTileN);
  const int kCtaPerSmOptions[4] = {4, 3, 2, 1};
  long long max_num_tasks = 0;
  for (int cta_per_sm : kCtaPerSmOptions) {
    const long long num_ctas = static_cast<long long>(num_sm) * cta_per_sm;
    const long long tile_per_cta =
        std::max((total_tiles + num_ctas - 1) / num_ctas, static_cast<long long>(min_process_len / kMinTileN));
    max_num_tasks = std::max(max_num_tasks, (tile_per_cta + 1) * num_ctas + 1);
  }
  const long long num_chunks_bytes = static_cast<long long>(max_num_batch) * num_head_kv * kIntSize;
  const long long max_num_batch_pad =
      (num_chunks_bytes + kTaskInfoByteSize - 1) / kTaskInfoByteSize * kTaskInfoByteSize;
  const long long num_cta_count_pad_ints =
      (static_cast<long long>(max_num_cta_count) + kTaskStrideInts - 1) / kTaskStrideInts * kTaskStrideInts;
  const long long num_cta_count_pad = num_cta_count_pad_ints * kIntSize;
  const long long sched_need_byte_size = max_num_tasks * kTaskInfoByteSize + max_num_batch_pad;
  return static_cast<size_t>(sched_need_byte_size + 2 * num_cta_count_pad);
}

}  // namespace

void HpcPagedDecodeAttentionFp8(void* out, const void* q_fp8, const float* qscale, const float* kscale,
                                const float* vscale, void* kcache, void* vcache, const int* block_table,
                                const int* context_lens, int batch, int q_seq_len, int num_heads, int num_kv_heads,
                                int head_size, int block_size, int max_blocks_per_seq, int num_kvcache_blocks,
                                int qscale_pad_stride, int ldq, bool is_first_layer, int rank,
                                cudaStream_t stream) {
  if (batch <= 0 || q_seq_len <= 0) return;

  static HpcAttentionPathMarker marker;
  marker.Announce(rank, "fp8 paged decode (dynamic, task_map scheduled)");

  // The dynamic kernel dispatches num_seq_q 1..4 and returns true regardless, so a deeper MTP step
  // computes nothing. One step deeper than the bf16 kernel, which stops at 3.
  KLLM_KERNEL_CHECK_WITH_INFO(q_seq_len <= 4,
                              "hpc-ops fp8 paged decode supports q_seq_len<=4 (mtp_step_num<=3), got %d", q_seq_len);
  // Upstream's assign entry caps the batch here (entry.cc:788-790). The task_map is sized for the
  // actual batch so nothing overruns, but the assign kernel is only claimed to work below this.
  KLLM_KERNEL_CHECK_WITH_INFO(batch <= 2048, "hpc-ops decode task assignment supports batch<=2048, got %d", batch);

  const int heads_per_group = num_heads / num_kv_heads;
  const int pad_hpg = ((heads_per_group + 7) / 8) * 8;
  const int ldY = num_heads * head_size;
  const int64_t kcache_block_stride = (int64_t)block_size * num_kv_heads * head_size;
  const int64_t kcache_token_stride = (int64_t)num_kv_heads * head_size;
  const int64_t kcache_head_stride = (int64_t)head_size;

  // ---- dynamic schedule (task_map assigned once per step, reused across layers) ----
  constexpr int kMinProcessLen = 512;  // must match TaskMapBytes' min_process_len
  const int num_sm = hpc::get_sm_count();
  const int splitk = CtaPerSmSm90(q_seq_len) * num_sm;  // == num_total_ctas

  // Split-k accumulation buffers sized by the dynamic splitk (== num_total_ctas), per entry.cc.
  const size_t lse_count = (size_t)batch * splitk * num_kv_heads * q_seq_len * pad_hpg;
  const size_t so_count = (size_t)batch * splitk * q_seq_len * num_heads * head_size;
  const size_t flag_count = (size_t)batch * num_kv_heads;
  void* lse = g_decode_fp8_scratch.lse.Ensure(lse_count * sizeof(float), "fp8 decode lse");
  void* split_out = g_decode_fp8_scratch.split_out.Ensure(so_count * sizeof(float), "fp8 decode split_out");
  void* split_flag = g_decode_fp8_scratch.split_flag.Ensure(flag_count * sizeof(int), "fp8 decode split_flag");
  HpcAttnCudaOrDie(cudaMemsetAsync(split_flag, 0, flag_count * sizeof(int), stream), "fp8 decode split_flag reset");

  // task_map: sized for an upper bound on seqlen (max_blocks_per_seq*block_size) so the buffer is
  // stable across steps; assigned for the actual KV lengths. Grow-on-demand + re-init header on
  // the first layer of each step (batch/seqlen are constant within a step).
  const int max_seqlen = max_blocks_per_seq * block_size;
  const size_t task_bytes = TaskMapBytes(batch, max_seqlen, num_kv_heads, kMinProcessLen, num_sm);
  int* task_map = reinterpret_cast<int*>(g_decode_fp8_scratch.task_map.Ensure(task_bytes, "fp8 decode task_map"));

  if (is_first_layer) {
    // Zero it first, matching hpc-ops, which allocates this buffer with torch.zeros
    // (hpc/attention.py: get_attention_decode_task_workspace). The assign kernel clears the chunk
    // region and writes terminators itself, but only up to num_tile_per_cta, and its own comment
    // says the stragglers it leaves behind are "safe on zero-init memory" (assign_task.cu:277-278).
    // Uninitialized cudaMalloc bytes would make that assumption false. One memset per step.
    HpcAttnCudaOrDie(cudaMemsetAsync(task_map, 0, task_bytes, stream), "fp8 decode task_map zero-init");
    // Header the assign kernel reads: int32[2]=num_head_kv, [3]=max_num_batch, [4]=sched_need_byte_size.
    // sched_need_byte_size = task_bytes - 2*num_cta_count_pad; recompute the pad the same way.
    constexpr int kTaskInfoByteSize = 48, kIntSize = 4, kMaxCtaPerSm = 4;
    constexpr int kTaskStrideInts = kTaskInfoByteSize / kIntSize;
    const int max_num_cta_count = num_sm * kMaxCtaPerSm;
    const long long num_cta_count_pad_ints =
        ((long long)max_num_cta_count + kTaskStrideInts - 1) / kTaskStrideInts * kTaskStrideInts;
    const long long sched_need_byte_size = (long long)task_bytes - 2 * num_cta_count_pad_ints * kIntSize;
    int header[5] = {0, 0, num_kv_heads, batch, static_cast<int>(sched_need_byte_size)};
    HpcAttnCudaOrDie(cudaMemcpyAsync(task_map, header, sizeof(header), cudaMemcpyHostToDevice, stream),
                     "fp8 decode task_map header");

    const bool assigned = hpc::attention::decode::assign_attention_decode_task_async(
        task_map, context_lens, /*num_total_ctas=*/splitk, batch, num_kv_heads, q_seq_len,
        /*tilen=*/64, /*new_kv_included=*/true, kMinProcessLen, stream);
    // Without a schedule the decode kernel below walks a task_map of nothing but terminators and
    // produces no output, so this must not be dropped.
    KLLM_KERNEL_CHECK_WITH_INFO(assigned, "hpc-ops decode task assignment did not launch (batch=%d, num_kv_heads=%d)",
                                batch, num_kv_heads);
  }

  const bool launched = hpc::attention::decode::smallm_fp8_qpertoken_perhead_kvpertensor_dim128_dynamic_async(
      out, lse, split_out, task_map, q_fp8, kcache, vcache, block_table, context_lens, qscale, kscale, vscale,
      reinterpret_cast<int*>(split_flag),
      /*new_kv_included=*/true, splitk, /*splitk_min_len=*/0, /*consumers=*/1, batch, q_seq_len, num_heads,
      num_kv_heads, num_kv_heads, head_size, head_size, num_kvcache_blocks, block_size, max_blocks_per_seq,
      qscale_pad_stride, ldY, ldq, kcache_block_stride, kcache_token_stride, kcache_head_stride, kcache_block_stride,
      kcache_token_stride, kcache_head_stride, stream);
  // false means the kernel rejected the geometry and wrote nothing — block_size outside {32, 64} or
  // head_dim != 128. Dropping it would leave `out` holding the previous step's values.
  KLLM_KERNEL_CHECK_WITH_INFO(launched,
                              "hpc-ops fp8 paged decode did not launch: block_size=%d (needs 32 or 64), "
                              "head_size=%d (needs 128)",
                              block_size, head_size);
}

}  // namespace nvidia
}  // namespace llm_kernels
