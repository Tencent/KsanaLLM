/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "configure/context.h"
#include "utils/tensor.h"

#ifdef ENABLE_CUDA
#  include "layers/nccl_all_gather_layer.h"
#  include "layers/nccl_reduce_scatter_layer.h"
#endif

namespace ksana_llm {

// Collectives inside a decode-context-parallel group: the dcp_size ranks that each physically
// store a disjoint, token-position-sharded slice of one request's decode-time KV cache (rank r
// owns global token position p iff p % dcp_size == r; see ComputeDcpLocalDenseLen in
// model_input.cpp / paged_attention_meta_builder.cpp). Each rank computes decode attention against
// only its own local KV shard, producing a partial output and a partial softmax log-sum-exp (LSE).
//
// This mirrors vLLM (vllm/v1/attention/ops/dcp.py: _gather_query, _cp_lse_common, correct_attn_out,
// cp_lse_ag_out_rs) and SGLang (sglang/srt/layers/dcp/comm.py: _ag_lse, correct_attn_out,
// cp_lse_ag_out_rs_mla) exactly:
//   1. GatherQueryForDcp:  AllGather this rank's Query along the HEAD axis, so every rank holds the
//      whole DCP group's head set and can attend over it using its own KV shard.
//   2. (caller runs one attention pass with the expanded head count -- see PagedMlaAttentionLayer)
//   3. CombineDcpAttention: AllGather the (small) partial LSE, rescale each partial output by
//      exp(local_lse - global_lse), then ReduceScatter along the head axis.
// The ReduceScatter both sums the cross-rank partial outputs AND hands each rank back exactly its
// own original head slice ([num_expanded_heads / dcp_size] heads) -- which is why DCP never changes
// head-sharding width and O_PROJ/weight loading stay completely DCP-unaware.
//
// Every rank in a DCP group decodes the same batch of requests in the same order (DCP shards KV
// storage, not the request batch), so unlike CpCommunicator's AllGatherKv/AllGatherHidden this
// never needs per-step padding: local_output/local_lse have the same shape on every rank.
class DcpCommunicator {
 public:
  DcpCommunicator(const RuntimeConfig& runtime_config, std::shared_ptr<Context> context);
  ~DcpCommunicator();

  // Pre-allocates the AllGather/ReduceScatter scratch so neither call allocates on the hot path.
  // Must be called once, after construction, before the first GatherQueryForDcp/CombineDcpAttention
  // call. max_tokens/num_expanded_heads bound the shapes they are ever called with, where
  // num_expanded_heads is num_heads_per_rank * dcp_size.
  // index_topk: DSA only (0 skips the MergeDcpTopK scratch entirely) -- the model's dsa->index_topk,
  // bounding the shapes MergeDcpTopK is ever called with.
  // max_topk_tokens: DSA only, defaults to max_tokens when left 0. The indexer top-K merge
  // (MergeDcpTopK, called from the flash/prefill path) may see many more rows in one call than the
  // decode-step collectives above ever do -- a whole step's token budget, not one token per
  // request -- so callers whose MergeDcpTopK row count can exceed max_tokens should pass a larger
  // bound here. Kept separate from max_tokens so it only grows the two topK AllGather buffers
  // (gathered_topk_raw_indices_/gathered_topk_scores_), not the much wider per-head
  // GatherQueryForDcp/CombineDcpAttention scratch below, which stays sized for max_tokens.
  void Reserve(int dcp_size, size_t max_tokens, size_t num_expanded_heads, size_t head_dim_qk, size_t head_dim_v,
               size_t index_topk = 0, size_t max_topk_tokens = 0);

  // AllGathers local_q_nope/local_q_pe along the head axis into gathered_q_nope/gathered_q_pe, so the
  // following attention pass can be run with num_expanded_heads = local heads * dcp_size.
  // local_q_*:    [num_tokens, num_heads_per_rank * head_dim_*], row-major (the flattened 2D form the
  //               MLA module carries; head_dim_* is passed explicitly because a 2D tensor cannot
  //               distinguish "heads * dim" columns from anything else).
  // gathered_q_*: [num_tokens, num_expanded_heads, head_dim_*], row-major -- rank i's heads occupy
  //               columns [i * num_heads_per_rank, (i+1) * num_heads_per_rank), matching what the
  //               later ReduceScatter expects to split back out.
  Status GatherQueryForDcp(Tensor& local_q_nope, Tensor& local_q_pe, Tensor& gathered_q_nope, Tensor& gathered_q_pe,
                           size_t num_tokens, size_t num_heads_per_rank, size_t head_dim_qk_nope,
                           size_t head_dim_qk_rope);

  // Merges every DCP rank's partial decode attention for this step's batch into this rank's own
  // slice of the full-KV result. See the class comment for the exact algorithm.
  // expanded_partial_output: [num_tokens, num_expanded_heads, head_dim], dtype T (overwritten as
  //                          scratch: it is rescaled in place before the ReduceScatter consumes it).
  // expanded_partial_lse:    [num_tokens, num_expanded_heads], float32, this rank's partial LSE.
  // final_output:            [num_tokens, num_heads_per_rank, head_dim], dtype T, written with this
  //                          rank's own heads after the cross-rank sum.
  // attn_sink: [num_expanded_heads] float32 on device, or null when the model has none. The
  // underlying flash_sparse_mla kernel's written-out LSE is always over real KV content only
  // (fp8_splitkv_mla.cuh's gSoftmaxLse never references its own attn_sink input); sink only
  // rescales that kernel's OUTPUT in place, using that call's own local max/sum. Passing
  // attn_sink into this rank's own per-rank LOCAL kernel call would fold a full copy of that
  // local rescale into every one of the dcp_size ranks' outputs independently, so the cross-rank
  // merge below would count the sink's probability mass dcp_size times over instead of once --
  // callers must therefore pass attn_sink=nullptr to their own local kernel call and rely on this
  // function to apply it exactly once, against the true cross-rank global LSE (see
  // DcpAttentionRescaleKernel's doc comment in dcp_attention_combine.cu).
  Status CombineDcpAttention(Tensor& expanded_partial_output, Tensor& expanded_partial_lse, Tensor& final_output,
                             size_t num_tokens, size_t num_expanded_heads, size_t head_dim,
                             const float* attn_sink = nullptr);

  // Merges every DCP rank's local top-K indexer candidates into the exact global top-K -- see
  // InvokeMergeDcpTopKCandidates's class comment for the pigeonhole-principle argument. DSA
  // (index_kpool == 1) only; requires Reserve to have been called with index_topk > 0.
  // local_raw_indices: [num_rows, topk], int32. This rank's local top-K LOGICAL (pre-page-table)
  //                    positions, as produced by TopKLayer's raw_indices_output.
  // local_scores:      [num_rows, topk], float32. The indexer score at each of those positions.
  // global_positions:  [num_rows, topk], int32, output. May alias local_raw_indices (this function
  //                    only reads it before writing, via the AllGather's stream ordering). This
  //                    row's exact global top-K token positions (GLOBAL LOGICAL, not yet localized
  //                    to any rank's physical cache slots), identical on every rank.
  Status MergeDcpTopK(Tensor& local_raw_indices, Tensor& local_scores, Tensor& global_positions, size_t num_rows,
                      size_t topk);

 private:
  std::shared_ptr<Context> context_ = nullptr;

#ifdef ENABLE_CUDA
  DataType inter_data_type_ = DataType::TYPE_INVALID;
  std::shared_ptr<NcclAllGatherLayer> nccl_all_gather_layer_ = nullptr;
  std::shared_ptr<NcclReduceScatterLayer> nccl_reduce_scatter_layer_ = nullptr;
  // [dcp_size, max_tokens, num_expanded_heads] float32: every rank's partial LSE, the only thing
  // that needs AllGathering (outputs are summed by the ReduceScatter instead). Sized once by
  // Reserve.
  Tensor gathered_lse_;
  // Scratch for the along-dim1 AllGather path's intermediate staging ([dcp_size * max_tokens,
  // heads_per_rank * widest_dim]). Must be a distinct buffer, never the destination: the layer
  // finishes that path with an InvokePermute that transposes {group_size, h, w} -> {1, 0, 2}, which
  // would corrupt itself if the permute's input and output were the same memory. Sized once by
  // Reserve.
  Tensor q_gather_permute_buf_;
  // [max_tokens, num_expanded_heads, head_dim]: output of the rescale kernel, laid out head-major
  // per (token, head) pair so ncclReduceScatter's leading-axis split lands rank r on exactly heads
  // [r * num_expanded_heads / dcp_size, (r+1) * ...). Sized once by Reserve.
  Tensor rescaled_output_head_major_;
  // [max_tokens, num_expanded_heads / dcp_size, head_dim]: ReduceScatter's destination. Kept
  // separate from rescaled_output_head_major_ rather than aliasing it -- an in-place
  // ncclReduceScatter would need the receive offset to be exactly rank * count, and every rank
  // reading from offset 0 while writing to offset 0 is a genuine data race between peers.
  Tensor scattered_output_head_major_;
  // [dcp_size, max_tokens, index_topk]: every rank's local indexer top-K candidates, AllGathered.
  // Zero-sized (Reserve's index_topk == 0) when DSA+DCP is not in use by this communicator's layer.
  Tensor gathered_topk_raw_indices_;
  Tensor gathered_topk_scores_;
  bool reserved_ = false;
  Event comm_finish_event_;
#endif
};

}  // namespace ksana_llm
