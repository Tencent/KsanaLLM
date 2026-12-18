/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "models/base/forwarding_context.h"

namespace ksana_llm {

class TpCommunicator {
 public:
  TpCommunicator() {}
  ~TpCommunicator() = default;

  // use_attn_tp_scope: when true and CP is active (model_input->cp_size_ > 1), restricts the reduce
  // to the CP ATTN_TP sub-group (NCCLParam::attn_tp_comm) instead of the node-wide TP group. Only
  // this rank's own local zigzag-chunk rows are valid input either way -- callers reducing a
  // CP-unaware weight shard (o_proj, kv_b_proj: sharded on GetAttentionWeightShardSize(), matching
  // attn_tp_comm's width) must pass true; MLP/embedding/shared-expert (still sharded on the full
  // tp_size, unrelated to CP) must leave it false, since attn_tp_comm's ranks hold different tokens
  // for those weights' shard boundaries. False is a no-op for non-CP callers regardless.
  // use_custom_allreduce=false forces the TRT/NCCL branch of ReduceSum.  The
  // custom all-reduce accepts only its own pre-registered buffer
  // (custom_all_reduce.cu throws "buffer address ... is not registered!" for
  // anything else), so callers reducing model-owned tensors must opt out.
  Status AllReduce(std::vector<Tensor>& reduce_buffer_tensors, std::vector<Tensor>& hidden_buffer_tensors_0,
                   const bool is_multi_token_forward, ForwardingContext& forwarding_context,
                   bool use_attn_tp_scope = false, const bool use_custom_allreduce = true);

  Status AllGather(Tensor& gather_tensor, Tensor& buffer, ForwardingContext& forwarding_context);
};  // namespace ksana_llm

}  // namespace ksana_llm
