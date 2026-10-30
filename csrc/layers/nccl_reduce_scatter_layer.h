/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/base_layer.h"

namespace ksana_llm {

struct NCCLSubComm;  // Forward declaration from device/nvidia/nccl_utils.h

class NcclReduceScatterLayer : public BaseLayer {
 public:
  // Scatters `input` along dim0: rank r of the group receives the sub-block at rows
  // [r * (input.shape[0] / group_size), (r + 1) * (input.shape[0] / group_size)), summed across every
  // rank's corresponding rows. Each rank's block must therefore have been computed from the same head
  // set -- see DcpCommunicator::CombineDcpAttention, where this closes out DCP's cross-rank merge:
  // input holds this rank's rescaled [dcp_size * H, D] contribution (its own KV shard's partial
  // attention over the whole DCP group's head set) and the result is this rank's own [H, D] slice of
  // the full-KV attention output, i.e. exactly what a non-DCP TP-sharded run would have produced.
  // sub_comm selects the communicator, letting CP/DCP sub-groups reuse this layer; nullptr means the
  // node-wide TP communicator.
  Status Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx = {},
                 const NCCLSubComm* sub_comm = nullptr);

 private:
  template <typename T>
  Status ForwardT(const Tensor& input, Tensor& output, const LayerExecContext& exec_ctx, const NCCLSubComm* sub_comm);
};

}  // namespace ksana_llm
