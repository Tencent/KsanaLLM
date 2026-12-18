/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/base_layer.h"
#include "layers/layer_exec_context.h"

namespace ksana_llm {

struct BKCLSubComm;  // Forward declaration from device/kunlun/bkcl_utils.h

// Kunlun counterpart of NcclReduceScatterLayer (see csrc/layers/nccl_reduce_scatter_layer.h for the
// full rationale). BKCL has no ncclCommSplit equivalent, so sub-groups are independent BKCLContext_t
// objects built by KunlunDeviceContextExtension::InitBkclParam; sub_comm selects which one this call
// targets, letting CP/DCP sub-groups reuse this layer exactly like the CUDA path does. nullptr means
// the node-wide TP communicator.
class BkclReduceScatterLayer : public BaseLayer {
 public:
  // Scatters `input` along dim0: rank r of the group receives the sub-block at rows
  // [r * (input.shape[0] / group_size), (r + 1) * (input.shape[0] / group_size)), summed across every
  // rank's corresponding rows. See NcclReduceScatterLayer::Forward's doc comment for how
  // DcpCommunicator::CombineDcpAttention uses this to close out DCP's cross-rank merge.
  Status Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx = {},
                 const BKCLSubComm* sub_comm = nullptr);
};

}  // namespace ksana_llm
