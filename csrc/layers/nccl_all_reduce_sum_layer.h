/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/base_layer.h"

namespace ksana_llm {

struct NCCLSubComm;  // Forward declaration from device/nvidia/nccl_utils.h

class NcclAllReduceSumLayer : public BaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;
  // sub_comm selects the communicator, letting CP's ATTN_TP sub-group reuse this layer; nullptr
  // means the node-wide TP communicator, which keeps every existing caller unchanged.
  Status Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx = {},
                 const NCCLSubComm* sub_comm = nullptr);

 private:
  bool need_sync_;
};

}  // namespace ksana_llm
