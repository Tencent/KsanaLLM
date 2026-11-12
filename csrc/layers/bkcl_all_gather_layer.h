/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/base_layer.h"
#include "layers/layer_exec_context.h"

namespace ksana_llm {

struct BKCLSubComm;  // Forward declaration from device/kunlun/bkcl_utils.h

class BkclAllGatherLayer : public BaseLayer {
 public:
  // sub_comm selects the communicator, letting CP/DCP sub-groups reuse this layer (mirrors
  // NcclAllGatherLayer::Forward); nullptr means the node-wide TP communicator, which keeps every
  // existing caller unchanged.
  Status Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                 const LayerExecContext& exec_ctx = {}, const BKCLSubComm* sub_comm = nullptr);
};

}  // namespace ksana_llm
