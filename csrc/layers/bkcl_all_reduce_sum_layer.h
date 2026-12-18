/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/base_layer.h"
#include "layers/copy_layer.h"
#include "layers/layer_exec_context.h"

namespace ksana_llm {

struct BKCLSubComm;  // Forward declaration from device/kunlun/bkcl_utils.h

class BkclAllReduceSumLayer : public BaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;
  // sub_comm selects the communicator, letting CP's ATTN_TP sub-group reuse this layer (mirrors
  // NcclAllReduceSumLayer::Forward); nullptr means the node-wide TP communicator, which keeps every
  // existing caller unchanged.
  Status Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                 const LayerExecContext& exec_ctx = {}, const BKCLSubComm* sub_comm = nullptr);

 private:
#ifdef ENABLE_KUNLUN
  bool reduce_in_fp32_{false};
  Tensor reduce_input_fp32_;
  Tensor reduce_output_fp32_;
#endif
  std::shared_ptr<CopyLayer> copy_layer_;
};

}  // namespace ksana_llm
