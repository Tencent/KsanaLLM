/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

#include "layers/base_layer.h"

namespace ksana_llm {

struct NCCLSubComm;  // Forward declaration from device/nvidia/nccl_utils.h

class NcclAllReduceSumLayer : public BaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;
#if defined(HAS_SM120) || defined(HAS_SM120A)
  void SetLparGuard(bool required, uint64_t threshold_bytes) {
    explicit_lpar_threshold_ = required;
    lpar_threshold_bytes_ = threshold_bytes;
  }
#endif
  // sub_comm selects the communicator, letting CP's ATTN_TP sub-group reuse this layer; nullptr
  // means the node-wide TP communicator, which keeps every existing caller unchanged.
  Status Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx = {},
                 const NCCLSubComm* sub_comm = nullptr);

 private:
  bool need_sync_;
#if defined(HAS_SM120) || defined(HAS_SM120A)
  bool explicit_lpar_threshold_{false};
  uint64_t lpar_threshold_bytes_{0};
#endif
};

}  // namespace ksana_llm
