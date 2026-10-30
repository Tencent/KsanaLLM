/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/base_layer.h"

namespace ksana_llm {

struct NCCLSubComm;  // Forward declaration from device/nvidia/nccl_utils.h

class NcclAllGatherLayer : public BaseLayer {
 public:
  // Gather along dim0: permute_buf==nullptr.
  // Gather along dim1: permute_buf is used as intermediate storage.
  // sub_comm selects the communicator, letting CP/DCP sub-groups reuse this layer; nullptr means
  // the node-wide TP communicator, which keeps every existing caller unchanged.
  Status Forward(const Tensor* local, Tensor* output, const Tensor* permute_buf = nullptr,
                 const LayerExecContext& exec_ctx = {}, const NCCLSubComm* sub_comm = nullptr);

 private:
  template <typename T>
  Status ForwardT(const Tensor& local, Tensor& output, const Tensor* permute_buf, const LayerExecContext& exec_ctx,
                  const NCCLSubComm* sub_comm);
};

}  // namespace ksana_llm
