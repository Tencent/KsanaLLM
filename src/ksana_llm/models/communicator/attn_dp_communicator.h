/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models/base/forwarding_context.h"

namespace ksana_llm {

template <typename T>
class AttnDpCommunicator {
 public:
  AttnDpCommunicator() {}
  ~AttnDpCommunicator() = default;

  Status PrepareInput(std::vector<Tensor>& dp_input_buffer_tensors, std::vector<Tensor>& hidden_buffer_tensors_0,
                      ForwardingContext<T>& forwarding_context);

  Status ReorderOutput(std::vector<Tensor>& reduce_buffer_tensors, std::vector<Tensor>& hidden_buffer_tensors_0,
                       std::vector<Tensor>& dp_input_buffer_tensors, ForwardingContext<T>& forwarding_context);

 private:
  Status GroupAllReduce(std::vector<Tensor>& reduce_buffer_tensors, std::vector<Tensor>& hidden_buffer_tensors_0,
                        ForwardingContext<T>& forwarding_context);

  Status BatchAllGather(Tensor& gather_tensor, Tensor& buffer, ForwardingContext<T>& forwarding_context);
};

}  // namespace ksana_llm