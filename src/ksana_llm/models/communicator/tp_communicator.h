/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models/base/forwarding_context.h"

namespace ksana_llm {

template <typename T>
class TpCommunicator {
 public:
  TpCommunicator() {}
  ~TpCommunicator() = default;

  Status AllReduce(std::vector<Tensor>& reduce_buffer_, std::vector<Tensor>& hidden_buffer_0_,
                   const bool is_multi_token_forward, ForwardingContext<T>& forwarding_context);
  Status AllGather(Tensor& gather_tensor, Tensor& buffer, ForwardingContext<T>& forwarding_context_);
};  // namespace ksana_llm

}  // namespace ksana_llm
