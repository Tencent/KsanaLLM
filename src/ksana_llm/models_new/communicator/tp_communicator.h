/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models_new/common/forwarding_context.h"

namespace ksana_llm {

template <typename T>
class TpCommunicator {
 public:
  TpCommunicator() {}
  ~TpCommunicator() = default;

  Status AllReduce(const bool is_multi_token_forward, ForwardingContext<T>& forwarding_context);
};  // namespace ksana_llm

}  // namespace ksana_llm
