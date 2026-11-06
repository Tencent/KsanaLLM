/* Copyright 2026 Tencent Inc. All rights reserved.
==============================================================================*/
#include <memory>
#include <stdexcept>
#include <string>

#include "encoder/output_receiver_interface.h"

namespace ksana_llm::encoder {
std::unique_ptr<OutputReceiverInterface> MakeEncoderTentWrapper(void*, uint64_t, const std::string&) {
  throw std::runtime_error("TENT encoder output requires WITH_ENCODER_TENT=ON");
}
}  // namespace ksana_llm::encoder
