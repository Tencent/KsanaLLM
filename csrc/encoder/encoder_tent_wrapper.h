/* Copyright 2026 Tencent Inc. All rights reserved.
==============================================================================*/
#pragma once

#include "encoder/output_receiver_interface.h"

namespace mooncake::tent {
class TransferEngine;
}

namespace ksana_llm::encoder {

// 封装 TENT 的内存注册和完成通知；底层共享内存由调用方持有。
class EncoderTentWrapper final : public OutputReceiverInterface {
 public:
  EncoderTentWrapper(void* address, uint64_t length, const std::string& shm_name);
  ~EncoderTentWrapper() override;

  std::string GetSegmentName() const override;
  std::vector<OutputNotification> ReceiveNotifications() override;
  void Retire() override;

 private:
  void* address_;
  uint64_t length_;
  std::unique_ptr<mooncake::tent::TransferEngine> engine_;
  bool registered_ = false;
};

}  // namespace ksana_llm::encoder
