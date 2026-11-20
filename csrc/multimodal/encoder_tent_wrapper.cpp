/* Copyright 2026 Tencent Inc. All rights reserved.
==============================================================================*/
#include "multimodal/encoder_tent_wrapper.h"

#ifdef WITH_ENCODER_TENT
#  include <tent/transfer_engine.h>

#  include <stdexcept>
#  include <utility>

namespace ksana_llm::encoder {
namespace {
void CheckTentStatus(const mooncake::tent::Status& status, const char* operation) {
  if (!status.ok()) {
    throw std::runtime_error(std::string(operation) + ": " + status.ToString());
  }
}
}  // namespace

class EncoderTentWrapper final : public OutputReceiverInterface {
 public:
  EncoderTentWrapper(void* address, uint64_t length, const std::string& name);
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

EncoderTentWrapper::EncoderTentWrapper(void* address, uint64_t length, const std::string& shm_name)
    : address_(address), length_(length) {
  // SDK 默认构造读取 MC_TENT_CONF；不包含 Config 头文件，避免引入 SDK 内置的 JSON 版本。
  engine_ = std::make_unique<mooncake::tent::TransferEngine>();
  if (!engine_->available()) {
    throw std::runtime_error("TENT Encoder receiver is unavailable");
  }
  mooncake::tent::MemoryOptions options;
  options.shm_path = "/" + shm_name;
  CheckTentStatus(engine_->registerLocalMemory(address_, length_, options), "Mooncake registerLocalMemory");
  registered_ = true;
}

EncoderTentWrapper::~EncoderTentWrapper() = default;

std::string EncoderTentWrapper::GetSegmentName() const { return engine_->getSegmentName(); }

std::vector<OutputNotification> EncoderTentWrapper::ReceiveNotifications() {
  std::vector<mooncake::tent::Notification> incoming;
  CheckTentStatus(engine_->receiveNotification(incoming), "Mooncake receiveNotification");
  std::vector<OutputNotification> result;
  result.reserve(incoming.size());
  for (auto& message : incoming) {
    result.push_back({std::move(message.name), std::move(message.msg)});
  }
  return result;
}

void EncoderTentWrapper::Retire() {
  if (registered_) {
    CheckTentStatus(engine_->unregisterLocalMemory(address_, length_), "Mooncake unregisterLocalMemory");
    registered_ = false;
  }
  engine_.reset();
}

std::unique_ptr<OutputReceiverInterface> MakeEncoderTentWrapper(void* address, uint64_t length,
                                                                const std::string& shm_name) {
  return std::make_unique<EncoderTentWrapper>(address, length, shm_name);
}

}  // namespace ksana_llm::encoder

#else
#  include <stdexcept>
namespace ksana_llm::encoder {
std::unique_ptr<OutputReceiverInterface> MakeEncoderTentWrapper(void*, uint64_t, const std::string&) {
  throw std::runtime_error("TENT embedding transport requires WITH_ENCODER_TENT=ON");
}
}  // namespace ksana_llm::encoder
#endif
