/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/base/base_model.h"

#ifdef ENABLE_CUDA
#  include "nvToolsExt.h"
#endif

namespace ksana_llm {

BaseModel::BaseModel() {
  if (std::getenv("ENABLE_PROFILE_EVENT") != nullptr) {
    KLLM_LOG_INFO << "PROFILE_EVENT is enabled";
    enable_profile_event = true;
  }
}

BaseModel::~BaseModel() { ReleaseBufferTensors(); }

Status BaseModel::CreateBufferTensor(Tensor& buf_tensor, const std::vector<size_t> shape, const DataType dtype,
                                     const MemoryDevice memory_device) {
  STATUS_CHECK_FAILURE(CreateTensor(buf_tensor, shape, dtype, rank_, memory_device));
  buffer_tensor_heap_.push_back(buf_tensor);
  total_buffer_size_ += buf_tensor.GetTotalBytes();
  return Status();
}

Status BaseModel::ReleaseBufferTensors() {
  for (Tensor& buf_tensor_ptr : buffer_tensor_heap_) {
    if (buf_tensor_ptr.GetElementNumber() > 0) {
      STATUS_CHECK_FAILURE(DestroyTensor(buf_tensor_ptr, rank_));
    }
  }
  buffer_tensor_heap_.clear();
  total_buffer_size_ = 0ul;
  return Status();
}

void BaseModel::PushProfileEvent(const std::string& profile_event_name) {
#ifdef ENABLE_CUDA
  if (enable_profile_event) {
    nvtxStringHandle_t nvtx_string_handle = nvtxDomainRegisterStringA(NULL, profile_event_name.c_str());
    nvtxEventAttributes_t event_attr = {0};
    event_attr.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
    event_attr.message.registered = nvtx_string_handle;
    event_attr.payloadType = NVTX_PAYLOAD_TYPE_INT32;
    event_attr.payload.iValue = rank_;
    nvtxRangePushEx(&event_attr);
  }
#endif
}

void BaseModel::PopProfileEvent() {
#ifdef ENABLE_CUDA
  if (enable_profile_event) {
    nvtxRangePop();
  }
#endif
}

const size_t BaseModel::GetBufferTensorsMemoryUsed() { return total_buffer_size_; }

}  // namespace ksana_llm
