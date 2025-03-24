/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/utils/perf_profiler.h"
#include "ksana_llm/utils/logger.h"


#ifdef ENABLE_CUDA
#  include "nvToolsExt.h"
#endif

namespace ksana_llm {

PerfProfiler::PerfProfiler() {
  if (std::getenv("ENABLE_PROFILE_EVENT") != nullptr) {
    KLLM_LOG_INFO << "PROFILE_EVENT is enabled";
    enable_profile_event = true;
  }
}

void PerfProfiler::PushProfileEvent(const std::string& profile_event_name) {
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

void PerfProfiler::PopProfileEvent() {
#ifdef ENABLE_CUDA
  if (enable_profile_event) {
    nvtxRangePop();
  }
#endif
}

}  // namespace ksana_llm
