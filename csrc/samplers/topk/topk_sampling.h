/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "samplers/base/base_sampling.h"

#ifdef ENABLE_ACL
#  include "kernels/ascend/kernel_wrapper.h"
#endif

namespace ksana_llm {

class TopkSampling : public BaseSampling {
 public:
  TopkSampling(size_t max_batch_size, size_t max_vocab_size, RandState* device_curandstates = nullptr);

  ~TopkSampling();

#ifdef ENABLE_DCU
  Status RunGreedyBf16(const void* logits, uint32_t* output_token, SamplingDeviceParameter sampling_device_parameter,
                       Stream& stream);
#endif

 private:
  Status RunSampling(float* logits, uint32_t* output_token, const SamplingConfig* sampling_config,
                     SamplingDeviceParameter sampling_device_parameter, Stream& stream) override;

  void* workspace_ = nullptr;
  size_t workspace_size_{0ul};

#ifdef ENABLE_ACL
  ArgMaxATBExecutor<float> atb_executor_;
  void* atb_executors_ptr_ = nullptr;
#endif  // ENABLE_ACL
#ifdef ENABLE_KUNLUN
  uint64_t philox_seed_ = 0;
  // Advance across sampling calls; do not reset per request to avoid reusing random numbers.
  uint64_t philox_offset_ = 0;
#endif
};

}  // namespace ksana_llm
