/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

#include "device/device_utils.h"
#include "utils/logger.h"
#include "utils/request.h"
#include "utils/status.h"

struct curandStateXORWOW;
typedef struct curandStateXORWOW curandState_t;

#ifdef ENABLE_CUDA
typedef curandState_t RandState;
#else
// TODO(karlluo): need implement ascend random
typedef int RandState;
#endif

namespace ksana_llm {
struct SamplingDeviceParameter {
  int* device_topKs = nullptr;
  float* device_topPs = nullptr;
  float* device_temperatures = nullptr;
  int** device_output_tokens_ptrs = nullptr;
  RandState* device_curandstates = nullptr;
  // Whether to perform softmax on logits.
  bool logits_softmax{false};
  // Whether to do sampling, i.e., get tokens based on logits.
  bool do_sampling{false};
  int vocab_size_padded = 0;
  int max_topK = 0;
  int bs = 0;
  DataType logits_dtype = TYPE_FP32;
  // The max number of input tokens logprobs of reqs.
  int max_input_top_logprobs_num = 0;
  // Platform-specific kernel context (xpytorch::xpu::api::Context* on Kunlun, nullptr otherwise).
  void* device_ctx = nullptr;
  // xdnn::Context* used by infer_ops; only set on Kunlun, nullptr on other backends.
  void* device_xdnn_ctx = nullptr;
};

// 将请求的 logprobs 数量 clamp 到词表大小内logprobs_num > vocab_size 会让 topk 的 k 超过词表，越界/Core。
inline int ClampLogprobsNumToVocabSize(int logprobs_num, int vocab_size_padded, int64_t req_id) {
  if (vocab_size_padded <= 0) {
    KLLM_LOG_ERROR << "req_id " << req_id << ": invalid vocab_size_padded (" << vocab_size_padded
                   << "), skip logprobs_num clamp.";
    return logprobs_num;
  }
  if (logprobs_num <= vocab_size_padded) {
    return logprobs_num;
  }
  KLLM_LOG_WARNING << "req_id " << req_id << ": logprobs_num (" << logprobs_num << ") exceeds vocab_size ("
                   << vocab_size_padded << "), clamping to vocab_size.";
  return vocab_size_padded;
}

class BaseSampling {
 public:
  BaseSampling(size_t max_batch_size, size_t max_vocab_size)
      : max_batch_size_(max_batch_size), max_vocab_size_(max_vocab_size) {}
  Status Forward(float* logits, uint32_t* output_token, const SamplingConfig* sampling_config,
                 SamplingDeviceParameter sampling_device_parameter, Stream& stream);
  virtual ~BaseSampling() {}

 protected:
  virtual Status RunSampling(float* logits, uint32_t* output_token, const SamplingConfig* sampling_config,
                             SamplingDeviceParameter sampling_device_parameter, Stream& stream) = 0;

  // The max batch size.
  size_t max_batch_size_ = 8;

  // The max vocab size.
  size_t max_vocab_size_ = 0;
};

}  // namespace ksana_llm
