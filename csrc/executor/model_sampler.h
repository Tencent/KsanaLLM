/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "runtime/infer_request.h"
#include "runtime/model_output.h"
#include "runtime/sampling_output.h"
#include "runtime/sampling_request.h"
#include "samplers/sampler.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

class StructuredGeneratorInterface;

class ModelSampler {
 public:
  ModelSampler(std::shared_ptr<Environment> env, std::shared_ptr<Context> context);
  ~ModelSampler();

  Status Sampling(std::shared_ptr<NewModelOutput> model_output, std::shared_ptr<SamplingOutput> sampling_output);
  Status LaunchSampling(std::shared_ptr<NewModelOutput> model_output, size_t host_token_offset = 0);
  Status FinalizeSampling(std::shared_ptr<NewModelOutput> model_output);

  // 暴露 Sampler 实例，供 build-ahead 同步路径使用（ModelRunner::HandleExecute 取上一步 ring slot 的 device 指针）。
  std::shared_ptr<Sampler> GetSampler() const { return sampler_; }

 private:
  // Build masks for a target verify chain, restoring the committed generator state.
  static Status AppendTokenBitmasks(StructuredGeneratorInterface& generator, const SamplingRequest& sampling_req,
                                    size_t bitmask_stride, size_t max_mask_rows, std::vector<size_t>& logits_offsets,
                                    int32_t* combined_bitmask);

  // Build sampling request.
  void BuildSamplingRequest(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                            std::vector<ForwardRequest>& frozen_forward_reqs,
                            std::vector<SamplingRequest>& sampling_reqs, const bool enable_main_layers_sampler = true);

  // Generate and apply bitmask from Executor-side generators
  Status GenerateAndApplyBitmask(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                                 std::vector<SamplingRequest>& sampling_reqs);

 private:
  std::shared_ptr<Environment> env_ = nullptr;
  std::shared_ptr<Context> context_ = nullptr;

  // The sampler instance on every device.
  std::shared_ptr<Sampler> sampler_ = nullptr;

  // vocab size for bitmask generation
  size_t vocab_size_ = 0;
  size_t bitmask_stride_ = 0;
  size_t max_mask_rows_ = 0;

  // Fixed maximum device capacity, allocated once when XGrammar is enabled.
  void* device_bitmask_ = nullptr;
  // Fixed-capacity pinned buffer, filled directly by the generators. FinalizeSampling
  // completes the upload before the next LaunchSampling may reuse this buffer.
  Tensor host_bitmask_;

  // Model-level flag: when true, skip the entire sampling pipeline (ArgMax, token generation).
  // Embedding models produce normalized hidden states (not logits), so sampling is meaningless.
  // Initialized once at construction from BaseModelConfig::is_embedding_model — no per-request overhead.
  bool is_embedding_model_ = false;
};

}  // namespace ksana_llm
