/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "runtime/infer_request.h"
#include "runtime/model_output.h"
#include "runtime/sampling_output.h"
#include "runtime/sampling_request.h"
#include "samplers/sampler.h"
#include "utils/status.h"

namespace ksana_llm {

class ModelSampler {
 public:
  ModelSampler(std::shared_ptr<Environment> env, std::shared_ptr<Context> context);

  Status Sampling(std::shared_ptr<NewModelOutput> model_output, std::shared_ptr<SamplingOutput> sampling_output);

 private:
  // Build sampling request.
  void BuildSamplingRequest(size_t multi_batch_id, std::vector<std::shared_ptr<ExecutorInferRequest>> &reqs,
                            std::vector<SamplingRequest> &sampling_reqs, const bool apply_grammar_constraint = true);

 private:
  std::shared_ptr<Environment> env_ = nullptr;
  std::shared_ptr<Context> context_ = nullptr;

  // The sampler instance on every device.
  std::shared_ptr<Sampler> sampler_ = nullptr;
};

}  // namespace ksana_llm
