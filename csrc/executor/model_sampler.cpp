/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_sampler.h"

#include <climits>
#include <utility>

#include "utils/logger.h"

namespace ksana_llm {

constexpr int kBitsPerInt = sizeof(int) * CHAR_BIT;

ModelSampler::ModelSampler(std::shared_ptr<Environment> env, std::shared_ptr<Context> context) {
  env_ = env;
  context_ = context;

  BatchSchedulerConfig batch_scheduler_config;
  env_->GetBatchSchedulerConfig(batch_scheduler_config);
  sampler_ = std::make_shared<Sampler>(batch_scheduler_config, context_->device->GetDeviceId(), context_);

  vocab_size_ = env_->GetVocabSize();
  bitmask_stride_ = (vocab_size_ + kBitsPerInt - 1) / kBitsPerInt;

  if (batch_scheduler_config.enable_xgrammar) {
    const size_t device_bitmask_capacity = batch_scheduler_config.max_batch_size * bitmask_stride_ * sizeof(int32_t);
    Malloc(&device_bitmask_, device_bitmask_capacity);
  }

  // Cache the model-level embedding flag once at construction.
  // This replaces per-request is_embedding_request checks and per-call request_target traversals.
  auto model_config = env_->GetBaseModelConfig();
  if (model_config) {
    is_embedding_model_ = model_config->is_embedding_model;
  }
}

ModelSampler::~ModelSampler() {
  if (device_bitmask_) {
    Free(device_bitmask_);
    device_bitmask_ = nullptr;
  }
}

void ModelSampler::BuildSamplingRequest(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                                        std::vector<ForwardRequest>& frozen_forward_reqs,
                                        std::vector<SamplingRequest>& sampling_reqs,
                                        const bool enable_main_layers_sampler) {
  PROFILE_EVENT_SCOPE(BuildSamplingRequest_, "BuildSamplingRequest");
  if (!frozen_forward_reqs.empty()) {
    KLLM_CHECK(frozen_forward_reqs.size() == reqs.size());
  }
  sampling_reqs.reserve(reqs.size());
  for (size_t i = 0; i < reqs.size(); ++i) {
    auto& req = reqs[i];
    if (frozen_forward_reqs.empty()) {
      sampling_reqs.emplace_back(*req->GetSamplingRequest(enable_main_layers_sampler));
      continue;
    }

    auto& forward_req = frozen_forward_reqs[i];
    KLLM_CHECK(forward_req.req_id == req->req_id);
    KLLM_CHECK(forward_req.forwarding_tokens != nullptr);
    sampling_reqs.emplace_back(*req->GetSamplingRequest(enable_main_layers_sampler, &forward_req));
  }
}

Status ModelSampler::GenerateAndApplyBitmask(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                                             std::vector<SamplingRequest>& sampling_reqs) {
  if (sampling_reqs.empty()) {
    return Status();
  }

  // Collect requests that have structured generators
  std::vector<size_t> logits_offsets;
  std::vector<int32_t> combined_bitmask;

  for (size_t i = 0; i < reqs.size(); ++i) {
    auto& req = reqs[i];
    if (sampling_reqs[i].sampling_token_num == 0) continue;
    if (req->structured_generator) {
      // Skip if generator is already terminated
      if (req->structured_generator->IsTerminated()) {
        KLLM_LOG_DEBUG << "Structured generator already terminated for req_id " << req->req_id
                       << ", skipping bitmask generation";
        continue;
      }
      // Generate bitmask for this request using the stride expected by ApplyTokenBitmaskSelective
      std::vector<int32_t> bitmask(bitmask_stride_, 0);
      bool need_constraint = req->structured_generator->FillNextTokenBitmask(bitmask.data());
      if (need_constraint) {
        logits_offsets.push_back(sampling_reqs[i].logits_offset);
        combined_bitmask.insert(combined_bitmask.end(), bitmask.begin(), bitmask.end());
      }
    }
  }

  // Apply bitmask if we have any
  if (!logits_offsets.empty() && !combined_bitmask.empty()) {
    float* device_logits = sampling_reqs[0].logits_buf;
    size_t bitmask_size = combined_bitmask.size() * sizeof(int32_t);
    MemcpyAsync(device_bitmask_, combined_bitmask.data(), bitmask_size, MEMCPY_HOST_TO_DEVICE,
                context_->device->GetPrimaryComputeStream());

    sampler_->ApplyTokenBitmaskSelective(device_logits, device_bitmask_, vocab_size_, logits_offsets,
                                         context_->device->GetPrimaryComputeStream());
  }
  return Status();
}

Status ModelSampler::LaunchSampling(std::shared_ptr<NewModelOutput> model_output) {
  if (model_output->sampling_output == nullptr) {
    model_output->sampling_output = std::make_shared<SamplingOutput>();
  }
  auto& sampling_output = model_output->sampling_output;
  sampling_output->schedule_id = model_output->schedule_output->schedule_id;
  sampling_output->schedule_output = model_output->schedule_output;

  // Embedding models skip sampling — results are already in response["layernorm"].
  // Build minimal sampling_reqs so SerializeSamplingOutput can transfer them back.
  if (is_embedding_model_) {
    for (auto& req : model_output->schedule_output->executor_running_reqs) {
      // Dummy token for embedding requests — sampling is skipped, but downstream
      // SerializeSamplingOutput expects non-empty sampling_result_tokens.
      // Token 0 is a harmless placeholder; it is never exposed to the user.
      req->sampling_result_tokens = {0};
      SamplingRequest sampling_req;
      sampling_req.req_id = req->req_id;
      sampling_req.response = &(req->response);
      sampling_req.logprobs = std::make_shared<std::vector<std::vector<std::pair<int, float>>>>();
      sampling_output->sampling_reqs.push_back(sampling_req);
    }
    return Status();
  }

  BuildSamplingRequest(model_output->schedule_output->executor_running_reqs, model_output->frozen_forward_reqs,
                       sampling_output->sampling_reqs, model_output->run_mode == RunMode::kMain);

  // 使用 ModelExecutor::Forward 时固化的 logits_offset (见 model_output->frozen_logits_offsets).
  const auto& frozen_offsets = model_output->frozen_logits_offsets;
  for (size_t i = 0; i < sampling_output->sampling_reqs.size(); ++i) {
    if (i >= frozen_offsets.size()) {
      break;
    }
    sampling_output->sampling_reqs[i].logits_offset = frozen_offsets[i];
  }

  // Generate and apply bitmask from Executor-side generators
  GenerateAndApplyBitmask(model_output->schedule_output->executor_running_reqs, sampling_output->sampling_reqs);

  return sampler_->LaunchSampling(sampling_output->sampling_reqs, context_->device->GetPrimaryComputeStream(),
                                  model_output->sampling_probs_output, model_output->slot_index,
                                  model_output->run_mode);
}

Status ModelSampler::FinalizeSampling(std::shared_ptr<NewModelOutput> model_output) {
  if (is_embedding_model_) {
    return Status();
  }
  KLLM_CHECK(model_output->sampling_output != nullptr);
  return sampler_->FinalizeSampling(model_output->sampling_output->sampling_reqs, model_output->sampling_probs_output);
}

Status ModelSampler::Sampling(std::shared_ptr<NewModelOutput> model_output,
                              std::shared_ptr<SamplingOutput> sampling_output) {
  model_output->sampling_output = std::move(sampling_output);
  STATUS_CHECK_RETURN(LaunchSampling(model_output));
  return FinalizeSampling(model_output);
}

}  // namespace ksana_llm
