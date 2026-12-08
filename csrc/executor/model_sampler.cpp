/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_sampler.h"

#include <algorithm>
#include <climits>
#include <utility>

#include "runtime/structured_generation/structured_generator_interface.h"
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
  // PTP services do not accept structured output; DSpark uses mtp_step_num.
  max_mask_rows_ = batch_scheduler_config.max_batch_size *
                   (1 + batch_scheduler_config.mtp_step_num + batch_scheduler_config.eagle3_step_num);

  if (batch_scheduler_config.enable_xgrammar) {
    const size_t bitmask_elements = max_mask_rows_ * bitmask_stride_;
    host_bitmask_ = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {bitmask_elements});
    Malloc(&device_bitmask_, bitmask_elements * sizeof(int32_t));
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
    // Kernels may still consume the device mask; the host upload must also finish.
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    Free(device_bitmask_);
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

Status ModelSampler::AppendTokenBitmasks(StructuredGeneratorInterface& generator, const SamplingRequest& sampling_req,
                                         size_t bitmask_stride, size_t max_mask_rows,
                                         std::vector<size_t>& logits_offsets, int32_t* combined_bitmask) {
  // Scoring rows may be sliced/shared and do not represent a generation chain.
  if (sampling_req.logits_custom_length > 0 || generator.IsTerminated()) {
    return Status();
  }
  if (combined_bitmask == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Target grammar host buffer is not allocated");
  }
  const size_t rows = sampling_req.own_logits_row_num;
  // Builder supplies disjoint rows; GetSamplingRequest supplies a valid token pointer.
  // Keep the write bound here: Sampler's equivalent check runs AFTER mask application.
  if (sampling_req.logits_offset >= max_mask_rows || rows > max_mask_rows - sampling_req.logits_offset) {
    return Status(RET_INVALID_ARGUMENT, "Invalid target grammar logits row range");
  }
  // Protect input indexing and the int count required by Rollback.
  if (rows > 1 && (rows - 1 > static_cast<size_t>(INT_MAX) || sampling_req.forwarding_tokens->size() < rows)) {
    return Status(RET_INVALID_ARGUMENT, "Invalid target grammar verify chain length");
  }

  // ModelInput selects the last `rows` input positions. Row 0 follows the committed
  // token; each later row follows one more draft token. Use the same frozen input
  // as the forward, not mutable request draft state. Even an unconstrained row
  // must advance the generator (e.g. a draft crossing the reasoning end marker).
  const size_t draft_begin = rows > 1 ? sampling_req.forwarding_tokens->size() - rows + 1 : 0;
  const size_t offsets_begin = logits_offsets.size();
  int accepted = 0;

  try {
    for (size_t row = 0; row < rows; ++row) {
      if (row > 0) {
        if (!generator.AcceptToken((*sampling_req.forwarding_tokens)[draft_begin + row - 1])) {
          break;  // This suffix is unreachable after the preceding masked target row.
        }
        ++accepted;
        if (generator.IsTerminated()) {
          break;  // No verification positions are reachable beyond a stop token.
        }
      }
      if (logits_offsets.size() >= max_mask_rows) {
        logits_offsets.resize(offsets_begin);
        generator.Rollback(accepted);
        return Status(RET_INVALID_ARGUMENT, "Target grammar mask rows exceed capacity");
      }
      int32_t* mask = combined_bitmask + logits_offsets.size() * bitmask_stride;
      std::fill_n(mask, bitmask_stride, 0);
      if (generator.FillNextTokenBitmask(mask)) {
        logits_offsets.push_back(sampling_req.logits_offset + row);
      }
    }
  } catch (...) {
    // Discard this request's partial output and undo successful temporary accepts.
    logits_offsets.resize(offsets_begin);
    generator.Rollback(accepted);
    throw;
  }
  // Undo only this verification's accepted drafts through the generator's own history.
  generator.Rollback(accepted);
  return Status();
}

Status ModelSampler::GenerateAndApplyBitmask(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                                             std::vector<SamplingRequest>& sampling_reqs) {
  if (sampling_reqs.empty()) {
    return Status();
  }
  // The caller completes the previous Sampling/FinalizeSampling before reuse;
  // its completion event covers the mask upload and sampling kernels.
  std::vector<size_t> logits_offsets;
  int32_t* combined_bitmask = host_bitmask_.GetPtr<int32_t>(false);

  for (size_t i = 0; i < reqs.size(); ++i) {
    auto& req = reqs[i];
    if (sampling_reqs[i].sampling_token_num == 0) continue;
    if (req->structured_generator) {
      STATUS_CHECK_RETURN(AppendTokenBitmasks(*req->structured_generator, sampling_reqs[i], bitmask_stride_,
                                              max_mask_rows_, logits_offsets, combined_bitmask));
    }
  }

  // Apply bitmask if we have any
  if (!logits_offsets.empty()) {
    float* device_logits = sampling_reqs[0].logits_buf;
    auto& stream = context_->device->GetPrimaryComputeStream();
    MemcpyAsync(device_bitmask_, combined_bitmask, logits_offsets.size() * bitmask_stride_ * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, stream);
    sampler_->ApplyTokenBitmaskSelective(device_logits, device_bitmask_, vocab_size_, logits_offsets, stream);
  }
  return Status();
}

Status ModelSampler::LaunchSampling(std::shared_ptr<NewModelOutput> model_output, size_t host_token_offset) {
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
  for (auto& req : sampling_output->sampling_reqs) req.logits_dtype = model_output->logits_dtype;
  for (size_t i = 0; i < sampling_output->sampling_reqs.size(); ++i) {
    if (i >= frozen_offsets.size()) {
      break;
    }
    sampling_output->sampling_reqs[i].logits_offset = frozen_offsets[i];
  }

  // Drafts generate freely, including CUDA MTP with the target vocabulary.
  // Target verify masks use temporary prefixes; only postprocess commits tokens.
  if (model_output->run_mode == RunMode::kMain) {
    STATUS_CHECK_RETURN(
        GenerateAndApplyBitmask(model_output->schedule_output->executor_running_reqs, sampling_output->sampling_reqs));
  }

  return sampler_->LaunchSampling(sampling_output->sampling_reqs, context_->device->GetPrimaryComputeStream(),
                                  model_output->sampling_probs_output, model_output->slot_index, model_output->run_mode,
                                  model_output->prompt_score_host_slot, host_token_offset);
}

Status ModelSampler::FinalizeSampling(std::shared_ptr<NewModelOutput> model_output) {
  if (is_embedding_model_) {
    return Status();
  }
  KLLM_CHECK(model_output->sampling_output != nullptr);
  return sampler_->FinalizeSampling(model_output->sampling_output->sampling_reqs, model_output->sampling_probs_output,
                                    model_output->prompt_score_output_ready_callback,
                                    model_output->prompt_score_host_slot);
}

Status ModelSampler::Sampling(std::shared_ptr<NewModelOutput> model_output,
                              std::shared_ptr<SamplingOutput> sampling_output) {
  model_output->sampling_output = std::move(sampling_output);
  STATUS_CHECK_RETURN(LaunchSampling(model_output));
  return FinalizeSampling(model_output);
}

}  // namespace ksana_llm
