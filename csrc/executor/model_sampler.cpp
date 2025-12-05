/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_sampler.h"

namespace ksana_llm {

ModelSampler::ModelSampler(std::shared_ptr<Environment> env, std::shared_ptr<Context> context) {
  env_ = env;
  context_ = context;

  BatchSchedulerConfig batch_scheduler_config;
  env_->GetBatchSchedulerConfig(batch_scheduler_config);
  sampler_ = std::make_shared<Sampler>(batch_scheduler_config, context_->device->GetDeviceId(), context_);
}

void ModelSampler::BuildSamplingRequest(size_t multi_batch_id, std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                                        std::vector<SamplingRequest>& sampling_reqs, bool apply_grammar_constraint) {
  PROFILE_EVENT_SCOPE(BuildSamplingRequest_, fmt::format("BuildSamplingRequest_{}", multi_batch_id));
  for (std::shared_ptr<ExecutorInferRequest> req_ptr : reqs) {
    SamplingRequest sampling_req;
    sampling_req.req_id = req_ptr->req_id;
    sampling_req.step = req_ptr->step;
    sampling_req.logits_custom_length = req_ptr->logits_custom_length;
    sampling_req.input_tokens = std::shared_ptr<std::vector<int>>(req_ptr, &req_ptr->input_tokens);
    sampling_req.forwarding_tokens = &(req_ptr->forwarding_tokens);
    sampling_req.origin_tokens = &(req_ptr->forwarding_tokens);
    sampling_req.sampling_token_num = req_ptr->sampling_token_num;
    sampling_req.last_step_token_num = req_ptr->last_step_token_num;
    sampling_req.sampling_result_tokens = &(req_ptr->sampling_result_tokens);
    sampling_req.sampling_result_tokens->clear();
    sampling_req.response = &(req_ptr->response);
    sampling_req.request_target =
        std::make_shared<const std::map<std::string, TargetDescribe>>(req_ptr->request_target);
    sampling_req.logprobs =
        std::shared_ptr<std::vector<std::vector<std::pair<int, float>>>>(req_ptr, &req_ptr->logprobs);
    sampling_req.logits_offset = req_ptr->logits_offset;
    sampling_req.logits_buf = req_ptr->model_instance->GetLogitsPtr(multi_batch_id);
    sampling_req.sampling_config = &(req_ptr->sampling_config);
    // sampling_req.req_group = &(req_ptr->req_group);
    sampling_req.req_ctx = req_ptr->req_ctx;
    if (sampling_req.sampling_config->num_beams > 1) {
      sampling_req.sampling_config->logprobs_num =
          std::max(sampling_req.sampling_config->logprobs_num, sampling_req.sampling_config->num_beams);
      sampling_req.sampling_config->topk =
          std::max(sampling_req.sampling_config->topk, sampling_req.sampling_config->num_beams);
    }
    sampling_req.ngram_dict = &(req_ptr->ngram_dict);
    sampling_req.model_config = &(req_ptr->model_instance->GetModelConfig());
    sampling_req.grammar_matcher = req_ptr->grammar_matcher;
    sampling_req.apply_grammar_constraint = apply_grammar_constraint;
    sampling_reqs.push_back(sampling_req);
  }
}

Status ModelSampler::Sampling(std::shared_ptr<NewModelOutput> model_output,
                              std::shared_ptr<SamplingOutput> sampling_output) {
  sampling_output->schedule_id = model_output->schedule_output->schedule_id;
  sampling_output->multi_batch_id = model_output->multi_batch_id;
  sampling_output->schedule_output = model_output->schedule_output;

  // NOTE: Sampling needed only on rank-0.
  if (context_->device->GetDeviceId() != 0) {
    KLLM_LOG_INFO << "ModelSampler::Sampling skipped.";
    return Status();
  }

  BuildSamplingRequest(model_output->multi_batch_id, model_output->schedule_output->executor_running_reqs,
                       sampling_output->sampling_reqs);

  sampler_->Sampling(model_output->multi_batch_id, sampling_output->sampling_reqs,
                     context_->device->GetPrimaryComputeStream());
  return Status();
}

}  // namespace ksana_llm
