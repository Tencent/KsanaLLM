/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_decoder.h"

#include "device/device_utils.h"
#include "executor/model_builder.h"
#include "runtime/executor_infer_request.h"
#include "runtime/model_input.h"
#include "runtime/schedule_output.h"
#include "runtime/speculative/mtp/mtp_state_guard.h"

namespace ksana_llm {
namespace {
struct DoneNotifier {
  std::shared_ptr<Waiter> waiter;
  ~DoneNotifier() {
    if (waiter) waiter->Notify();
  }
};
}  // namespace

DFlashDecoder::DFlashDecoder(std::shared_ptr<DFlashRuntime> runtime, ModelBuilder* model_builder,
                             std::mutex* infer_req_mutex)
    : runtime_(std::move(runtime)),
      model_builder_(model_builder),
      infer_req_mutex_(infer_req_mutex),
      prev_done_(std::make_shared<Waiter>(0)) {
  const auto& cfg = runtime_->GetConfig();
  const size_t block = cfg.block_size;
  const size_t gamma = cfg.DraftTokenNum();
  const size_t top_k = cfg.selector_top_k;
  auto& stream = runtime_->GetContext()->device->GetMemoryManageStream();
  embeddings_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {block, cfg.hidden_size}, nullptr, &stream,
                       "dflash_embeddings");
  hidden_ =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {block, cfg.hidden_size}, nullptr, &stream, "dflash_hidden");
  candidate_ids_ =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT32, {1, gamma, top_k}, nullptr, &stream, "dflash_candidate_ids");
  unary_logits_ =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, gamma, top_k}, nullptr, &stream, "dflash_unary_logits");
  projected_hidden_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, gamma, cfg.selector_rank}, nullptr,
                             &stream, "dflash_selector_hidden");
  scores_ =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, gamma, top_k, top_k}, nullptr, &stream, "dflash_scores");
  anchor_ids_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT32, {1}, nullptr, &stream, "dflash_anchor");
  uniforms_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, gamma}, nullptr, &stream, "dflash_uniforms");
  temperatures_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1}, nullptr, &stream, "dflash_temperatures");
  greedy_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BOOL, {1}, nullptr, &stream, "dflash_greedy");
  sampled_tokens_ =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT32, {1, gamma}, nullptr, &stream, "dflash_sampled_tokens");
  q_rows_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, gamma, top_k}, nullptr, &stream, "dflash_q_rows");
}

SpecSchedulingInfo DFlashDecoder::GetSchedulingInfo() const {
  SpecSchedulingInfo info;
  const size_t block = runtime_->GetConfig().block_size;
  info.extra_kv_tokens = block;
  info.extra_token_capacity = block;
  info.workload_multiplier = block;
  return info;
}

Status DFlashDecoder::ExecuteForward(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                                     std::shared_ptr<ScheduleOutput> schedule_output) {
  if (reqs.empty()) {
    prev_done_->Notify();
    return Status();
  }
  DoneNotifier done{prev_done_};
  if (reqs.size() != 1) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 correctness path requires max_batch_size=1");
  }
  auto& req = reqs[0];
  if (!IsPlainGreedySamplingConfig(&req->sampling_config)) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 correctness path currently supports greedy sampling only");
  }

  std::lock_guard<std::mutex> lock(*infer_req_mutex_);
  MtpStateGuard state_guard(reqs);
  const auto& cfg = runtime_->GetConfig();
  auto& stream = runtime_->GetContext()->device->GetPrimaryComputeStream();
  req->spec_state.draft_tokens.clear();
  req->forwarding_tokens.resize(req->forwarding_tokens.size() - req->spec_state.forwarding_tokens_draft_num +
                                req->spec_state.accepted_tokens.size());
  req->prefix_cache_len = req->kv_cached_token_num = req->forwarding_tokens.size();
  req->forwarding_tokens.insert(req->forwarding_tokens.end(), req->generated_tokens.begin(),
                                req->generated_tokens.end());
  if (req->generated_tokens.size() != 1) {
    return Status(RET_RUNTIME_FAILED, "DFlash2 expected exactly one target bonus token");
  }
  req->forwarding_tokens.insert(req->forwarding_tokens.end(), cfg.block_size - 1, cfg.mask_token_id);
  req->sampling_token_num = cfg.block_size;

  auto model_input = std::make_shared<NewModelInput>();
  STATUS_CHECK_RETURN(model_builder_->BuildModelInput(schedule_output, model_input));
  STATUS_CHECK_RETURN(runtime_->PrepareForward(model_input->reqs));
  STATUS_CHECK_RETURN(runtime_->MaterializeTargetContext(reqs));
  STATUS_CHECK_RETURN(runtime_->LookupTargetEmbedding(embeddings_));
  STATUS_CHECK_RETURN(runtime_->ForwardBackbone(embeddings_, hidden_));

  const size_t gamma = cfg.DraftTokenNum();
  Tensor pred_hidden = hidden_.GetView({gamma, cfg.hidden_size}, cfg.hidden_size);
  Tensor ids_2d = candidate_ids_;
  ids_2d.shape = {gamma, cfg.selector_top_k};
  Tensor unary_2d = unary_logits_;
  unary_2d.shape = {gamma, cfg.selector_top_k};
  STATUS_CHECK_RETURN(runtime_->ForwardTargetLmHeadCandidates(pred_hidden, ids_2d, unary_2d));
  auto& selector = runtime_->GetBackbone()->CandidateSelector();

  uint32_t anchor = static_cast<uint32_t>(req->generated_tokens[0]);
  std::vector<float> zeros(gamma, 0.0f);
  const float temperature = 1.0f;
  const bool greedy = true;
  MemcpyAsync(anchor_ids_.GetPtr<void>(), &anchor, sizeof(anchor), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(uniforms_.GetPtr<void>(), zeros.data(), gamma * sizeof(float), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(temperatures_.GetPtr<void>(), &temperature, sizeof(float), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(greedy_.GetPtr<void>(), &greedy, sizeof(bool), MEMCPY_HOST_TO_DEVICE, stream);
  Tensor hidden_3d = pred_hidden;
  hidden_3d.shape = {1, gamma, cfg.hidden_size};
  STATUS_CHECK_RETURN(
      selector.BuildLattice(hidden_3d, candidate_ids_, unary_logits_, anchor_ids_, projected_hidden_, scores_));
  STATUS_CHECK_RETURN(
      selector.SamplePath(scores_, candidate_ids_, uniforms_, temperatures_, greedy_, sampled_tokens_, q_rows_));

  std::vector<uint32_t> host_tokens(gamma);
  MemcpyAsync(host_tokens.data(), sampled_tokens_.GetPtr<void>(), gamma * sizeof(uint32_t), MEMCPY_DEVICE_TO_HOST,
              stream);
  // DFlash work is ordered on this stream; collectives on a communication
  // stream insert an event dependency back onto it. This is the only host
  // synchronization required because the CPU consumes the sampled tokens
  // immediately below.
  StreamSynchronize(stream);
  for (uint32_t token : host_tokens) req->spec_state.draft_tokens.mtp.push_back(token);
  // The next target forward must return one logit row for the real token and
  // one for every proposed draft token.  Leaving this at one makes the target
  // forward verify an incomplete sequence and corrupts generation after the
  // first otherwise-correct token.
  req->sampling_token_num = kStepGenerateTokenNum + req->spec_state.draft_tokens.size();
  runtime_->GetForwardingContext()->UpdateAfterForward(model_input->reqs);
  state_guard.MarkComplete();
  return Status();
}

void DFlashDecoder::Shutdown() {
  if (prev_done_) prev_done_->Stop();
}

}  // namespace ksana_llm
