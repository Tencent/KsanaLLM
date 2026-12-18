/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_decoder_adapter.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "fmt/format.h"
#include "runtime/executor_infer_request.h"

#include "configure/schedule_config_parser.h"
#include "executor/executor_runtime.h"
#include "runtime/speculative/common/draft_generator_interface.h"
#include "runtime/speculative/common/speculative_resource_profile.h"
#include "runtime/speculative/dflash/dflash_decoder.h"
#include "runtime/speculative/dflash/dflash_runtime.h"
#include "runtime/speculative/orchestration/composite_speculative_decoder.h"
#include "utils/logger.h"

namespace ksana_llm {

void EnsureDFlashDecoderAdapterLinked() {}

SpecSchedulingInfo DFlashDecoderAdapter::GetSchedulingInfo() const {
  return decoder_ ? decoder_->GetSchedulingInfo() : SpecSchedulingInfo{};
}

void DFlashDecoderAdapter::PreMainForward(SpecContext& ctx) {
  if (!decoder_) return;  // parser-registration placeholder
  auto waiter = decoder_->GetPrevDoneWaiter();
  if (waiter && !waiter->Wait()) {
    ctx.execution_status = Status(RET_INFER_FAILED, "DFlash2 decoder is stopping");
    return;
  }
  if (waiter) waiter->Reset(1);
}

void DFlashDecoderAdapter::ExecuteForward(SpecContext& ctx) {
  if (!decoder_ || !ctx.reqs || !ctx.schedule_output) return;
  ctx.execution_status = decoder_->ExecuteForward(*ctx.reqs, ctx.schedule_output);
}

void DFlashDecoderAdapter::Verify(SpecContext& ctx) {
  if (!decoder_ || !ctx.reqs) return;
  for (auto& req : *ctx.reqs) {
    // Prefill / first step carries no draft: not a verify round (SGLang does
    // not count it either).
    const size_t num_drafts = req->spec_state.draft_tokens.size();
    DefaultFilterDraftTokens(req);
    if (num_drafts > 0) RecordAcceptance(num_drafts, req->spec_state.accepted_tokens.size());
  }
}

void DFlashDecoderAdapter::RecordAcceptance(size_t num_drafts, size_t num_accepted_drafts) {
  std::lock_guard<std::mutex> lock(metrics_mutex_);
  if (log_interval_ == 0) {
    const char* env = std::getenv("KLLM_DFLASH_METRICS_INTERVAL");
    const int64_t value = env ? static_cast<int64_t>(std::strtoll(env, nullptr, 10)) : 0;
    log_interval_ = value > 0 ? static_cast<size_t>(value) : 40;  // SGLang decode_log_interval default
  }
  ++window_verify_ct_;
  window_accepted_drafts_ += num_accepted_drafts;
  window_proposed_drafts_ += num_drafts;
  ++total_verify_ct_;
  total_accepted_drafts_ += num_accepted_drafts;
  total_proposed_drafts_ += num_drafts;
  if (window_verify_ct_ < log_interval_) return;

  auto len = [](size_t acc, size_t ct) { return ct ? static_cast<double>(acc + ct) / ct : 0.0; };
  auto rate = [](size_t acc, size_t prop) { return prop ? static_cast<double>(acc) / prop : 0.0; };
  const std::string msg = fmt::format(
      "DFlash2 decode, block_size: {}, accept len: {:.2f}, accept rate: {:.2f}, "
      "#verify-steps: {} | lifetime accept len: {:.2f}, accept rate: {:.2f}, #verify-steps: {}",
      num_drafts + 1, len(window_accepted_drafts_, window_verify_ct_),
      rate(window_accepted_drafts_, window_proposed_drafts_), window_verify_ct_,
      len(total_accepted_drafts_, total_verify_ct_), rate(total_accepted_drafts_, total_proposed_drafts_),
      total_verify_ct_);
  KLLM_LOG_INFO << msg;
  fprintf(stderr, "[DFlash2 METRICS] %s\n", msg.c_str());
  fflush(stderr);
  window_verify_ct_ = window_accepted_drafts_ = window_proposed_drafts_ = 0;
}

bool DFlashDecoderAdapter::IsCombinableWith(const SpeculativeDecoderInterface* other) const { return other == nullptr; }

void DFlashDecoderAdapter::Shutdown() {
  if (decoder_) decoder_->Shutdown();
}

namespace {

const bool kDFlashRegistered = []() {
  // Register the method name for config validation.  The model-bound adapter
  // is appended by the post-init callback below, so the early factory must not
  // also add a placeholder to the composite decoder.
  SpeculativeRegistry::Get().RegisterDecoder("dflash2",
                                             [](const BatchSchedulerConfig&) { return DecoderFactoryResult{}; });
  SpeculativeRegistry::Get().Register([](const BatchSchedulerConfig& cfg) {
    SpeculativeResourceProfile profile;
    if (cfg.enable_speculative_decoding && cfg.speculative_method == "dflash2" && cfg.dflash_config) {
      const size_t block = cfg.dflash_config->block_size;
      profile.extra_decode_tokens_per_req = block;
      profile.extra_kv_tokens = block;
      profile.extra_token_capacity = block;
      profile.workload_multiplier = block;
    }
    return profile;
  });
  SpeculativeRegistry::Get().RegisterPostInitSetup([](const SpeculativeSetupContext& ctx) {
    if (!ctx.context || !ctx.executor_runtime || !ctx.composite_decoder || !ctx.model_instance) return;
    const RuntimeConfig& runtime_config = ctx.model_instance->GetRuntimeConfig();
    if (runtime_config.speculative_method != "dflash2" || !runtime_config.dflash_config) return;
    ctx.executor_runtime->RegisterPostInitCallback([composite = ctx.composite_decoder, model = ctx.model_instance,
                                                    context = ctx.context, executor = ctx.executor_runtime,
                                                    config = runtime_config.dflash_config]() {
      auto runtime = std::make_shared<DFlashRuntime>();
      Status status = runtime->Init(*config, context, model);
      KLLM_CHECK_WITH_INFO(status.OK(), "DFlash2 runtime initialization failed: " + status.GetMessage());
      auto decoder =
          std::make_shared<DFlashDecoder>(runtime, executor->GetModelBuilder().get(), &executor->GetInferReqMutex());
      composite->Register(std::make_unique<DFlashDecoderAdapter>(decoder));
      KLLM_LOG_INFO << "DFlash2 decoder initialized: block_size=" << config->block_size
                    << ", batch=1, eager greedy correctness path";
    });
  });
  return true;
}();

}  // namespace
}  // namespace ksana_llm
