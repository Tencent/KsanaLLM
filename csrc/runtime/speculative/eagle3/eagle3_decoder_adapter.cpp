/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/eagle3/eagle3_decoder_adapter.h"

#include "configure/schedule_config_parser.h"
#include "executor/executor_runtime.h"
#include "executor/model_builder.h"
#include "executor/model_executor.h"
#include "executor/model_sampler.h"
#include "models/base/model_delegate.h"
#include "runtime/model_instance.h"
#include "runtime/speculative/common/speculative_resource_profile.h"
#include "runtime/speculative/eagle3/eagle3_decoder.h"
#include "runtime/speculative/orchestration/composite_speculative_decoder.h"
#include "utils/logger.h"

namespace ksana_llm {

Eagle3DecoderAdapter::Eagle3DecoderAdapter(std::shared_ptr<Eagle3Decoder> decoder, ModelExecutor* model_executor,
                                           ModelSampler* model_sampler, ModelBuilder* model_builder)
    : decoder_(std::move(decoder)),
      model_executor_(model_executor),
      model_sampler_(model_sampler),
      model_builder_(model_builder) {}

SpecSchedulingInfo Eagle3DecoderAdapter::GetSchedulingInfo() const {
  return decoder_ ? decoder_->GetSchedulingInfo() : SpecSchedulingInfo{};
}

void Eagle3DecoderAdapter::PreMainForward(SpecContext& ctx) {
  if (!decoder_) return;

  // The target's captured auxiliary state is model-owned and must remain intact until all draft steps finish, so the
  // next main forward is serialized on every sampling node, independent of pipeline batch count.
  if (decoder_->IsSerializationRequired()) {
    auto waiter = decoder_->GetPreviousDraftDoneWaiter();
    if (waiter) {
      waiter->Wait();
      waiter->Reset(1);
    }
  }
  if (ctx.forwarding_context) {
    decoder_->PrepareForMainForward(*ctx.forwarding_context);
  }
}

void Eagle3DecoderAdapter::ExecuteForward(SpecContext& ctx) {
  if (!decoder_ || !ctx.reqs || !ctx.hidden_unit || !ctx.schedule_output) return;
  decoder_->ExecuteForward(*ctx.reqs, ctx.hidden_unit, ctx.schedule_output, model_executor_, model_sampler_,
                           model_builder_);
}

void Eagle3DecoderAdapter::Verify(SpecContext& ctx) {
  if (!ctx.reqs) return;
  for (auto& req : *ctx.reqs) {
    DefaultFilterDraftTokens(req);
  }
}

bool Eagle3DecoderAdapter::IsCombinableWith(const SpeculativeDecoderInterface* other) const {
  // Eagle3 owns the model-backed draft phase and its shared hidden-state buffers; it must run as the only decoder.
  return other == nullptr;
}

void Eagle3DecoderAdapter::Shutdown() {
  if (decoder_) decoder_->Shutdown();
}

namespace {

SpeculativeResourceProfile EstimateEagle3Profile(const BatchSchedulerConfig& config) {
  SpeculativeResourceProfile profile;
  if (config.eagle3_step_num == 0) return profile;

  const auto info = Eagle3Decoder::ComputeSchedulingInfo(config.eagle3_step_num);
  profile.extra_decode_tokens_per_req = config.eagle3_step_num;
  profile.workload_multiplier = info.workload_multiplier;
  profile.extra_token_capacity = info.extra_token_capacity;
  profile.extra_kv_tokens = info.extra_kv_tokens;
  return profile;
}

const bool kEagle3ResourceRegistered = []() {
  SpeculativeRegistry::Get().Register(EstimateEagle3Profile);
  return true;
}();

const bool kEagle3PostInitRegistered = []() {
  SpeculativeRegistry::Get().RegisterPostInitSetup([](const SpeculativeSetupContext& ctx) {
    if (!ctx.context || !ctx.executor_runtime || !ctx.composite_decoder || !ctx.model_instance) return;
    const size_t step_num = ctx.context->global->GetEagle3StepNum();
    if (step_num == 0) return;

    ctx.executor_runtime->RegisterPostInitCallback([composite_decoder = ctx.composite_decoder,
                                                    model_instance = ctx.model_instance, context = ctx.context,
                                                    executor_runtime = ctx.executor_runtime, step_num]() {
      auto base_model = model_instance->GetBaseModel();
      auto* delegate = base_model ? dynamic_cast<ModelDelegate*>(base_model.get()) : nullptr;
      if (!delegate) return;

      // EAGLE3 auxiliary/chain buffers are shared across the main and draft forwards on the sampling node, so this
      // serialization is a correctness requirement even when max_pp_batch_num is one.
      const bool serialize_main_draft = context->global->IsSamplingNode();
      auto decoder = std::make_shared<Eagle3Decoder>(step_num, serialize_main_draft, delegate,
                                                     &executor_runtime->GetInferReqMutex());
      auto adapter = std::make_unique<Eagle3DecoderAdapter>(
          decoder, executor_runtime->GetModelExecutor().get(), executor_runtime->GetModelSampler().get(),
          executor_runtime->GetModelBuilder().get());
      composite_decoder->Register(std::move(adapter));
      KLLM_LOG_INFO << "EAGLE3 decoder registered: step_num=" << step_num
                    << ", serialize=" << serialize_main_draft;
    });
  });
  return true;
}();

}  // namespace
}  // namespace ksana_llm
