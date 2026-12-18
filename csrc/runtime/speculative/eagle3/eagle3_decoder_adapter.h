/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "runtime/speculative/common/speculative_decoder_interface.h"

namespace ksana_llm {

class Eagle3Decoder;
class ModelBuilder;
class ModelExecutor;
class ModelSampler;

// Bridges EAGLE3 into CompositeSpeculativeDecoder so core executor and scheduler code stay method-agnostic.
class Eagle3DecoderAdapter : public SpeculativeDecoderInterface {
 public:
  Eagle3DecoderAdapter(std::shared_ptr<Eagle3Decoder> decoder, ModelExecutor* model_executor,
                       ModelSampler* model_sampler, ModelBuilder* model_builder);
  ~Eagle3DecoderAdapter() override = default;

  const char* GetName() const override { return "EAGLE3"; }
  SpecSchedulingInfo GetSchedulingInfo() const override;
  void BeforeForward(SpecContext&) override {}
  void ExecuteForward(SpecContext& ctx) override;
  void AfterForward(SpecContext&) override {}
  void Verify(SpecContext& ctx) override;
  bool IsCombinableWith(const SpeculativeDecoderInterface* other) const override;
  void PreMainForward(SpecContext& ctx) override;
  void Shutdown() override;

 private:
  std::shared_ptr<Eagle3Decoder> decoder_;
  ModelExecutor* model_executor_;  // Non-owning; stable after ExecutorRuntime initialization.
  ModelSampler* model_sampler_;    // Non-owning; stable after ExecutorRuntime initialization.
  ModelBuilder* model_builder_;    // Non-owning; stable after ExecutorRuntime initialization.
};

}  // namespace ksana_llm
