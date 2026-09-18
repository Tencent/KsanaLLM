/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <mutex>
#include <vector>

#include "runtime/speculative/common/draft_generator_interface.h"
#include "runtime/speculative/common/spec_scheduling_info.h"
#include "utils/status.h"

namespace ksana_llm {

class ExecutorInferRequest;
class ForwardingContext;
class HiddenUnitDeviceBuffer;
class ModelBuilder;
class ModelDelegate;
class ModelExecutor;
class ModelSampler;
class MtpGatherIndexBuilder;
class ScheduleOutput;
class Waiter;

// Drives Eagle3LlamaDecoderLayer through the regular ModelExecutor pipeline. The target model owns the
// auxiliary hidden state and that decoder; this class only owns request-loop state and orchestration resources.
class Eagle3Decoder : public DraftGeneratorInterface {
 public:
  Eagle3Decoder(size_t step_num, bool serialize_main_draft, ModelDelegate* model_delegate,
                std::mutex* infer_req_mutex);
  ~Eagle3Decoder() override;

  void GenerateDraft(std::shared_ptr<ExecutorInferRequest>) override {}
  SpecSchedulingInfo GetSchedulingInfo() const override;
  static SpecSchedulingInfo ComputeSchedulingInfo(size_t step_num);

  Status ExecuteForward(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                        HiddenUnitDeviceBuffer* hidden_unit, std::shared_ptr<ScheduleOutput> schedule_output,
                        ModelExecutor* model_executor, ModelSampler* model_sampler, ModelBuilder* model_builder);

  void PrepareForMainForward(ForwardingContext& forwarding_context);
  void Shutdown();

  bool IsSerializationRequired() const { return serialize_main_draft_; }
  std::shared_ptr<Waiter> GetPreviousDraftDoneWaiter() const { return previous_draft_done_; }

 private:
  size_t step_num_;
  bool serialize_main_draft_;
  ModelDelegate* model_delegate_;  // Non-owning; the model outlives the decoder.
  std::mutex* infer_req_mutex_;    // Non-owning; shared with ExecutorRuntime request updates.
  std::unique_ptr<MtpGatherIndexBuilder> gather_index_builder_;
  std::shared_ptr<Waiter> previous_draft_done_;
};

}  // namespace ksana_llm
