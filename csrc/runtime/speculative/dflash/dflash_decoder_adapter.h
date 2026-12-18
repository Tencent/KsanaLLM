/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <mutex>

#include "runtime/speculative/common/speculative_decoder_interface.h"

namespace ksana_llm {

class DFlashDecoder;
void EnsureDFlashDecoderAdapterLinked();

class DFlashDecoderAdapter : public SpeculativeDecoderInterface {
 public:
  explicit DFlashDecoderAdapter(std::shared_ptr<DFlashDecoder> decoder) : decoder_(std::move(decoder)) {}

  const char* GetName() const override { return "DFlash2"; }
  SpecSchedulingInfo GetSchedulingInfo() const override;
  void PreMainForward(SpecContext& ctx) override;
  void BeforeForward(SpecContext&) override {}
  void ExecuteForward(SpecContext& ctx) override;
  void AfterForward(SpecContext&) override {}
  void Verify(SpecContext& ctx) override;
  bool IsCombinableWith(const SpeculativeDecoderInterface* other) const override;
  void Shutdown() override;

 private:
  // Acceptance metrics, computed with the same definitions as SGLang's
  // scheduler metrics_reporter so the two logs are directly comparable:
  //   accept len  = (accepted drafts + 1 bonus token) / verify steps
  //   accept rate = accepted drafts / (verify steps * (block_size - 1))
  // Window counters reset every log interval (SGLang: decode_log_interval=40).
  void RecordAcceptance(size_t num_drafts, size_t num_accepted_drafts);

  std::shared_ptr<DFlashDecoder> decoder_;
  std::mutex metrics_mutex_;
  size_t window_verify_ct_ = 0;
  size_t window_accepted_drafts_ = 0;
  size_t window_proposed_drafts_ = 0;
  size_t total_verify_ct_ = 0;
  size_t total_accepted_drafts_ = 0;
  size_t total_proposed_drafts_ = 0;
  size_t log_interval_ = 0;
};

}  // namespace ksana_llm
