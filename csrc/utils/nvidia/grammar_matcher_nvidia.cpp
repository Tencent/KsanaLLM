/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "utils/nvidia/grammar_matcher_nvidia.h"
#include <dlpack/dlpack.h>

#include <stdexcept>

namespace ksana_llm {

GrammarMatcherWrapperNvidia::GrammarMatcherWrapperNvidia(std::shared_ptr<CompiledGrammar> compiled_grammar)
    : GrammarMatcherWrapper(compiled_grammar) {
  // XGrammar v0.2.5 retains all history and ignores max_rollback_tokens.
  matcher_ = std::make_unique<xgrammar::GrammarMatcher>(
      *compiled_grammar_,
      std::nullopt,  // override_stop_tokens: use the compiled tokenizer's stop tokens.
      false);       // terminate_without_stop_token: require a stop token to terminate.

  int vocab_size_ = compiled_grammar_->GetTokenizerInfo().GetVocabSize();
  bitmask_size_ = xgrammar::GetBitmaskSize(vocab_size_);
  KLLM_LOG_DEBUG << "GrammarMatcher created, vocab_size: " << vocab_size_ << ", bitmask_size: " << bitmask_size_;
}

GrammarMatcherWrapperNvidia::~GrammarMatcherWrapperNvidia() {}

bool GrammarMatcherWrapperNvidia::FillNextTokenBitmask(void* bitmask_data, int batch_index) {
  if (matcher_ == nullptr) {
    KLLM_LOG_ERROR << "Grammar matcher is null, cannot fill token bitmask";
    return false;
  }

  // Create a DLTensor for the bitmask
  DLTensor bitmask_tensor;
  bitmask_tensor.data = bitmask_data;
  bitmask_tensor.device = {kDLCPU, 0};  // CPU
  bitmask_tensor.ndim = 1;
  bitmask_tensor.dtype = xgrammar::GetBitmaskDLType();  // int32

  // Shape: (bitmask_size,)
  int64_t shape[1] = {static_cast<int64_t>(bitmask_size_)};
  bitmask_tensor.shape = shape;
  bitmask_tensor.strides = nullptr;
  bitmask_tensor.byte_offset = 0;

  bool needs_mask = matcher_->FillNextTokenBitmask(&bitmask_tensor,  // next_token_bitmask
                                                   batch_index,      // index
                                                   false);           // debug_print
  return needs_mask;
}

bool GrammarMatcherWrapperNvidia::AcceptToken(int token_id) {
  if (matcher_ == nullptr) {
    KLLM_LOG_ERROR << "Grammar matcher is null, cannot accept token " << token_id;
    return false;
  }

  bool accepted = matcher_->AcceptToken(static_cast<int32_t>(token_id),  // token_id
                                        false);                          // debug_print
  if (accepted) {
    ++accepted_token_count_;
  }
  KLLM_LOG_DEBUG << "AcceptToken(" << token_id << ") = " << accepted;
  return accepted;
}

void GrammarMatcherWrapperNvidia::Rollback(int rollback_token_num) {
  if (rollback_token_num < 0) {
    throw std::invalid_argument("Rollback token num must be greater than or equal to 0");
  }
  if (static_cast<size_t>(rollback_token_num) > accepted_token_count_) {
    throw std::invalid_argument("Rollback token num exceeds accepted token count");
  }
  if (rollback_token_num == 0) {
    return;
  }
  matcher_->Rollback(rollback_token_num);
  accepted_token_count_ -= static_cast<size_t>(rollback_token_num);
  KLLM_LOG_DEBUG << "Rolled back " << rollback_token_num << " tokens";
}

void GrammarMatcherWrapperNvidia::Reset() {
  if (matcher_ == nullptr) {
    KLLM_LOG_ERROR << "Grammar matcher is null, cannot reset";
    return;
  }
  matcher_->Reset();
  accepted_token_count_ = 0;
}

bool GrammarMatcherWrapperNvidia::IsTerminated() const {
  if (matcher_ == nullptr) {
    KLLM_LOG_ERROR << "Grammar matcher is null, assuming terminated";
    return true;
  }
  return matcher_->IsTerminated();
}

bool GrammarMatcherWrapperNvidia::IsCompleted() const {
  if (matcher_ == nullptr) {
    return false;
  }
  return matcher_->IsCompleted();
}

}  // namespace ksana_llm
