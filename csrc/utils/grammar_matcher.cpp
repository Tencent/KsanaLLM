/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "utils/grammar_matcher.h"

#include <dlpack/dlpack.h>
#include <cstddef>
#include <cstdint>

#include <stdexcept>

#include "utils/logger.h"

namespace ksana_llm {
namespace {

class XGrammarMatcher : public GrammarMatcherWrapper {
 public:
  explicit XGrammarMatcher(std::shared_ptr<CompiledGrammar> compiled_grammar);

  bool FillNextTokenBitmask(void* bitmask_data, int batch_index = 0) override;
  bool AcceptToken(int token_id) override;
  void Rollback(int rollback_token_num) override;
  void Reset() override;
  bool IsTerminated() const override;
  bool IsCompleted() const override;
  bool IsInitialized() const override { return true; }

 private:
  std::unique_ptr<xgrammar::GrammarMatcher> matcher_;
  int bitmask_size_;
  // Successful AcceptToken calls still retained in the matcher, including stop tokens.
  size_t accepted_token_count_ = 0;
};

XGrammarMatcher::XGrammarMatcher(std::shared_ptr<CompiledGrammar> compiled_grammar)
    : GrammarMatcherWrapper(compiled_grammar) {
  // XGrammar retains all history and ignores max_rollback_tokens.
  matcher_ = std::make_unique<xgrammar::GrammarMatcher>(
      *compiled_grammar_,
      std::nullopt,  // override_stop_tokens: use the compiled tokenizer's stop tokens.
      false);        // terminate_without_stop_token: require a stop token to terminate.

  int vocab_size_ = compiled_grammar_->GetTokenizerInfo().GetVocabSize();
  bitmask_size_ = xgrammar::GetBitmaskSize(vocab_size_);
  KLLM_LOG_DEBUG << "GrammarMatcher created, vocab_size: " << vocab_size_ << ", bitmask_size: " << bitmask_size_;
}

bool XGrammarMatcher::FillNextTokenBitmask(void* bitmask_data, int batch_index) {
  if (bitmask_data == nullptr) {
    throw std::invalid_argument("Token bitmask data cannot be null");
  }
  // TODO(ethanyczeng): support batched storage; XGrammar validates index zero for this 1D tensor.
  // XGrammar synchronously fills the caller-owned single mask row.
  DLTensor bitmask_tensor{};
  bitmask_tensor.data = bitmask_data;
  bitmask_tensor.device = {kDLCPU, 0};  // CPU
  bitmask_tensor.ndim = 1;
  bitmask_tensor.dtype = xgrammar::GetBitmaskDLType();  // int32

  // Shape: (bitmask_size,)
  int64_t shape[1] = {static_cast<int64_t>(bitmask_size_)};
  bitmask_tensor.shape = shape;

  bool needs_mask = matcher_->FillNextTokenBitmask(&bitmask_tensor,  // next_token_bitmask
                                                   batch_index,      // index
                                                   false);           // debug_print
  return needs_mask;
}

bool XGrammarMatcher::AcceptToken(int token_id) {
  bool accepted = matcher_->AcceptToken(static_cast<int32_t>(token_id),  // token_id
                                        false);                          // debug_print
  if (accepted) {
    ++accepted_token_count_;
  }
  KLLM_LOG_DEBUG << "AcceptToken(" << token_id << ") = " << accepted;
  return accepted;
}

void XGrammarMatcher::Rollback(int rollback_token_num) {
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

void XGrammarMatcher::Reset() {
  matcher_->Reset();
  accepted_token_count_ = 0;
}

bool XGrammarMatcher::IsTerminated() const { return matcher_->IsTerminated(); }

bool XGrammarMatcher::IsCompleted() const { return matcher_->IsCompleted(); }

}  // namespace

std::shared_ptr<GrammarMatcherWrapper> GrammarMatcherWrapper::Create(
    std::shared_ptr<CompiledGrammar> compiled_grammar) {
  return std::make_shared<XGrammarMatcher>(compiled_grammar);
}

}  // namespace ksana_llm
