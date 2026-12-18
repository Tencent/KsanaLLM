/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "runtime/structured_generation/reasoning_structured_generator.h"

#include <algorithm>
#include <stdexcept>

namespace ksana_llm {

ReasoningStructuredGenerator::TokenSequenceMatcher::TokenSequenceMatcher(const std::vector<int>& pattern)
    : pattern_(pattern) {
  prefix_lengths_.assign(pattern_.size(), 0);
  int length = 0;
  for (size_t i = 1; i < pattern_.size(); ++i) {
    while (length > 0 && pattern_[i] != pattern_[length]) {
      length = prefix_lengths_[length - 1];
    }
    if (pattern_[i] == pattern_[length]) {
      ++length;
    }
    prefix_lengths_[i] = length;
  }
}

int ReasoningStructuredGenerator::TokenSequenceMatcher::Advance(int matched, int token_id) const {
  if (pattern_.empty()) {
    return 0;
  }
  while (matched > 0 && pattern_[matched] != token_id) {
    matched = prefix_lengths_[matched - 1];
  }
  if (pattern_[matched] == token_id) {
    ++matched;
  }
  return matched;
}

ReasoningStructuredGenerator::ReasoningStructuredGenerator(
    const std::shared_ptr<StructuredGeneratorInterface>& inner_generator, const std::vector<int>& think_end_token_ids,
    bool start_in_reasoning)
    : inner_generator_(inner_generator),
      think_end_matcher_(think_end_token_ids),
      start_in_reasoning_(start_in_reasoning),
      is_in_reasoning_(start_in_reasoning) {
  if (!inner_generator_) {
    throw std::invalid_argument("Inner generator cannot be null");
  }
}

bool ReasoningStructuredGenerator::AcceptToken(int token_id) {
  if (!is_in_reasoning_) {
    const bool accepted = inner_generator_->AcceptToken(token_id);
    if (accepted) {
      ++tokens_after_end_;
    }
    return accepted;
  }
  thinking_match_history_.push_back(matched_think_end_tokens_);
  const int matched = think_end_matcher_.Advance(matched_think_end_tokens_, token_id);
  if (think_end_matcher_.Size() > 0 && matched == think_end_matcher_.Size()) {
    matched_think_end_tokens_ = 0;
    is_in_reasoning_ = false;
    tokens_after_end_ = 0;
  } else {
    matched_think_end_tokens_ = matched;
  }
  return true;
}

bool ReasoningStructuredGenerator::FillNextTokenBitmask(void* next_token_bitmask) {
  if (is_in_reasoning_) {
    return false;
  }
  return inner_generator_->FillNextTokenBitmask(next_token_bitmask);
}

void ReasoningStructuredGenerator::Rollback(int rollback_token_num) {
  if (rollback_token_num < 0) {
    throw std::invalid_argument("Rollback token num must be greater than or equal to 0");
  }
  const size_t accepted_token_count = thinking_match_history_.size() + static_cast<size_t>(tokens_after_end_);
  if (static_cast<size_t>(rollback_token_num) > accepted_token_count) {
    throw std::invalid_argument("Rollback token num exceeds accepted token count");
  }

  int remaining = rollback_token_num;
  if (!is_in_reasoning_ && tokens_after_end_ > 0) {
    const int from_generation = std::min(remaining, tokens_after_end_);
    inner_generator_->Rollback(from_generation);
    tokens_after_end_ -= from_generation;
    remaining -= from_generation;
  }
  if (remaining == 0) {
    return;
  }
  is_in_reasoning_ = true;
  tokens_after_end_ = 0;
  while (remaining > 0 && !thinking_match_history_.empty()) {
    matched_think_end_tokens_ = thinking_match_history_.back();
    thinking_match_history_.pop_back();
    --remaining;
  }
}

void ReasoningStructuredGenerator::Reset() {
  inner_generator_->Reset();
  tokens_after_end_ = 0;
  thinking_match_history_.clear();
  matched_think_end_tokens_ = 0;
  is_in_reasoning_ = start_in_reasoning_;
}

bool ReasoningStructuredGenerator::FindJumpForwardTokens(std::vector<int>& jump_tokens) {
  if (is_in_reasoning_) {
    jump_tokens.clear();
    return false;
  }
  return inner_generator_->FindJumpForwardTokens(jump_tokens);
}

bool ReasoningStructuredGenerator::IsTerminated() const {
  if (is_in_reasoning_) {
    return false;
  }
  return inner_generator_->IsTerminated();
}

bool ReasoningStructuredGenerator::IsCompleted() const {
  if (is_in_reasoning_) {
    return false;
  }
  return inner_generator_->IsCompleted();
}

bool ReasoningStructuredGenerator::IsValid() const {
  return inner_generator_ && inner_generator_->IsValid();
}

StructuredConstraintType ReasoningStructuredGenerator::GetConstraintType() const {
  return inner_generator_->GetConstraintType();
}

}  // namespace ksana_llm
