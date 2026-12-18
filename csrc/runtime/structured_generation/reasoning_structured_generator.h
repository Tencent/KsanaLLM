/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "runtime/structured_generation/structured_generator_interface.h"

namespace ksana_llm {

/*!
 * \brief Wrapper that delays inner grammar until a reasoning-end token sequence.
 *
 * A single-token boundary is a sequence of length 1.  Structural Tag requests
 * should not use this wrapper.
 *
 * Usage (aligned with SGLang ReasonerGrammarObject):
 * - Reasoning: AcceptToken calls TokenSequenceMatcher::Advance and does not
 *   consult the inner grammar.  FillNextTokenBitmask returns false.
 * - thinking_match_history_ stores matched_think_end_tokens_ from before each
 *   Advance so Rollback can restore a partial marker (including self-overlap).
 * - After a full match, the next AcceptToken / FillNextTokenBitmask go to the
 *   inner generator; tokens_after_end_ counts those delegated tokens.
 * - matched_think_end_tokens_ is the next index into the think-end sequence
 *   (think_end_ids[matched]) when a later thinking budget forces the close.
 */
class ReasoningStructuredGenerator : public StructuredGeneratorInterface {
 public:
  ReasoningStructuredGenerator(const std::shared_ptr<StructuredGeneratorInterface>& inner_generator,
                               const std::vector<int>& think_end_token_ids, bool start_in_reasoning);

  virtual ~ReasoningStructuredGenerator() = default;

  bool AcceptToken(int token_id) override;
  bool FillNextTokenBitmask(void* next_token_bitmask) override;
  void Rollback(int rollback_token_num) override;
  void Reset() override;
  bool FindJumpForwardTokens(std::vector<int>& jump_tokens) override;
  bool IsTerminated() const override;
  bool IsCompleted() const override;
  bool IsValid() const override;
  StructuredConstraintType GetConstraintType() const override;

  bool IsInReasoningPhase() const { return is_in_reasoning_; }

 private:
  /*!
   * \brief Streaming KMP matcher for a token-id pattern.
   *
   * prefix_lengths_ exists so a self-overlapping marker (e.g. {2,2,3} against
   * 2,2,2,3) keeps the longest valid prefix instead of resetting to 0.
   * Advance is a pure step: state lives on the wrapper as
   * matched_think_end_tokens_, matching SGLang TokenSequenceMatcher.advance.
   */
  class TokenSequenceMatcher {
   public:
    explicit TokenSequenceMatcher(const std::vector<int>& pattern);
    int Advance(int matched, int token_id) const;
    int Size() const { return static_cast<int>(pattern_.size()); }

   private:
    std::vector<int> pattern_;
    std::vector<int> prefix_lengths_;
  };

  std::shared_ptr<StructuredGeneratorInterface> inner_generator_;
  TokenSequenceMatcher think_end_matcher_;
  std::vector<int> thinking_match_history_;
  int matched_think_end_tokens_ = 0;
  int tokens_after_end_ = 0;
  const bool start_in_reasoning_;
  bool is_in_reasoning_;
};

}  // namespace ksana_llm
