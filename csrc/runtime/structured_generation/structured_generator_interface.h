/* Copyright 2025 Tencent Inc.  All rights reserved.
==============================================================================*/
#pragma once
#include <string>
#include <vector>
namespace ksana_llm {
/*!
 * \\brief The type of structured generation constraint.
 */
enum class StructuredConstraintType {
  NONE,            // No constraint
  JSON,            // JSON schema constraint
  REGEX,           // Regular expression constraint
  GRAMMAR,         // EBNF grammar constraint
  STRUCTURAL_TAG,  // XGrammar structural tag constraint
};
/*!
 * \\brief Configuration for structured generator creation.
 */
struct StructuredGeneratorConfig {
  StructuredConstraintType constraint_type = StructuredConstraintType::NONE;
  std::string constraint_spec;  // JSON schema, regex, EBNF grammar, or structural tag JSON.
  StructuredGeneratorConfig() = default;
  StructuredGeneratorConfig(StructuredConstraintType type, const std::string& spec)
      : constraint_type(type), constraint_spec(spec) {
    if (constraint_spec.empty()) {
      constraint_type = StructuredConstraintType::NONE;
    }
  }

  bool HasConstraint() const { return (constraint_type != StructuredConstraintType::NONE) && !constraint_spec.empty(); }
};

/*!
 * \\brief Abstract interface for structured generators.
 *
 * auto generator = CreateStructuredGenerator(config);
 *
 * std::vector<int32_t> next_token_bitmask;
 * generator->FillNextTokenBitmask(next_token_bitmask.data());
 *
 * int generated_token = 56;
 * generated_tokens.push_back(generated_token);
 * generator->AcceptToken(generated_token);
 *
 * std::vector<int> jump_tokens;
 * bool have_jump_tokens = generator->FindJumpForwardTokens(jump_tokens);
 * if (have_jump_tokens) {
 *   for(auto token : jump_tokens) {
 *     ASSERT_TRUE(generator->AcceptToken(token));
 *     generated_tokens.push_back(token);
 *   }
 * }
 *
 * \\endcode
 */
class StructuredGeneratorInterface {
 public:
  virtual ~StructuredGeneratorInterface() = default;
  /*!
   * \\brief Accept one token and update the generator state.
   * \\param token_id The id of the token to accept.
   * \\return Whether the token is accepted by the constraint. Rejection leaves
   * the state unchanged and does not add a rollback entry.
   */
  virtual bool AcceptToken(int token_id) = 0;
  /*!
   * \\brief Get the set of tokens that are acceptable for the next step.
   * \\param next_token_bitmask The bitmask to store the result.
   * \\return Whether the constraint needs to be applied (not all tokens are valid).
   */
  virtual bool FillNextTokenBitmask(void* next_token_bitmask) = 0;

  /*!
   * \\brief Rollback the generator state by a certain number of tokens.
   * \\param rollback_token_num The number of successfully accepted tokens to undo,
   * including stop tokens. Zero is a no-op; rejected tokens do not count.
   * \\throws std::invalid_argument If the count is negative or exceeds the retained
   * accepted tokens since Reset(), after previous rollbacks.
   * \\note Invalid counts leave state unchanged. Reset clears rollback history.
   * Legal rollback restores completion/termination and reasoning boundary state.
   * Serialize mask generation, temporary accepts, commits and rollback per request.
   * Call before releasing the generator; output tokens, KV cache, logprobs and
   * random state must be restored separately by the caller.
   * Callers using temporary accepts must roll back successful accepts on exceptions.
   */
  virtual void Rollback(int rollback_token_num) = 0;

  /*! \brief Reset the generator to its initial state. */
  virtual void Reset() = 0;

  /*!
   * \\brief Try to find the jump-forward tokens for jump-forward decoding.
   * \\param jump_tokens The vector to store the jump-forward tokens.
   * \\return Whether jump-forward tokens are found
   */
  virtual bool FindJumpForwardTokens(std::vector<int>& jump_tokens) = 0;

  /*!
   * \\brief Check if the generator has reached a termination state.
   * \\return Whether the generator is terminated.
   */
  virtual bool IsTerminated() const = 0;
  /*! \brief Check whether the constraint is complete before a stop token. */
  virtual bool IsCompleted() const = 0;
  /*!
   * \\brief Check if the current generation is valid according to the constraint.
   * \\return Whether the current generation satisfies the constraint.
   */
  virtual bool IsValid() const = 0;
  /*!
   * \\brief Get the type of constraint being used.
   * \\return The constraint type.
   */
  virtual StructuredConstraintType GetConstraintType() const = 0;
};
}  // namespace ksana_llm
