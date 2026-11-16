/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "batch_scheduler/request_admission.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "utils/ret_code.h"

namespace ksana_llm {

Status ValidateRequestAdmission(const std::shared_ptr<InferRequest>& req, const BatchSchedulerConfig& config,
                                bool compact_prompt_score) {
  const size_t input_len = req->input_tokens.size();
  const size_t max_logits_custom_length =
      std::min(input_len, compact_prompt_score ? config.max_step_token_num : config.max_batch_size);
  if (input_len > config.max_token_len || req->logits_custom_length > max_logits_custom_length) {
    return Status(RET_INPUT_LENGTH_EXCEEDED, "input length or logits_custom_length exceeds the limit.");
  }
  return Status();
}

void SanitizeUserDraftTokens(InferRequest& req, const BatchSchedulerConfig& config, size_t dp_max_logits_num) {
  if (req.draft_tokens.spec.empty()) {
    return;
  }
  if (!config.enable_speculative_decoding) {
    req.draft_tokens.spec.clear();
    return;
  }
  // Use the current sequence length (covering both fresh admission and restart/recompute where
  // output_tokens / prefilling_tokens_ already includes previously generated tokens).
  const size_t committed_seq_len =
      std::max({req.input_tokens.size(), req.output_tokens.size(), req.GetPrefillingTokens().size()});
  const size_t max_by_seq =
      config.max_token_len > 0
          ? (committed_seq_len < config.max_token_len ? config.max_token_len - committed_seq_len : 0)
          : SIZE_MAX;
  auto& spec = req.draft_tokens.spec;
  std::vector<int> filtered;
  filtered.reserve(std::min(spec.size(), max_by_seq));
  for (const int draft_token : spec) {
    if (draft_token < 0 || (config.max_vocab_size > 0 && draft_token >= static_cast<int>(config.max_vocab_size))) {
      continue;
    }
    if (filtered.size() + kStepGenerateTokenNum >= dp_max_logits_num || filtered.size() >= max_by_seq) {
      break;
    }
    filtered.push_back(draft_token);
  }
  spec = std::move(filtered);
}

}  // namespace ksana_llm
