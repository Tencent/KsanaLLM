/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "configure/schedule_config_parser.h"
#include "kernels/prompt_score.h"
#include "utils/request.h"

namespace ksana_llm {

// Select the actual compact-score operations only for compatible request layouts.
// Only the default scheduler isolates compact scores from generation batches.
// Conservatively retain the legacy path whenever prefill can be split or a
// speculative decoder can add work. If the configured input limit exceeds one
// step, preserve the legacy path even for shorter requests; every participant
// can make this conservative decision without mutable per-step metadata.
inline bool CanUseCompactTokenId(const BatchSchedulerConfig& scheduler, const RuntimeConfig& runtime,
                                 const PromptScoreKernels* kernels = GetPromptScoreKernels()) {
  return kernels != nullptr && kernels->probabilities != nullptr && kernels->expand != nullptr &&
         scheduler.scheduler_type == SchedulerType::DEFAULT &&
         runtime.parallel_basic_config.tensor_parallel_size == 1 &&
         runtime.parallel_basic_config.attn_data_parallel_size == 1 &&
         runtime.parallel_basic_config.attn_cp_size == 1 && runtime.parallel_basic_config.dcp_size == 1 &&
         !runtime.enable_prefix_caching && !runtime.enable_flexible_caching && !runtime.linear_attn_snapshot_enabled &&
         !runtime.separate_prefill_decode && runtime.mtp_step_num == 0 && !runtime.enable_speculative_decoding &&
         scheduler.split_fuse_token_num == 0 && scheduler.ptp_step_num == 0 &&
         scheduler.max_token_len <= scheduler.max_step_token_num;
}

// Select compact scoring only when it preserves the requested output and sampling semantics.
// A false result leaves the requested reduction mode to the ordinary path.
inline bool CanUseCompactPromptScore(const std::unordered_map<std::string, TargetDescribe>& targets,
                                     const SamplingConfig* config, bool compact_enabled = true,
                                     const EmbeddingSlice* refit = nullptr) {
  // Use the materialized fields transferred by ScheduleOutput on both sides of IPC.
  if (refit != nullptr && (!refit->pos.empty() || !refit->embeddings.empty() || !refit->embedding_tensors.empty() ||
                           !refit->additional_tensors.empty())) {
    return false;
  }
  if (targets.size() != 1) return false;
  const auto it = targets.find("logits");
  if (it == targets.end() || it->second.slice_pos.empty() || !it->second.token_id.empty() ||
      it->second.input_top_logprobs_num != 0) {
    return false;
  }
  const auto mode = it->second.token_reduce_mode;
  if (!compact_enabled || mode != TokenReduceMode::GATHER_TOKEN_ID || !it->second.cutoff_layer.empty() || !config ||
      config->max_new_tokens != 1 || config->num_beams != 1 || config->num_return_sequences != 1 || config->topk != 1 ||
      config->topp != 1.0f || config->temperature != 1.0f || config->repetition_penalty != 1.0f ||
      config->logprobs_num != 0 || config->no_repeat_ngram_size != 0 || config->encoder_no_repeat_ngram_size != 0 ||
      config->decoder_no_repeat_ngram_size != 0 || config->enable_structured_output || !config->json_schema.empty() ||
      !config->regex.empty() || !config->grammar.empty() || !config->structural_tag.empty() ||
      config->ptp_token_num > 0) {
    return false;
  }
  return true;
}

// Preserve the ordinary GATHER_TOKEN_ID rule: missing or out-of-vocabulary
// next tokens select column zero. Shared hidden rows still use each request's target.
inline int32_t PromptScoreTargetToken(const std::vector<int>& tokens, size_t position, size_t vocab_size) {
  if (position >= tokens.size() || tokens.size() - position <= 1) return 0;
  const int token = tokens[position + 1];
  return token < 0 || static_cast<size_t>(token) >= vocab_size ? 0 : token;
}

}  // namespace ksana_llm
