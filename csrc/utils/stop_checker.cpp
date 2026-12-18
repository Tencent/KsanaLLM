/* Copyright 2024 Tencent Inc.  All rights reserved.
==============================================================================*/

#include "utils/stop_checker.h"

#include <utility>

#include "utils/tokenizer.h"

namespace ksana_llm {
namespace {

std::pair<size_t, std::string> FindEarliestStopString(const std::string& text,
                                                      const std::vector<std::string>& stop_strings) {
  size_t best_pos = std::string::npos;
  std::string best_str;
  for (const auto& str : stop_strings) {
    if (str.empty()) {
      continue;
    }
    const size_t pos = text.find(str);
    if (pos != std::string::npos && pos < best_pos) {
      best_pos = pos;
      best_str = str;
    }
  }
  return {best_pos, best_str};
}

bool HasInputTopLogprobs(const std::shared_ptr<InferRequest>& req) {
  return req->request_ptr != nullptr && req->request_ptr->input_top_logprobs_num > 0;
}

bool ApplyMatchedStopString(const std::shared_ptr<InferRequest>& req, std::string& decoded_str, size_t pos,
                            const std::string& matched_str) {
  const bool keep_stop = req->sampling_config.no_stop_trim || req->sampling_config.include_stop_str_in_output;
  const size_t truncate_pos = keep_stop ? (pos + matched_str.size()) : pos;
  const bool needs_reencode = truncate_pos < decoded_str.size();

  std::vector<int> truncated_output_tokens;
  if (needs_reencode) {
    decoded_str.erase(truncate_pos);
    Singleton<Tokenizer>::GetInstance()->Encode(decoded_str, truncated_output_tokens, false);
  }

  std::lock_guard<std::mutex> lock(req->output_mutex);
  req->finish_reason = "stop";
  req->matched_stop = matched_str;
  if (needs_reencode) {
    req->output_tokens.erase(req->output_tokens.begin() + req->input_tokens.size(), req->output_tokens.end());
    req->output_tokens.insert(req->output_tokens.begin() + req->input_tokens.size(), truncated_output_tokens.begin(),
                              truncated_output_tokens.end());
    if (req->sampling_config.logprobs_num > 0 && !HasInputTopLogprobs(req) &&
        req->logprobs.size() > truncated_output_tokens.size()) {
      req->logprobs.resize(truncated_output_tokens.size());
    }
  }
  return true;
}

}  // namespace

bool StopChecker::CheckIncrementalStopStrings(const std::shared_ptr<InferRequest> req) {
  if (!req->sampling_config.stop_strings.empty() && req->output_tokens.size() > req->input_tokens.size()) {
    // A speculative step can emit multiple tokens. Preserve all accepted text and multibyte characters.
    const size_t generated = req->output_tokens.size() - req->input_tokens.size();
    const auto generated_begin = req->output_tokens.begin() + req->input_tokens.size();
    if (req->incremental_decoded_complete && req->incremental_decoded_token_num <= generated) {
      // The previous step ended on a complete character, so only the new tokens are decoded and appended. This
      // holds when the tokenizer decodes a suffix the same way it decodes the whole text so far (byte-level BPE,
      // which is what we ship); when a step ends mid-character incremental_decoded_complete forces the full
      // re-decode below, and that path stays the reference for context-dependent tokenizers.
      std::vector<int> new_tokens(generated_begin + static_cast<std::ptrdiff_t>(req->incremental_decoded_token_num),
                                  req->output_tokens.end());
      if (!new_tokens.empty()) {
        std::string decoded_delta;
        Singleton<Tokenizer>::GetInstance()->Decode(new_tokens, decoded_delta);
        req->incremental_decoded_str += decoded_delta;
      }
    } else {
      req->incremental_decoded_str.clear();
      std::vector<int> generated_output(generated_begin, req->output_tokens.end());
      Singleton<Tokenizer>::GetInstance()->Decode(generated_output, req->incremental_decoded_str);
    }
    req->incremental_decoded_token_num = generated;
    req->incremental_decoded_complete = true;
    const std::string suffix = "\ufffd";
    if (req->incremental_decoded_str.size() >= suffix.size() &&
        req->incremental_decoded_str.compare(req->incremental_decoded_str.size() - suffix.size(), suffix.size(),
                                             suffix) == 0) {
      req->incremental_decoded_str.erase(req->incremental_decoded_str.size() - suffix.size());
      // Re-decode from scratch next step, otherwise the split character would be lost.
      req->incremental_decoded_complete = false;
    }
    const auto [pos, matched_str] =
        FindEarliestStopString(req->incremental_decoded_str, req->sampling_config.stop_strings);
    if (pos != std::string::npos) {
      ApplyMatchedStopString(req, req->incremental_decoded_str, pos, matched_str);
      KLLM_LOG_DEBUG << "CheckRequestFinish Request " << req->req_id << " finished.";
      return true;
    }
  }
  return false;
}

void StopChecker::CheckCompleteStopStrings(const std::shared_ptr<InferRequest> req) {
  if (!req->sampling_config.stop_strings.empty() && req->output_tokens.size() > req->input_tokens.size()) {
    std::string decoded_output_tokens;
    std::vector<int> generated_output{req->output_tokens.begin() + req->input_tokens.size(), req->output_tokens.end()};
    Singleton<Tokenizer>::GetInstance()->Decode(generated_output, decoded_output_tokens);
    const auto [pos, matched_str] = FindEarliestStopString(decoded_output_tokens, req->sampling_config.stop_strings);
    if (pos != std::string::npos) {
      ApplyMatchedStopString(req, decoded_output_tokens, pos, matched_str);
    }
  }
}

}  // namespace ksana_llm
