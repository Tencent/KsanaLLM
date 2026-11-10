/* Copyright 2024 Tencent Inc.  All rights reserved.
==============================================================================*/

#include "utils/stop_checker.h"

#include "utils/tokenizer.h"

namespace ksana_llm {

bool StopChecker::CheckIncrementalStopStrings(const std::shared_ptr<InferRequest> req) {
  if (!req->sampling_config.stop_strings.empty() && req->output_tokens.size() > req->input_tokens.size()) {
    std::vector<int> truncated_output_tokens;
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
    for (const auto& str : req->sampling_config.stop_strings) {
      if (req->incremental_decoded_str.find(str) != std::string::npos) {
        req->incremental_decoded_str.erase(req->incremental_decoded_str.find(str));
        Singleton<Tokenizer>::GetInstance()->Encode(req->incremental_decoded_str, truncated_output_tokens, false);
        // 原因写入与 token 截断使用同一把锁，避免流式输出读取到不一致的状态。
        std::lock_guard<std::mutex> lock(req->output_mutex);
        req->finish_reason = "stop";
        req->output_tokens.erase(req->output_tokens.begin() + req->input_tokens.size(), req->output_tokens.end());
        req->output_tokens.insert(req->output_tokens.begin() + req->input_tokens.size(),
                                  truncated_output_tokens.begin(), truncated_output_tokens.end());
        KLLM_LOG_DEBUG << "CheckRequestFinish Request " << req->req_id << " finished.";
        return true;
      }
    }
  }
  return false;
}

void StopChecker::CheckCompleteStopStrings(const std::shared_ptr<InferRequest> req) {
  if (!req->sampling_config.stop_strings.empty()) {
    std::string decoded_output_tokens;
    std::vector<int> truncated_output_tokens;
    std::vector<int> generated_output{req->output_tokens.begin() + req->input_tokens.size(), req->output_tokens.end()};
    Singleton<Tokenizer>::GetInstance()->Decode(generated_output, decoded_output_tokens);
    for (const auto& str : req->sampling_config.stop_strings) {
      if (decoded_output_tokens.find(str) != std::string::npos) {
        decoded_output_tokens.erase(decoded_output_tokens.find(str));
        Singleton<Tokenizer>::GetInstance()->Encode(decoded_output_tokens, truncated_output_tokens, false);
        req->output_tokens.erase(req->output_tokens.begin() + req->input_tokens.size(), req->output_tokens.end());
        req->output_tokens.insert(req->output_tokens.end(), truncated_output_tokens.begin(),
                                  truncated_output_tokens.end());
      }
    }
  }
}

}  // namespace ksana_llm
