/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <memory>
#include <mutex>
#include <variant>

#include "configure/schedule_config_parser.h"
#include "runtime/infer_request.h"

namespace ksana_llm {

// Returns true when the request still has remaining prefill workload (e.g. split-fuse chunks).
// output_tokens is initialized from input_tokens, so length-based finish checks must be skipped
// until prefill is fully done.
inline bool HasRemainingPrefillWorkload(const std::shared_ptr<InferRequest>& req) {
  return req->GetRemainingWorkload().prefill_token_num > 0;
}

// 检查 EOS、生成长度和总长度上限，停止时记录当前 choice 的原因。
// 分块 prefill 仍在进行时返回 false，不设置原因。
inline bool IsRequestFinished(const std::shared_ptr<InferRequest>& req, const BatchSchedulerConfig& config) {
  if (!req->finish_status.OK()) {
    return true;
  }
  if (HasRemainingPrefillWorkload(req)) {
    return false;
  }
  const bool is_eos_generated = req->IsEosGenerated();
  const bool is_exceed_length_limit =
      (req->sampling_config.max_new_tokens > 0 &&
       req->output_tokens.size() >= req->input_tokens.size() + req->sampling_config.max_new_tokens) ||
      req->output_tokens.size() >= config.max_token_len;
  if (!is_eos_generated && !is_exceed_length_limit) return false;
  // EOS 与上限同时命中时按自然结束处理；只在实际停止点记录原因。
  std::lock_guard<std::mutex> lock(req->output_mutex);
  req->finish_reason = is_eos_generated ? "stop" : "length";
  if (is_eos_generated && std::holds_alternative<std::monostate>(req->matched_stop) &&
      req->output_tokens.size() > req->input_tokens.size()) {
    const int last_token = req->output_tokens.back();
    const auto& stop_token_ids = req->sampling_config.stop_token_ids;
    if (std::find(stop_token_ids.begin(), stop_token_ids.end(), last_token) != stop_token_ids.end()) {
      req->matched_stop = last_token;
      if (!req->sampling_config.no_stop_trim) {
        req->output_tokens.pop_back();
        const size_t generated_len = req->output_tokens.size() - req->input_tokens.size();
        if (req->sampling_config.logprobs_num > 0 && req->logprobs.size() > generated_len) {
          const bool has_input_top_logprobs =
              req->request_ptr != nullptr && req->request_ptr->input_top_logprobs_num > 0;
          if (!has_input_top_logprobs) {
            req->logprobs.resize(generated_len);
          }
        }
      }
    }
  }
  return true;
}

}  // namespace ksana_llm
