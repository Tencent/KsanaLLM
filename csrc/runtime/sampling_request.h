/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <vector>

#include "runtime/infer_request.h"
#include "utils/request.h"

namespace ksana_llm {

// The information used for sampling.
struct SamplingRequest {
  // The req id of the user's request.
  int64_t req_id;

  // The custom length for the logits output, allowing for a specific size of logits to be generated.
  size_t logits_custom_length = 0;

  // The sampling config.
  SamplingConfig* sampling_config = nullptr;
  const EmbeddingSlice* input_refit_embedding = nullptr;

  // The logits buf and offset.
  float* logits_buf = nullptr;

  // Frozen with this forward result; the model may already be executing its next step.
  DataType logits_dtype = TYPE_FP32;
  float* prompt_scores_buf = nullptr;
  size_t prompt_scores_capacity = 0;
  // Full result offset, frozen per sampling batch; logits_offset counts deduplicated rows.
  size_t prompt_scores_offset = 0;
  size_t logits_offset = 0;

  std::shared_ptr<std::vector<int>> input_tokens;

  const std::vector<int>* forwarding_tokens = nullptr;

  // Generated tokens in this sampling.
  std::vector<int>* sampling_result_tokens = nullptr;

  size_t sampling_token_num = 1;

  // BatchShared 去重后本请求实际占用的 logits buffer 自有行数（物理值）。详见 executor_infer_request.h。
  size_t own_logits_row_num = 1;

  size_t last_step_token_num = 1;

  // BatchShared 采样 gather 恢复：逐前缀 token 的源请求 id（trie 节点创建者，已拍平）。
  // shared_req_ids[j] = 本请求第 j 个共享前缀 token 由哪个 req_id 实际计算。共享段是连续前缀
  // [0, shared_req_ids->size())。CopyProbsOutput 用它把共享位置的概率行从源请求 gather 回来。
  // nullptr 或 empty 表示本请求无共享前缀（走自有行）。
  const std::vector<int64_t>* shared_req_ids = nullptr;

  // The key is the request target, which can only be a predefined set of requestable targets {embedding_lookup,
  // layernorm, transformer, logits}.
  std::shared_ptr<const std::unordered_map<std::string, TargetDescribe>> request_target;

  // The result of request_target.
  std::unordered_map<std::string, PythonTensor>* response = nullptr;

  // Store token and their corresponding float probability values.
  std::shared_ptr<std::vector<std::vector<std::pair<int, float>>>> logprobs;

  // The no_reapete_ngram sampling map
  NgramDict* ngram_dict = nullptr;

  // Flag to control whether to skip ngram_no_repeat sampling and output logprobs calculation during sampling used in
  // MTP mode
  bool enable_mtp_sampler = false;

  // Number of top logprobs to return for input tokens
  int input_top_logprobs_num = 0;
};

}  // namespace ksana_llm
