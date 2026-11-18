/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail.h"

#include <algorithm>
#include <limits>

#include "utils/logger.h"

namespace ksana_llm {

static Status BuildTailLayout(const std::vector<const ForwardRequest*>& reqs, size_t window,
                              LateLayerTailLayout& layout) {
  layout.Clear();
  if (window == 0) {
    return Status(RET_INVALID_ARGUMENT, "BuildLateLayerTailLayout requires a non-zero sliding window");
  }

  int64_t base = 0;
  for (const ForwardRequest* req : reqs) {
    if (req == nullptr || !req->forwarding_tokens) {
      layout.Clear();
      return Status(RET_INVALID_ARGUMENT, "BuildLateLayerTailLayout requires forwarding_tokens for every request");
    }
    const size_t seq_len = req->forwarding_tokens->size();
    const size_t extend_len = req->GetInputIdsLength();
    const size_t tail_len = std::min(extend_len, window);
    const size_t tail_start = extend_len - tail_len;
    const size_t floor = seq_len - tail_len;
    if (seq_len > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        extend_len > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        base > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(extend_len)) {
      layout.Clear();
      return Status(RET_INVALID_ARGUMENT, "BuildLateLayerTailLayout exceeds supported token index range");
    }

    layout.tail_lens.push_back(static_cast<int32_t>(tail_len));
    layout.tail_starts.push_back(static_cast<int32_t>(tail_start));
    layout.swa_floors.push_back(static_cast<int32_t>(floor));
    for (int64_t row = base + static_cast<int64_t>(tail_start); row < base + static_cast<int64_t>(extend_len); ++row) {
      layout.token_indices.push_back(row);
    }
    base += static_cast<int64_t>(extend_len);
  }
  layout.total_tail_tokens = layout.token_indices.size();

  KLLM_LOG_DEBUG << "deepseek_v41 late-layer tail: " << reqs.size() << " request(s), window=" << window
                 << ", tail tokens=" << layout.total_tail_tokens;
  return Status();
}

Status BuildLateLayerTailLayout(const std::vector<ForwardRequest>& reqs, size_t window, LateLayerTailLayout& layout) {
  std::vector<const ForwardRequest*> pointers;
  pointers.reserve(reqs.size());
  for (const auto& req : reqs) pointers.push_back(&req);
  return BuildTailLayout(pointers, window, layout);
}

Status BuildLateLayerTailLayout(const std::vector<const ForwardRequest*>& reqs, size_t window,
                                LateLayerTailLayout& layout) {
  return BuildTailLayout(reqs, window, layout);
}

Status BuildLateLayerTailLayout(const std::vector<ForwardRequest*>& reqs, size_t window, LateLayerTailLayout& layout) {
  return BuildTailLayout(std::vector<const ForwardRequest*>(reqs.begin(), reqs.end()), window, layout);
}

Status ValidateLateLayerTailReaders(const std::vector<const ForwardRequest*>& reqs,
                                    const LateLayerTailLayout& layout) {
  if (reqs.size() != layout.tail_lens.size()) {
    return Status(RET_INVALID_ARGUMENT, "Tail reader request count does not match the layout");
  }
  for (size_t r = 0; r < reqs.size(); ++r) {
    const auto* req = reqs[r];
    if (!req || !req->forwarding_tokens || req->kv_from_remote || req->kv_to_remote) {
      return Status(RET_INVALID_ARGUMENT, "decoder SWA bounded replay requires local prefill requests");
    }
    if ((req->request_target && !req->request_target->empty()) || req->logits_custom_length != 0) {
      return Status(RET_INVALID_ARGUMENT,
                    "decoder SWA bounded replay cannot return custom prompt logits or hidden states");
    }
    if (layout.tail_lens[r] == 0) {
      if (req->sampling_token_num != 0 || req->own_logits_row_num != 0) {
        return Status(RET_INVALID_ARGUMENT, "A fully cached request cannot read an empty decoder tail");
      }
      continue;
    }
    if (layout.tail_lens[r] < 0 || req->own_logits_row_num > static_cast<size_t>(layout.tail_lens[r])) {
      return Status(RET_INVALID_ARGUMENT, "Requested logits rows fall outside the computed decoder tail");
    }
    if (!req->is_last_prefill_step && (req->sampling_token_num != 0 || req->own_logits_row_num != 0)) {
      return Status(RET_INVALID_ARGUMENT, "Middle prefill chunks must not sample output tokens");
    }
    if (req->flexible_cache_len != 0) {
      return Status(RET_INVALID_ARGUMENT, "decoder SWA bounded replay does not support flexible cache copies");
    }
  }
  return Status();
}

Status ValidateLateLayerTailReaders(const std::vector<ForwardRequest*>& reqs, const LateLayerTailLayout& layout) {
  return ValidateLateLayerTailReaders(std::vector<const ForwardRequest*>(reqs.begin(), reqs.end()), layout);
}

Status BuildLateLayerMixedLayout(const LateLayerTailLayout& flash_tail, size_t full_flash_tokens, size_t decode_tokens,
                                 LateLayerMixedLayout& mixed) {
  mixed = {};
  if (full_flash_tokens > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      decode_tokens > static_cast<size_t>(std::numeric_limits<int32_t>::max()) - full_flash_tokens ||
      flash_tail.token_indices.size() != flash_tail.total_tail_tokens) {
    return Status(RET_INVALID_ARGUMENT, "Mixed decoder tail exceeds supported packed token range");
  }
  int64_t previous = -1;
  for (const auto row : flash_tail.token_indices) {
    if (row <= previous || row < 0 || static_cast<size_t>(row) >= full_flash_tokens) {
      return Status(RET_INVALID_ARGUMENT, "Invalid flash tail row in mixed layout");
    }
    previous = row;
  }
  mixed.token_indices = flash_tail.token_indices;
  for (size_t row = full_flash_tokens; row < full_flash_tokens + decode_tokens; ++row) {
    mixed.token_indices.push_back(static_cast<int64_t>(row));
  }
  mixed.full_flash_tokens = full_flash_tokens;
  mixed.tail_flash_tokens = flash_tail.total_tail_tokens;
  mixed.decode_tokens = decode_tokens;
  return Status();
}

Status BuildLateLayerTailChunks(const LateLayerTailLayout& layout, const std::vector<int32_t>& full_token_starts,
                                LateLayerTailChunks& chunks) {
  chunks.token_starts.assign(1, 0);
  chunks.source_chunks.clear();
  if (full_token_starts.empty() || full_token_starts.front() != 0 ||
      !std::is_sorted(full_token_starts.begin(), full_token_starts.end()) ||
      layout.total_tail_tokens != layout.token_indices.size() ||
      layout.total_tail_tokens > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return Status(RET_INVALID_ARGUMENT, "Invalid late-layer tail chunk boundaries");
  }
  int64_t previous = -1;
  for (int64_t row : layout.token_indices) {
    if (row <= previous || row < 0 || row >= full_token_starts.back()) {
      return Status(RET_INVALID_ARGUMENT, "Tail rows must be unique, sorted and inside the full query layout");
    }
    previous = row;
  }
  size_t selected = 0;
  for (size_t c = 0; c + 1 < full_token_starts.size(); ++c) {
    const size_t begin = selected;
    while (selected < layout.token_indices.size() && layout.token_indices[selected] < full_token_starts[c + 1]) {
      ++selected;
    }
    if (selected != begin) {
      chunks.source_chunks.push_back(c);
      chunks.token_starts.push_back(static_cast<int32_t>(selected));
    }
  }
  return Status();
}

}  // namespace ksana_llm
