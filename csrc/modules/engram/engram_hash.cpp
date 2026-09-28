/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_hash.h"

#include <cstring>

#include "utils/logger.h"

namespace ksana_llm {

EngramHashMap::EngramHashMap(const EngramMeta& meta)
    : meta_(meta),
      max_ngram_size_(meta.max_ngram_size),
      num_layers_(static_cast<size_t>(meta.n_layers)),
      n_heads_(static_cast<size_t>(meta.n_heads)),
      n_hash_cols_(static_cast<size_t>(meta.n_hash_cols())) {
  KLLM_CHECK_WITH_INFO(meta.n_vocab > 0 && meta.token_map.size() == static_cast<size_t>(meta.n_vocab),
                       "engram meta has no usable token map");
  KLLM_CHECK_WITH_INFO(meta.pad_id >= 0 && static_cast<size_t>(meta.pad_id) < meta.token_map.size(),
                       "engram pad token id is outside the token map");
  compressed_pad_id_ = meta.token_map[static_cast<size_t>(meta.pad_id)];
}

int32_t EngramHashMap::Compress(int32_t token_id) const {
  if (token_id < 0 || static_cast<size_t>(token_id) >= meta_.token_map.size()) {
    return kDeadToken;
  }
  return meta_.token_map[static_cast<size_t>(token_id)];
}

void EngramHashMap::Compress(const int32_t* token_ids, size_t count, int32_t* out) const {
  for (size_t i = 0; i < count; ++i) {
    out[i] = Compress(token_ids[i]);
  }
}

Status EngramHashMap::ComputeHashIds(const std::vector<EngramHashRequest>& requests, std::vector<int64_t>& out) const {
  size_t total_tokens = 0;
  for (const auto& req : requests) {
    if (req.token_num > 0 && req.tokens == nullptr) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "engram hash request has tokens but no buffer");
    }
    if (req.history_size > 0 && req.history == nullptr) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "engram hash request has history but no buffer");
    }
    total_tokens += req.token_num;
  }

  out.assign(total_tokens * num_layers_ * n_hash_cols_, 0);
  if (total_tokens == 0) {
    return Status();
  }

  const int64_t* multipliers = meta_.multipliers.data();
  const int64_t* primes = meta_.primes.data();
  const int64_t* offsets = meta_.offsets.data();

  std::vector<int64_t> ngram(static_cast<size_t>(max_ngram_size_));
  size_t token_base = 0;
  for (const auto& req : requests) {
    for (size_t i = 0; i < req.token_num; ++i) {
      const size_t position = req.history_size + i;

      // Gather the look-back window. Blocking is cumulative: once a slot is unusable every
      // longer n-gram is padded too, matching the training-time kernel.
      bool blocked = false;
      for (int shift = 0; shift < max_ngram_size_; ++shift) {
        if (blocked) {
          ngram[static_cast<size_t>(shift)] = compressed_pad_id_;
          continue;
        }
        const int64_t source = static_cast<int64_t>(position) - shift;
        if (source < 0) {
          blocked = true;
          ngram[static_cast<size_t>(shift)] = compressed_pad_id_;
          continue;
        }
        const size_t src = static_cast<size_t>(source);
        const int32_t value = (src < req.history_size) ? req.history[src] : req.tokens[src - req.history_size];
        if (value == kDeadToken) {
          blocked = true;
          ngram[static_cast<size_t>(shift)] = compressed_pad_id_;
          continue;
        }
        ngram[static_cast<size_t>(shift)] = value;
      }

      // XOR the multiplied ids one look-back at a time, so the running value after step k is
      // the hash of the (k+1)-gram. Each head reduces the same value modulo its own prime.
      for (size_t layer = 0; layer < num_layers_; ++layer) {
        const size_t layer_mult = layer * static_cast<size_t>(max_ngram_size_);
        const size_t layer_col = layer * n_hash_cols_;
        int64_t rolling = ngram[0] * multipliers[layer_mult];
        for (int k = 1; k < max_ngram_size_; ++k) {
          rolling ^= ngram[static_cast<size_t>(k)] * multipliers[layer_mult + static_cast<size_t>(k)];
          const size_t col_base = layer_col + static_cast<size_t>(k - 1) * n_heads_;
          for (size_t head = 0; head < n_heads_; ++head) {
            const int64_t prime = primes[col_base + head];
            // The products are non-negative by construction (odd multipliers times compressed
            // ids), but stay on python's modulo semantics in case that ever stops holding.
            int64_t bucket = rolling % prime;
            if (bucket < 0) {
              bucket += prime;
            }
            out[(token_base + i) * num_layers_ * n_hash_cols_ + col_base + head] = bucket + offsets[col_base + head];
          }
        }
      }
    }
    token_base += req.token_num;
  }
  return Status();
}

}  // namespace ksana_llm
