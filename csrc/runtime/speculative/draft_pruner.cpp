/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/draft_pruner.h"

#include <algorithm>
#include <cmath>

#include "runtime/executor_infer_request.h"
#include "utils/logger.h"
#include "utils/tensor.h"
#include "utils/utils.h"

namespace ksana_llm {

namespace {

float Probability(float value) { return std::isfinite(value) ? std::clamp(value, 0.0f, 1.0f) : 0.0f; }

}  // namespace

std::vector<size_t> DraftPruner::ComputeKeptPrefixes(size_t batch_size, size_t draft_num,
                                                     const std::vector<float>& scores, const CostTable& costs) {
  std::vector<size_t> kept(batch_size, draft_num);

  struct Entry {
    double survival;
    size_t request;
    size_t position;
  };

  std::vector<Entry> entries;
  entries.reserve(scores.size());

  for (size_t r = 0; r < batch_size; ++r) {
    double survival = 1.0;
    for (size_t p = 0; p < draft_num; ++p) {
      survival *= Probability(scores[r * draft_num + p]);
      entries.push_back({survival, r, p});
    }
  }

  std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
    if (a.survival != b.survival) return a.survival > b.survival;
    if (a.position != b.position) return a.position < b.position;
    return a.request < b.request;
  });

  double expected = static_cast<double>(batch_size);
  double best_value = -1.0;
  size_t best_budget = 0;

  for (size_t budget = 0; budget <= entries.size(); ++budget) {
    int64_t ns = 0;
    // Missing shapes are not comparable; fall back to the fixed-width path.
    if (!costs.Get(batch_size, batch_size + budget, ns)) return kept;

    const double value = expected / static_cast<double>(ns);
    if (value > best_value) {
      best_value = value;
      best_budget = budget;
    }

    if (budget < entries.size()) expected += entries[budget].survival;
  }

  std::fill(kept.begin(), kept.end(), 0);
  for (size_t i = 0; i < best_budget; ++i) ++kept[entries[i].request];

  return kept;
}

std::vector<size_t> DraftPruner::ComputeUniformKeptPrefixes(size_t batch_size, size_t draft_num,
                                                          const std::vector<float>& scores, const CostTable& costs) {
  std::vector<size_t> kept(batch_size, draft_num);
  if (batch_size == 0 || draft_num == 0) return kept;
  KLLM_CHECK(scores.size() == batch_size * draft_num);
  double best = -1.0;
  size_t best_width = draft_num;
  for (size_t width = 0; width <= draft_num; ++width) {
    int64_t ns = 0;
    // WarmupCostProfiler keys costs by verification queries, including the base token.
    if (!costs.Get(batch_size, batch_size * (width + 1), ns)) return kept;
    double expected = static_cast<double>(batch_size);
    for (size_t request = 0; request < batch_size; ++request) {
      double survival = 1.0;
      for (size_t position = 0; position < width; ++position) {
        survival *= Probability(scores[request * draft_num + position]);
        expected += survival;
      }
    }
    const double value = expected / static_cast<double>(ns);
    if (value > best) {
      best = value;
      best_width = width;
    }
  }
  std::fill(kept.begin(), kept.end(), best_width);
  return kept;
}

void DraftPruner::PruneDraftsOnly(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs, const Tensor& scores,
                                  const CostTable& costs) {
  if (reqs.empty() || costs.Empty()) return;

  const size_t width = reqs.front()->spec_state.draft_tokens.mtp.size();
  if (width == 0) return;

  const size_t score_count = scores.GetElementNumber();
  KLLM_CHECK(score_count == reqs.size() * width);
  const float* score_data = scores.GetPtr<float>();
  const std::vector<float> confidences(score_data, score_data + score_count);

  for (size_t r = 0; r < reqs.size(); ++r) {
    KLLM_CHECK(reqs[r]->spec_state.draft_tokens.mtp.size() == width);
  }

  static const bool uniform_width = GetEnvAsPositiveInt("KLLM_DSPARK_UNIFORM_PRUNING", 0) > 0;
  const auto kept = uniform_width ? ComputeUniformKeptPrefixes(reqs.size(), width, confidences, costs)
                                   : ComputeKeptPrefixes(reqs.size(), width, confidences, costs);

  size_t total = 0;
  for (size_t r = 0; r < reqs.size(); ++r) {
    reqs[r]->spec_state.draft_tokens.mtp.resize(kept[r]);
    total += kept[r];
  }

  KLLM_LOG_DEBUG << "Adaptive DSpark: batch=" << reqs.size() << ", drafts=" << score_count << " -> " << total;

  static IntervalLogger interval_logger(10000);
  if (interval_logger.ShouldLog()) {
    const auto range = std::minmax_element(kept.begin(), kept.end());
    KLLM_LOG_INFO << "Adaptive DSpark: batch=" << reqs.size() << ", drafts=" << score_count << " -> " << total
                  << ", per_request_range=[" << *range.first << ", " << *range.second << "]"
                  << ", mode=" << (uniform_width ? "uniform" : "per_request");
  }
}

}  // namespace ksana_llm
