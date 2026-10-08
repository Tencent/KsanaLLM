/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <any>
#include <cstdint>
#include <vector>

#include "layers/base_layer.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Metadata rows consumed by topk_v2 are PlanItem (2 int32) entries plus the
// GlobalMetadata row 0; 4 ints per row keeps the historical [rows+1, 4]
// tensor layout oversized-but-compatible as launcher scratch.
constexpr size_t kTopkV2MetadataIntsPerBatch = 4;

// -----------------------------------------------------------------------------
// TopKLayer (any k in (0, kMaxTopK]).
// -----------------------------------------------------------------------------
class TopKLayer : public BaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  // V2 path
  Status Forward(const Tensor* scores, const Tensor* seq_lens, const Tensor* page_table, const Tensor* metadata,
                 Tensor* output, const Tensor* batch_indices = nullptr, const LayerExecContext& exec_ctx = {});

  // KPool path: pool-level radix top-K for the NSA kpool indexer.
  Status ForwardKPool(const Tensor* scores, const Tensor* lengths, const Tensor* seq_lens, const Tensor* page_table,
                      Tensor* output, const Tensor* batch_indices = nullptr, const LayerExecContext& exec_ctx = {});

 private:
  uint32_t k_ = 512;
  uint32_t page_bits_ = 4;
  uint32_t pool_size_ = 1;
};

}  // namespace ksana_llm
