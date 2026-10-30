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

  // Simplified V2 entry used by FlashSparseMlaIndexer: scores, seq_lens, page_table, metadata, output.
  // raw_indices_output: optional. When non-null, filled with the pre-page-table logical position
  // of each selected top-K entry (TopKMode::DUAL_OUTPUT), needed by the DCP cross-rank top-K merge
  // (see DcpCommunicator::MergeDcpTopK). -1 for unfilled slots, matching `output`'s own -1 padding.
  Status Forward(const Tensor* scores, const Tensor* seq_lens, const Tensor* page_table, const Tensor* metadata,
                 Tensor* output, const Tensor* batch_indices = nullptr, const LayerExecContext& exec_ctx = {},
                 Tensor* raw_indices_output = nullptr);

  // Dispatch entry used by PagedSparseMlaIndexer: always delegates to ForwardV2.
  // workspace is accepted for API compatibility but unused (metadata is the scratch buffer).
  // raw_indices_output: optional. When non-null, filled with the pre-page-table logical position
  // of each selected top-K entry (TopKMode::DUAL_OUTPUT), needed by the DCP cross-rank top-K merge
  // (see DcpCommunicator::MergeDcpTopK). -1 for unfilled slots, matching `output`'s own -1 padding.
  Status ForwardDispatch(const Tensor* scores, const Tensor* row_starts, const Tensor* row_ends,
                         const Tensor* page_table, const Tensor* workspace, const Tensor* metadata, Tensor* output,
                         const Tensor* batch_indices = nullptr, const LayerExecContext& exec_ctx = {},
                         Tensor* raw_indices_output = nullptr);

  // V2 path: workspace is accepted but unused; metadata is the actual scratch buffer.
  // raw_indices_output: see ForwardDispatch's doc comment.
  Status ForwardV2(const Tensor* scores, const Tensor* seq_lens, const Tensor* page_table, const Tensor* workspace,
                   int64_t workspace_stride_bytes, const Tensor* metadata, Tensor* output,
                   const Tensor* batch_indices = nullptr, const LayerExecContext& exec_ctx = {},
                   Tensor* raw_indices_output = nullptr);

  // KPool path: pool-level radix top-K for the NSA kpool indexer.
  Status ForwardKPool(const Tensor* scores, const Tensor* lengths, const Tensor* seq_lens, const Tensor* page_table,
                      Tensor* output, const Tensor* batch_indices = nullptr, const LayerExecContext& exec_ctx = {});

  // No longer read anywhere (ForwardDispatch always uses the V2 DUAL_OUTPUT mode for raw indices
  // now) -- kept only to avoid touching its one caller's call site in this change; candidate for
  // removal in a follow-up cleanup.
  void SetUseV2(bool v) { use_v2_ = v; }

 private:
  bool use_v2_ = true;
  uint32_t k_ = 512;
  uint32_t page_bits_ = 4;
  uint32_t pool_size_ = 1;
};

}  // namespace ksana_llm
