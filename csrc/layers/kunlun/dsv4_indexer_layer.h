/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "kernels/kunlun/rotary_embedding/rotary_embedding.h"
#include "layers/flash_sparse_mla_indexer_layer.h"
#include "layers/paged_sparse_mla_indexer_layer.h"

namespace ksana_llm {

class PagedDsv4IndexerLayer : public PagedSparseMlaIndexerLayer {
 public:
  Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
              std::shared_ptr<Context> context, int rank) override;
  size_t GetWorkspaceSize() override;
  Status Forward(const PagedSparseMlaIndexerParams& params, Tensor* output,
                 const LayerExecContext& exec_ctx = {}) override;

  struct PagedWorkspace {
    size_t logits_bytes = 0;
    float* logits_ptr = nullptr;
  };

 private:
  template <typename Layer>
  friend Status InitDsv4Indexer(Layer& layer, const std::vector<std::any>& parameters,
                                const RuntimeConfig& runtime_config, std::shared_ptr<Context> context, int rank,
                                const char* layer_name);

  int max_position_embeddings_ = 0;
  std::optional<kunlun::RotaryEmbedding> rotary_embedding_klx_;
  PagedWorkspace ws_;
};

class FlashDsv4IndexerLayer : public FlashSparseMlaIndexerLayer {
 public:
  Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
              std::shared_ptr<Context> context, int rank) override;
  size_t GetWorkspaceSize() override;
  Status Forward(const FlashSparseMlaIndexerParams& params, Tensor* output,
                 const LayerExecContext& exec_ctx = {}) override;

  struct FlashWorkspace : PagedDsv4IndexerLayer::PagedWorkspace {
    size_t k_bytes = 0;
    uint8_t* k_ptr = nullptr;
    size_t gather_bytes = 0;
    int32_t* gather_ptr = nullptr;
  };

 private:
  template <typename Layer>
  friend Status InitDsv4Indexer(Layer& layer, const std::vector<std::any>& parameters,
                                const RuntimeConfig& runtime_config, std::shared_ptr<Context> context, int rank,
                                const char* layer_name);

  int max_position_embeddings_ = 0;
  std::optional<kunlun::RotaryEmbedding> rotary_embedding_klx_;
  FlashWorkspace ws_;
};

}  // namespace ksana_llm
