/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "configure/dflash_config.h"
#include "layers/emb_lookup_layer.h"
#include "models/base/forwarding_context.h"
#include "modules/basic/linear.h"
#include "runtime/speculative/dflash/dflash_backbone.h"
#include "runtime/speculative/dflash/dflash_weight.h"
#include "utils/status.h"

namespace ksana_llm {

class ModelInstance;
class ExecutorInferRequest;
class ForwardingContext;

// Owns the standalone DFlash2 model state attached to one target-model rank.
// Request scheduling and allocator ownership remain with the target model;
// attention metadata is rebuilt through a draft-only ForwardingContext.
class DFlashRuntime {
 public:
  ~DFlashRuntime();

  Status Init(const DFlashConfig& config, const std::shared_ptr<Context>& context,
              const std::shared_ptr<ModelInstance>& target_model);

  bool IsInitialized() const { return backbone_ != nullptr; }
  DFlashBackbone* GetBackbone() const { return backbone_.get(); }
  ForwardingContext* GetForwardingContext() { return &forwarding_context_; }
  const BaseModelConfig* GetBaseModelConfig() const { return base_config_.get(); }
  const DFlashConfig& GetConfig() const { return config_; }
  const RuntimeConfig& GetRuntimeConfig() const { return runtime_config_; }
  std::shared_ptr<Context> GetContext() const { return context_; }

  Status PrepareForward(std::vector<ForwardRequest>& forward_reqs);
  Status LookupTargetEmbedding(Tensor& output);
  Status ForwardBackbone(const Tensor& input_embeddings, Tensor& output);
  Status ForwardTargetLmHeadCandidates(const Tensor& hidden_states, Tensor& candidate_ids, Tensor& unary_logits);
  Status MaterializeTargetContext(const std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs);

 private:
  DFlashConfig config_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<BaseModelConfig> base_config_;
  RuntimeConfig runtime_config_;
  PipelineConfig pipeline_config_;
  std::shared_ptr<DFlashWeight> weight_;
  std::shared_ptr<BaseWeight> target_weight_;
  std::shared_ptr<BaseModel> target_base_model_;
  std::shared_ptr<BaseModelCacheLayout> cache_layout_;
  ForwardingContext* target_forwarding_context_ = nullptr;

  ForwardingBuffers forwarding_buffers_;
  ForwardingContext forwarding_context_;
  Tensor cos_sin_cache_;
  std::shared_ptr<EmbLookupLayer> target_embedding_;
  Tensor local_embeddings_;
  Tensor embedding_gather_workspace_;
  std::unique_ptr<Linear> target_lm_head_;
  Tensor local_logits_;
  Tensor local_topk_packed_;
  Tensor local_topk_workspace_;
  Tensor topk_gather_workspace_;
  Tensor gathered_topk_packed_;
  Tensor context_projected_;
  Tensor context_hidden_;
  Tensor context_kv_;
  // Pinned host staging for asynchronous context metadata uploads. These
  // buffers must outlive MaterializeTargetContext because its H2D copies can
  // still be in flight when the function returns.
  Tensor context_positions_host_;
  Tensor context_slots_host_;
#ifdef ENABLE_DCU
  Event context_metadata_upload_event_;
  bool context_metadata_upload_event_created_ = false;
  bool context_metadata_upload_pending_ = false;
#endif
  Tensor context_positions_;
  Tensor context_slots_;
  std::unique_ptr<DFlashBackbone> backbone_;
};

}  // namespace ksana_llm
