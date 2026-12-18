/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/attention_meta/glm5_next_attention_meta_creator.h"

#include "executor/inflight_resource.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"

namespace ksana_llm {

std::unique_ptr<SharedAttentionMeta> Glm5NextAttentionMetaCreator::CreateSharedAttentionMeta() {
  auto meta = std::make_unique<Glm5NextSharedAttentionMeta>();
  InitDeepSeekV3SharedMeta(meta.get());
  // Initialize Glm5Next-specific shared tensors.
  // The draft slot runs NextN only. KDA state stays on the main slot.
  meta->Init(config_.runtime_config, config_.layer_num_on_node, config_.rank, config_.block_cache_layout,
             /*allocate_mamba_state=*/!config_.is_speculative_draft);
  meta->is_speculative_draft = config_.is_speculative_draft;
  return meta;
}

std::unique_ptr<FlashAttentionMeta> Glm5NextAttentionMetaCreator::CreateFlashAttentionMeta() {
  return std::make_unique<Glm5NextFlashAttentionMeta>();
}

std::unique_ptr<PagedAttentionMeta> Glm5NextAttentionMetaCreator::CreatePagedAttentionMeta() {
  return std::make_unique<Glm5NextPagedAttentionMeta>();
}

AttentionMetaCreator::MetaArrays Glm5NextAttentionMetaCreator::BuildAttentionMetas(
    const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id, SharedAttentionMeta& shared_meta) {
  auto& glm5_shared = static_cast<Glm5NextSharedAttentionMeta&>(shared_meta);
  // Reset kpool shared tensor cursors.
  glm5_shared.kpool.kpool_seq_lens_tensor.shape = {0};
  glm5_shared.kpool.kpool_visible_lengths_tensor.shape = {0};
  glm5_shared.kpool.kpool_tail_lengths_tensor.shape = {0};
  glm5_shared.kpool.kpool_visible_row_data_tensor.shape = {0};
  glm5_shared.kpool.kpool_local_lengths_tensor.shape = {0};
  glm5_shared.kpool.kpool_query_starts_tensor.shape = {0};
  glm5_shared.kpool.kpool_pages_tensor.shape = {0};
  glm5_shared.kpool.kpool_qlod_tensor.shape = {0};
  glm5_shared.kpool.kpool_kvlod_tensor.shape = {0};
  glm5_shared.kpool.kpool_state_indices_tensor.shape = {0};
  glm5_shared.kpool.assemble_plan_rows = 0;
#ifdef ENABLE_KUNLUN
  glm5_shared.kpool.gather_plan_rows = 0;
#endif
  glm5_shared.kpool.tail_plan_rows = 0;
  glm5_shared.kpool.write_plan_rows = 0;

  return KimiK3AttentionMetaCreator::BuildAttentionMetas(forward_reqs, attn_dp_group_id, shared_meta);
}

std::unique_ptr<FlashAttentionMetaBuilder> Glm5NextAttentionMetaCreator::CreateFlashBuilder(
    const AttentionBuilderConfig& config) {
  return std::make_unique<Glm5NextFlashAttentionMetaBuilder>(config);
}

std::unique_ptr<PagedAttentionMetaBuilder> Glm5NextAttentionMetaCreator::CreatePagedBuilder(
    const AttentionBuilderConfig& config) {
  return std::make_unique<Glm5NextPagedAttentionMetaBuilder>(config);
}

void Glm5NextAttentionMetaCreator::WireInflightResources(InflightResourceManager* mgr,
                                                         SharedAttentionMeta* shared_meta) {
  if (!mgr || !shared_meta) {
    return;
  }
  // Wire mamba slot (inherited from KimiK3).
  KimiK3AttentionMetaCreator::WireInflightResources(mgr, shared_meta);
  // Wire kpool slot.
  auto* glm5 = static_cast<Glm5NextSharedAttentionMeta*>(shared_meta);
  glm5->kpool_slot_resource_ = mgr->GetTypedResource<CompressorSlotResource>("kpool_slot");
}

}  // namespace ksana_llm
