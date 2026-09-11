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
  meta->Init(config_.runtime_config, config_.layer_num_on_node, config_.rank, config_.block_cache_layout);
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
  glm5_shared.kpool.kpool_state_indices_tensor.shape = {0};
  glm5_shared.kpool.kpool_assemble_req_tensor.shape = {0};
  glm5_shared.kpool.kpool_assemble_n_from_tail_tensor.shape = {0};
  glm5_shared.kpool.kpool_assemble_chunk_src_start_tensor.shape = {0};
  glm5_shared.kpool.kpool_assemble_tail_logical_base_tensor.shape = {0};
  glm5_shared.kpool.kpool_assemble_write_loc_tensor.shape = {0};
  glm5_shared.kpool.kpool_tail_req_tensor.shape = {0};
  glm5_shared.kpool.kpool_tail_dst_logical_start_tensor.shape = {0};
  glm5_shared.kpool.kpool_tail_chunk_src_start_tensor.shape = {0};
  glm5_shared.kpool.kpool_tail_n_write_tensor.shape = {0};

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
