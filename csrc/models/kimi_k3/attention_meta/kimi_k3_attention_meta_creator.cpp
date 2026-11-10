/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/kimi_k3/attention_meta/kimi_k3_attention_meta_creator.h"

#include "executor/inflight_resource.h"
#include "models/kimi_k3/attention_meta/kimi_k3_compressor_slot_resource.h"

namespace ksana_llm {

std::unique_ptr<SharedAttentionMeta> KimiK3AttentionMetaCreator::CreateSharedAttentionMeta() {
  auto meta = std::make_unique<KimiK3SharedAttentionMeta>();
  InitDeepSeekV3SharedMeta(meta.get());

  // Initialize KimiK3-specific shared tensors.
  meta->Init(config_.runtime_config, config_.layer_num_on_node, config_.rank, config_.block_cache_layout,
             /*allocate_mamba_state=*/!config_.is_speculative_draft);

  return meta;
}

std::unique_ptr<FlashAttentionMeta> KimiK3AttentionMetaCreator::CreateFlashAttentionMeta() {
  return std::make_unique<KimiK3FlashAttentionMeta>();
}

std::unique_ptr<PagedAttentionMeta> KimiK3AttentionMetaCreator::CreatePagedAttentionMeta() {
  return std::make_unique<KimiK3PagedAttentionMeta>();
}

AttentionMetaCreator::MetaArrays KimiK3AttentionMetaCreator::BuildAttentionMetas(
    const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id, SharedAttentionMeta& shared_meta) {
  auto& kimi_shared = static_cast<KimiK3SharedAttentionMeta&>(shared_meta);
  // Reset shared tensor cursors.
  kimi_shared.state_indices_tensor.shape = {0};
  kimi_shared.has_initial_state_tensor.shape = {0};
  kimi_shared.chunk_offsets_tensor.shape = {0};
  kimi_shared.chunk_indices_tensor.shape = {0};
  kimi_shared.state_group_indices_tensor.shape = {0};
  kimi_shared.commit_dst_indices_tensor.shape = {0};
  kimi_shared.verify_cu_seqlens_tensor.shape = {0};
  // state 快照任务表每步重建（flash/paged builder 填，KDA 层首/末层消费）。
  kimi_shared.snapshot_restore_tasks.clear();
  kimi_shared.snapshot_publish_tasks.clear();

  return DeepSeekV3AttentionMetaCreator::BuildAttentionMetas(forward_reqs, attn_dp_group_id, shared_meta);
}

std::unique_ptr<FlashAttentionMetaBuilder> KimiK3AttentionMetaCreator::CreateFlashBuilder(
    const AttentionBuilderConfig& config) {
  return std::make_unique<KimiK3FlashAttentionMetaBuilder>(config);
}

std::unique_ptr<PagedAttentionMetaBuilder> KimiK3AttentionMetaCreator::CreatePagedBuilder(
    const AttentionBuilderConfig& config) {
  return std::make_unique<KimiK3PagedAttentionMetaBuilder>(config);
}

void KimiK3AttentionMetaCreator::WireInflightResources(InflightResourceManager* mgr, SharedAttentionMeta* shared_meta) {
  if (!mgr || !shared_meta) {
    return;
  }
  auto* kimi = static_cast<KimiK3SharedAttentionMeta*>(shared_meta);
  kimi->slot_resource_ = mgr->GetTypedResource<KimiK3CompressorSlotResource>("mamba_slot");
  // GetTypedResource 按 dynamic_cast 取资源：注册成基类 CompressorSlotResource 时也会返回 null，
  // 与"没注册"表现相同，这里把两种情况区分开，避免排查时误判。
  KLLM_CHECK_WITH_INFO(kimi->slot_resource_ != nullptr,
                       "mamba_slot must be registered as KimiK3CompressorSlotResource "
                       "(type mismatch or not registered).");
}

}  // namespace ksana_llm
