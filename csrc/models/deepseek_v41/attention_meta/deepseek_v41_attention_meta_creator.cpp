/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator.h"

#include "executor/inflight_resource.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

std::unique_ptr<SharedAttentionMeta> DeepSeekV41AttentionMetaCreator::CreateSharedAttentionMeta() {
  auto meta = std::make_unique<DeepSeekV41SharedAttentionMeta>();
  InitStandardSharedAttentionMeta(*meta);

  const RuntimeConfig& runtime_config = config_.runtime_config;

#ifdef ENABLE_KUNLUN
  meta->shared_indexer.Init(runtime_config, config_.model_config, config_.layer_num_on_node,
                            config_.max_table_block_num, config_.rank);
  meta->shared_compressor_v41.Init(runtime_config, config_.model_config, config_.layer_num_on_node,
                                   config_.layer_start_on_node, *config_.block_cache_layout);
  meta->shared_mqa_v41.Init(runtime_config, config_.model_config, config_.layer_num_on_node,
                            config_.layer_start_on_node, *config_.block_cache_layout);
#elif defined(ENABLE_CUDA)
  meta->mla.Init(runtime_config, config_.decode_token_num_threshold, config_.rank);
  if (config_.model_config.dsa != nullptr) {
    const auto* dsv41_cfg = config_.model_config.dsv41_attn;
    const size_t candidate_topk_blocks =
        (dsv41_cfg != nullptr && dsv41_cfg->IsHierarchicalIndexerEnabled()) ? dsv41_cfg->candidate_topk_blocks : 0;
    const size_t max_blocks_per_seq =
        attention_meta_builder_detail::ComputeMaxBlocksPerSeq(config_.model_config, runtime_config);
    meta->dsa.Init(runtime_config, config_.layer_num_on_node, max_blocks_per_seq, config_.max_token_num,
                   config_.decode_token_num_threshold, candidate_topk_blocks);
  }
  meta->c1_indexer.InitCore(runtime_config, config_.rank, /*compress_ratio_val=*/1);
  meta->c2_indexer.InitCore(runtime_config, config_.rank, /*compress_ratio_val=*/2);
  meta->compressor_v41.Init(runtime_config, config_.layer_num_on_node, config_.layer_start_on_node,
                            config_.block_cache_layout);
  meta->mqa_v41.Init(runtime_config, config_.layer_num_on_node, config_.rank, config_.block_cache_layout);
#endif
  // Tail replay metadata is consumed only by the main ModelInput slot.
  if (runtime_config.enable_decoder_swa_bounded_replay && !config_.is_speculative_draft) {
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
    meta->late_layer_tail = std::make_unique<DeepSeekV41TailAttentionMetadata>();
    meta->late_layer_tail->Init(runtime_config, config_.model_config, *meta, config_.rank, config_.layer_num_on_node,
                                config_.layer_start_on_node, config_.max_table_block_num,
                                config_.block_cache_layout.get());
#else
    KLLM_CHECK_WITH_INFO(false, "decoder SWA bounded replay requires CUDA or Kunlun");
#endif
  }

  return meta;
}

std::unique_ptr<FlashAttentionMeta> DeepSeekV41AttentionMetaCreator::CreateFlashAttentionMeta() {
  return std::make_unique<DeepSeekV41FlashAttentionMeta>();
}

std::unique_ptr<PagedAttentionMeta> DeepSeekV41AttentionMetaCreator::CreatePagedAttentionMeta() {
  return std::make_unique<DeepSeekV41PagedAttentionMeta>();
}

AttentionMetaCreator::MetaArrays DeepSeekV41AttentionMetaCreator::BuildAttentionMetas(
    const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id, SharedAttentionMeta& shared_meta) {
  auto& dsv41_shared = static_cast<DeepSeekV41SharedAttentionMeta&>(shared_meta);
  if (dsv41_shared.late_layer_tail) dsv41_shared.late_layer_tail->Reset();
  dsv41_shared.published_topk_ratio = -1;
  // Reset shared tensor cursors and statistics before each batch.
#ifdef ENABLE_KUNLUN
  auto& compressor_v41 = dsv41_shared.shared_compressor_v41;
  auto& mqa_v41 = dsv41_shared.shared_mqa_v41;
  auto& indexer = dsv41_shared.shared_indexer;
  compressor_v41.ResetCursor();
  mqa_v41.ResetCursor();
  indexer.ResetCursor();
#elif defined(ENABLE_CUDA)
  dsv41_shared.mqa_v41.ResetCursor();
  dsv41_shared.c1_indexer.ResetCursor();
  dsv41_shared.c2_indexer.ResetCursor();
#endif

  MetaArrays result = AttentionMetaCreator::BuildAttentionMetas(forward_reqs, attn_dp_group_id, shared_meta);

#ifdef ENABLE_KUNLUN
  compressor_v41.Partition(forward_reqs, attn_dp_group_id, dsv41_shared.compressor_v41);
  mqa_v41.Partition(forward_reqs, attn_dp_group_id, dsv41_shared.mqa_v41.noncausal, dsv41_shared.mqa_v41);
  auto& dsv41_flash = static_cast<DeepSeekV41FlashAttentionMeta&>(*result.flash_meta);
  std::vector<Dsv4IndexerBatchMeta> paged_indexers;
  indexer.Partition(forward_reqs, attn_dp_group_id, dsv41_flash.indexer, paged_indexers);
  KLLM_CHECK(dsv41_flash.indexer.requests.size() == dsv41_flash.dp_reqs.size() &&
             dsv41_flash.indexer.token_num == dsv41_flash.total_dp_input_ids_len &&
             paged_indexers.size() == result.page_metas.size());
  if (dsv41_shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>() == nullptr) {
    dsv41_shared.dsa.layer_indexer_kv_cache_ptr = dsv41_flash.indexer.layer_kv_cache_ptr_tensor;
  }
  for (size_t i = 0; i < result.page_metas.size(); ++i) {
    auto& page = result.page_metas[i];
    auto& dsv41_page = static_cast<DeepSeekV41PagedAttentionMeta&>(*page);
    KLLM_CHECK(paged_indexers[i].requests.size() == page->dp_reqs.size() &&
               paged_indexers[i].extend_len == page->q_seq_len &&
               paged_indexers[i].token_num == page->total_dp_input_ids_len);
    dsv41_page.indexer = std::move(paged_indexers[i]);
  }
#else
  auto& dsv41_flash = static_cast<DeepSeekV41FlashAttentionMeta&>(*result.flash_meta);

  // The single-token decode page_meta (q_seq_len == 1). page_metas are
  // decode-descending, so the last bucket carries the smallest q_seq_len.
  DeepSeekV41PagedAttentionMeta* dsv41_paged = nullptr;
  if (!result.page_metas.empty()) {
    auto* last_paged = static_cast<DeepSeekV41PagedAttentionMeta*>(result.page_metas.back().get());
    if (last_paged->q_seq_len == 1) {
      dsv41_paged = last_paged;
    }
  }

  PrepareCompressorV41(forward_reqs, attn_dp_group_id, dsv41_shared.compressor_v41, dsv41_flash.compressor_v41,
                       dsv41_paged ? &dsv41_paged->compressor_v41 : nullptr, config_.context,
                       config_.runtime_config.parallel_basic_config.IsAddCardDpGrouping());
#endif

  return result;
}

std::unique_ptr<FlashAttentionMetaBuilder> DeepSeekV41AttentionMetaCreator::CreateFlashBuilder(
    const AttentionBuilderConfig& config) {
  return std::make_unique<DeepSeekV41FlashAttentionMetaBuilder>(config);
}

std::unique_ptr<PagedAttentionMetaBuilder> DeepSeekV41AttentionMetaCreator::CreatePagedBuilder(
    const AttentionBuilderConfig& config) {
  return std::make_unique<DeepSeekV41PagedAttentionMetaBuilder>(config);
}

void DeepSeekV41AttentionMetaCreator::PrepareLateLayerTailMetadata(
    const FlashAttentionMeta& flash_meta, SharedAttentionMeta& shared_meta,
    const AttentionBuilderConfig& builder_config, bool batch_shared,
    const std::vector<std::unique_ptr<PagedAttentionMeta>>& page_metas,
    const std::vector<ForwardRequest>& forward_reqs) {
  if (builder_config.run_mode != RunMode::kMain) return;
  auto& full_shared = static_cast<DeepSeekV41SharedAttentionMeta&>(shared_meta);
  KLLM_CHECK_WITH_INFO(full_shared.late_layer_tail != nullptr, "V4.1 tail metadata buffers are not initialized");
  if (batch_shared) {
    KLLM_LOG_WARNING << "Skip decoder SWA bounded replay for an actual BatchShared batch; use the full V4.1 forward";
    return;
  }
  // PCP: the tail path reads flash_meta.total_dp_input_ids_len as the GLOBAL new-token count, but
  // ModelInput::PrepareCpFlashSlots has already narrowed it to this rank's zigzag-local share (see
  // DeepSeekV41TailAttentionMetadata::Build's matching guard). Take the same graceful escape the
  // reader check below takes rather than letting Build's KLLM_CHECK throw -- the full V4.1 forward
  // is always a correct fallback, it just skips the bounded-replay optimization.
  if (builder_config.runtime_config.parallel_basic_config.attn_cp_size > 1) {
    KLLM_LOG_WARNING << "Skip decoder SWA bounded replay under context parallelism (attn_cp_size > 1); "
                        "use the full V4.1 forward";
    return;
  }
  // Tail admission must be identical on every TP rank. flash_meta.dp_reqs only contains this
  // rank's DP group, so validate the whole batch's flash requests instead.
  std::vector<const ForwardRequest*> all_flash_reqs;
  all_flash_reqs.reserve(forward_reqs.size());
  for (const auto& req : forward_reqs) {
    if (req.GetType() == ForwardRequestType::kFlash) {
      all_flash_reqs.push_back(&req);
    }
  }
  if (all_flash_reqs.empty()) return;
  LateLayerTailLayout layout;
  const Status layout_status =
      BuildLateLayerTailLayout(all_flash_reqs, MqaV41SharedAttentionMeta::kSwaSize, layout);
  KLLM_CHECK_WITH_INFO(layout_status.OK(), layout_status.ToString());
  const Status reader_status = ValidateLateLayerTailReaders(all_flash_reqs, layout);
  if (!reader_status.OK()) {
    KLLM_LOG_WARNING << "Skip decoder SWA bounded replay for this batch: " << reader_status.ToString()
                     << "; use the full V4.1 forward";
    return;
  }
  const Status status = full_shared.late_layer_tail->Build(
      static_cast<const DeepSeekV41FlashAttentionMeta&>(flash_meta), full_shared, builder_config.runtime_config,
      builder_config.context->device->GetH2DStream(), &page_metas, &forward_reqs);
  KLLM_CHECK_WITH_INFO(status.OK(), status.ToString());
}

void DeepSeekV41AttentionMetaCreator::WireInflightResources(InflightResourceManager* mgr,
                                                            SharedAttentionMeta* shared_meta) {
  if (!mgr || !shared_meta) {
    return;
  }
  // V4.1 reuses the V4 "compressor_slot" pool for the ratio-2 ring state.
  auto* dsv41 = static_cast<DeepSeekV41SharedAttentionMeta*>(shared_meta);
  dsv41->compressor_v41.slot_resource_ = mgr->GetTypedResource<CompressorSlotResource>("compressor_slot");
}

}  // namespace ksana_llm
