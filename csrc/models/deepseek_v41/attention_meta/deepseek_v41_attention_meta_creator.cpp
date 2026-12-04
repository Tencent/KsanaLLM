/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator.h"

#include <fmt/core.h>

#include "executor/inflight_resource.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.h"
#include "pd_v2/public/pd_v2_connector.h"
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
  mqa_v41.Partition(forward_reqs, attn_dp_group_id, dsv41_shared.mqa_v41.noncausal, dsv41_shared.mqa_v41);
  auto& dsv41_flash = static_cast<DeepSeekV41FlashAttentionMeta&>(*result.flash_meta);
  if (dsv41_shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>() == nullptr) {
    // An empty batch exposes the cache table without preparing indexer queries,
    // including when the first step is SWA-only DSpark.
    indexer.BindBatchViews({}, Dsv4IndexerBatchMeta::Type::kPrefill, dsv41_flash.indexer);
    dsv41_shared.dsa.layer_indexer_kv_cache_ptr = dsv41_flash.indexer.layer_kv_cache_ptr_tensor;
  }
  // SetRunMode marks only kDSpark as noncausal. Its draft layers use pure SWA;
  // retain MQA geometry but skip compressor slots and indexer query/chunk views.
  if (dsv41_shared.mqa_v41.noncausal) return result;
  compressor_v41.Partition(forward_reqs, attn_dp_group_id, dsv41_shared.compressor_v41);
  std::vector<Dsv4IndexerBatchMeta> paged_indexers;
  indexer.Partition(forward_reqs, attn_dp_group_id, dsv41_flash.indexer, paged_indexers);
  KLLM_CHECK(dsv41_flash.indexer.requests.size() == dsv41_flash.dp_reqs.size() &&
             dsv41_flash.indexer.token_num == dsv41_flash.total_dp_input_ids_len &&
             paged_indexers.size() == result.page_metas.size());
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
    const AttentionBuilderConfig& builder_config, const std::vector<std::unique_ptr<PagedAttentionMeta>>& page_metas,
    const std::vector<ForwardRequest>& forward_reqs) {
  if (builder_config.run_mode != RunMode::kMain) return;
  auto& full_shared = static_cast<DeepSeekV41SharedAttentionMeta&>(shared_meta);
  KLLM_CHECK_WITH_INFO(full_shared.late_layer_tail != nullptr, "V4.1 tail metadata buffers are not initialized");
  // PCP: the tail is CP-independent. DeepSeekV41DecoderLayer::Forward drops out of its CP branch for
  // the duration of the tail (see its cp_active_this_step), so every CP rank runs the whole tail
  // redundantly on the identical all-gathered trunk. Build it the same way as without CP;
  // DeepSeekV41TailAttentionMetadata::Build sums the global row count from the requests rather than
  // from the zigzag-narrowed flash meta.
  // Tail admission must be identical on every TP rank. flash_meta.dp_reqs only contains this
  // rank's DP group, so validate the whole batch's flash requests instead.
  bool has_flash_reqs = false;
  for (const auto& req : forward_reqs) {
    if ((req.request_target && !req.request_target->empty()) || req.logits_custom_length != 0) return;
    if (req.GetType() == ForwardRequestType::kFlash) {
      has_flash_reqs = true;
    }
  }
  if (!has_flash_reqs) return;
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

#ifdef ENABLE_KUNLUN
  // pd_v2 has no Kunlun data plane (the Mooncake backend is CUDA-only), so the C2 ring
  // (kept in CompressorBatchMeta here) is never registered. Refuse rather than run pd_v2 and
  // silently ship no C2 state: Decode would then continue from an empty ring and produce wrong
  // tokens for every request whose prompt ends on an unpaired ratio-2 row. Without pd_v2 the
  // connector is null and this is a no-op, so plain Kunlun serving is unaffected.
  KLLM_CHECK_WITH_INFO(pd_v2::GetLocalExecutorPdV2Connector() == nullptr,
                       "pd_v2 DeepSeek-V4.1 is not supported on the Kunlun build");
#else
  // pd_v2: register the C2 pair-ring state with this process's executor connector so Prefill
  // can hand a request's pending (unpaired) ratio-2 state to Decode. Like the V4 compressor
  // pools, the buffer lives on the shared meta and is not allocated yet at create_block_manager
  // time, so it is registered here. No-op without pd_v2 or without a ratio-2 kv-source layer.
  //
  // V4.1 has no c128 / c4 / c4-indexer pools, so the ring is published through the c4 state
  // pool slot: the pd_v2 path treats each pool as an opaque slot-addressed buffer
  // (base + decode_compressor_slot_id * slot_stride_bytes, whole-slot copy), and both sides
  // derive the stride from the same model config, so the existing wire / dispatcher /
  // slot-reservation path carries it unchanged. The ring is declared
  // [slot_pool_capacity, c2_slot_num, block_cache_size] (deepseek_v41_attention_meta.cpp): the
  // middle dim is the ratio-2 PAIR slot (c2_slot_num == 2), not the layer — every layer of a
  // ring row lives inside block_cache_size at the offset layer_c2_state_ptr_tensor gives. One
  // slot (both pair rows, all layers) is contiguous and copied whole, so
  // slot_stride_bytes = total_bytes / slot_pool_capacity.
  // Only the main model publishes the ratio-2 ring. The MTP/DSpark draft ModelInput slot
  // allocates a state_ring_buffer of its own, but draft layers have compress_ratio == 0 and
  // never write it. The executor connector holds a single c4-state base VA, so publishing the
  // draft ring here would overwrite the main ring's registration (last writer wins), and
  // Prefill would then ship an all-zero ring to Decode. Skip the draft slot outright.
  if (config_.is_speculative_draft) {
    KLLM_LOG_INFO << "pd_v2: skip C2 state pool registration for the speculative-draft ModelInput slot "
                     "(the main slot owns the ratio-2 ring)";
    return;
  }
  if (auto* connector = pd_v2::GetLocalExecutorPdV2Connector(); connector != nullptr) {
    Tensor& ring = dsv41->compressor_v41.state_ring_buffer;
    const size_t total_bytes = ring.GetTotalBytes();
    const size_t slot_pool_capacity = ring.shape.empty() ? 0 : ring.shape[0];
    // An unallocated ring here means either that this model has no ratio-2 kv-source layer
    // (nothing to transfer, and CompressorV41SharedAttentionMeta::Init allocates nothing) or
    // that the wiring ran before Init — which would leave pd_v2 shipping no C2 state and Decode
    // continuing from an empty ring. The two are told apart by c2_layer_num_on_node, which Init
    // sets: non-zero means Init ran, so a missing ring at that point is a real ordering bug and
    // must fail loudly, exactly like a rejected registration below.
    KLLM_CHECK_WITH_INFO(
        dsv41->compressor_v41.c2_layer_num_on_node == 0 || (total_bytes > 0 && slot_pool_capacity > 0),
        fmt::format("pd_v2 DeepSeek-V4.1 C2 state ring is not allocated while the node holds {} ratio-2 layer(s): "
                    "WireInflightResources ran before CompressorV41SharedAttentionMeta::Init",
                    dsv41->compressor_v41.c2_layer_num_on_node));
    if (total_bytes > 0 && slot_pool_capacity > 0) {
      void* base = ring.GetPtr<void>();
      // The stride is derived, not read from the tensor, so refuse a ring whose size is not a
      // whole number of slots: a truncated stride would address every slot after the first at
      // the wrong offset and copy past the slot boundary.
      KLLM_CHECK_WITH_INFO(total_bytes % slot_pool_capacity == 0,
                           fmt::format("pd_v2 DeepSeek-V4.1 C2 state ring: total_bytes={} is not a multiple of "
                                       "slot_pool_capacity={}",
                                       total_bytes, slot_pool_capacity));
      const size_t slot_stride_bytes = total_bytes / slot_pool_capacity;
      // Fail at startup rather than log: with pd_v2 active and the pool unregistered, Prefill
      // would ship no C2 state and Decode would continue from an empty ring, silently producing
      // wrong tokens for every request whose prompt ends on an unpaired ratio-2 row.
      Status s = connector->RegisterC4StatePool(base, total_bytes, slot_stride_bytes, slot_pool_capacity);
      KLLM_CHECK_WITH_INFO(s.OK(), "pd_v2 register DeepSeek-V4.1 C2 state pool failed: " + s.GetMessage());
      KLLM_LOG_INFO << "pd_v2 register DeepSeek-V4.1 C2 state pool (c4 state slot): base=" << base
                    << " total_bytes=" << total_bytes << " slot_stride_bytes=" << slot_stride_bytes
                    << " slot_pool_capacity=" << slot_pool_capacity;
    }
  }
#endif  // ENABLE_KUNLUN
}

}  // namespace ksana_llm
