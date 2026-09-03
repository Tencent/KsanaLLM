/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta_creator.h"

#include "executor/inflight_resource.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "pd_v2/public/pd_v2_connector.h"
#include "utils/logger.h"

namespace ksana_llm {

std::unique_ptr<SharedAttentionMeta> DeepSeekV4AttentionMetaCreator::CreateSharedAttentionMeta() {
  auto meta = std::make_unique<DeepSeekV4SharedAttentionMeta>();
  InitStandardSharedAttentionMeta(*meta);

  const ModelConfig& model_config = config_.model_config;
  const RuntimeConfig& runtime_config = config_.runtime_config;

  meta->dsa.Init(model_config, runtime_config, config_.layer_num_on_node, config_.max_table_block_num,
                 config_.max_token_num, config_.decode_token_num_threshold);
  meta->mla.Init(model_config, runtime_config, config_.decode_token_num_threshold, config_.rank);
  meta->compressor.Init(model_config, runtime_config, config_.layer_num_on_node, config_.layer_start_on_node,
                        config_.rank, config_.block_cache_layout);
  meta->mqa.Init(model_config, runtime_config, config_.layer_num_on_node, config_.rank, config_.block_cache_layout);
  meta->c4_indexer.Init(model_config, runtime_config, config_.rank);

  if (runtime_config.enable_flexible_caching && model_config.use_mla) {
    meta->dp_dst_flexible_rotary_embedding_pos =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {config_.max_token_num});
  }

  if (!runtime_config.enable_flexible_caching && config_.enable_blocked_multi_token_forwarding_kv &&
      model_config.use_mla) {
    meta->dp_flexible_offset_uint64_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {runtime_config.max_batch_size + 1});
  }

  return meta;
}

std::unique_ptr<FlashAttentionMeta> DeepSeekV4AttentionMetaCreator::CreateFlashAttentionMeta() {
  return std::make_unique<DeepSeekV4FlashAttentionMeta>();
}

std::unique_ptr<PagedAttentionMeta> DeepSeekV4AttentionMetaCreator::CreatePagedAttentionMeta() {
  return std::make_unique<DeepSeekV4PagedAttentionMeta>();
}

AttentionMetaCreator::MetaArrays DeepSeekV4AttentionMetaCreator::BuildAttentionMetas(
    const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id, SharedAttentionMeta& shared_meta) {
  // Reset MQA shared tensor shapes; must happen before the builders inspect them.
  auto& dsv4_shared = static_cast<DeepSeekV4SharedAttentionMeta&>(shared_meta);
  dsv4_shared.mqa.raw_out_loc_tensor.shape = {0};
  dsv4_shared.mqa.swa_block_indices_tensor.shape = {0};
  dsv4_shared.mqa.c128_block_indices_tensor.shape = {0};
  dsv4_shared.mqa.c128_topk_lengths_tensor.shape = {0};
  dsv4_shared.mqa.c4_num_splits_tensor.shape = {0};
  dsv4_shared.mqa.c128_num_splits_tensor.shape = {0};

  // Reset C4 indexer shared tensor shapes and statistics.
  dsv4_shared.c4_indexer.cu_seq_len_start_tensor.shape = {0};
  dsv4_shared.c4_indexer.cu_seq_len_end_tensor.shape = {0};
  dsv4_shared.c4_indexer.batch_indices_tensor.shape = {0};
  if (!dsv4_shared.c4_indexer.expanded_seq_len_tensor.shape.empty()) {
    dsv4_shared.c4_indexer.expanded_seq_len_tensor.shape = {0};
  }
  dsv4_shared.c4_indexer.c4_seq_lens_tensor.shape = {0};
  if (!dsv4_shared.c4_indexer.expanded_c4_seq_lens_tensor.shape.empty()) {
    dsv4_shared.c4_indexer.expanded_c4_seq_lens_tensor.shape = {0};
  }
  dsv4_shared.c4_indexer.dp_context_tokens = 0;
  dsv4_shared.c4_indexer.dp_decode_tokens = 0;
  dsv4_shared.c4_indexer.dp_context_kv_tokens = 0;

  // Use standard routing (ForwardRequestType::kFlash / kPage) for flash_meta / page_metas.
  // C4IndexerMeta, MQA and other modules all depend on page_metas following standard bucketing.
  // Compressor has its own internal IsPaged policy (q_seq_len==1) handled by PrepareCompressor below.
  MetaArrays result = AttentionMetaCreator::BuildAttentionMetas(forward_reqs, attn_dp_group_id, shared_meta);

  // Prepare compressor metadata. PrepareCompressor independently applies its own IsPaged routing
  // (q_seq_len==1 && kv_cached → paged compressor, others → flash compressor), which may differ
  // from the standard kFlash/kPage bucketing above.
  auto& dsv4_flash = static_cast<DeepSeekV4FlashAttentionMeta&>(*result.flash_meta);

  // Find the q_seq_len==1 paged bucket for the paged compressor path.
  DeepSeekV4PagedAttentionMeta* dsv4_paged = nullptr;
  for (auto& pi : result.page_metas) {
    if (pi->q_seq_len == 1) {
      dsv4_paged = static_cast<DeepSeekV4PagedAttentionMeta*>(pi.get());
      break;
    }
  }

  if (dsv4_paged) {
    PrepareCompressor(forward_reqs, dsv4_shared.compressor, dsv4_flash.compressor, dsv4_paged->compressor,
                      config_.context);
  } else {
    // Pure prefill batch: no q_seq_len==1 decode requests; sink paged output into a temporary.
    DeepSeekV4PagedAttentionMeta tmp_paged;
    PrepareCompressor(forward_reqs, dsv4_shared.compressor, dsv4_flash.compressor, tmp_paged.compressor,
                      config_.context);
  }

  return result;
}

std::unique_ptr<FlashAttentionMetaBuilder> DeepSeekV4AttentionMetaCreator::CreateFlashBuilder(
    const AttentionBuilderConfig& config) {
  return std::make_unique<DeepSeekV4FlashAttentionMetaBuilder>(config);
}

std::unique_ptr<PagedAttentionMetaBuilder> DeepSeekV4AttentionMetaCreator::CreatePagedBuilder(
    const AttentionBuilderConfig& config) {
  return std::make_unique<DeepSeekV4PagedAttentionMetaBuilder>(config);
}

void DeepSeekV4AttentionMetaCreator::WireInflightResources(InflightResourceManager* mgr,
                                                           SharedAttentionMeta* shared_meta) {
  if (!mgr || !shared_meta) {
    return;
  }
  // Creator guarantees shared_meta is DeepSeekV4SharedAttentionMeta (created by
  // CreateSharedAttentionMeta above), so static_cast is safe here.
  auto* dsv4 = static_cast<DeepSeekV4SharedAttentionMeta*>(shared_meta);
  dsv4->compressor.slot_resource_ = mgr->GetTypedResource<CompressorSlotResource>("compressor_slot");

  // pd_v2 (DeepSeek-V4) c1 惰性注册：把 c128 compressor-state 池注册到本进程的 executor
  // 连接器。该 buffer (c128_state_buffer) 位于 model 的 ModelInput 上，在
  // create_block_manager 阶段尚未分配（不同于主 KV / SWA 池），故在此 Load 后一次性 hook
  // 注册。pd_v2 未启用 (connector 为空) 或模型无 c128 层 (buffer 空) 时 no-op。
  // 寻址：某请求的 c128 状态位于 base + decode_slot_id * slot_stride_bytes，其中
  //   slot_stride_bytes = total_bytes / slot_pool_capacity (= c128_slot_num * layout_size)。
  // TODO(winminkong): FastPathController 双 ModelInput 时每个 shared_meta 各有独立 c128_state_buffer，
  // 本期 c128 传输假设单 ModelInput；若二次注册的 base 不同会覆盖，dual-path + pd_v2 c128
  // 需后续单独支持（此处仅注册，warn 留待引入 dual-path 时处理）。
  if (auto* connector = pd_v2::GetLocalExecutorPdV2Connector(); connector != nullptr) {
    Tensor& c128_buf = dsv4->compressor.c128_state_buffer;
    const size_t total_bytes = c128_buf.GetTotalBytes();
    const size_t slot_pool_capacity = c128_buf.shape.empty() ? 0 : c128_buf.shape[0];
    if (total_bytes > 0 && slot_pool_capacity > 0) {
      void* base = c128_buf.GetPtr<void>();
      const size_t slot_stride_bytes = total_bytes / slot_pool_capacity;
      Status s = connector->RegisterC128StatePool(base, total_bytes, slot_stride_bytes, slot_pool_capacity);
      if (!s.OK()) {
        KLLM_LOG_ERROR << "pd_v2 RegisterC128StatePool failed: " << s.GetMessage();
      } else {
        KLLM_LOG_INFO << "pd_v2 RegisterC128StatePool: base=" << base << " total_bytes=" << total_bytes
                      << " slot_stride_bytes=" << slot_stride_bytes << " slot_pool_capacity=" << slot_pool_capacity;
      }
    }

    // 平行注册 c4_state / c4_indexer_state 池（与 c128 同构，slot 复用同一
    // decode_compressor_slot_id；stride 各自独立，= total_bytes / slot_pool_capacity）。
    Tensor& c4_buf = dsv4->compressor.c4_state_buffer;
    const size_t c4_total_bytes = c4_buf.GetTotalBytes();
    const size_t c4_slot_pool_capacity = c4_buf.shape.empty() ? 0 : c4_buf.shape[0];
    if (c4_total_bytes > 0 && c4_slot_pool_capacity > 0) {
      void* base = c4_buf.GetPtr<void>();
      const size_t slot_stride_bytes = c4_total_bytes / c4_slot_pool_capacity;
      Status s = connector->RegisterC4StatePool(base, c4_total_bytes, slot_stride_bytes, c4_slot_pool_capacity);
      if (!s.OK()) {
        KLLM_LOG_ERROR << "pd_v2 RegisterC4StatePool failed: " << s.GetMessage();
      } else {
        KLLM_LOG_INFO << "pd_v2 RegisterC4StatePool: base=" << base << " total_bytes=" << c4_total_bytes
                      << " slot_stride_bytes=" << slot_stride_bytes
                      << " slot_pool_capacity=" << c4_slot_pool_capacity;
      }
    }

    Tensor& c4_indexer_buf = dsv4->compressor.c4_indexer_state_buffer;
    const size_t c4i_total_bytes = c4_indexer_buf.GetTotalBytes();
    const size_t c4i_slot_pool_capacity = c4_indexer_buf.shape.empty() ? 0 : c4_indexer_buf.shape[0];
    if (c4i_total_bytes > 0 && c4i_slot_pool_capacity > 0) {
      void* base = c4_indexer_buf.GetPtr<void>();
      const size_t slot_stride_bytes = c4i_total_bytes / c4i_slot_pool_capacity;
      Status s =
          connector->RegisterC4IndexerStatePool(base, c4i_total_bytes, slot_stride_bytes, c4i_slot_pool_capacity);
      if (!s.OK()) {
        KLLM_LOG_ERROR << "pd_v2 RegisterC4IndexerStatePool failed: " << s.GetMessage();
      } else {
        KLLM_LOG_INFO << "pd_v2 RegisterC4IndexerStatePool: base=" << base << " total_bytes=" << c4i_total_bytes
                      << " slot_stride_bytes=" << slot_stride_bytes
                      << " slot_pool_capacity=" << c4i_slot_pool_capacity;
      }
    }
  }
}

}  // namespace ksana_llm
