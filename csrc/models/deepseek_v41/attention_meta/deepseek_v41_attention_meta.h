/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "models/base/attention_meta/attention_meta.h"
#include "models/base/attention_meta/attention_meta_builder.h"
#include "models/base/attention_meta/indexer_attention_meta.h"
#include "models/base/attention_meta/indexer_shared_attention_meta.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail.h"
#include "runtime/forward_request.h"
#include "utils/status.h"

namespace ksana_llm {

// Forward declarations.
class CompressorSlotResource;
struct DeepSeekV41TailAttentionMetadata;

// V4.1 compressor (ratio 1/2) shared tensors and pool state.
struct CompressorV41SharedAttentionMeta {
  // Pre-allocated shared backing tensors (per-batch views are sliced from these)
  Tensor positions_tensor;   // [max_token_num] cumulative token position
  Tensor indices_tensor;     // [max_token_num] flat ring slot: slot_id * c2_layer_num_on_node
  Tensor c1_out_loc_tensor;  // [max_token_num] ratio-1 store slot (every token)
  Tensor c2_out_loc_tensor;  // [max_token_num] ratio-2 store slot (-1 on even positions)

  // INT64 mirrors of the three tensors above, plus the flat pair-ring cell.
  //
  // The Kunlun compressor ops take int64 positions/slots, and their ratio-2 state ring wants the
  // ring cell directly (`state_slot = indices * c2_slot_num + position % c2_slot_num`). Building
  // these alongside the int32 originals keeps the per-forward conversion out of the layers, and
  // the CUDA path simply never reads them.
  Tensor positions_i64_tensor;      // [max_token_num] int64, absolute position
  Tensor positions_minus1_i64_tensor;  // [max_token_num] int64, position - 1 (ratio-2 group base)
  Tensor state_slot_i64_tensor;     // [max_token_num] int64, pair-ring cell
  Tensor c1_out_loc_i64_tensor;     // [max_token_num] int64
  Tensor c2_out_loc_i64_tensor;     // [max_token_num] int64

  // Request geometry of one phase's token range, for the ratio-2 pair ring: a token pair may
  // straddle two chunks, and the Kunlun pooling op needs the request boundaries and the
  // token -> request map to find the parked half.
  Tensor query_start_loc_tensor;  // [max_batch_size + 1] int32
  Tensor token_to_req_tensor;     // [max_token_num] int32

  // Pair-ring state pool for ratio-2 layers:
  // [slot_pool_capacity, c2_slot_num, block_cache_size].
  Tensor state_ring_buffer;
  // Per-layer state base into state_ring_buffer (HOST, INT64, [layer_num_on_node]).
  Tensor layer_c2_state_ptr_tensor;
  bool layer_state_ptr_initialized = false;

  // Configuration fields (set by Init)
  int c2_layer_num_on_node = 0;
  int c2_slot_num = 2;
  int block_token_num = 0;

  // Cached at registration time; reuses the V4 "compressor_slot" pool.
  CompressorSlotResource* slot_resource_ = nullptr;

  // Allocates all tensors and initialises configuration.
  void Init(const RuntimeConfig& runtime_config, int layer_num_on_node, int layer_start_on_node,
            std::shared_ptr<BaseModelCacheLayout> block_cache_layout);
};

// V4.1 MQA attention shared tensors and per-layer SWA pool state.
struct MqaV41SharedAttentionMeta {
  static constexpr size_t kSwaSize = 128;

  // SWA pool pointer table, layout:
  //   slot 0       : device_block_num (int64), filled by ResolveSwaBasePointers
  //   slot 1       : swa_block_size   (int64), filled by Init
  //   slot 2..2+N-1: per-layer SWA base — offsets after Init, absolute pointers after
  //                   ResolveSwaBasePointers (must run once at executor startup)
  Tensor layer_swa_kv_cache_ptr_tensor;  // HOST, INT64, [2 + layer_num_on_node]

  // Per-batch backing tensors.
  Tensor raw_out_loc_tensor;        // DEVICE, INT32, [max_token_num]
  Tensor swa_block_indices_tensor;  // DEVICE, INT32, [max_token_num, kSwaSize]

  // One tile-scheduler pool per compress ratio (1 / 2):
  // One entry per decode q_seq_len bucket [1..threshold], plus one extra for
  // flash (prefill).
  std::vector<Tensor> c1_tile_scheduler_metadatas;
  std::vector<Tensor> c2_tile_scheduler_metadatas;
  Tensor c1_num_splits_tensor;  // DEVICE, INT32, [max_batch_size + 1 + decode_token_num_threshold]
  Tensor c2_num_splits_tensor;  // DEVICE, INT32, [max_batch_size + 1 + decode_token_num_threshold]

  // Scratch tensors for the InvokePrepareDsv4MqaMeta GPU kernel (SWA-only mode).
  Tensor cu_extend_lens_tensor;                 // DEVICE, INT32, [max_batch_size + 1]
  Tensor cu_prefix_lens_tensor;                 // DEVICE, INT32, [max_batch_size + 1]
  Tensor swa_prefix_tail_block_indices_tensor;  // DEVICE, INT32, [max_batch_size, kSwaSize]
  std::vector<int> cu_extend_lens_host;
  std::vector<int> cu_prefix_lens_host;
  std::vector<int> swa_prefix_tail_block_indices_host;

  // Configuration (set by Init, read-only during Prepare*)
  int layer_num_on_node = 0;
  int swa_block_size = 0;
  int block_token_num = 0;
  bool layer_kv_cache_ptr_initialized = false;

  // Allocates all tensors and initialises configuration. No-op when dsv41_attn is nullptr.
  void Init(const RuntimeConfig& runtime_config, int layer_num_on_node_param, int rank,
            std::shared_ptr<BaseModelCacheLayout> block_cache_layout);

  // Resets shared tensor write cursors before each batch.
  void ResetCursor();

  // Resolves SWA pool base addresses eagerly.
  Status ResolveSwaBasePointers(const void* pool_base, int64_t pool_block_num);
};

// V4.1 compressor per-batch attention input tensors.
struct CompressorV41AttentionMeta {
  // Requests handled by this path (flash or paged) for this dp group.
  std::vector<const ForwardRequest*> dp_reqs;

  // Total input token count for this path.
  size_t dp_tokens = 0;

  // Tensor views of the shared backing tensors
  Tensor positions_tensor;
  Tensor indices_tensor;
  Tensor c1_out_loc_tensor;
  Tensor c2_out_loc_tensor;
  Tensor positions_i64_tensor;
  Tensor positions_minus1_i64_tensor;
  Tensor state_slot_i64_tensor;
  Tensor c1_out_loc_i64_tensor;
  Tensor c2_out_loc_i64_tensor;
  Tensor query_start_loc_tensor;
  Tensor token_to_req_tensor;

  // Persistent host staging vectors (must outlive async H2D memcpy)
  std::vector<int> positions_host;
  std::vector<int> indices_host;
  std::vector<int> c1_out_loc_host;
  std::vector<int> c2_out_loc_host;
  std::vector<int64_t> positions_i64_host;
  std::vector<int64_t> positions_minus1_i64_host;
  std::vector<int64_t> state_slot_i64_host;
  std::vector<int64_t> c1_out_loc_i64_host;
  std::vector<int64_t> c2_out_loc_i64_host;
  std::vector<int32_t> query_start_loc_host;
  std::vector<int32_t> token_to_req_host;

  void Reset() {
    dp_reqs.clear();
    dp_tokens = 0;
    positions_host.clear();
    indices_host.clear();
    c1_out_loc_host.clear();
    c2_out_loc_host.clear();
    positions_i64_host.clear();
    positions_minus1_i64_host.clear();
    state_slot_i64_host.clear();
    c1_out_loc_i64_host.clear();
    c2_out_loc_i64_host.clear();
    query_start_loc_host.clear();
    token_to_req_host.clear();
  }
};

// V4.1 MQA per-batch attention input tensors.
// Each tensor is a view sliced from MqaV41SharedAttentionMeta's backing tensors.
struct MqaV41AttentionMeta {
  bool noncausal = false;
  // Tensor views of the shared backing tensors
  Tensor raw_out_loc_tensor;
  Tensor swa_block_indices_tensor;

  // tile_scheduler_metadata & num_splits sliced from the shared pool per batch
  Tensor c1_tile_scheduler_metadata;
  Tensor c2_tile_scheduler_metadata;
  Tensor c1_num_splits;
  Tensor c2_num_splits;

  // Persistent host staging vector (must outlive async H2D memcpy)
  std::vector<int> raw_out_loc_host;

  // This batch's request geometry, cumulative and [batch + 1]: the extend (query) lengths and the
  // prefix lengths. A backend that builds its own window index rows from the request layout — the
  // Kunlun SWA layer — needs them; the CUDA path consumes `swa_block_indices` and ignores them.
  // Kept per meta rather than in the shared struct: the shared host vectors are reused by every
  // builder call of a step, so they only hold the request list of the last one.
  std::vector<int32_t> host_q_lods;
  std::vector<int32_t> host_prefix_lods;

  // Each request's prefix tail as pool rows, `kSwaSize` entries per request, entry m naming the
  // pool row of prefix position `prefix_len - (kSwaSize - 1) + m`, or
  // `prefix_len - kSwaSize + m` for noncausal attention (and -1 before the sequence
  // starts). The same per-meta argument applies: the shared vector is overwritten by the next
  // builder call of the step.
  std::vector<int32_t> host_prefix_tail_rows;

  void Reset() {
    noncausal = false;
    raw_out_loc_host.clear();
    host_q_lods.clear();
    host_prefix_lods.clear();
    host_prefix_tail_rows.clear();
  }
};

// DeepSeekV4.1-specific shared attention tensors (standard + MLA + DSA + c1/c2 indexer +
// compressor + MQA).
struct DeepSeekV41SharedAttentionMeta : public StandardSharedAttentionMeta {
  MLASharedAttentionMeta mla;
  DSASharedAttentionMeta dsa;
  IndexerSharedAttentionMeta c1_indexer;
  IndexerSharedAttentionMeta c2_indexer;
  CompressorV41SharedAttentionMeta compressor_v41;
  MqaV41SharedAttentionMeta mqa_v41;
  std::unique_ptr<DeepSeekV41TailAttentionMetadata> late_layer_tail;
  int published_topk_ratio = -1;

  ~DeepSeekV41SharedAttentionMeta() override;

  MLASharedAttentionMeta* GetMLA() override { return &mla; }
  const MLASharedAttentionMeta* GetMLA() const override { return &mla; }
  DSASharedAttentionMeta* GetDSA() override { return &dsa; }
  const DSASharedAttentionMeta* GetDSA() const override { return &dsa; }
  IndexerSharedAttentionMeta* GetIndexer() override { return &c1_indexer; }
  const IndexerSharedAttentionMeta* GetIndexer() const override { return &c1_indexer; }
  MqaV41SharedAttentionMeta* GetMqaV41() override { return &mqa_v41; }
  const MqaV41SharedAttentionMeta* GetMqaV41() const override { return &mqa_v41; }
};

// DeepSeekV4.1-specific flash (prefill) attention input.
struct DeepSeekV41FlashAttentionMeta : public FlashAttentionMeta {
  MLAAttentionMeta mla;
  DSAAttentionMeta dsa;
  IndexerAttentionMeta c1_indexer;
  IndexerAttentionMeta c2_indexer;
  CompressorV41AttentionMeta compressor_v41;
  MqaV41AttentionMeta mqa_v41;

  MLAAttentionMeta* GetMLA() override { return &mla; }
  const MLAAttentionMeta* GetMLA() const override { return &mla; }
  DSAAttentionMeta* GetDSA() override { return &dsa; }
  const DSAAttentionMeta* GetDSA() const override { return &dsa; }
  IndexerAttentionMeta* GetIndexer() override { return &c1_indexer; }
  const IndexerAttentionMeta* GetIndexer() const override { return &c1_indexer; }
};

// DeepSeekV4.1-specific paged (decode) attention input.
struct DeepSeekV41PagedAttentionMeta : public PagedAttentionMeta {
  MLAAttentionMeta mla;
  DSAAttentionMeta dsa;
  IndexerAttentionMeta c1_indexer;
  IndexerAttentionMeta c2_indexer;
  CompressorV41AttentionMeta compressor_v41;
  MqaV41AttentionMeta mqa_v41;

  MLAAttentionMeta* GetMLA() override { return &mla; }
  const MLAAttentionMeta* GetMLA() const override { return &mla; }
  DSAAttentionMeta* GetDSA() override { return &dsa; }
  const DSAAttentionMeta* GetDSA() const override { return &dsa; }
  IndexerAttentionMeta* GetIndexer() override { return &c1_indexer; }
  const IndexerAttentionMeta* GetIndexer() const override { return &c1_indexer; }
};

// Independent query storage; the source's compressed cache and block table remain shared.
struct DeepSeekV41TailAttentionMetadata {
  LateLayerTailLayout layout;
  LateLayerMixedLayout mixed_layout;
  std::vector<int32_t> raw_out_loc_host;
  std::unique_ptr<DeepSeekV41SharedAttentionMeta> shared;
  std::unique_ptr<FlashAttentionMeta> flash;
  Tensor token_indices;
  Tensor input_ids;
  Tensor topk_indices;
  std::vector<int32_t> token_indices_host;
  std::vector<int32_t> input_ids_host;
  std::vector<int64_t> positions_host;
  std::vector<int64_t> rotary_mask_host;
  std::vector<int32_t> swa_indices_host;
  bool prepared = false;
  bool source_rows_ready = false;
  size_t full_tokens = 0;
  size_t total_prefix_tokens = 0;
  size_t token_capacity = 0;
  size_t batch_capacity = 0;
  Event ready_event{};
  bool event_initialized = false;

  ~DeepSeekV41TailAttentionMetadata();
  void Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config,
            const DeepSeekV41SharedAttentionMeta& full_shared);
  Status Build(const DeepSeekV41FlashAttentionMeta& full_flash, const DeepSeekV41SharedAttentionMeta& full_shared,
               const RuntimeConfig& runtime_config, Stream& h2d_stream,
               const std::vector<std::unique_ptr<PagedAttentionMeta>>* pages = nullptr);
  // Must run after the source layers, on their compute stream, before the first tail reader.
  Status GatherSourceRows(const Tensor& full_topk, const DeepSeekV41SharedAttentionMeta& full_shared,
                          Stream& compute_stream);
  void RestoreRows(Tensor& rows, const Tensor& full_view, Tensor& workspace, Stream& compute_stream) const;
  void Reset();
};

}  // namespace ksana_llm
