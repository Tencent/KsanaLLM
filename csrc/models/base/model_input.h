/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "configure/environment.h"
#include "models/base/attention_meta/attention_meta.h"
#include "models/base/attention_meta/attention_meta_creator.h"
#include "models/base/attention_meta/flash_attention_meta_builder.h"
#include "models/base/attention_meta/paged_attention_meta_builder.h"
#include "models/base/base_model.h"
#include "runtime/forward_request.h"
#include "runtime/infer_stage.h"
#include "utils/tensor.h"

namespace ksana_llm {

// 插件给出的多模态下标是整段请求上的绝对位置。本次 forward 只算 [win_begin, win_end)：
// win_begin 是已缓存长度（prefix 命中或上一块 split fuse），win_end 是本块 forwarding_tokens 长度。
// 与窗口不相交的段丢弃；相交时只保留窗口内那一截，dst_token 相对 win_begin。
struct RefitTailSlice {
  bool drop = true;
  size_t dst_token = 0;
  size_t src_token = 0;
  size_t keep_tokens = 0;
};

inline RefitTailSlice ClipRefitToTail(int64_t abs_pos, size_t emb_tokens, size_t win_begin, size_t win_end) {
  RefitTailSlice slice;
  if (abs_pos < 0 || emb_tokens == 0 || win_end <= win_begin) {
    return slice;
  }
  const size_t abs_start = static_cast<size_t>(abs_pos);
  const size_t abs_end = abs_start + emb_tokens;
  if (abs_end <= win_begin || abs_start >= win_end) {
    return slice;
  }
  const size_t keep_begin = abs_start < win_begin ? win_begin : abs_start;
  const size_t keep_end = abs_end < win_end ? abs_end : win_end;
  slice.drop = false;
  slice.src_token = keep_begin - abs_start;
  slice.dst_token = keep_begin - win_begin;
  slice.keep_tokens = keep_end - keep_begin;
  return slice;
}

// 视觉请求首块（无缓存）只取本块 token 对应的 3 行/token mrope 位置，不拷整段。
inline size_t FirstChunkMRopeElems(size_t tensor_elems, size_t chunk_tokens, size_t pos_factor) {
  const size_t chunk_elems = chunk_tokens * pos_factor;
  return tensor_elems < chunk_elems ? tensor_elems : chunk_elems;
}

// 与 python/ksana_plugin/mm_prefix_cache.py 的 MM_PAD_SHIFT_VALUE 一致。
constexpr int kMmPrefixPadShift = 1 << 30;

// prefix cache 写入的图像 pad 都落在 [2^30, 2^31) 。真实词表小于这个起点。
inline bool IsMmPrefixPadId(int token_id) { return token_id >= kMmPrefixPadShift; }

// 多模态 prefix cache 的 pad id 在词表外。embedding 查表前必须夹回词表内。
// image_token_id >= 0 时，pad 夹回图像占位，供 V4.1 MoE 识别视觉 bias；其它越界仍夹到词表末位。
// vocab_size==0 表示配置未就绪，不夹，避免把全部 id 收成 -1。
inline int ClampEmbeddingTokenId(int token_id, uint32_t vocab_size, int image_token_id = -1) {
  if (vocab_size == 0 || vocab_size > static_cast<uint32_t>(INT32_MAX)) {
    return token_id;
  }
  if (static_cast<int64_t>(token_id) >= static_cast<int64_t>(vocab_size)) {
    if (image_token_id >= 0 && IsMmPrefixPadId(token_id) &&
        static_cast<int64_t>(image_token_id) < static_cast<int64_t>(vocab_size)) {
      return image_token_id;
    }
    return static_cast<int>(vocab_size) - 1;
  }
  return token_id;
}

// Forward declaration for gather index builder injection
class GatherIndexBuilderInterface;

// Convert input ids to expected format.
class ModelInput {
 public:
  // Select the creator before allocating attention metadata.
  using AttentionMetaCreatorFactory =
      std::function<std::unique_ptr<AttentionMetaCreator>(const AttentionMetaCreator::Config&)>;

  ModelInput(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context,
             std::shared_ptr<BaseModelCacheLayout> block_cache_layout,
             const AttentionMetaCreatorFactory& creator_factory = {}, bool is_speculative_draft = false);
  // Standalone auxiliary-model path. Explicit configs bypass the process-wide
  // target model/runtime/pipeline singletons while retaining shared request
  // and allocator metadata.
  ModelInput(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context,
             std::shared_ptr<BaseModelCacheLayout> block_cache_layout, const BaseModelConfig& base_cfg,
             const PipelineConfig& pipeline_config);
  ~ModelInput();

  bool TracksInputConsumption() const { return track_input_consumption_; }

  // Keep this slot's staging and metadata intact until its own compute consumers finish.
  class ConsumptionGuard {
   public:
    ConsumptionGuard(ModelInput& input, Stream& stream);
    ~ConsumptionGuard();
    ConsumptionGuard(const ConsumptionGuard&) = delete;
    ConsumptionGuard& operator=(const ConsumptionGuard&) = delete;

   private:
    ModelInput& input_;
    Stream& stream_;
  };

  // Parse forward request into model input tensors.
  void ParseFromRequests(const std::vector<ForwardRequest>& forward_reqs, const RunMode run_mode = RunMode::kMain);

  // Returns this rank's start in the routed batch layout.
  size_t GetAttnDpGroupOffset() const;

  // H2D decode rotary pos onto graph_rotary_pos_buf on the H2D stream (not captured AddOne).
  // 非昆仑空实现。
  void UploadDecodeRotaryPos(const std::vector<ForwardRequest>& forward_reqs);

  // Propagate graph capture state to attention meta builders.
  void SetGraphCapturing(bool capturing);

  // build-ahead: 指定本 step 使用的 ModelInput slot，H2D 走对应 slot stream。
  void SetParseSlot(size_t slot) { parse_slot_ = slot; }

  // Propagate inflight resource manager to CompressorSharedAttentionMeta (DSv4-specific;
  // no-op for other models). Called from ForwardingContext::SetInflightResourceManager.
  void SetInflightResourceManager(InflightResourceManager* mgr);

  // Inject an external gather index builder (owned by MtpDecoder or Eagle3Decoder).
  // When non-null, PrepareMainForwardGather / PrepareDraftGatherIndices delegate to this builder.
  void SetExternalGatherIdxBuilder(GatherIndexBuilderInterface* builder) { external_gather_idx_builder_ = builder; }

  // Return the currently injected external gather index builder (nullptr if none).
  // Used by speculative decoders to temporarily detach the builder around calls that would otherwise
  // trigger an unwanted UpdateMainForward (see ExecuteForward).
  GatherIndexBuilderInterface* GetExternalGatherIdxBuilder() const { return external_gather_idx_builder_; }

  // Return the external builder's gather index tensor.
  // The builder must be injected via SetExternalGatherIdxBuilder before calling this method.
  // Called by MTP layers (DeepSeekV4MtpLayer, GLM4MoE) via forwarding_context.GetModelInput().
  Tensor* GetEffectiveNextNGatherIdxTensor();

  // Build draft gather indices from external builder state. Shared by MTP and EAGLE3 kNextN.
  void PrepareDraftGatherIndices(const std::vector<ForwardRequest>& forward_reqs);

 private:
  ModelInput(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context,
             std::shared_ptr<BaseModelCacheLayout> block_cache_layout,
             const AttentionMetaCreatorFactory& creator_factory, bool is_speculative_draft,
             const BaseModelConfig* explicit_base_cfg, const PipelineConfig& explicit_pipeline_config);
  void PrepareInputRefit(const std::vector<ForwardRequest>& forward_reqs);
  void PrepareVLInputRefit(const std::vector<ForwardRequest>& forward_reqs);
  void CreateVLTensors();
  void PrepareVLRequest(const std::vector<ForwardRequest>& forward_reqs);
  void PrepareCutoffLayer(const std::vector<ForwardRequest>& forward_reqs);
  void PrepareMainForwardGather(const std::vector<ForwardRequest>& forward_reqs);

  // Prepare MRope position for qwen2_vl
  void PrepareMRopePos(const std::vector<ForwardRequest>& forward_reqs);
  // Prepare XDRope position for arc_hunyuan_video
  void PrepareXDRopePos(const std::vector<ForwardRequest>& forward_reqs);
  // Prepare DeepStack injection data for qwen3_vl
  void PrepareDeepstack(const std::vector<ForwardRequest>& forward_reqs);

#ifdef ENABLE_CUDA
  template <typename T>
  void PrepareImgMask(size_t pos_num);

  void PrepareCudagraphParams(const std::vector<ForwardRequest>& forward_reqs);
#endif

#if defined(ENABLE_ACL) || defined(ENABLE_KUNLUN)
  // Must be called inside ParseFromRequests; depends on dp_total_prefix_len set there.
  void PrepareATBKVCache(const std::vector<ForwardRequest>& forward_reqs, bool is_multi_token_forward);
  // Prepare draft model meta.
  void PrepareATBDraftKVCache(const std::vector<ForwardRequest>& forward_reqs, bool is_multi_token_forward);
  bool PrepareMixedDecodeBlockTable(const std::vector<ForwardRequest>& forward_reqs, size_t& max_num_blocks_per_query);
#  ifdef ENABLE_KUNLUN
  void PrepareCachedFlashBlockTable(const std::vector<ForwardRequest>& forward_reqs);
#  endif

  // Single source of truth for the ATB per-token slot convention.
  size_t BuildPerTokenSlotRows(const ForwardRequest& req, const std::vector<int32_t>& pages, size_t block_token_num,
                               size_t num_layers, size_t layer_stride, size_t token_begin, size_t offset, int32_t* out);
#endif

 public:
  // This step's forward mode, set by the most recent ParseFromRequests call. Dsv4Mqa::Forward
  // reads this to tell a DSpark (noncausal) decode pass apart from an ordinary/kNextN (causal)
  // one -- DeepSeekV4DecoderLayer::Forward and DeepSeekV4DSparkLayer::Forward both call into the
  // SAME Dsv4Mqa instance for dspark_target_layer_ids layers (DSpark reuses the main decoder
  // layer's attention module), neither threading run_mode through their own Forward() signature,
  // so this is the only place left to recover it.
  RunMode run_mode = RunMode::kMain;

  // Draft-loop IndexShare. ParseFromRequests resets this to -1. The MTP loop then sets the
  // step: 0 computes indexer top-k and keeps each request's last query row; later steps reuse
  // that row and skip the indexer. Request ids are in the same order as input_offset_list.
  int nextn_index_share_step = -1;
  std::vector<int64_t> nextn_index_share_req_ids;

  // The input batch size.
  size_t batch_size = 0;
  size_t dp_batch_size = 0;

  // Number of dp tokens in context/decode phase
  size_t dp_context_tokens = 0;
  size_t dp_decode_tokens = 0;

  // Number of kv cache blocks in context/decode phase
  size_t context_kv_cache_block_num = 0;
  size_t decode_kv_cache_block_num = 0;

  // Number of requests who are forwarding multi-tokens in this step.
  size_t multi_token_request_num = 0;
  size_t dp_multi_token_request_num = 0;

  // Number of requests who are forwarding single-token in this step.
  size_t single_token_request_num = 0;
  size_t dp_single_token_request_num = 0;

  // The max tokens.
  // *_max_tokens are the per-request FULL length (prefix + new, = forwarding_tokens->size()) max.
  // In the flash/decode total_len=prefix_len+q_len decomposition this is the max of total_len.
  size_t multi_token_request_max_tokens = 0;
  size_t single_token_request_max_tokens = 0;
  size_t dp_multi_token_request_max_tokens = 0;
  size_t dp_single_token_request_max_tokens = 0;

  // The total dp prefix length.
  size_t dp_total_prefix_len = 0;

  // Three flash(prefill)-request maxima over the dp group, forming the total_len = prefix_len + q_len
  // triplet (max of each term, NOT termwise-decomposable: max(total) != max(prefix) + max(q)):
  //   dp_multi_token_request_max_tokens        = max total_len (prefix + new)  [shape[8]]
  //   dp_multi_token_request_max_prefix_tokens = max prefix_len (skip)         [shape[13]]
  //   dp_multi_token_request_max_new_tokens    = max q_len (new tokens)        [shape[14]]
  // Consumed as xfa max_seq_* hints: flash/flash_mla self-attn max_seq_q/kv = max_new_tokens;
  // flash extend max_seq_kv = max_tokens; flash_mla chunk cross-attn prefix side = max_prefix_tokens.
  size_t dp_multi_token_request_max_prefix_tokens = 0;
  size_t dp_multi_token_request_max_new_tokens = 0;

  // current request batchsize matches cudagraph catpure range
  bool is_cudagraph_batchsize_matched = false;

  // Whether the current batch concerns the request_target
  bool has_request_target = false;

  // For cutoff layer
  int cutoff_layer = 0;

  // Whether to use kv cache.
  bool use_cache = true;

  std::vector<size_t> dp_input_prefix_list_uint64;
  std::vector<size_t> input_offset_list_uint64;
  std::vector<size_t> input_prefix_list_uint64;

  std::vector<int> input_ids_cpu;

  // The infer stage, context decode or decode.
  InferStage infer_stage;

  // The input ids, int32
  Tensor input_ids;

  // 本步 batch 的 (req_id, last_token_offset) 配对 tensor（int64，容量 2 * max_batch_size）。
  // ReplaceLastTokenKernel 作查询键，WriteRingKernel 取 req_id（offset 部分忽略）。
  // 慢路径不 launch 读它的 kernel，但 PrepareInputIds 仍 fill 一次 H2D 以简化分支。
  Tensor cur_batch_pairs_tensor;

  // The ids offset tensor, uint64
  Tensor input_offset_uint64_tensor;
  Tensor dp_input_offset_uint64_host;
  Tensor dp_input_offset_uint64_tensor;

  // The input's prefix length
  Tensor input_prefix_uint64_tensor;
  Tensor dp_input_prefix_uint64_tensor;

  Tensor dp_prefill_q_offset_uint64_host;
  Tensor dp_prefill_q_offset_uint64_tensor;

#ifdef ENABLE_KUNLUN
  size_t mtp_hidden_row_offset = 0;  // GLM main stage spans; the independent draft slot stays packed from row 0.

  // Kunlun-specific int32 tensors for xfa VectorParam (qlod/kvlod/prefix_kvlod).
  // device tensors are packed into input_pack_device_ (see BindInputPackDeviceViews).
  // host tensors are standalone LOCATION_HOST (directly consumed by layer ForwardT).
  Tensor dp_prefill_q_offset_int32_tensor;       // device: qlod
  Tensor dp_prefill_q_offset_int32_host_tensor;  // host: qlod

  Tensor dp_input_offset_int32_tensor;       // device: kvlod
  Tensor dp_input_offset_int32_host_tensor;  // host: kvlod

  Tensor dp_input_prefix_int32_tensor;       // device: prefix_kvlod (packed into input_pack_device_)
  Tensor dp_input_prefix_int32_host_tensor;  // host: prefix_kvlod [0, prefix_len_0, ...]
#endif
#ifdef ENABLE_DCU
  // Stable per-input-slot offsets reused by eager attention in each PIECEWISE segment.
  Tensor graph_dp_prefill_cu_seqlens_int32_tensor;
  bool use_precomputed_dense_cu_seqlens = false;
#endif

  // The 3-dimentional index position for multimodal rotarty embedding.
  Tensor dp_mrotary_embedding_pos;
  // The 4-dimentional index position for xd rotarty embedding.
  Tensor dp_xdrotary_embedding_pos;

  // Record which logits in the output of all tokens need to be extracted for subsequent sampling calculations
  // Due to the presence of logits_custom_length and speculative_decoding, a single request may require extracting more
  // than one logit. In the standard case, only the last logit of each request needs to be retrieved
  Tensor logits_idx_uint64_tensor;
  // Host mirror used to compose prompt-score rows with the batch-shared mapping.
  std::vector<size_t> prompt_score_logits_idx_list;

  // Index mapping for batch shared
  // When multiple requests within a batch share the same prefix, their computation can be reused
  // Example: req 1 is [a,b,c], req 2 is [a,b,d], prefix [a,b] can be shared
  // shared_idx_from_full: shared-position → full-position index map.
  //   For each position in the shared (de-duplicated) token sequence, stores the
  //   corresponding index in the full (padded) input sequence.
  //   Size = number of non-shared tokens. Values ∈ [0, full_seq_len).
  //   Example: [0,1,2,5]
  std::vector<int> shared_idx_from_full;
  // full_idx_from_shared: full-position → shared-position index map.
  //   For each position in the full input sequence, stores the corresponding
  //   index in the shared (de-duplicated) token sequence.
  //   Size = total token count (shared + non-shared). Values ∈ [0, shared_seq_len).
  //   Example: [0,1,2,0,1,3]
  std::vector<int> full_idx_from_shared;
  Tensor shared_idx_from_full_tensor;
  Tensor full_idx_from_shared_tensor;

  // Whether batch shared (intra-batch prefix de-duplication) is active for the current step.
  // Batch shared is active iff the shared (de-duplicated) sequence is shorter than the full
  // (padded) sequence, i.e. shared_idx_from_full.size() != full_idx_from_shared.size().
  bool IsBatchSharedActive() const { return shared_idx_from_full.size() != full_idx_from_shared.size(); }

  // Tensors to hold pairs(pos, data_length) and embeddings ptr of positions for input_refit on the CPU.
  struct {
    Tensor pos_tensor;
    std::vector<Tensor> emb_tensors;
  } cpu_input_refit_tensor;

  // DeepStack injection data for Qwen3-VL prefill.
  // GPU buffers are pre-allocated at construction to avoid runtime OOM.
  struct DeepstackData {
    bool active = false;
    int num_layers = 0;
    // Per-segment descriptor for scatter-add.
    struct Segment {
      int batch_pos;     // absolute token position in the batched residual buffer
      int embed_offset;  // row offset in the per-layer embed tensor
      int length;        // number of visual tokens in this segment
    };
    std::vector<Segment> segments;
    // Pre-allocated GPU embed tensors, one per deepstack layer.
    // Shape: [max_step_token_num, hidden_size]. Actual valid rows per batch <= max_step_token_num.
    std::vector<Tensor> layer_embeds;
    // Maps text decoder layer index to deepstack embed index for O(1) lookup during Forward.
    std::unordered_map<int, int> layer_to_deepstack_idx;

    // Reset per-batch metadata. Preserves pre-allocated layer_embeds and num_layers.
    void Reset() {
      active = false;
      segments.clear();
      layer_to_deepstack_idx.clear();
    }
  } deepstack_data;

  // IXC model use PLoRA
  bool is_mask = false;
  Tensor im_mask;

  Event kvcache_offset_event;
  Event rotary_embedding_event;
  Event input_ids_event;
  // PrepareATBKVCache 完成时 record。未 record 的后端不要 wait（默认 false）。
  Event h2d_atb_event;
#ifdef ENABLE_KUNLUN
  // Graph replay must see the paged attention/kpool H2D metas even when the
  // ATB pack uses compute-stream AddOne and does not arm h2d_atb_event.
  Event graph_meta_h2d_event;
#endif
  bool h2d_atb_wait_h2d_stream_ = false;
  bool input_ids_wait_h2d_stream_ = true;
  // Reset to false at the top of UploadDecodeRotaryPos each step; set only after the rotary H2D is actually submitted.
  // WaitGraphPrepareEvents waits only when true, avoiding a stale or never-recorded event.
  bool rotary_embedding_wait_h2d_stream_ = false;
  // V4.1 and Kunlun skip the legacy KV list/table upload and its event.
  bool wait_kvcache_offset_event_ = true;
  bool xpu_graph_mode_{false};

#if defined(ENABLE_ACL) || defined(ENABLE_KUNLUN)
  // record all reqs token number on host, shape: [batch_size]
  Tensor context_len_host;
  // device mirror of context_len_host, prepared once per batch in PrepareATBKVCache.
  // The ATB pack context_len slot — one H2D serves both MLA and MHA paged attention decode.
  Tensor context_len_device;
  // valid_batch for xfa MLA paged attention kernel: host-side [0,1,...,batch_size-1] prefix sequence.
  // Prepared once per batch in PrepareATBKVCache together with its device mirror, so the kernel's
  // VectorParam::to_xpu() can skip the per-forward H2D copy (device pointer is pre-populated).
  // shape: [batch_size], dtype int32
  Tensor valid_batch_host;
  Tensor valid_batch_device;
  // Tensor to save kv cache base. detail doc please refer:
  // docs/Technology/kvcache-relationship-between-ascend-atb-and-ksana.md shape: [total_k/v_blocks, block_token_num,
  // kv_head_num, head_dim]
  Tensor k_cache_blocks_base;
  Tensor v_cache_blocks_base;

  // for multi-token forwarding: layers_slot_mapping shape is [num_layers, all_reqs_tokens_num]
  // for single-token forwarding: layers_block_table shape is [num_layers, batch_size]
  // Slot id ABI follows current Kunlun/ATB reshape_and_cache SDK (int32).
  using AtbSlotId = int32_t;
  std::vector<AtbSlotId> layers_slot_mapping_host;
  // 空列 pad：昇腾 -1，昆仑 0（dummy ATB page 0）。只用于填表，不当功能开关。
  int32_t block_table_unused_id_ = -1;
  // 昆仑构造时赋 true。混部 compact decode table、页内 AddOne、h2d_atb_event 各看对应 flag。
  bool compact_mixed_decode_block_table_ = false;
  bool enable_inpage_addone_ = false;
  bool enable_h2d_atb_event_ = false;
  Tensor layers_slot_mapping;

  // Per-layer block-table host staging and device storage.
  // Logical layout: [num_layers, batch_size * max_num_blocks_per_query].
  std::vector<int32_t> layers_block_table_host;
  Tensor layers_block_table;
#  ifdef ENABLE_KUNLUN
  // Cached-extend table follows all DP-local Flash rows, independently of the Page table.
  Tensor layers_flash_block_table;
  std::vector<int32_t> layers_flash_block_table_host;
  size_t flash_max_blocks_per_seq_ = 0;
#  endif
  // Cache signature for skip-if-unchanged: batch_size, full-width stride, global table row,
  // req_id and the shareable block ids (dummy-pad ids excluded where they carry no content).
  // Graph captures the device pointer of layers_block_table, not its contents.
  std::vector<int32_t> block_table_cache_sig_;

  // ── EAGLE3 draft pool ATB inputs (independent from the target tensors: the draft layer runs under
  // kNextN while the target tensors carry kMain semantics; values are draft PAGE ids, one row for
  // the single draft layer). Consumed via use_draft_kv_pool_ routing in modules/basic/{flash,paged}_attention.
  Tensor draft_k_cache_blocks_base;  // shape: [draft_pool_block_num × 2, block_token_num, kv_heads, head_dim]
  Tensor draft_v_cache_blocks_base;
  Tensor draft_layers_slot_mapping;  // shape: [1, max_slot_mapping_dim], int32
  std::vector<AtbSlotId> draft_layers_slot_mapping_host;
  Tensor draft_layers_block_table;  // shape: [1, batch_size × max_num_blocks_per_query], int32
  std::vector<int32_t> draft_layers_block_table_host;
  // Draft MHA geometry (per attn-tp), cached at Init from base_cfg_->eagle3.
  size_t draft_kv_head_num_ = 0;
  size_t draft_size_per_head_ = 0;

  // Previous decode context_len_host. In-page +1 on device when each req grew by 1 and
  // (seq_len-1)%page_size != 0 (new page still H2Ds the ATB pack).
  std::vector<int32_t> decode_seq_len_cache_;

  // Host staging leftover; decode mask H2D now uses StandardSharedAttentionMeta::decode_rotary_mask_ones_device
  // (filled once). Prefill still writes non-ones into the shared rotary_embedding_mask buffer.
  std::vector<int64_t> decode_rotary_mask_ones_;

  // Reusable host staging buffer for PrepareDecodeRotary's rotary positions. On KUNLUN that path no longer
  // does a host-side StreamSynchronize after the H2D (it publishes rotary_embedding_event and lets the
  // consumer StreamWaitEvent on it instead), so the copy's *source* must outlive the enqueue: a function
  // local vector would be freed the instant PrepareDecodeRotary returns, while the DMA may still be in
  // flight. Keeping it as a member also removes a per-step allocation. Safe to overwrite on the next step
  // because the intervening forward has already waited on rotary_embedding_event.
  std::vector<int64_t> decode_rotary_pos_host_;

  // since layer's forward only support Tensor as input (nothing to do with karlluo), such crappy design ignore runtime
  // attribute, so we need a tensor to be attribute.
  // shape: [2]; 0: layers_slot_mapping_dim_1; 1: max_num_blocks_per_query
  Tensor atb_attention_attr;

  // assemble last token index for gather, dtype is int64_t
  Tensor last_token_index_tensor;

  std::vector<void*> kv_cache_ptrs;
  Tensor kv_cache_ptrs_tensor;

  // decode-graph 钉死的缓冲。空列 block_table 用 block_table_unused_id_。
  size_t graph_fixed_max_blocks_per_query_{0};
  Tensor graph_rotary_pos_buf;
#endif

  // Stage-3 PCP: this step's full-sequence rotary positions (int64, one entry per CP-group prefill
  // row), built and uploaded ONCE per step by the model and then shared read-only by every CP
  // attention layer. Without it each of V4.1's 21 CP layers rebuilt the same host vector and
  // re-issued the same H2D. Empty whenever CP did not prepare them.
  Tensor cp_full_rotary_pos;
  std::vector<int64_t> cp_full_rotary_pos_host_;
  // Shared attention tensors, flexible-cache tensors, and lazy-initialized kv-cache pointer state.
  std::unique_ptr<SharedAttentionMeta> shared_attention_meta;

  size_t dp_max_forwarding_tokens = 0;

  // current rank related attention data para group id
  // NOTE(karlluo): for example: machine has 4 GPUs, Attention Data Parallelism is 2, Tensor Parallelism is 2.
  // |----Attn DP Group id 0----|----Attn DP Group id 1----|
  // |     TP 0   |     TP1     |     TP0    |     TP1     |
  // |     GPU0   |     GPU1    |     GPU2   |     GPU3    |
  size_t attn_dp_group_id_ = 0;
  int attn_dp_rank_id_ = 0;
  // KV block allocator group id: stays node-wide (rank / attn_tensor_parallel_size) under
  // KLLM_PCP_OPT_8CARD_DP so each request's KV remains an 8-rank replica, while attn_dp_group_id_
  // above narrows to the request-routing DP group (rank / (tp/cp)).
  size_t kv_block_group_id_ = 0;
  // KV block allocator rank id: rank % attn_tensor_parallel_size (= rank under add-card, one shared
  // group). Distinct from attn_dp_rank_id_ (= rank % route_group_width), which is the request-routing
  // DP rank; block allocators (KV/SWA) must be indexed by kv_block_group_id_/kv_block_rank_id_.
  int kv_block_rank_id_ = 0;

  size_t attn_dp_group_size_;

  // The starting offset of tokens handled by each DP group,
  // in format [group0_offset, group1_offset, ...]
  std::vector<int> attn_dp_group_offsets_;

  // This rank's position within its context-parallel group (PCP query sharding).
  // 1/0 when CP is disabled, so CP-specific branches downstream can gate on cp_size_ > 1.
  int cp_size_ = 1;
  int cp_rank_ = 0;

 private:
  const BaseModelConfig* base_cfg_ = nullptr;
  RuntimeConfig runtime_config_;
  ConnectorConfig connector_config_;
  bool token_id_compact_enabled_ = false;

  bool enable_blocked_multi_token_forwarding_kv_;
  bool use_flashinfer_for_decode_;

  const int rank_;
  std::shared_ptr<Context> context_;

  // The cache layout of every kv cache block.
  std::shared_ptr<BaseModelCacheLayout> block_cache_layout_ = nullptr;

  // Active kv cache types for the current model ("attention" / optionally "indexer").
  // The model layout is fixed at startup, so this list is computed once after construction.
  std::vector<std::string> kv_cache_types_;

  // Per-(kv_cache_type, layer_index) offsets, computed once after construction.
  // Outer key is the kv_cache_type; inner index is the layer index.
  std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> kv_cache_layer_offsets_;

  // Total bytes occupied by one kv cache block
  int block_size_;
  int layer_num_on_node_;
  size_t draft_block_size_ = 0;
  std::vector<KvCacheLayerOffsets> draft_kv_cache_layer_offsets_;
  size_t total_sampling_token_num_;

  // External gather index builder injected by speculative decoders.
  // When non-null, PrepareMainForwardGather / PrepareDraftGatherIndices delegate to this builder.
  GatherIndexBuilderInterface* external_gather_idx_builder_ = nullptr;

  // host 侧缓冲，与 cur_batch_pairs_tensor 一一对应，layout [req_id_0, offset_0, ...]。
  std::vector<int64_t> cur_batch_pairs_cpu_;

  // PrepareInputIds 统一 H2D：固定 meta 区在前，末尾接 input_ids（按本步实际长度传输）。
  // 布局（字节）：pairs | logits | input_offset | input_prefix | dp_input_offset |
  //               dp_input_prefix | dp_prefill_q_offset | input_ids
  struct InputPackLayout {
    size_t off_cur_batch_pairs = 0;
    size_t off_logits_idx = 0;
    size_t off_input_offset = 0;
    size_t off_input_prefix = 0;
    size_t off_dp_input_offset = 0;
    size_t off_dp_input_prefix = 0;
    size_t off_dp_prefill_q_offset = 0;
    size_t off_input_ids = 0;  // == meta_pack_bytes
    size_t meta_pack_bytes = 0;
    size_t total_pack_bytes = 0;
    size_t cur_batch_pairs_bytes = 0;
    size_t logits_idx_bytes = 0;
    size_t batch_offset_bytes = 0;  // (max_batch + 1) * sizeof(uint64_t)
#ifdef ENABLE_KUNLUN
    size_t off_dp_prefill_q_offset_int32 = 0;
    size_t off_dp_input_offset_int32 = 0;
    size_t off_dp_input_prefix_int32 = 0;
    size_t int32_offset_bytes = 0;  // (max_batch + 1) * sizeof(int32_t)
#endif
  };
  InputPackLayout input_pack_layout_;
  Tensor input_pack_host_;
  Tensor input_pack_device_;

#if defined(ENABLE_ACL) || defined(ENABLE_KUNLUN)
  // Fixed-offset pack for per-step ATB small tensors: last_token | seq_len | slot_mapping.
  // Device views (last_token_index_tensor, context_len_device, layers_slot_mapping)
  // pin graph-stable pointers; each step copies header + this-step slot_mapping in one H2D.
  struct AtbKvPackLayout {
    size_t off_last_token = 0;
    size_t off_seq_len = 0;
    size_t off_slot_mapping = 0;
    size_t header_bytes = 0;
    size_t last_token_bytes = 0;
    size_t seq_len_bytes = 0;
    size_t slot_capacity_bytes = 0;
    size_t slot_mapping_dim = 0;
    size_t total_pack_bytes = 0;
  };
  AtbKvPackLayout atb_kv_pack_layout_;
  Tensor atb_kv_pack_host_;
  Tensor atb_kv_pack_device_;
  void BindAtbKvPackDeviceViews();
#endif

  // ParseFromRequests 期间使用的 slot (决定 GetParseH2DStream).
  size_t parse_slot_ = 0;
  Stream& GetParseH2DStream();

  void WaitForInputConsumption();
  void RecordInputConsumption(Stream& stream);
  Event input_consumed_event_{};
  Event input_staging_event_{};
  bool track_input_consumption_ = false;
  bool input_consumed_event_valid_ = false;

  // 将各公开 device Tensor 绑到 input_pack_device_ 的固定偏移（shared view）。
  void BindInputPackDeviceViews();

  // Shared config for all attention meta builders.
  std::unique_ptr<AttentionBuilderConfig> builder_config_;
  // Builders that construct flash_meta / page_metas for each forward step.
  // Initialized in the constructor by the selected creator;
  // can be replaced (e.g., via a setter) to swap in alternative backends.
  std::unique_ptr<AttentionMetaCreator> attention_meta_creator_;
  std::unique_ptr<FlashAttentionMetaBuilder> flash_builder_;
  std::unique_ptr<PagedAttentionMetaBuilder> paged_builder_;
  FlashAttentionMeta* attention_flash_override_ = nullptr;
  SharedAttentionMeta* attention_shared_override_ = nullptr;
  Tensor* attention_topk_override_ = nullptr;

 public:
  // input_ids length is non-specialized, use flash attention
  std::unique_ptr<FlashAttentionMeta> flash_meta;
  // input_ids length is fixed (`[1, decode_token_num_threshold]`), use paged attention.
  // Only entries with non-empty `dp_reqs` are maintained.
  std::vector<std::unique_ptr<PagedAttentionMeta>> page_metas;

  // Typed accessors for use by attention modules.
  FlashAttentionMeta& GetFlashMeta() {
    return *(attention_flash_override_ ? attention_flash_override_ : flash_meta.get());
  }
  const FlashAttentionMeta& GetFlashMeta() const {
    return *(attention_flash_override_ ? attention_flash_override_ : flash_meta.get());
  }
  SharedAttentionMeta& GetSharedAttentionMeta() {
    return *(attention_shared_override_ ? attention_shared_override_ : shared_attention_meta.get());
  }
  const SharedAttentionMeta& GetSharedAttentionMeta() const {
    return *(attention_shared_override_ ? attention_shared_override_ : shared_attention_meta.get());
  }
  bool IsLateLayerTailActive() const { return attention_flash_override_ != nullptr; }
  Tensor* GetAttentionTopkOverride() const { return attention_topk_override_; }

  // Stage-3 PCP full-sequence rotary positions for this step; nullptr when the model did not prepare
  // them (CP inactive, late-layer tail step, graph capture, or a caller driving the attention module
  // directly), in which case a CP attention layer builds its own copy exactly as before.
  const Tensor* GetCpFullRotaryPos() const {
    if (cp_full_rotary_pos.GetPtr<void>(false) == nullptr || cp_full_rotary_pos.shape.size() != 1) {
      return nullptr;
    }
    return &cp_full_rotary_pos;
  }
  void ClearCpFullRotaryPos() { cp_full_rotary_pos = Tensor(); }
  // Build (once per step, before the decoder layer loop) the CP full-sequence rotary positions from
  // the flash meta's requests and upload them into `dst`, the CP scratch the layers already own.
  Status PrepareCpFullRotaryPos(const Tensor& dst);
  // Host-side single source of truth for those positions: for every request in dispatch order, the
  // rope positions of its extend tokens (prefix_len..seq_len). Returns the number of entries written
  // (never more than host.size()); unused tail entries keep their previous value.
  static size_t BuildCpFullRotaryPosHost(const std::vector<ForwardRequest*>& dp_reqs,
                                         std::vector<int64_t>& host);
  // Stage-3 PCP Mixed-step optimizations off switch (KSANA_DISABLE_PCP_MIXED_OPT=1) so the previous
  // formulation stays reproducible from the same binary in one A/B window.
  static bool PcpMixedStage3Enabled();
  void SetLateLayerTailView(const Tensor& ids, size_t context_tokens, size_t prefix_tokens, FlashAttentionMeta* flash,
                            SharedAttentionMeta* shared, Tensor* topk) {
    input_ids = ids;
    dp_context_tokens = context_tokens;
    dp_total_prefix_len = prefix_tokens;
    attention_flash_override_ = flash;
    attention_shared_override_ = shared;
    attention_topk_override_ = topk;
  }
  std::vector<std::unique_ptr<PagedAttentionMeta>>& GetPagedMetas() { return page_metas; }
  const std::vector<std::unique_ptr<PagedAttentionMeta>>& GetPagedMetas() const { return page_metas; }

  // Return the config used to construct the current AttentionMetaCreator.
  // Useful when replacing the creator with a model-specific subclass.
  const AttentionMetaCreator::Config& GetCreatorConfig() const;

  // Replace the attention info creator and rebuild shared_attention_meta / flash_meta.
  // Called during model initialization to swap in a model-specific creator.
  void ReplaceAttentionMetaCreator(std::unique_ptr<AttentionMetaCreator> creator);

  // Divide the forward requests into two categories: flash, page (with different lengths)
  void PrepareInputInfo(const std::vector<ForwardRequest>& forward_reqs);
  // PCP: zigzag-split every flash request's query across cp ranks, filling flash_meta's slots /
  // local_abs_positions. No-op when cp_size_ == 1.
  void PrepareCpFlashSlots(FlashAttentionMeta& flash_meta);
  // Prepare information related to tokens of the current batch of requests
  void PrepareInputIds(const std::vector<ForwardRequest>& forward_reqs, const RunMode run_mode = RunMode::kMain);
  // Prepare index mappings required for batch sharing
  void PrepareBatchShared(const std::vector<ForwardRequest>& forward_reqs);

  void PreparePrefill();
  void PrepareDecode();
};

}  // namespace ksana_llm
