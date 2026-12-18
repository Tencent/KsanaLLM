/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <limits>
#include <memory>
#include <vector>

#include "layers/copy_layer.h"
#include "layers/flash_dsv4_attention_layer.h"
#include "layers/paged_dsv4_attention_layer.h"
#include "models/base/buffer_manager.h"
#include "models/base/forwarding_context.h"
#include "models/base/layer_creation_context.h"
#include "models/communicator/cp_communicator.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "modules/attention/compressor_v41.h"
#include "modules/attention/sparse_mla_indexer.h"
#include "modules/basic/bmm.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "utils/memory_utils.h"
#include "utils/status.h"

namespace ksana_llm {

class SpCommunicator;

struct Dsv41PcpSpInputs {
  Tensor q_a;            // Normalized CP-local BF16/INT8 queries.
  Tensor kv_a;           // Full-order normalized KV-A, already gathered.
  Tensor compressor;     // Full-order C1 normalized latent or C2 raw projection.
  Tensor index_weights;  // CP-local FP32 index weights.
};

struct Dsv41InputBuffer {
  Tensor qkv;            // BF16 Q/KV A projection (full gathered rows under PCP).
  Tensor compressor;     // BF16, this rank's own rows under PCP, before the compressor's optional FP32 cast.
  Tensor index_weights;  // FP32 indexer weights, this rank's own rows under PCP.
};

// One field list and alignment rule for both workspace capacity and per-step binding.
// token_num reserves rows for SP expansion; bound views may expose fewer live rows.
template <typename Bind>
size_t LayoutDsv41InputFields(size_t token_num, DataType row_dtype, size_t qkv_width, size_t compressor_width,
                              size_t index_width, Bind&& bind) {
  KLLM_CHECK(qkv_width > 0);
  const struct Field {
    Tensor Dsv41InputBuffer::* member;
    DataType dtype;
    size_t width;
  } fields[] = {{&Dsv41InputBuffer::qkv, row_dtype, qkv_width},
                {&Dsv41InputBuffer::compressor, row_dtype, compressor_width},
                {&Dsv41InputBuffer::index_weights, TYPE_FP32, index_width}};
  size_t offset = 0;
  for (const auto& field : fields) {
    if (field.width == 0) continue;
    offset = RoundUp(offset, size_t{64});
    const size_t bytes = token_num * field.width * GetTypeSize(field.dtype);
    bind(field.member, field.dtype, field.width, offset, bytes);
    offset += bytes;
  }
  return offset;
}

// Buffers used in DSV4.1 MQA attention.
// Pre-allocated once during model creation and shared across all DSV4.1 MQA layers.
struct Dsv41AttnBuffer {
  // CP off: [max_token_num, head_dim]; CP on: the compressor runs at the CP group's full-sequence
  // width and its full-width output rides this same buffer -- one allocation sized
  // max(max_token_num, cp_full_tokens) * head_dim covers both.
  TensorBuffer* kv_compressed_output_buffer;
  // Immutable allocation capacity: non-CP decode changes the buffer tensor's logical row count.
  size_t kv_compressed_capacity_rows = 0;
  // CP off: [max_token_num, index_topk]; CP on: rows [0, full_context_tokens) are the gathered
  // prefill rows in sequence-major order and [full_context_tokens, +dp_decode_tokens) are this
  // rank's decode rows -- the global packed layout the CP attend and the late-layer publish read.
  // One allocation of max(max_token_num, cp_full_tokens) rows covers both.
  TensorBuffer* topk_indices_buffer;
  // Scratch for SparseMlaIndexer's projected Q, mirroring Dsv4AttnBuffer::q_indexer_buffer. PCP runs the
  // indexer on this rank's own rows, so max_step_token_num is the bound on every path (the CP path is
  // at most cp_local_tokens; the late-layer tail replay, which runs without CP, at most
  // DeepSeekV41TailAttentionMetadata::TokenCapacity). Without it the indexer scratch-writes Q over its
  // `x` input, which only fits by luck.
  TensorBuffer* q_indexer_buffer = nullptr;  // [max_token_num, idx_heads, idx_head_dim]
  // Only indexer/main wq_b use this workspace. Q is quantized once before both projections;
  // SP gathers local rows/scales in place. Shared across layers, which run serially on one stream.
  std::shared_ptr<LayerWorkspaceManager> q_quant_workspace_mgr;

  // ── PCP (cp_size > 1) full-sequence scratch, mirroring Dsv4AttnBuffer's cp_* fields (see that
  // struct's comments for the sizing rationale; same formulas, V4.1 shapes) ──
  TensorBuffer* cp_full_x_buffer = nullptr;          // [cp_full_tokens, 4 * head_dim]: compressor /
                                                     //   indexer scratch (no gathered hidden states).
  TensorBuffer* cp_full_q_a_buffer = nullptr;        // Gathered compressor projection or PCP+SP local Q_a.
  TensorBuffer* cp_full_kv_a_buffer = nullptr;       // [cp_full_tokens, head_dim]
  TensorBuffer* cp_full_q_buffer = nullptr;          // This rank's own Q rows (wq_b output):
                                                     //   CP shards the whole Q path, so no
                                                     //   full-sequence Q is ever materialized.
  TensorBuffer* cp_full_workspace_buffer = nullptr;  // [cp_local_tokens, qkv + compressor + indexer
                                                     //   projection widths]
  TensorBuffer* cp_local_q_a_buffer = nullptr;       // [cp_local_tokens, q_lora_rank] rank-local q_a
                                                     //   (wq_b's input under PCP). CUDA only.
  // This rank's own rows, with independent allocations.
  TensorBuffer* cp_local_expanded_q_buffer = nullptr;    // QNorm+RoPE output (CUDA only)
  TensorBuffer* cp_local_topk_indices_buffer = nullptr;  // [cp_local_tokens, index_topk] int32
  TensorBuffer* cp_local_rotary_pos_buffer = nullptr;    // [cp_local_tokens] int64
  // SWA indices for this rank's own rows, sized for the widest CUDA DSpark draft batch.
  TensorBuffer* cp_local_swa_block_indices_buffer = nullptr;
  // DecoderLayer's scatter/gather dance scratch. Trunk-sized when CP is on; zero-sized when
  // cp_size <= 1 (never touched -- the consumer sits under cp_active_this_step).
  TensorBuffer* cp_local_hidden_buffer = nullptr;  // [cp_trunk_tokens, hidden]
};

/*
 * Dsv41Mqa: Multi-Query Attention module for DeepSeek V4.1 (CSA2, compress_ratio 0/1/2).
 */
class Dsv41Mqa {
 public:
  Dsv41Mqa(int layer_idx, bool is_neox, LayerCreationContext& creation_context,
           ModelCreationConfig& model_creation_config, Dsv41AttnBuffer& dsv41_attn_buffer);
  ~Dsv41Mqa() = default;

  // CP/SP communicators are model-wide instances passed by the decoder for each Forward.
  // cp_collective_active mirrors Dsv4Mqa::Forward's same parameter (idle ranks must still join the
  // CP collectives their peers block in).
  Status Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                 ForwardingContext& forwarding_context, std::shared_ptr<CpCommunicator> cp_communicator = nullptr,
                 bool cp_collective_active = false, SpCommunicator* sp_communicator = nullptr);

  // True when the AllReduce that follows this module's Forward -- the decoder's
  // tp_comm_->AllReduce(..., use_attn_tp_scope = true) -- only copies what Forward already produced,
  // so both the copy and the decoder's collective can be skipped. Under PCP the CP ATTN_TP
  // sub-communicator holds this rank alone (attn_tp == 1), so that call degenerates into one
  // cudaMemcpyAsync(D2D) of the reduce buffer into hidden_buffer_tensors_0 plus a cross-stream event
  // pair, on every layer. Forward then writes its output straight into hidden_buffer_tensors_0 and
  // the decoder skips the collective: one D2D copy and one serialization point less per layer.
  //
  // The output-target choice inside Forward and the decoder's skip must agree, so both call this one
  // helper. The copy is an identity only when the reduce buffer's row space is exactly this rank's
  // own output rows (a single attention-DP group covering the whole batch) and when the trunk is wide
  // enough to be written in place (hidden_units <= n_local_heads_ * head_dim_).
  bool CanBypassSingleRankAttnTpAllReduce(ForwardingContext& forwarding_context) const;

  // The pure core of CanBypassSingleRankAttnTpAllReduce. It takes the runtime values as arguments so
  // every boundary combination stays unit-testable without a live NCCL topology (see
  // dsv41_mqa_test.cpp); the member above only performs the lookups.
  //   cp_size            : this layer's CP width. Only the CP path stages the attention output
  //                        through the reduce buffer, and only CP creates the ATTN_TP sub-group.
  //   attn_tp_world_size : NCCLParam::attn_tp_comm.world_size.
  //   attn_dp_group_size : ModelInput::attn_dp_group_size_, the request-routing groups over the batch.
  //   dp_tokens          : this step's rows for this rank's group (prefill + decode).
  //   hidden_units / q_stride : trunk width / this rank's full attention row width.
  static bool CanBypassSingleRankAttnTpAllReduceFor(int cp_size, int attn_tp_world_size, size_t attn_dp_group_size,
                                                    size_t dp_tokens, size_t hidden_units, size_t q_stride);

  // Pre-allocate dsv41_attn_buffer. Called once during model creation.
  static Status CreateBuffers(BufferManager* buffer_mgr, const AttentionCreationConfig& attn_config,
                              const RuntimeConfig& runtime_config, Dsv41AttnBuffer& dsv41_attn_buffer);

#ifdef ENABLE_KUNLUN
  bool SupportsPcpSp() const;
  // Consume SP-normalized local hidden without materializing wide hidden. Returns
  // already-reduced CP-local output in reduce; caller restores full order then scatters to SP.
  Status ForwardWithPcpSp(std::vector<Tensor>& hidden, std::vector<Tensor>& reduce, ForwardingContext& context,
                          std::shared_ptr<CpCommunicator> cp, SpCommunicator& sp);

  // Kunlun PCP may keep local hidden in a narrow buffer and reuse the main
  // wide hidden allocation for attention output after all input reads finish.
  Status ForwardWithPcpScratch(std::vector<Tensor>& hidden, std::vector<Tensor>& reduce, ForwardingContext& context,
                               std::shared_ptr<CpCommunicator> cp, const Tensor& attention_scratch);

#endif

 private:
  // SP reserves token_num rows for each field so it can expand the rank-local result in place.
  Dsv41InputBuffer BindInputBuffer(size_t rows, DataType row_dtype, const Tensor& storage, size_t token_num,
                                   ForwardingContext& context) const;

  Status ProjectInputs(const Tensor& x, Dsv41InputBuffer& projected);

  // Sentinel for RunDsv4Attention's kv_elem_offset: keep using the query rows' offset.
  static constexpr size_t kKvOffsetFollowsQuery = std::numeric_limits<size_t>::max();

  // q_elem_offset/kv_elem_offset are ELEMENT offsets, not row indices: decode-TP packs its decode
  // rows at a narrower row stride than the KV rows, so the two no longer advance together.
  // `attn_sink` overrides the full local-head sink for callers that pass a head shard.
  // All per-batch tensors (positions, raw out loc, SWA window indices, tile schedulers) come from the
  // layer-owned Dsv41MqaBatchMeta, which the caller passes explicitly (prefill / decode view).
  template <typename LayerT>
  Status RunDsv4Attention(LayerT* attention_layer, Dsv41MqaBatchMeta& mqa_input_info, Tensor& q_tensor,
                          Tensor& kv_tensor, Tensor& attn_output, Tensor& topk_indices_tensor, size_t token_count,
                          size_t q_elem_offset, size_t topk_offset, size_t q_stride, size_t kv_stride,
                          Tensor* layer_kv_cache_ptr = nullptr, Tensor* layer_swa_kv_cache_ptr_tensor = nullptr,
                          size_t kv_elem_offset = kKvOffsetFollowsQuery, const Tensor* attn_sink = nullptr);

#ifndef ENABLE_KUNLUN
  // Project this rank's full-head prefill rows and its compact decode heads into `q`: prefill keeps
  // the full Q width at row offset 0, decode follows it at 1/decode_tp_size of that width.
  Status ProjectQueriesByPhase(const Tensor& q_a, Tensor& q, size_t prefill, size_t decode);
  // wo_a + wo_b for both phases and the CP-group sum of the decode rows only (see the definition).
  Status ProjectDecodeTpOutput(Tensor& attention, Tensor& workspace, Tensor& target, size_t prefill, size_t decode,
                               ForwardingContext& forwarding_context);
#endif

#ifdef ENABLE_KUNLUN
  bool pcp_sp_topology_supported_ = false;
  std::unique_ptr<FlashDsv4AttentionLayer> decode_flash_attention_layer_;

  // Pack full-head prefill followed by compact TP-head decode into existing scratch.
  // Does NOT stamp the packed geometry onto `q`: the compact decode rows do not follow the
  // {prefill + decode, full_width} row-major layout, so callers keep their own shape.
  Status ProjectQueries(const Tensor& q_a, const Tensor& q, size_t prefill, size_t decode);
  Status ProjectDecodeTpOutput(Tensor& attention, Tensor& workspace, Tensor& reduce, size_t total_rows,
                               size_t token_offset, size_t prefill, size_t decode, ForwardingContext& context);
  Status ProjectDecodeTpOutput(Tensor& attention, Tensor& workspace, Tensor& reduce, size_t total_rows,
                               size_t token_offset, size_t prefill, size_t decode, ForwardingContext& context,
                               bool reduce_decode_heads);

  // True iff layer_idx + 1 == LateLayerStart(): publish the packed C1 topk here (set in ctor).
  bool pcp_tail_boundary_ = false;
  Status ForwardKunlunPcp(CpCommunicator& communicator, const Tensor& x, const Tensor& norm_scratch,
                          Tensor& attn_output, ForwardingContext& forwarding_context, const Dsv41PcpSpInputs* prepared,
                          Tensor& local_topk_indices);
  Status PreparePcpSpInputs(SpCommunicator& sp, CpCommunicator& cp, const Tensor& storage, const Tensor& norm_storage,
                            ForwardingContext& context, Dsv41PcpSpInputs& prepared);
#else
  // True iff layer_idx + 1 == LateLayerStart(): the last KV-source layer, whose C1 top-k (and hierarchical
  // candidate table) must be published in the global packed row space for the late-layer tail replay.
  bool pcp_tail_boundary_ = false;
  // PCP three-phase: insert the CP group's full gathered new-token KV into this rank's replicated
  // pool, normalize+RoPE this rank's own Q rows (local_q, already in zigzag order), then attend them.
  // The full-sequence Q and its expansion scratch are gone: only KV still runs over the gathered set
  // (the pools are replicas, so every rank must hold every token). It takes the per-axis metas
  // directly (FlashAttentionMeta / Dsv41MqaBatchMeta); the Kunlun variant (ENABLE_KUNLUN branch
  // above) goes through Dsv41MqaBatchMeta instead (see ForwardKunlunPcp). `local_topk_indices` holds
  // this rank's own top-k rows (prefill first, then the decode rows), so the attend phase needs no
  // ScatterToLocal of a full-sequence result.
  Status RunDsv4AttentionCP(std::shared_ptr<CpCommunicator> cp_communicator, FlashAttentionMeta& flash_meta,
                            Dsv41MqaBatchMeta& mqa_meta, Tensor& local_q, Tensor& full_kv, Tensor& full_rotary_pos,
                            Tensor& local_topk_indices, Tensor& attn_output, Tensor& layer_kv_cache_ptr,
                            Tensor& layer_swa_kv_cache_ptr_tensor, size_t full_token_count, size_t local_token_count,
                            ForwardingContext& forwarding_context);
#endif

 private:
  Status ForwardImpl(std::vector<Tensor>& hidden, std::vector<Tensor>& reduce, ForwardingContext& context,
                     std::shared_ptr<CpCommunicator> cp, bool cp_active, SpCommunicator* sp,
                     const Tensor* attention_scratch, bool pcp_sp_prepared = false);

  // ── Q path ──────────────────────────────────────────────────────────────────
  // wqkv_a: [hidden_size → q_lora_rank + head_dim], replicated
  std::unique_ptr<Linear> wqkv_a_proj_;
  // Parallel q_norm + kv_norm: strided RMSNorm on q_lora_rank and head_dim
  std::unique_ptr<Layernorm> qkv_a_norm_;
  // wq_b: [q_lora_rank → n_heads * head_dim], TP column-parallel
  std::unique_ptr<Linear> wq_b_proj_;

  // Kunlun INT8: main and indexer wq_b reuse the same quantized q_a and scales.
  bool reuse_q_quant_ = false;

  // ── Attention ────────────────────────────────────────────────────────────────
  // Flash DSV4 attention (prefill/context phase)
  std::unique_ptr<FlashDsv4AttentionLayer> flash_dsv4_attention_layer_;
  // Paged DSV4 attention (decode phase)
  std::unique_ptr<PagedDsv4AttentionLayer> paged_dsv4_attention_layer_;
  // Attention sink weight: [n_local_heads, head_dim]
  Tensor attn_sink_weight_;

  // ── Output path ─────────────────────────────────────────────────────────────
  // wo_a: group-wise Bmm, einsum "tgd,grd->tgr"
  // weight shape [n_local_groups, o_lora_rank, head_dim * n_local_heads / n_local_groups]
  std::unique_ptr<Bmm> wo_a_bmm_;
  // wo_b: [o_groups * o_lora_rank → hidden_size], TP row-parallel
  std::unique_ptr<Linear> wo_b_proj_;

  // ── Decode-TP (CP > 1) shards ───────────────────────────────────────────────
  // PCP prefill owns the full Q path, but its decode rows are the same requests on every CP peer, so
  // each peer only needs 1/decode_tp_size of the heads and output groups and the wo_b partial
  // products are summed over the CP group. 1 keeps the historical full-weight decode path.
  size_t decode_tp_size_ = 1;
  std::unique_ptr<Linear> decode_wq_b_proj_;  // wq_b.decode_tp: this peer's decode heads only
  std::unique_ptr<Bmm> decode_wo_a_bmm_;      // wo_a.decode_tp: this peer's output groups only
  std::unique_ptr<Linear> decode_wo_b_proj_;  // wo_b.decode_tp: the matching input channels
  Tensor decode_attn_sink_weight_;            // attn_sink.decode_tp: this peer's head shard

  // ── Flags & dimensions ───────────────────────────────────────────────────────
  // = attn_config.idx (0-based within this pipeline node); reported to the pd_v2 layer tracker
  // and used in the tail-boundary publish diagnostic.
  int local_layer_idx_ = 0;
  // True for a DSpark stage layer: its prompt KV is written by the main forward's
  // InjectKVForward, which reports the layer to pd_v2 itself (see DeepSeekV41DSparkLayer).
  bool pd_v2_progress_from_inject_ = false;
  // 0 = pure SWA, 1 = C1 (per-token latent), 2 = C2 (pair-pooled latent)
  uint32_t compress_ratio_;

  // KV cache element format. Selects the expanded-Q layout the write/attend split produces and
  // consumes: kFp8DsMla expands Q to 64 heads of the model dtype, kFp8E4M3 emits DENSE fp8 at the
  // true n_local_heads_ width (see FlashDsv4AttentionLayer::ForwardAttendOnlyT). RunDsv4AttentionCP
  // needs it so its cp_*_expanded_q views carry the matching width and element size -- CpCommunicator
  // ::ScatterToLocal derives its row stride from the tensor's own GetTotalBytes()/rows.
  DataType kv_cache_dtype_ = DataType::TYPE_INVALID;

  // CP topology, from attn_config.layer_info (same values as the model-wide communicator).
  int cp_size_ = 1;
  int cp_rank_ = 0;

  // Dimension fields derived from model config at construction time
  uint32_t head_dim_;      // qk_nope_head_dim + qk_rope_head_dim
  uint32_t q_lora_rank_;   // LoRA rank for Q projection
  uint32_t o_lora_rank_;   // LoRA rank for output projection
  size_t n_local_heads_;   // head_num / attn_tensor_parallel_size
  size_t o_local_groups_;  // o_groups / attn_tensor_parallel_size

  // ── Shared pre-allocated buffers ────────────────────────────────────────────
  Dsv41AttnBuffer& dsv41_attn_buffer_;

  // ── Compressor / Indexer ────────────────────────────────────────────────────
  // Non-null when this layer is a V4.1 kv-source layer (compress_ratio 1/2).
  std::unique_ptr<CompressorV41> compressor_v41_;
  // Non-null when this layer is a V4.1 index-source layer.
  std::unique_ptr<SparseMlaIndexer> sparse_mla_indexer_;
  // Device-to-device copies on the PCP path (CopyLayer: a copy kernel on KUNLUN, MemcpyAsync elsewhere).
  std::unique_ptr<CopyLayer> copy_layer_;
};

}  // namespace ksana_llm
