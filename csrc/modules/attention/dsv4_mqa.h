/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <memory>
#include <vector>

#include "layers/flash_dsv4_attention_layer.h"
#include "layers/paged_dsv4_attention_layer.h"
#include "models/base/buffer_manager.h"
#include "models/base/forwarding_context.h"
#include "models/base/layer_creation_context.h"
#include "models/communicator/cp_communicator.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta.h"
#include "modules/attention/c4_indexer.h"
#include "modules/attention/compressor.h"
#include "modules/basic/bmm.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "utils/status.h"

namespace ksana_llm {

// Buffers used in DSV4 MQA attention.
// Pre-allocated once during model creation and shared across all DSV4 MQA layers.
struct Dsv4AttnBuffer {
  // kv_compressed_output_buffer/q_indexer_buffer below are only the DECLARED field names; the
  // actual device allocation they point to is SHARED with cp_full_kv_compressed_buffer/
  // cp_full_q_indexer_buffer respectively (see Dsv4Mqa::CreateBuffers) -- the two pairs are
  // mutually exclusive within any single Forward() call (gated by the same cp_active bool), so one
  // capacity-sized allocation safely backs both logical shapes.
  TensorBuffer* kv_compressed_output_buffer;  // [max_token_num, head_dim]
  TensorBuffer* q_indexer_buffer;             // [max_token_num, index_n_heads, index_head_dim]

  // PCP (prefill context parallelism) only -- see Dsv4Mqa::Forward's cp_size_ > 1 branch.
  // cp_full_x_buffer: AllGatherKv's destination for this CP group's local zigzag hidden-state
  //   shards, restored to full-sequence absolute order. compressor_/c4_indexer_ need every new
  //   token's hidden state (not just this rank's own zigzag rows) because their compressed-KV
  //   write is causal/incremental across the whole step's new tokens, some of which -- by zigzag's
  //   own design -- are computed on OTHER ranks this same step. Sized for this CP group's worst
  //   case (cp_size * max_token_num); zero-sized when cp_size <= 1.
  TensorBuffer* cp_full_x_buffer = nullptr;
  // cp_full_q_a_buffer: same idea, but for the (already wqkv_a_proj_+qkv_a_norm_-projected) q_a
  //   latent -- c4_indexer_'s `qr` parameter must be row-matched with its `x` parameter
  //   (cp_full_x_buffer above), so q_a needs the same full-sequence reconstruction. Narrower than
  //   cp_full_x_buffer (q_lora_rank vs hidden_units), kept separate to avoid aliasing.
  TensorBuffer* cp_full_q_a_buffer = nullptr;
  // cp_full_q_indexer_buffer / cp_full_kv_compressed_buffer: full-sequence-sized counterparts of
  //   q_indexer_buffer / kv_compressed_output_buffer above, used as compressor_/c4_indexer_'s
  //   scratch output when called with the full-sequence x/q_a (PCP only). Aliases the same
  //   allocation as its plain counterpart above -- see that field's comment.
  TensorBuffer* cp_full_q_indexer_buffer = nullptr;
  TensorBuffer* cp_full_kv_compressed_buffer = nullptr;
  // cp_full_topk_indices_buffer: c4_indexer_'s topk_indices output at full-sequence width; this
  //   rank's own local rows are selected out of it (CpCommunicator::ScatterToLocal) before being
  //   fed to RunDsv4Attention -- see Dsv4Mqa::Forward.
  TensorBuffer* cp_full_topk_indices_buffer = nullptr;
  // cp_full_workspace_buffer: dedicated compressor_/c4_indexer_ scratch for the full-sequence CP
  //   calls. The model-wide shared hidden_buffer_1 scratch (reused for this same purpose in the
  //   non-CP path) is sized only for one rank's local token count, not the whole CP group's gathered
  //   width, so it cannot be reused here without risking overflow. Sized generously at hidden_units
  //   width (compressor_/c4_indexer_'s own internal scratch is narrower than that).
  TensorBuffer* cp_full_workspace_buffer = nullptr;
  // cp_full_kv_a_buffer: AllGatherKv's destination for the (already qkv_a_norm_-normed) per-token KV
  //   latent. The write phase's fused RoPE+quant+cache-insert kernel must run over every CP rank's
  //   new tokens (PCP replicates the full KV/SWA pool on every rank, so every rank's own copy needs
  //   every new token written), so this normed latent must be reconstructed to full-sequence before
  //   FlashDsv4AttentionLayer::ForwardWriteOnly runs.
  TensorBuffer* cp_full_kv_a_buffer = nullptr;
  // cp_full_q_buffer: wq_b_proj_'s output run on the full-sequence q_a (cp_full_q_a_buffer) --
  //   ForwardWriteOnly's fused kernel takes Q and KV together at the same token_num, so Q must be
  //   widened to full-sequence too even though only this rank's local rows end up attended.
  TensorBuffer* cp_full_q_buffer = nullptr;
  // cp_full_rotary_pos_buffer: full-sequence absolute token positions (int64), used by
  //   ForwardWriteOnly's fused RoPE. Built directly from dp_reqs on the host (mirrors the
  //   non-CP iota StandardFlashAttentionMetaBuilder::PrepareFlashRotary already computes) rather
  //   than gathered via NCCL: CpCommunicator::AllGatherKv/AllGatherHidden are hardcoded to the
  //   model's float inter_data_type_, not the int64 rotary_embedding_pos dtype -- see Dsv4Mqa::Forward.
  TensorBuffer* cp_full_rotary_pos_buffer = nullptr;
  // cp_full_expanded_q_buffer: ForwardWriteOnly's expanded-Q output (kMinNumHeads=64-wide) at
  //   full-sequence width; this rank's local rows are selected out of it (ScatterToLocal) into
  //   cp_local_expanded_q_buffer before ForwardAttendOnly.
  TensorBuffer* cp_full_expanded_q_buffer = nullptr;
  // cp_local_expanded_q_buffer: this rank's own rows of cp_full_expanded_q_buffer, selected out via
  //   ScatterToLocal (a cross-rank gather/reorder), fed to ForwardAttendOnly. Kept as its OWN
  //   separate allocation, unlike the 4 fields below -- ScatterToLocal reads cp_full_expanded_q_buffer
  //   and writes this tensor in the same call, so aliasing it onto cp_full_expanded_q_buffer's memory
  //   would make that call read and write overlapping device memory, which GatherFirstDimLayer's
  //   kernel gives no guarantee of handling correctly (it is a general gather, not specified as safe
  //   for in-place use).
  TensorBuffer* cp_local_expanded_q_buffer = nullptr;
  // cp_local_swa_block_indices_buffer / cp_local_c128_block_indices_buffer /
  //   cp_local_c4_topk_indices_buffer / cp_local_rotary_pos_buffer (below): local-row selections
  //   (ScatterToLocal) of the GLOBAL-width swa_block_indices_tensor / c128_block_indices_tensor /
  //   c4 topk_indices / full_rotary_pos (see deepseek_v4_mqa_builder.cpp's
  //   PrepareBlockIndicesAndTopkLengths CP branch and Dsv4Mqa::Forward's CP branch), fed to
  //   FlashDsv4AttentionLayer::ForwardAttendOnly. Unlike cp_local_expanded_q_buffer above, these 4
  //   fields' underlying device memory is ALIASED into cp_full_expanded_q_buffer's allocation (see
  //   Dsv4Mqa::CreateBuffers) instead of separately allocated -- each one's own ScatterToLocal call
  //   reads a DIFFERENT global-width source tensor (never cp_full_expanded_q_buffer itself), so none
  //   of them has cp_local_expanded_q_buffer's read/write-same-buffer hazard. RunDsv4AttentionCP's
  //   write phase fully consumes cp_full_expanded_q_buffer before its attend phase first touches any
  //   of these 4 fields -- the two phases run back-to-back on the same compute stream with no gap a
  //   reader could observe -- so reusing that now-dead memory for the attend phase's much smaller
  //   per-rank scratch needs is safe and costs nothing extra.
  TensorBuffer* cp_local_swa_block_indices_buffer = nullptr;
  TensorBuffer* cp_local_c128_block_indices_buffer = nullptr;
  TensorBuffer* cp_local_c4_topk_indices_buffer = nullptr;
  // cp_local_rotary_pos_buffer: this rank's own rows (ScatterToLocal, via local_abs_positions_dev)
  //   of full_rotary_pos -- the PER-REQUEST-RELATIVE (resets to 0 at each request's own first new
  //   token) rotary position array built in Dsv4Mqa::Forward's CP branch. Used for
  //   ForwardAttendOnly's inverse-RoPE instead of FlashAttentionMeta::rotary_embedding_pos: that
  //   shared-infrastructure field is built by StandardFlashAttentionMetaBuilder::PrepareFlashRotary's
  //   CP branch directly from local_abs_positions, which are GLOBAL batch-concatenated positions (see
  //   CpCoordinator::PartitionZigzag) -- correct for indexing into gathered full-sequence buffers,
  //   but NOT the same thing as "this token's position within its own request", which is what RoPE
  //   (encoded at write time via full_rotary_pos, and inverse-RoPE'd here) actually needs. The two
  //   coincide only when a step's batch has exactly one request (offset 0), which is why this was
  //   never caught by single-request PCP testing -- every request past the first in a multi-request
  //   batch gets inverse-RoPE'd with the wrong (too-large) position otherwise. Aliased memory -- see
  //   cp_local_swa_block_indices_buffer's comment above.
  TensorBuffer* cp_local_rotary_pos_buffer = nullptr;

  // Decoder-layer-level scatter/gather dance scratch (mirrors MlaBuffers::cp_local_hidden_buffer/
  // cp_local_residual_buffer/cp_full_attn_output_buffer) -- used by DeepSeekV4DecoderLayer::Forward,
  // not by Dsv4Mqa itself, but kept alongside Dsv4Mqa's own CP scratch since both are owned/allocated
  // at the same model-construction scope. cp_local_*: stash for the full-sequence hidden/residual
  // before ScatterToLocal narrows hidden_buffer_tensors_0/residual_buffer to this rank's local rows
  // for the mqa_->Forward call; sized for one rank's local worst case (max_token_num). Zero-sized
  // when cp_size <= 1.
  TensorBuffer* cp_local_hidden_buffer = nullptr;
  TensorBuffer* cp_local_residual_buffer = nullptr;
  // cp_full_attn_output_buffer: AllGatherKv's destination when restoring the post-attention
  // hidden/residual back to full-sequence rows; reused sequentially for both. Zero-sized when
  // cp_size <= 1.
  TensorBuffer* cp_full_attn_output_buffer = nullptr;

  // dspark_group_expanded_q_buffer: DCP+DSpark two-phase split scratch (see
  // PagedDsv4AttentionLayer::ForwardWriteOnly/ForwardAttendOnly's doc comments and memory
  // project_cp_pcp_verification_checklist.md §56.0). Holds one DSpark split group's worth of
  // kMinNumHeads=64-wide expanded Q (one row per split position of the SAME request), written by
  // ForwardWriteOnly and consumed by ForwardAttendOnly only after every split in the group has
  // written its own row -- unlike the PCP cp_full/cp_local_expanded_q_buffer pair above, a DSpark
  // group never needs scatter-to-local (every split in the group is attended by this same rank).
  // Reused sequentially across groups within a step (processed one group at a time), so sized for
  // just one group's worst case, not the whole step's decode batch.
  TensorBuffer* dspark_group_expanded_q_buffer = nullptr;
};

/*
 * Dsv4Mqa: Multi-Query Attention module for DeepSeek V4.
 *
 * Computation graph:
 *   hidden --+--> wqkv_a --> split --+--> q_norm --> wq_b --> q_post --> RoPE --+
 *            |                       |                                          |
 *            |                       +--> kv_norm --> RoPE ---------------------+
 *            |                                                                  |
 *            +--> [compress_ratio!=0] compressor --> kv_compressed              |
 *            +--> [compress_ratio==4] c4_indexer --> topk_indices               |
 *                                                                               |
 *                                                                               v
 *                                                                           MQA attn
 *                                                                               |
 *                                                                               v
 *                                                                           inv-RoPE
 *                                                                               |
 *                                                                               v
 *                                                                      reshape [T, G, D/G]
 *                                                                               |
 *                                                                               v
 *                                                                       wo_a (group Bmm)
 *                                                                               |
 *                                                                               v
 *                                                                             wo_b
 */
class Dsv4Mqa {
 public:
  Dsv4Mqa(int layer_idx, bool is_neox, LayerCreationContext& creation_context,
          ModelCreationConfig& model_creation_config, Dsv4AttnBuffer& dsv4_attn_buffer);
  ~Dsv4Mqa() = default;

  // cp_collective_active must describe the WHOLE CP group, not this rank's own token count:
  // zigzag sharding can give one rank zero local tokens while its peers have some, and NCCL
  // requires every rank in the group to enter the same collectives. Callers pass the batch-level
  // decision (DeepSeekV4DecoderLayer::Forward's cp_active_this_step); deriving it here from
  // model_input->dp_context_tokens would deadlock the ranks that do have tokens.
  Status Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                 ForwardingContext& forwarding_context, std::shared_ptr<CpCommunicator> cp_communicator = nullptr,
                 std::shared_ptr<DcpCommunicator> dcp_communicator = nullptr, bool cp_collective_active = false);

  // Pre-allocate dsv4_attn_buffer. Called once during model creation.
  static Status CreateBuffers(BufferManager* buffer_mgr, const AttentionCreationConfig& attn_config,
                              const RuntimeConfig& runtime_config, Dsv4AttnBuffer& dsv4_attn_buffer);

 private:
  template <typename LayerT>
  Status RunDsv4Attention(LayerT* attention_layer, StandardAttentionMeta& model_input_info,
                          MqaAttentionMeta& mqa_input_info, Tensor& q_tensor, Tensor& kv_tensor, Tensor& attn_output,
                          Tensor& topk_indices_tensor, Tensor& layer_kv_cache_ptr,
                          Tensor& layer_swa_kv_cache_ptr_tensor, size_t token_count, size_t token_offset,
                          size_t q_stride, size_t kv_stride,
                          std::shared_ptr<DcpCommunicator> dcp_communicator = nullptr, int dcp_rank = 0,
                          Tensor* dcp_global_topk_positions = nullptr);

  // PCP (prefill context parallelism) only: flash-prefill attention split into a full-sequence write
  // phase (every CP rank's gathered new tokens, writing this rank's own physical SWA/extra pool) and
  // a local-only attend phase (only this rank's own zigzag Q rows) -- see FlashDsv4AttentionLayer::
  // ForwardWriteOnly/ForwardAttendOnly's doc comments for why the split is necessary. Called instead
  // of RunDsv4Attention<FlashDsv4AttentionLayer> when cp_size_ > 1; decode (paged) attention never
  // runs under CP (PCP only shards the prefill sub-range -- see DeepSeekV4DecoderLayer::Forward), so
  // RunDsv4Attention's PagedDsv4AttentionLayer instantiation is untouched.
  // full_q/full_kv: this CP group's whole gathered new-token set (produced by the caller's
  // AllGatherKv/wq_b_proj_-on-full-q_a); full_rotary_pos: matching full-sequence absolute positions
  // (see Dsv4Mqa::Forward's CP branch); full_topk_indices: the same, for the c4 extra-index path
  // (unused when compress_ratio_ != 4). attn_output: this rank's own local rows only.
  Status RunDsv4AttentionCP(std::shared_ptr<CpCommunicator> cp_communicator, FlashAttentionMeta& flash_meta,
                            MqaAttentionMeta& mqa_meta, Tensor& full_q, Tensor& full_kv, Tensor& full_rotary_pos,
                            Tensor& full_topk_indices, Tensor& attn_output, Tensor& layer_kv_cache_ptr,
                            Tensor& layer_swa_kv_cache_ptr_tensor, size_t full_token_count, size_t local_token_count,
                            ForwardingContext& forwarding_context);

  // DCP (decode context parallelism) + DSpark only: a DSpark split group's two-phase write/attend
  // split -- see PagedDsv4AttentionLayer::ForwardWriteOnly/ForwardAttendOnly's doc comments and
  // memory project_cp_pcp_verification_checklist.md §56.0 for why DSpark's noncausal "every split
  // sees the same complete window" contract needs every split's KV written before any split's
  // attend runs, unlike causal MTP's existing per-split write-then-attend-immediately order (which
  // Dsv4Mqa::Forward's grouping leaves untouched -- see its is_dspark_pass check). model_input's
  // page_metas[group_start, group_end) is one request's N split positions (dcp_mtp_token_index =
  // 0..N-1), q_tensor/kv_tensor/attn_output/topk_indices_tensor are the step's shared buffers
  // (sliced here the same way RunDsv4Attention slices them for a single meta), and
  // group_token_offset is this group's starting row in those shared buffers.
  Status RunDsv4AttentionDSparkGroup(ModelInput& model_input, size_t group_start, size_t group_end,
                                     MqaSharedAttentionMeta& mqa_shared, Tensor& q_tensor, Tensor& kv_tensor,
                                     Tensor& attn_output, Tensor& topk_indices_tensor, Tensor& layer_kv_cache_ptr,
                                     size_t group_token_offset, size_t q_stride, size_t kv_stride,
                                     std::shared_ptr<DcpCommunicator> dcp_communicator, int dcp_rank,
                                     ForwardingContext& forwarding_context);

  // ── Q path ──────────────────────────────────────────────────────────────────
  // wqkv_a: [hidden_size → q_lora_rank + head_dim], replicated
  std::unique_ptr<Linear> wqkv_a_proj_;
  // Parallel q_norm + kv_norm: strided RMSNorm on q_lora_rank and head_dim
  std::unique_ptr<Layernorm> qkv_a_norm_;
  // wq_b: [q_lora_rank → n_heads * head_dim], TP column-parallel
  std::unique_ptr<Linear> wq_b_proj_;

  // ── KV path ─────────────────────────────────────────────────────────────────
  // (kv_norm is fused into qkv_a_norm_ above)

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

  // ── Flags & dimensions ───────────────────────────────────────────────────────
  int layer_idx_;
  int local_layer_idx_;  // = attn_config.idx (0-based within this pipeline node); used to look up
                         //   per-layer pool offset for SWA buffer pre/post copy.
  // 0 = no compression, 4 = C4 sparse, 128 = C128 compression
  uint32_t compress_ratio_;

  // KV cache element format. Selects the expanded-Q layout the write/attend split produces and
  // consumes: kFp8DsMla expands Q to 64 heads of the model dtype, kFp8E4M3 emits DENSE fp8 at the
  // true n_local_heads_ width (see FlashDsv4AttentionLayer::ForwardAttendOnlyT). RunDsv4AttentionCP
  // needs it so its cp_*_expanded_q views carry the matching width and element size -- CpCommunicator
  // ::ScatterToLocal derives its row stride from the tensor's own GetTotalBytes()/rows.
  DataType kv_cache_dtype_ = DataType::TYPE_INVALID;

  // Context parallelism (prefill): only used to gate the internal AllGatherKv this module runs for
  // compressor_/c4_indexer_'s benefit (see Forward). The attention-step scatter/gather of the trunk
  // hidden state itself is the caller's (DeepSeekV4DecoderLayer::Forward's) responsibility, mirrored
  // from MultiHeadLatentAttention's split with its own decoder layer.
  int cp_size_ = 1;
  int cp_rank_ = 0;
  int dcp_size_ = 1;
  int dcp_rank_ = 0;

  // Q-side CP localization of the C4 indexer is enabled iff CP is active. DSV4 never uses the
  // hierarchical indexer, so this matches PrepareFlashIndexer's `cp_size > 1 && !hierarchical` gate;
  // keeping the two in lockstep avoids the stale two-site predicate hazard.
  bool CpLocalIndexerEnabled() const { return cp_size_ > 1; }

  // Dimension fields derived from model config at construction time
  uint32_t head_dim_;      // qk_nope_head_dim + qk_rope_head_dim
  uint32_t q_lora_rank_;   // LoRA rank for Q projection
  uint32_t o_lora_rank_;   // LoRA rank for output projection
  size_t n_local_heads_;   // head_num / attn_tensor_parallel_size
  size_t o_local_groups_;  // o_groups / attn_tensor_parallel_size
  size_t atp_size_ = 1;    // attn_tensor_parallel_size; ==1 under KLLM_PCP_OPT_ATTN_TP1 (no head shard)
  // add-card + decode DP grouping: compact output layout + all_gather merge hold only under this
  // topology; otherwise the full-batch layout + zero-pad + node-wide AllReduce path must be used.
  bool dp_grouping_active_ = false;

  // ── Shared pre-allocated buffers ────────────────────────────────────────────
  Dsv4AttnBuffer& dsv4_attn_buffer_;

  // ── Compressor / C4Indexer ──────────────────────────────────────────────────
  // Non-null when compress_ratio_ != 0.
  std::unique_ptr<Compressor> compressor_;
  // Non-null when compress_ratio_ == 4.
  std::unique_ptr<C4Indexer> c4_indexer_;
};

}  // namespace ksana_llm
