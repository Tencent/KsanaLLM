/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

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
  Tensor qkv;            // BF16 Q/KV A projection.
  Tensor compressor;     // BF16, before the compressor's optional FP32 cast.
  Tensor index_weights;  // FP32 indexer weights, transported without conversion.
};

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
  // Scratch for SparseMlaIndexer's projected Q, mirroring Dsv4AttnBuffer::q_indexer_buffer. Sized
  // for the CP full-sequence width too, so the one allocation serves both the plain and the PCP
  // call (they are mutually exclusive within a Forward, same as kv_compressed_output_buffer).
  // Without it the indexer scratch-writes Q over its `x` input, which only fits by luck.
  TensorBuffer* q_indexer_buffer = nullptr;  // [max(max_token_num, cp_full_tokens), idx_heads, idx_head_dim]
  // Only indexer/main wq_b use this workspace. Q is quantized once before both projections;
  // SP gathers local rows/scales in place. Shared across layers, which run serially on one stream.
  std::shared_ptr<LayerWorkspaceManager> q_quant_workspace_mgr;

  // ── PCP (cp_size > 1) full-sequence scratch, mirroring Dsv4AttnBuffer's cp_* fields (see that
  // struct's comments for the sizing rationale; same formulas, V4.1 shapes) ──
  TensorBuffer* cp_full_x_buffer = nullptr;           // [cp_full_tokens, hidden]
  TensorBuffer* cp_full_q_a_buffer = nullptr;         // Full Q A on CUDA, gathered C2 projection on Kunlun.
  TensorBuffer* cp_full_kv_a_buffer = nullptr;        // [cp_full_tokens, head_dim]
  TensorBuffer* cp_full_rotary_pos_buffer = nullptr;  // [cp_full_tokens] int64
  TensorBuffer* cp_full_q_buffer = nullptr;           // Full Q on CUDA, rank-local Q on Kunlun.
  TensorBuffer* cp_full_workspace_buffer = nullptr;   // [cp_full_tokens, hidden] (indexer/compressor)
  TensorBuffer* cp_full_expanded_q_buffer = nullptr;  // [cp_full_tokens, 64 * head_dim]
  // This rank's own rows after ScatterToLocal. cp_local_expanded_q_buffer is its own allocation
  // (ScatterToLocal reads cp_full_expanded_q_buffer in the same call); the two buffers below alias
  // into cp_full_expanded_q_buffer's capacity (different source tensors, no read/write hazard).
  TensorBuffer* cp_local_expanded_q_buffer = nullptr;    // [cp_local_tokens, 64 * head_dim]
  TensorBuffer* cp_local_topk_indices_buffer = nullptr;  // [cp_local_tokens, index_topk] int32
  TensorBuffer* cp_local_rotary_pos_buffer = nullptr;    // [cp_local_tokens] int64
  // SWA block indices for this rank's own rows (ScatterToLocal of mqa_meta.window_indices_tensor).
  TensorBuffer* cp_local_swa_block_indices_buffer = nullptr;  // [cp_local_tokens, kDsv41SwaSize] int32
  // DecoderLayer's scatter/gather dance scratch. Trunk-sized when CP is on; zero-sized when
  // cp_size <= 1 (never touched -- the consumer sits under cp_active_this_step).
  TensorBuffer* cp_local_hidden_buffer = nullptr;      // [cp_trunk_tokens, hidden]
  TensorBuffer* cp_full_attn_output_buffer = nullptr;  // [cp_full_tokens(+decode), hidden]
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
  Dsv41InputBuffer BindInputBuffer(const Tensor& x, const Tensor& storage, size_t token_num,
                                   ForwardingContext& context) const;

  Status ProjectInputs(const Tensor& x, const Tensor& qkv_x, Dsv41InputBuffer& projected);

  template <typename LayerT>
  Status RunDsv4Attention(LayerT* attention_layer, Dsv41MqaBatchMeta& mqa_input_info, Tensor& q_tensor,
                          Tensor& kv_tensor, Tensor& attn_output, Tensor& topk_indices_tensor, size_t token_count,
                          size_t token_offset, size_t topk_offset, size_t q_stride, size_t kv_stride,
                          Tensor* layer_kv_cache_ptr = nullptr, Tensor* layer_swa_kv_cache_ptr_tensor = nullptr);

#ifdef ENABLE_KUNLUN
  bool pcp_sp_topology_supported_ = false;
  size_t decode_tp_size_ = 1;
  std::unique_ptr<Linear> decode_wq_b_proj_;
  std::unique_ptr<Bmm> decode_wo_a_bmm_;
  std::unique_ptr<Linear> decode_wo_b_proj_;
  std::unique_ptr<FlashDsv4AttentionLayer> decode_flash_attention_layer_;
  Tensor decode_attn_sink_weight_;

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
                          Tensor& attn_output, ForwardingContext& forwarding_context,
                          const Dsv41PcpSpInputs* prepared = nullptr);
  Status PreparePcpSpInputs(SpCommunicator& sp, CpCommunicator& cp, const Tensor& storage, const Tensor& norm_storage,
                            ForwardingContext& context, Dsv41PcpSpInputs& prepared);
#else
  // PCP two-phase (mirrors Dsv4Mqa::RunDsv4AttentionCP): write over the CP group's full gathered
  // new-token set, ScatterToLocal this rank's zigzag rows, attend. It takes the per-axis metas
  // directly (FlashAttentionMeta / Dsv41MqaBatchMeta); the Kunlun variant (ENABLE_KUNLUN branch
  // above) goes through Dsv41MqaBatchMeta instead (see ForwardKunlunPcp).
  Status RunDsv4AttentionCP(std::shared_ptr<CpCommunicator> cp_communicator, FlashAttentionMeta& flash_meta,
                            Dsv41MqaBatchMeta& mqa_meta, Tensor& full_q, Tensor& full_kv, Tensor& full_rotary_pos,
                            Tensor& full_topk_indices, Tensor& attn_output, Tensor& layer_kv_cache_ptr,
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
