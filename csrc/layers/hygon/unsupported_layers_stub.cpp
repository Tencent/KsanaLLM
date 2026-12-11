/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Complete the common layer interfaces without enabling unsupported computation.
#include "layers/attn_res_layer.h"
#include "layers/compressor_layer.h"
#include "layers/copy_layer.h"
#include "layers/dspark_layer.h"
#include "layers/engram_layer.h"
#include "layers/flash_dsv4_attention_layer.h"
#include "layers/flash_mla_attention_layer.h"
#include "layers/flash_sparse_mla_attention_layer.h"
#include "layers/flash_sparse_mla_indexer_layer.h"
#include "layers/gated_deltanet_layer.h"
#include "layers/hyper_connection_layer.h"
#include "layers/kda_attention_layer.h"
#include "layers/mhc_layer.h"
#include "layers/paged_dsv4_attention_layer.h"
#include "layers/paged_mla_attention_layer.h"
#include "layers/paged_sparse_mla_attention_layer.h"
#include "layers/paged_sparse_mla_indexer_layer.h"
#include "layers/ple_layer.h"
#include "layers/topk_layer.h"

namespace ksana_llm {

// Qwen4Exp is linked by the common model factory, but these layers have no DCU kernels.
Status HyperConnectionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                  std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

size_t HyperConnectionLayer::GetWorkspaceSize() { return 0; }

Status HyperConnectionLayer::ForwardMix(const Tensor*, const Tensor*, const Tensor*, const Tensor*, Tensor*, Tensor*,
                                        const LayerExecContext&) {
  KLLM_THROW("HyperConnectionLayer::ForwardMix is not implemented on DCU.");
}

Status HyperConnectionLayer::ForwardCombine(const Tensor*, const Tensor*, const Tensor*, const Tensor*, Tensor*,
                                            const LayerExecContext&) {
  KLLM_THROW("HyperConnectionLayer::ForwardCombine is not implemented on DCU.");
}

Status PleLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

size_t PleLayer::GetWorkspaceSize() { return 0; }

Status PleLayer::ForwardEmbedding(const Tensor*, const PleWeights&, const PleBatch&, const Tensor*, int64_t, int64_t,
                                  PleScratch*, const LayerExecContext&) {
  KLLM_THROW("PleLayer::ForwardEmbedding is not implemented on DCU.");
}

Status PleLayer::ForwardProjection(const Tensor*, const PleWeights&, const PleBatch&, const Tensor*, const Tensor*,
                                   PleScratch*, Tensor*, const LayerExecContext&) {
  KLLM_THROW("PleLayer::ForwardProjection is not implemented on DCU.");
}

Status CopyLayer::Forward(const Tensor* src, Tensor* dst, size_t dst_col_offset, size_t dst_row_width,
                          const LayerExecContext& exec_ctx) {
  KLLM_THROW("CopyLayer::Forward is not implemented on DCU.");
}

Status FlashSparseMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                          std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

Status FlashSparseMlaAttentionLayer::Forward(const FlashSparseMlaAttentionInputs& inputs, Tensor* output) {
  KLLM_THROW("FlashSparseMlaAttentionLayer::Forward is not implemented on DCU.");
}

size_t FlashSparseMlaAttentionLayer::GetWorkspaceSize() { return 0; }

Status PagedSparseMlaIndexerLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                        std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

Status PagedSparseMlaIndexerLayer::Forward(const PagedSparseMlaIndexerParams& params, Tensor* output,
                                           const LayerExecContext& exec_ctx) {
  KLLM_THROW("PagedSparseMlaIndexerLayer::Forward is not implemented on DCU.");
}

size_t PagedSparseMlaIndexerLayer::GetWorkspaceSize() { return 0; }

Status AttnResLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                          std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

Status AttnResLayer::Forward(const Tensor* prefix, const Tensor* delta, const Tensor* blocks, const Tensor* norm_weight,
                             const Tensor* qk_weight, const Tensor* output_norm_weight, Tensor* output,
                             bool write_block, const LayerExecContext& exec_ctx) {
  KLLM_THROW("AttnResLayer::Forward is not implemented on DCU.");
}

Status CompressorLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                             std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

Status CompressorLayer::ForwardPrefillC4(const Tensor* kv_score_buffer_tensor, const Tensor* kv_score_input,
                                         const Tensor* score_bias, const Tensor* indices, const Tensor* extra,
                                         Tensor* compress_plan, Tensor* write_plan, const Tensor* seq_lens,
                                         const Tensor* extend_lens, const Tensor* norm_weight,
                                         const Tensor* layer_kv_cache_ptr, const Tensor* compressed_out_loc,
                                         Tensor* output, bool plan_initialized) {
  KLLM_THROW("CompressorLayer::ForwardPrefillC4 is not implemented on DCU.");
}

Status CompressorLayer::ForwardPrefillC128(const Tensor* kv_score_buffer_tensor, const Tensor* kv_score_input,
                                           const Tensor* score_bias, const Tensor* indices, const Tensor* load_indices,
                                           Tensor* compress_plan, Tensor* write_plan, const Tensor* seq_lens,
                                           const Tensor* extend_lens, const Tensor* norm_weight,
                                           const Tensor* layer_kv_cache_ptr, const Tensor* compressed_out_loc,
                                           Tensor* output, bool plan_initialized) {
  KLLM_THROW("CompressorLayer::ForwardPrefillC128 is not implemented on DCU.");
}

Status CompressorLayer::ForwardDecodeC4(const Tensor* kv_score_buffer_tensor, const Tensor* kv_score_input,
                                        const Tensor* score_bias, const Tensor* indices, const Tensor* seq_lens,
                                        const Tensor* extra, const Tensor* norm_weight,
                                        const Tensor* layer_kv_cache_ptr, const Tensor* compressed_out_loc,
                                        Tensor* output) {
  KLLM_THROW("CompressorLayer::ForwardDecodeC4 is not implemented on DCU.");
}

Status CompressorLayer::ForwardDecodeC128(const Tensor* kv_score_buffer_tensor, const Tensor* kv_score_input,
                                          const Tensor* score_bias, const Tensor* indices, const Tensor* seq_lens,
                                          const Tensor* norm_weight, const Tensor* layer_kv_cache_ptr,
                                          const Tensor* compressed_out_loc, Tensor* output) {
  KLLM_THROW("CompressorLayer::ForwardDecodeC128 is not implemented on DCU.");
}

Status CompressorLayer::ForwardC1(const Tensor* kv_score_input, const Tensor* norm_weight, const Tensor* positions,
                                  const Tensor* layer_kv_cache_ptr, const Tensor* compressed_out_loc, Tensor* output) {
  KLLM_THROW("CompressorLayer::ForwardC1 is not implemented on DCU.");
}

Status CompressorLayer::ForwardC2Prefill(const Tensor* kv_score_input, const Tensor* positions, const Tensor* indices,
                                         const Tensor* layer_state_ptr, uint32_t ring_size, const Tensor* norm_weight,
                                         const Tensor* layer_kv_cache_ptr, const Tensor* compressed_out_loc,
                                         Tensor* output) {
  KLLM_THROW("CompressorLayer::ForwardC2Prefill is not implemented on DCU.");
}

Status CompressorLayer::ForwardC2Decode(const Tensor* kv_score_input, const Tensor* positions, const Tensor* indices,
                                        const Tensor* layer_state_ptr, uint32_t ring_size, const Tensor* norm_weight,
                                        const Tensor* layer_kv_cache_ptr, const Tensor* compressed_out_loc,
                                        Tensor* output) {
  KLLM_THROW("CompressorLayer::ForwardC2Decode is not implemented on DCU.");
}

Status CompressorLayer::ForwardIndexerStore(const Tensor* k_input, const Tensor* norm_weight, float norm_eps,
                                            const Tensor* positions, const Tensor* layer_indexer_kv_cache_ptr,
                                            const Tensor* compressed_out_loc) {
  KLLM_THROW("CompressorLayer::ForwardIndexerStore is not implemented on DCU.");
}

Status FlashDsv4AttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                     std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

Status FlashDsv4AttentionLayer::Forward(const Dsv4AttentionInputs& inputs, Tensor* output) {
  KLLM_THROW("FlashDsv4AttentionLayer::Forward is not implemented on DCU.");
}

Status FlashDsv4AttentionLayer::ForwardWriteOnly(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out) {
  KLLM_THROW("FlashDsv4AttentionLayer::ForwardWriteOnly is not implemented on DCU.");
}

Status FlashDsv4AttentionLayer::ForwardKVInsertOnly(const Dsv4AttentionInputs& inputs) {
  KLLM_THROW("FlashDsv4AttentionLayer::ForwardKVInsertOnly is not implemented on DCU.");
}

Status FlashDsv4AttentionLayer::ForwardQNormRopeOnly(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out) {
  KLLM_THROW("FlashDsv4AttentionLayer::ForwardQNormRopeOnly is not implemented on DCU.");
}

Status FlashDsv4AttentionLayer::ForwardAttendOnly(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in,
                                            Tensor* output) {
  KLLM_THROW("FlashDsv4AttentionLayer::ForwardAttendOnly is not implemented on DCU.");
}

size_t FlashDsv4AttentionLayer::GetWorkspaceSize() { return 0; }

Status PagedDsv4AttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                     std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

Status PagedDsv4AttentionLayer::Forward(const Dsv4AttentionInputs& inputs, Tensor* output) {
  KLLM_THROW("PagedDsv4AttentionLayer::Forward is not implemented on DCU.");
}

Status FlashMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                    std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

Status FlashMlaAttentionLayer::Forward(const FlashMlaAttentionInputs& inputs, Tensor* output) {
  KLLM_THROW("FlashMlaAttentionLayer::Forward is not implemented on DCU.");
}

size_t FlashMlaAttentionLayer::GetWorkspaceSize() { return 0; }

Status PagedMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                    std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

Status PagedMlaAttentionLayer::Forward(const PagedMlaAttentionInputs& inputs, Tensor* output) {
  KLLM_THROW("PagedMlaAttentionLayer::Forward is not implemented on DCU.");
}

Status PagedSparseMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                          std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

Status PagedSparseMlaAttentionLayer::Forward(const PagedSparseMlaAttentionInputs& inputs, Tensor* output) {
  KLLM_THROW("PagedSparseMlaAttentionLayer::Forward is not implemented on DCU.");
}

Status FlashSparseMlaIndexerLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                        std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

Status FlashSparseMlaIndexerLayer::Forward(const FlashSparseMlaIndexerParams& params, Tensor* output,
                                           const LayerExecContext& exec_ctx) {
  KLLM_THROW("FlashSparseMlaIndexerLayer::Forward is not implemented on DCU.");
}

size_t FlashSparseMlaIndexerLayer::GetWorkspaceSize() { return 0; }

Status EngramLayer::Dequant(const void* fp8_data, const void* e8m0_scale, void* bf16_out, int64_t element_num,
                            int block_size, Stream& stream) {
  KLLM_THROW("EngramLayer::Dequant is not implemented on DCU.");
}

Status EngramLayer::CastF16ToBf16(const void* fp16_in, void* bf16_out, int64_t element_num, Stream& stream) {
  KLLM_THROW("EngramLayer::CastF16ToBf16 is not implemented on DCU.");
}

Status EngramLayer::Gate(const void* residual, const void* kv, const void* q_weight, const void* k_weight, void* out,
                         int token_num, int hc_mult, int hidden_dim, float eps, Stream& stream,
                         const int32_t* input_ids, int32_t image_token_id) {
  KLLM_THROW("EngramLayer::Gate is not implemented on DCU.");
}

bool EngramLayer::SupportsKvLayout(EngramKvLayout layout, int hc_mult, int hidden_dim) const { return false; }

Status EngramLayer::GateWithLayout(const void* residual, const void* kv, const void* q_weight, const void* k_weight,
                                   void* out, int token_num, int hc_mult, int hidden_dim, float eps, Stream& stream,
                                   const int32_t* input_ids, int32_t image_token_id, EngramKvLayout layout) {
  KLLM_THROW("EngramLayer::GateWithLayout is not implemented on DCU.");
}

Status DSparkLayer::ForwardCaptureMeanReduce(void* dst, const void* src, int num_tokens, int hc_mult, int hidden_dim,
                                             int64_t dst_pitch_bytes) {
  KLLM_THROW("DSparkLayer::ForwardCaptureMeanReduce is not implemented on DCU.");
}

Status DSparkLayer::ForwardInjectKV(void* kv_in, const void* kv_norm_weight, void* swa_kv_cache,
                                    const int64_t* positions, const void* cos_sin_cache, const int32_t* raw_out_loc,
                                    float norm_eps, int num_tokens, int64_t page_stride, int page_bits,
                                    DataType kv_cache_dtype, int64_t num_blocks) {
  KLLM_THROW("DSparkLayer::ForwardInjectKV is not implemented on DCU.");
}

Status DSparkLayer::ForwardLogitsAdd(const void* logits, const void* bias, float* out, int batch_size, int vocab_size) {
  KLLM_THROW("DSparkLayer::ForwardLogitsAdd is not implemented on DCU.");
}

Status DSparkLayer::ForwardMarkovEmbedConfidence(void* embed_out, float* out, const uint32_t* token_ids,
                                                 const void* hidden, const void* emb_table, const void* weight,
                                                 int batch_size, int hidden_dim, int markov_rank, int vocab_size,
                                                 int out_stride) {
  KLLM_THROW("DSparkLayer::ForwardMarkovEmbedConfidence is not implemented on DCU.");
}

Status MhcLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

Status MhcLayer::ForwardPreWithNorm(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale_w,
                                    const Tensor* base_w, const Tensor* norm_w, Tensor* out, Tensor* mix_h,
                                    Tensor* norm_buf, Tensor* h_post, Tensor* h_res, const LayerExecContext& exec_ctx) {
  KLLM_THROW("MhcLayer::ForwardPreWithNorm is not implemented on DCU.");
}

Status MhcLayer::ForwardPost(const Tensor* hidden, const Tensor* h_post, const Tensor* h_res, Tensor* output,
                             const LayerExecContext& exec_ctx) {
  KLLM_THROW("MhcLayer::ForwardPost is not implemented on DCU.");
}

Status MhcLayer::ForwardInitial(const Tensor* hidden, Tensor* output, const LayerExecContext& exec_ctx) {
  KLLM_THROW("MhcLayer::ForwardInitial is not implemented on DCU.");
}

Status MhcLayer::ForwardFinal(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale_w, const Tensor* base_w,
                              Tensor* out, Tensor* mix_h, Tensor* norm_buf, const LayerExecContext& exec_ctx) {
  KLLM_THROW("MhcLayer::ForwardFinal is not implemented on DCU.");
}

Status MhcLayer::ForwardPreShift(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale_w, const Tensor* base_w,
                                 Tensor* h_pre, Tensor* h_post, Tensor* h_res, Tensor* mix_h, Tensor* norm_buf,
                                 const LayerExecContext& exec_ctx) {
  KLLM_THROW("MhcLayer::ForwardPreShift is not implemented on DCU.");
}

Status MhcLayer::ForwardApplyWithNormShift(const Tensor* residual, const Tensor* prev_pre, const Tensor* norm_w,
                                           Tensor* out, const LayerExecContext& exec_ctx) {
  KLLM_THROW("MhcLayer::ForwardApplyWithNormShift is not implemented on DCU.");
}

Status MhcLayer::ForwardApplyShift(const Tensor* residual, const Tensor* prev_pre, Tensor* out,
                                   const LayerExecContext& exec_ctx) {
  KLLM_THROW("MhcLayer::ForwardApplyShift is not implemented on DCU.");
}

Status KdaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                               std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

size_t KdaAttentionLayer::GetWorkspaceSize() { return 0; }

Status KdaAttentionLayer::ForwardPrefill(const KdaPrefillInputs& inputs, Tensor* output,
                                         const LayerExecContext& exec_ctx) {
  KLLM_THROW("KdaAttentionLayer::ForwardPrefill is not implemented on DCU.");
}

Status KdaAttentionLayer::ForwardDecode(const KdaDecodeInputs& inputs, Tensor* output,
                                        const LayerExecContext& exec_ctx) {
  KLLM_THROW("KdaAttentionLayer::ForwardDecode is not implemented on DCU.");
}

Status KdaAttentionLayer::ForwardVerify(const KdaVerifyInputs& inputs, Tensor* output,
                                        const LayerExecContext& exec_ctx) {
  KLLM_THROW("KdaAttentionLayer::ForwardVerify is not implemented on DCU.");
}

Status TopKLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                       std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

Status TopKLayer::Forward(const Tensor* scores, const Tensor* seq_lens, const Tensor* page_table,
                          const Tensor* metadata, Tensor* output, const Tensor* batch_indices,
                          const LayerExecContext& exec_ctx) {
  KLLM_THROW("TopKLayer::Forward is not implemented on DCU.");
}

Status TopKLayer::ForwardDispatch(const Tensor* scores, const Tensor* row_starts, const Tensor* row_ends,
                                  const Tensor* page_table, const Tensor* workspace, const Tensor* metadata,
                                  Tensor* output, const Tensor* batch_indices, const LayerExecContext& exec_ctx) {
  KLLM_THROW("TopKLayer::ForwardDispatch is not implemented on DCU.");
}

Status TopKLayer::ForwardV2(const Tensor* scores, const Tensor* seq_lens, const Tensor* page_table,
                            const Tensor* workspace, int64_t workspace_stride_bytes, const Tensor* metadata,
                            Tensor* output, const Tensor* batch_indices, const LayerExecContext& exec_ctx) {
  KLLM_THROW("TopKLayer::ForwardV2 is not implemented on DCU.");
}

Status TopKLayer::ForwardKPool(const Tensor* scores, const Tensor* lengths, const Tensor* seq_lens,
                               const Tensor* page_table, Tensor* output, const Tensor* batch_indices,
                               const LayerExecContext& exec_ctx) {
  KLLM_THROW("TopKLayer::ForwardKPool is not implemented on DCU.");
}

}  // namespace ksana_llm
