/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Stub implementations for layers not yet supported on Kunlun backend.
// These prevent undefined vtable symbols when libtorch_serving.so is loaded.

#include "layers/add_mul_layer.h"
#include "layers/all_reduce_residual_add_norm_layer.h"
#include "layers/attn_res_layer.h"
#include "layers/compressor_layer.h"
#include "layers/dspark_layer.h"
#include "layers/engram_compute.h"
#include "layers/flash_dsv4_attention_layer.h"
#include "layers/gated_deltanet_layer.h"
#include "layers/mem_adjuster_layer.h"
#include "layers/mla_output_gate_layer.h"
#include "layers/paged_dsv4_attention_layer.h"
#include "layers/situ_mul_layer.h"
#include "modules/attention/gated_deltanet_attention.h"

namespace ksana_llm {

// AttnResLayer
Status AttnResLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                          std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}
Status AttnResLayer::Forward(const Tensor*, const Tensor*, const Tensor*, const Tensor*, const Tensor*, const Tensor*,
                             Tensor*, bool, const LayerExecContext&) {
  KLLM_THROW("AttnResLayer not supported on Kunlun.");
}

// AddMulLayer
Status AddMulLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                         std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}
Status AddMulLayer::Forward(const Tensor*, const Tensor*, Tensor*, const LayerExecContext&) {
  KLLM_THROW("AddMulLayer not supported on Kunlun.");
}

// AllReduceResidualAddNormLayer
Status AllReduceResidualAddNormLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                           std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}
Status AllReduceResidualAddNormLayer::Forward(const Tensor*, Tensor*, const LayerExecContext&) {
  KLLM_THROW("AllReduceResidualAddNormLayer not supported on Kunlun.");
}
Status AllReduceResidualAddNormLayer::Forward(const Tensor*, const Tensor*, Tensor*, const LayerExecContext&) {
  KLLM_THROW("AllReduceResidualAddNormLayer not supported on Kunlun.");
}

// MemAdjusterLayer
Status MemAdjusterLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                              std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}
Status MemAdjusterLayer::ExtractSubMatrix(const Tensor& input_tensor, Tensor& output_tensor, size_t input_offset,
                                          size_t output_n) {
  KLLM_THROW("MemAdjusterLayer::ExtractSubMatrix not supported on Kunlun.");
}

// FlashDsv4AttentionLayer: Init/Forward/GetWorkspaceSize are implemented in
// dsv4_swa_attention_layer.cpp (V4.1 Flash); only the PCP/DCP split helpers lack a Kunlun impl.
Status FlashDsv4AttentionLayer::ForwardWriteOnly(const Dsv4AttentionInputs&, Tensor*) {
  KLLM_THROW("FlashDsv4AttentionLayer::ForwardWriteOnly not supported on Kunlun.");
}
Status FlashDsv4AttentionLayer::ForwardAttendOnly(const Dsv4AttentionInputs&, Tensor&, Tensor*) {
  KLLM_THROW("FlashDsv4AttentionLayer::ForwardAttendOnly not supported on Kunlun.");
}

// PagedDsv4AttentionLayer: Init/Forward are implemented in dsv4_swa_attention_layer.cpp (V4.1
// Flash); only the PCP/DCP split helpers lack a Kunlun impl.
Status PagedDsv4AttentionLayer::ForwardWriteOnly(const Dsv4AttentionInputs&, Tensor*) {
  KLLM_THROW("PagedDsv4AttentionLayer::ForwardWriteOnly not supported on Kunlun.");
}
Status PagedDsv4AttentionLayer::ForwardAttendOnly(const Dsv4AttentionInputs&, Tensor&, Tensor*) {
  KLLM_THROW("PagedDsv4AttentionLayer::ForwardAttendOnly not supported on Kunlun.");
}

// CompressorLayer: V4 C4/C128 is unsupported; V4.1 C1/C2 is implemented in compressor_layer.cpp.
Status CompressorLayer::ForwardPrefillC4(const Tensor*, const Tensor*, const Tensor*, const Tensor*, const Tensor*,
                                        Tensor*, Tensor*, const Tensor*, const Tensor*, const Tensor*, const Tensor*,
                                        const Tensor*, Tensor*, bool) {
  KLLM_THROW("CompressorLayer::ForwardPrefillC4: the V4 C4/C128 compressor is not implemented on Kunlun.");
}
Status CompressorLayer::ForwardPrefillC128(const Tensor*, const Tensor*, const Tensor*, const Tensor*, const Tensor*,
                                          Tensor*, Tensor*, const Tensor*, const Tensor*, const Tensor*, const Tensor*,
                                          const Tensor*, Tensor*, bool) {
  KLLM_THROW("CompressorLayer::ForwardPrefillC128: the V4 C4/C128 compressor is not implemented on Kunlun.");
}
Status CompressorLayer::ForwardDecodeC4(const Tensor*, const Tensor*, const Tensor*, const Tensor*, const Tensor*,
                                       const Tensor*, const Tensor*, const Tensor*, const Tensor*, Tensor*) {
  KLLM_THROW("CompressorLayer::ForwardDecodeC4: the V4 C4 compressor is not implemented on Kunlun.");
}
Status CompressorLayer::ForwardDecodeC128(const Tensor*, const Tensor*, const Tensor*, const Tensor*, const Tensor*,
                                         const Tensor*, const Tensor*, const Tensor*, Tensor*) {
  KLLM_THROW("CompressorLayer::ForwardDecodeC128: the V4 C128 compressor is not implemented on Kunlun.");
}

// MlaOutputGateLayer
Status MlaOutputGateLayer::Forward(const Tensor*, const Tensor*, Tensor*, const LayerExecContext&) {
  KLLM_THROW("MlaOutputGateLayer not supported on Kunlun.");
}

// SituMulLayer
Status SituMulLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                          std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}
Status SituMulLayer::Forward(const Tensor*, Tensor*, const LayerExecContext&) {
  KLLM_THROW("SituMulLayer not supported on Kunlun.");
}

// GatedDeltaNetLayer（Qwen3.5 linear attention）
Status GatedDeltaNetLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                std::shared_ptr<Context> context, int rank) {
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}
size_t GatedDeltaNetLayer::GetWorkspaceSize() { return 0; }
Status GatedDeltaNetLayer::ForwardPrefill(const GdnPrefillInputs&, Tensor*, const LayerExecContext&) {
  KLLM_THROW("GatedDeltaNetLayer not supported on Kunlun.");
}
Status GatedDeltaNetLayer::ForwardDecode(const GdnDecodeInputs&, Tensor*, const LayerExecContext&) {
  KLLM_THROW("GatedDeltaNetLayer not supported on Kunlun.");
}
// GatedDeltaNetAttention（Qwen3.5 linear attention 模型侧壳）
GatedDeltaNetAttention::GatedDeltaNetAttention(int, LayerCreationContext&, ModelCreationConfig&)
    : layer_(std::make_unique<GatedDeltaNetLayer>()) {}

Status GatedDeltaNetAttention::Forward(std::vector<Tensor>&, std::vector<Tensor>&, ForwardingContext&,
                                       Qwen35SharedAttentionMeta&, Qwen35FlashAttentionMeta&) {
  KLLM_THROW("GatedDeltaNetAttention not supported on Kunlun.");
}

void LaunchEngramDequant(const void* /*fp8_data*/, const void* /*e8m0_scale*/, void* /*bf16_out*/,
                         int64_t /*element_num*/, int /*block_size*/, void* /*stream*/) {
  KLLM_THROW("LaunchEngramDequant not supported on Kunlun.");
}
void LaunchEngramGate(const void* /*residual*/, const void* /*kv*/, const void* /*q_weight*/, const void* /*k_weight*/,
                      void* /*out*/, int /*token_num*/, int /*hc_mult*/, int /*hidden_dim*/, float /*eps*/,
                      void* /*stream*/, const int32_t* /*input_ids*/, int32_t /*image_token_id*/) {
  KLLM_THROW("LaunchEngramGate not supported on Kunlun.");
}

}  // namespace ksana_llm
