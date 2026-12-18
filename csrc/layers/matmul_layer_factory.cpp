/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/matmul_layer_factory.h"

#include "utils/weight_layout.h"

#include "layers/matmul_base_layer.h"

#include "layers/batched_matmul_layer.h"
#include "layers/blockwise_matmul_layer.h"
#include "layers/cutlass_matmul_layer.h"
#include "layers/finegrained_mixed_dtype_gemm_layer.h"
#include "layers/fp8_matmul_layer.h"
#include "layers/machete_matmul_layer.h"
#include "layers/marlin_matmul_layer.h"
#include "layers/matmul_layer.h"
#ifdef ENABLE_CUDA
#  include "models/deepseek_v41/deepseek_v41_weight_utils.h"
#endif
#ifdef ENABLE_DCU
#  include "layers/hygon_int8_matmul_layer.h"
#endif
#ifdef ENABLE_KUNLUN
#  include "layers/kunlun_int8_matmul_layer.h"
#endif

namespace ksana_llm {

MatMulLayerFactory::MatMulLayerFactory(const RuntimeConfig& runtime_config, const int rank,
                                       std::shared_ptr<Context> context) {
  context_ = context;
  rank_ = rank;
  base_cfg_ = Singleton<Environment>::GetInstance()->GetBaseModelConfig().get();
  runtime_config_ = runtime_config;
#ifdef ENABLE_DCU
  builder_map_[{TYPE_INT8, TYPE_BF16, TYPE_BF16, QUANT_W8A8_DCU, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<DcuInt8MatMulLayer>;
#endif

  builder_map_[{TYPE_FP32, TYPE_FP32, TYPE_FP32, QUANT_NONE, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<MatMulLayer>;
  builder_map_[{TYPE_FP16, TYPE_FP16, TYPE_FP16, QUANT_NONE, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<MatMulLayer>;
  builder_map_[{TYPE_BF16, TYPE_BF16, TYPE_BF16, QUANT_NONE, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<MatMulLayer>;

  builder_map_[{TYPE_VOID, TYPE_FP32, TYPE_FP32, QUANT_NONE, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<BatchedMatMulLayer>;
  builder_map_[{TYPE_VOID, TYPE_FP16, TYPE_FP16, QUANT_NONE, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<BatchedMatMulLayer>;
  builder_map_[{TYPE_VOID, TYPE_BF16, TYPE_BF16, QUANT_NONE, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<BatchedMatMulLayer>;

#ifdef ENABLE_CUDA
  builder_map_[{TYPE_I4_GROUP, TYPE_FP16, TYPE_FP16, QUANT_GPTQ, CUTLASS_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<CutlassMatMulLayer>;
  builder_map_[{TYPE_I4_GROUP, TYPE_FP16, TYPE_FP16, QUANT_AWQ, CUTLASS_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<CutlassMatMulLayer>;

  builder_map_[{TYPE_I4_GROUP, TYPE_FP16, TYPE_FP16, QUANT_GPTQ, MARLIN_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<MarlinMatMulLayer>;
  builder_map_[{TYPE_I4_GROUP, TYPE_BF16, TYPE_BF16, QUANT_GPTQ, MARLIN_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<MarlinMatMulLayer>;
  builder_map_[{TYPE_I4_GROUP, TYPE_FP16, TYPE_FP16, QUANT_AWQ, MARLIN_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<MarlinMatMulLayer>;

  builder_map_[{TYPE_I4_GROUP, TYPE_FP16, TYPE_FP16, QUANT_GPTQ, MACHETE_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<MacheteMatMulLayer>;
  builder_map_[{TYPE_I4_GROUP, TYPE_FP16, TYPE_FP16, QUANT_AWQ, MACHETE_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<MacheteMatMulLayer>;
  builder_map_[{TYPE_I4_GROUP, TYPE_BF16, TYPE_BF16, QUANT_GPTQ, MACHETE_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<MacheteMatMulLayer>;
  builder_map_[{TYPE_I4_GROUP, TYPE_BF16, TYPE_BF16, QUANT_AWQ, MACHETE_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<MacheteMatMulLayer>;

  builder_map_[{TYPE_I4_GROUP, TYPE_FP16, TYPE_FP16, QUANT_W4A8_AWQ, CUTLASS_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<FinegrainedMixedDtypeGemmLayer>;
  builder_map_[{TYPE_I4_GROUP, TYPE_BF16, TYPE_BF16, QUANT_W4A8_AWQ, CUTLASS_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<FinegrainedMixedDtypeGemmLayer>;

#endif
#ifdef ENABLE_FP8
  builder_map_[{TYPE_FP8_E4M3, TYPE_FP32, TYPE_FP32, QUANT_FP8_E4M3, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<Fp8MatMulLayer>;
  builder_map_[{TYPE_FP8_E4M3, TYPE_FP16, TYPE_FP16, QUANT_FP8_E4M3, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<Fp8MatMulLayer>;
  builder_map_[{TYPE_FP8_E4M3, TYPE_BF16, TYPE_BF16, QUANT_FP8_E4M3, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<Fp8MatMulLayer>;

  builder_map_[{TYPE_FP8_E4M3, TYPE_FP32, TYPE_FP32, QUANT_BLOCK_FP8_E4M3, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<BlockwiseMatMulLayer>;
  builder_map_[{TYPE_FP8_E4M3, TYPE_FP16, TYPE_FP16, QUANT_BLOCK_FP8_E4M3, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<BlockwiseMatMulLayer>;
  builder_map_[{TYPE_FP8_E4M3, TYPE_BF16, TYPE_BF16, QUANT_BLOCK_FP8_E4M3, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<BlockwiseMatMulLayer>;

#endif

#ifdef ENABLE_KUNLUN
  builder_map_[{TYPE_INT8, TYPE_BF16, TYPE_BF16, QUANT_W8A8_KLX, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<KunlunInt8MatMulLayer>;
  builder_map_[{TYPE_INT8, TYPE_FP16, TYPE_FP16, QUANT_W8A8_KLX, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<KunlunInt8MatMulLayer>;
  builder_map_[{TYPE_INT8, TYPE_BF16, TYPE_BF16, QUANT_W4A8_KLX, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<KunlunInt8MatMulLayer>;
  builder_map_[{TYPE_INT8, TYPE_FP16, TYPE_FP16, QUANT_W4A8_KLX, DEFAULT_LINEAR_BACKEND}] =
      &MatMulLayerFactory::BuildLayer<KunlunInt8MatMulLayer>;
#endif
}

std::shared_ptr<MatMulBaseLayer> MatMulLayerFactory::AutoCreateLayer(std::shared_ptr<BaseWeight> base_weight,
                                                                     std::string weight_name, DataType weight_type,
                                                                     DataType input_type, DataType output_type,
                                                                     LinearComputeBackend backend,
                                                                     const std::vector<std::any>& init_params) {
  // Layout terminology: "transposed" (default) = loader ran Permute2D, weight is [k, n], GEMM uses
  // (CUBLAS_OP_N, CUBLAS_OP_N); "untransposed" (KLLM_FC_TRANS_B) = weight stays [n, k], GEMM uses
  // (CUBLAS_OP_T, CUBLAS_OP_N). Append the flag here rather than in Linear so directly created
  // layers, e.g. the reranker's standalone lm_head projection, get the same handshake.
  std::vector<std::any> params = init_params;
  if (IsUntransposedWeight(weight_name)) {
    // MatMulLayer reads the flag at index 2, behind (skip_quant, swiglu_limit); creators outside
    // Linear pass no parameters, so materialize those fixed slots first.
    while (params.size() < 2) {
      params.emplace_back();
    }
    params.push_back(true);
#ifdef ENABLE_CUDA
    const Tensor& weight = base_weight->GetModelWeights(weight_name);
    if (base_cfg_->type == "deepseek_v41" && weight.dtype == TYPE_BF16 &&
        IsV41TinyGemmWeight(weight_name, weight.shape)) {
      params.emplace_back(std::pair{static_cast<int>(weight.shape[0]), static_cast<int>(weight.shape[1])});
    }
#endif
  }
  // w4a8_awq
  const WeightStatus& weight_status = context_->device->GetWeightStatus(weight_name);
  // Quantized layers derive n/k from the quantized weight's own layout and are built through the
  // overload below that has no weight_name, so they bypass the ConsumesUntransposedWeight() check at
  // the bottom of this file. A weight registered as [n, k] must never reach one of them; reject it
  // loudly instead of letting the GEMM read the wrong dimensions.
  const auto reject_untransposed = [&weight_name]() {
    KLLM_CHECK_WITH_INFO(!IsUntransposedWeight(weight_name),
                         fmt::format("weight '{}' was kept in its loaded [n, k] layout (KLLM_FC_TRANS_B), but the "
                                     "selected quantized matmul layer does not support that layout",
                                     weight_name));
  };
#ifdef ENABLE_DCU
  if (!weight_name.empty() && base_cfg_->quant != nullptr && base_cfg_->quant->method == QUANT_W8A8_DCU) {
    const auto& weight = base_weight->GetModelWeights(weight_name);
    if (weight.dtype == TYPE_INT8) {
      reject_untransposed();
      KLLM_CHECK_WITH_INFO(weight.shape.size() == 2 && weight.weight_scales,
                           "W8A8 matrix requires bound per-channel scales: " + weight_name);
      return CreateLayer(
          TYPE_INT8, input_type, output_type,
          {DcuInt8MatMulParameters{runtime_config_.max_step_token_num, weight.shape[0], weight.shape[1]}},
          QUANT_W8A8_DCU, DEFAULT_LINEAR_BACKEND);
    }
  }
#endif
  if (weight_status.quant_mode == QUANT_W4A8_AWQ) {
    reject_untransposed();
    using Parameters = FinegrainedMixedDtypeGemmLayerParameters;
    Parameters param{.m = runtime_config_.max_step_token_num,
                     .n = weight_status.layout.at("n"),
                     .k = weight_status.layout.at("k"),
                     .group_size = 128,
                     .has_zero = false,
                     .activation_type = TYPE_FP8_E4M3,
                     .output_type = output_type};
    return CreateLayer(TYPE_I4_GROUP, input_type, output_type, {param}, QUANT_W4A8_AWQ, CUTLASS_LINEAR_BACKEND);
  }
#ifdef ENABLE_KUNLUN
  // W8A8_KLX, W4A8_KLX INT8 linear weights and load-time INT8 quantization share the per-channel GEMM.
  // BF16 weights (router gates, etc.) still fall through to the default layer.
  {
    const Tensor& quantized_weight = base_weight->GetModelWeights(weight_name);
    QuantMode quant_mode = weight_status.quant_mode;
    if (quant_mode != QUANT_W8A8_KLX && quant_mode != QUANT_W4A8_KLX) {
      quant_mode = base_cfg_->quant != nullptr ? base_cfg_->quant->method : QUANT_NONE;
    }
    const bool is_klx_int8 = quant_mode == QUANT_W8A8_KLX || quant_mode == QUANT_W4A8_KLX;
    if (quantized_weight.dtype == TYPE_INT8 && (is_klx_int8 || quantized_weight.weight_scales != nullptr)) {
      reject_untransposed();
      KLLM_CHECK_WITH_INFO(quantized_weight.shape.size() == 2, "Kunlun INT8 linear weights must have shape [N, K]");
      // K is needed before Linear requests the shared quantization workspace.
      std::vector<std::any> kunlun_params{quantized_weight.shape[1]};
      kunlun_params.insert(kunlun_params.end(), init_params.begin(), init_params.end());
      return CreateLayer(TYPE_INT8, input_type, output_type, kunlun_params, is_klx_int8 ? quant_mode : QUANT_W4A8_KLX,
                         DEFAULT_LINEAR_BACKEND);
    }
  }
#endif
  // gptq layer
  if ((base_cfg_->quant != nullptr) &&
      (base_cfg_->quant->method == QUANT_GPTQ || base_cfg_->quant->method == QUANT_AWQ)) {
    bool enable_full_shared_expert = runtime_config_.enable_full_shared_expert;
    size_t tp = enable_full_shared_expert ? 1 : runtime_config_.parallel_basic_config.tensor_parallel_size;
    size_t attn_tp = runtime_config_.parallel_basic_config.attn_tensor_parallel_size;
    size_t hidden_size = base_cfg_->hidden_units;
    size_t inter_size_per_rank = base_cfg_->inter_size;
    size_t shared_expert_inter_size_per_rank = base_cfg_->moe != nullptr ? base_cfg_->moe->shared_expert_inter_size : 0;
    if (!enable_full_shared_expert) {
      inter_size_per_rank /= tp;
      shared_expert_inter_size_per_rank /= tp;
    }
    uint32_t qk_rope_head_dim = base_cfg_->mla != nullptr ? base_cfg_->mla->qk_rope_head_dim : 0;
    uint32_t qk_nope_head_dim = base_cfg_->mla != nullptr ? base_cfg_->mla->qk_nope_head_dim : 0;
    uint32_t q_lora_rank = base_cfg_->mla != nullptr ? base_cfg_->mla->q_lora_rank : 0;
    uint32_t kv_lora_rank = base_cfg_->mla != nullptr ? base_cfg_->mla->kv_lora_rank : 0;
    uint32_t v_head_dim = base_cfg_->mla != nullptr ? base_cfg_->mla->v_head_dim : 0;
    size_t head_num = base_cfg_->head_num;
    // The inter size in config.json for the qwen1 model is twice the true inter size.
    if (base_cfg_->type == "qwen") {
      inter_size_per_rank /= 2;
    }
    size_t qkv_size = base_cfg_->size_per_head * (base_cfg_->head_num + 2 * base_cfg_->num_key_value_heads);
    // Because the layout convertion, we can't get n/k from weight shape, and have to calculate it.
    std::map<std::string, std::tuple<size_t, size_t, bool>> kn_pairs;
    // mlp
    kn_pairs["mlp.gate_proj"] = std::make_tuple(hidden_size, inter_size_per_rank, true);
    kn_pairs["mlp.up_proj"] = kn_pairs["mlp.gate_proj"];
    kn_pairs["mlp.down_proj"] = std::make_tuple(inter_size_per_rank, hidden_size, false);
    kn_pairs["mlp.shared_expert.gate_proj"] = std::make_tuple(hidden_size, shared_expert_inter_size_per_rank, true);
    kn_pairs["mlp.shared_expert.up_proj"] = kn_pairs["mlp.shared_expert.gate_proj"];
    kn_pairs["mlp.shared_expert.down_proj"] = std::make_tuple(shared_expert_inter_size_per_rank, hidden_size, false);
    kn_pairs["query_key_value"] = std::make_tuple(hidden_size, qkv_size / attn_tp, true);
    kn_pairs["q_proj"] = std::make_tuple(hidden_size, hidden_size / attn_tp, true);

    // attn
    kn_pairs["q_a_proj"] = std::make_tuple(hidden_size, q_lora_rank, false);
    kn_pairs["kv_a_lora_proj"] = std::make_tuple(hidden_size, kv_lora_rank, false);
    kn_pairs["q_b_nope_proj"] = std::make_tuple(q_lora_rank, head_num / attn_tp * qk_nope_head_dim, true);
    kn_pairs["q_b_nope_rope_proj"] =
        std::make_tuple(q_lora_rank, head_num / attn_tp * (qk_nope_head_dim + qk_rope_head_dim), true);
    kn_pairs["kv_b_nope_proj"] = std::make_tuple(kv_lora_rank, head_num / attn_tp * qk_nope_head_dim, true);
    kn_pairs["v_head_proj"] = std::make_tuple(kv_lora_rank, head_num / attn_tp * v_head_dim, true);
    if (qk_rope_head_dim > 0) {
      kn_pairs["kv_a_rope_proj"] = std::make_tuple(hidden_size, qk_rope_head_dim, false);
      kn_pairs["q_b_rope_proj"] = std::make_tuple(q_lora_rank, head_num / attn_tp * qk_rope_head_dim, true);
    }
    if (v_head_dim > 0) {  // mla
      kn_pairs["o_proj"] = std::make_tuple(head_num / attn_tp * v_head_dim, hidden_size, false);
    } else {
      kn_pairs["o_proj"] = std::make_tuple(head_num / attn_tp * base_cfg_->size_per_head, hidden_size, false);
    }

    for (const auto& kn : kn_pairs) {
      if (weight_name.find(kn.first) != std::string::npos) {
        reject_untransposed();
        std::vector<std::any> group_matmul_param;
        group_matmul_param.push_back(runtime_config_.max_step_token_num);                        // m
        group_matmul_param.push_back(std::get<1>(kn.second));                                    // n
        group_matmul_param.push_back(std::get<0>(kn.second));                                    // k
        group_matmul_param.push_back(base_cfg_->quant->group_size);                              // groupsize
        group_matmul_param.push_back(static_cast<bool>(base_cfg_->quant->method == QUANT_AWQ));  // awq
        group_matmul_param.push_back(static_cast<bool>(base_cfg_->quant->desc_act));             // gptq desc
        group_matmul_param.push_back(static_cast<bool>(std::get<2>(kn.second)));                 // k full
        group_matmul_param.push_back(true);                                                      // cuda gemv
        group_matmul_param.push_back(TYPE_I4_GROUP);                                             // weight data type
        if (weight_name.find("kv_a_rope_proj") != std::string::npos) {
          return CreateLayer(TYPE_I4_GROUP, input_type, output_type, group_matmul_param, QUANT_GPTQ,
                             MARLIN_LINEAR_BACKEND);
        }
        return CreateLayer(TYPE_I4_GROUP, input_type, output_type, group_matmul_param, QUANT_GPTQ, backend);
      }
    }
  }
  // fp8 layer
  if (base_weight->GetModelWeights(weight_name).dtype == TYPE_FP8_E4M3) {
    reject_untransposed();
    if (base_cfg_->quant->method == QUANT_BLOCK_FP8_E4M3) {
      std::vector<std::any> fp8_blockwise_matmul_params;
      fp8_blockwise_matmul_params.push_back(runtime_config_.max_step_token_num);  // m
      // weight is [n， k]
      fp8_blockwise_matmul_params.push_back(size_t(base_weight->GetModelWeights(weight_name).shape[0]));  // n
      fp8_blockwise_matmul_params.push_back(size_t(base_weight->GetModelWeights(weight_name).shape[1]));  // k
      // block_k size
      fp8_blockwise_matmul_params.push_back(base_cfg_->quant->weight_block_size[1]);
      // weight
      fp8_blockwise_matmul_params.push_back(base_weight->GetModelWeights(weight_name));
      // append init params
      for (const auto& param : init_params) {
        fp8_blockwise_matmul_params.push_back(param);
      }
      return CreateLayer(TYPE_FP8_E4M3, input_type, output_type, fp8_blockwise_matmul_params, QUANT_BLOCK_FP8_E4M3,
                         DEFAULT_LINEAR_BACKEND);
    } else {
      std::vector<std::any> fp8_matmul_params;
      // max_m_
      fp8_matmul_params.push_back(runtime_config_.max_step_token_num);
      // weight is [n, k], k is shape[1]
      fp8_matmul_params.push_back(size_t(base_weight->GetModelWeights(weight_name).shape[1]));
      return CreateLayer(TYPE_FP8_E4M3, input_type, output_type, fp8_matmul_params, QUANT_FP8_E4M3,
                         DEFAULT_LINEAR_BACKEND);
    }
  }
  // batched matmul has no weight
  if (weight_name == "" && weight_type == TYPE_VOID) {
    return CreateLayer(weight_type, input_type, output_type, init_params, QUANT_NONE, DEFAULT_LINEAR_BACKEND);
  }
  // default layer
  return CreateLayer(base_weight, weight_name, input_type, output_type, params, QUANT_NONE, DEFAULT_LINEAR_BACKEND);
}

std::shared_ptr<MatMulBaseLayer> MatMulLayerFactory::CreateLayer(std::shared_ptr<BaseWeight> base_weight,
                                                                 std::string weight_name, DataType input_type,
                                                                 DataType output_type,
                                                                 const std::vector<std::any>& init_params,
                                                                 QuantMode quant_mode, LinearComputeBackend backend) {
  DataType weight_type = base_weight->GetModelWeights(weight_name).dtype;
  // deepseek v3
  if (weight_type == TYPE_INVALID) {
    weight_type = input_type;
  }
  KLLM_LOG_DEBUG << fmt::format(
      "MatMul Creating weight_name: {}, weight_type {}, input_type {}, output_type {}, quant_mode {}, backend {}.",
      weight_name, GetTypeString(weight_type), GetTypeString(input_type), GetTypeString(output_type),
      GetQuantModeString(quant_mode), GetLinearComputeBackendString(backend));
  std::shared_ptr<MatMulBaseLayer> layer =
      CreateLayer(weight_type, input_type, output_type, init_params, quant_mode, backend);
  // A weight kept in [n, k] that lands on a layer without the flag would compute with n and k
  // swapped and silently return wrong numbers, so fail loudly instead.
  KLLM_CHECK_WITH_INFO(!IsUntransposedWeight(weight_name) || layer->ConsumesUntransposedWeight(),
                       fmt::format("weight '{}' was kept in its loaded [n, k] layout (KLLM_FC_TRANS_B), but the "
                                   "selected matmul layer does not support that layout",
                                   weight_name));
  return layer;
}

std::shared_ptr<MatMulBaseLayer> MatMulLayerFactory::CreateLayer(DataType weight_type, DataType input_type,
                                                                 DataType output_type,
                                                                 const std::vector<std::any>& init_params,
                                                                 QuantMode quant_mode, LinearComputeBackend backend) {
  auto it = builder_map_.find({weight_type, input_type, output_type, quant_mode, backend});
  if (it != builder_map_.end()) {
    std::shared_ptr<MatMulBaseLayer> layer = (this->*(it->second))();
    const Status status = layer->Init(init_params, runtime_config_, context_, rank_);
    if (quant_mode == QUANT_W8A8_DCU) KLLM_CHECK_WITH_INFO(status.OK(), status.GetMessage());
    return layer;
  } else {
    KLLM_THROW(
        fmt::format("MatMul Not support weight_type {}, input_type {}, output_type {}, quant_mode {}, backend {}.",
                    GetTypeString(weight_type), GetTypeString(input_type), GetTypeString(output_type),
                    GetQuantModeString(quant_mode), GetLinearComputeBackendString(backend)));
  }
}

}  // namespace ksana_llm
