/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/kunlun_moe_layer.h"

#include <algorithm>
#include <type_traits>
#include <vector>

#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/moe_kernel_wrapper.h"
#include "kernels/kunlun/quant_gemm_wrapper.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {

struct MoeQuantWorkspaceLayout {
  size_t sorted_int8;
  size_t act_int8;
  size_t act_scale1;
  size_t act_scale2;
  size_t end;
};

// W4A8 FC1 consumes sorted_int8 before SwiGLU writes act_int8 on the same stream,
// so these inputs share storage. W8A8 keeps its existing independent buffers.
// Use the same layout when sizing and slicing, including alignment after LOD.
MoeQuantWorkspaceLayout GetMoeQuantWorkspaceLayout(size_t offset, size_t m, size_t topk, size_t hidden, size_t inter,
                                                   bool reuse_inputs) {
  auto reserve = [&offset](size_t bytes) {
    offset = (offset + 63) & ~size_t{63};
    const size_t begin = offset;
    offset += bytes;
    return begin;
  };
  const size_t sorted_int8 = reserve(m * topk * (reuse_inputs ? std::max(hidden, inter) : hidden));
  const size_t act_int8 = reuse_inputs ? sorted_int8 : reserve(m * topk * inter);
  const size_t act_scale1 = reserve(m * topk * sizeof(float));
  const size_t act_scale2 = reserve(m * topk * sizeof(float));
  return {sorted_int8, act_int8, act_scale1, act_scale2, offset};
}

}  // namespace

// MoE expert FCs go through the current MoeDescV5 + MoeEpilogueV2 entry (XpuMoeFcFusionV5 /
// XpuMoeFcFusionInt8), and for non-gated GELU experts the activation is folded into the FC1 epilogue, so
// no separate GELU kernel runs. Mirrors xsglang's klx_fused_experts.cc (`fuse_fc_activation = !is_gated`,
// `Activation_t::GELU`) — the only xsglang MoE path that covers non-gated GELU at all (klx_fused_moe.cc
// is gated-only).
//
// Gated SwiGLU deliberately keeps its separate activation kernel: the fused SWISH_GLU epilogue is not
// usable on bf16 (xsglang marks it broken — klx_fused_experts.cc kFusedSwigluBroken), so only the
// non-gated case folds.
//
// FC2 (down projection) never folds an activation, so it keeps the legacy XpuMoeFcFusion entry.
Status KunlunMoeLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                            std::shared_ptr<Context> context, int rank) {
  context_ = context;
  rank_ = rank;
  inter_data_type_ = runtime_config.inter_data_type;

  // All MoE layer variants now receive a single MoeLayerParameters struct (see MoeLayerFactory).
  params_ = std::any_cast<MoeLayerParameters>(parameters.front());
  max_token_num_ = params_.max_token_num;
  layer_idx_ = params_.layer_idx;
  expert_num_per_node_ = params_.expert_num_per_node;
  expert_hidden_size_ = params_.expert_hidden_size;
  expert_inter_size_ = params_.expert_inter_size;
  expert_topk_ = params_.expert_topk;
  num_expert_group_ = params_.num_expert_group;
  topk_group_ = params_.expert_groups_topk;
  scoring_func_ = params_.scoring_func;
  // Routing-weight renormalization on Kunlun is driven by norm_topk_prob_ alone (see the softmax
  // branches in ForwardT). But the framework carries TWO independent signals for "renormalize the
  // selected top-k routing weights to sum to 1": some models set moe_config.norm_topk_prob (Qwen),
  // others express it via the MoeScaleNormMode::RE_NORM construction argument (gpt_moe, Mixtral) and
  // leave norm_topk_prob at its false default. The NVIDIA MoE honors BOTH (nvidia/moe_layer.cpp:624
  // keys the RENORMALIZE dispatch off moe_scale_norm_mode). Kunlun previously honored only
  // norm_topk_prob_, so an RE_NORM-only model (gpt_moe: topk=2, expects the two selected expert
  // weights to sum to 1) silently ran with raw un-normalized softmax weights — each expert output
  // scaled down, compounding across layers into catastrophically wrong logits. Fold RE_NORM in here
  // so the two backends agree. (Sigmoid-routing models are unaffected: they take the separate
  // scoring_func_=="sigmoid" branch below and already set norm_topk_prob=true via their config.)
  norm_topk_prob_ = params_.norm_topk_prob || (params_.moe_scale_norm_mode == MoeScaleNormMode::RE_NORM);
  routed_scaling_factor_ = params_.routed_scaling_factor;
  use_e_score_correction_bias_ = params_.use_e_score_correction_bias;
  // Expert weight quant dtype drives the W4A8 (INT4x2) dispatch below.
  const DataType int_weight_dtype = params_.int_weight_dtype;

  // Determine if expert weights are W4A8 quantized (INT4 packed in pairs, aligned with CUDA dispatch)
  is_w4a8_quantized_ = (int_weight_dtype == DataType::TYPE_INT4x2);
  // Determine if expert weights are W8A8 INT8 (hy_v3 w8a8_int8): plain int8 weights, per-channel
  // max-abs scales, dynamic per-token activation quantization.
  is_w8a8_quantized_ = (int_weight_dtype == DataType::TYPE_INT8);

  // INT8 (W8A8) experts, yaml setting.global.enable_moe_int8. Cached here because GetWorkspaceSize
  // (called right after Init) and ForwardT both need it, and ForwardT has no runtime_config handle.
  enable_moe_int8_ = runtime_config.enable_moe_int8;

  // Expert activation type. Mirrors nvidia/moe_layer.cpp — the framework carries the activation as a
  // string on params_, and each backend maps it to its ActivationType enum. Like the NVIDIA MoE, the
  // Kunlun MoE supports exactly two: non-gated GELU (GPT-2 style, e.g. gpt_moe) and gated SwiGLU
  // (Qwen etc., the default). Reject everything else up front, mirroring the NVIDIA MoE guard
  // (nvidia/moe_layer.cpp:609): the framework enum also has Relu and Geglu, but neither MoE backend
  // implements them, and silently treating an unknown string as SwiGLU would be wrong. params_ is
  // assigned once above and never mutated afterwards, so checking here (instead of in ForwardT)
  // fails fast at startup and avoids re-validating on every forward call.
  // With fused gate/up FC1, checkpoint activation "silu" means SwiGLU: silu(gate) * up.
  KLLM_CHECK_WITH_INFO(params_.activation_function == "swiglu" || params_.activation_function == "silu" ||
                           params_.activation_function == "gelu",
                       fmt::format("KunlunMoeLayer: unsupported activation function: {}. Only silu/swiglu and gelu "
                                   "are supported (Relu/Geglu not implemented).",
                                   params_.activation_function));
  act_type_ = (params_.activation_function == "gelu") ? ActivationType::Gelu : ActivationType::Swiglu;
  // Among the two supported types only SwiGLU is gated (its expert FC1 is a fused gate|up projection,
  // output dim 2*I; non-gated GELU's FC1 is a single up-projection, output dim I). NOTE: at the
  // framework level Geglu is ALSO a gated activation (see nvidia IsGatedActivation), so this equality
  // is not a general is-gated test — it is only correct because the guard above has already reduced the
  // set to {Gelu, Swiglu}. We do not fold Geglu in here: it would need a gelu-based gate, not the
  // silu-based XpuSwiglu path, so mislabeling it gated would silently apply the wrong activation.
  is_gated_ = (act_type_ == ActivationType::Swiglu);

  // The W4A8 quantized expert path (XpuSiluAndMulQuantUnt) only implements the gated SwiGLU
  // activation; reject the W4A8 + non-gated GELU combination here instead of on every forward call.
  KLLM_CHECK_WITH_INFO(!is_w4a8_quantized_ || is_gated_,
                       "KunlunMoeLayer: W4A8 quantized experts only support gated SwiGLU");

  // Expert parallelism config (same formula as nvidia/moe_layer.cpp)
  KLLM_CHECK_WITH_INFO(runtime_config.parallel_basic_config.expert_world_size == 1,
                       "Kunlun platform does not support multi-node expert parallelism (expert_world_size must be 1)");
  ep_size_ = runtime_config.parallel_basic_config.expert_parallel_size *
             runtime_config.parallel_basic_config.expert_world_size;
  ep_rank_ =
      context_->global->GetExpertParallelExpertNodeRank() * runtime_config.parallel_basic_config.expert_parallel_size +
      rank_;
  expert_num_total_ = expert_num_per_node_ * ep_size_;

  KLLM_LOG_INFO << fmt::format(
      "KunlunMoeLayer::Init layer={} int_weight_dtype_raw={} is_w4a8={} is_w8a8={} "
      "experts={} topk={} hidden={} inter={} max_tokens={} scoring={} use_bias={} "
      "ep_size={} ep_rank={} num_expert_group={} topk_group={} swiglu_limit={}",
      layer_idx_, GetTypeString(int_weight_dtype), is_w4a8_quantized_, is_w8a8_quantized_, expert_num_per_node_,
      expert_topk_, expert_hidden_size_, expert_inter_size_, max_token_num_, scoring_func_,
      use_e_score_correction_bias_, ep_size_, ep_rank_, num_expert_group_, topk_group_, params_.swiglu_limit);

  if (scoring_func_ == "sigmoid" && use_e_score_correction_bias_) {
    KLLM_LOG_WARNING << fmt::format(
        "KunlunMoeLayer::Init layer={}: using XpuMoeSigmoidTopkNorm (scale={}, n_group={}, topk_group={})", layer_idx_,
        routed_scaling_factor_, num_expert_group_, topk_group_);
  }

  return Status();
}

size_t KunlunMoeLayer::GetWorkspaceSize() {
  // Workspace layout (for max_token_num_ tokens):
  //   m = max_token_num_, K = expert_topk_, H = expert_hidden_size_
  //   I = expert_inter_size_, E = expert_num_per_node_
  //
  // Using xsglang-style buffer reuse:
  //   buffer1: max(m*K*2*I, m*K*H) * sizeof(T)  → fc1_out / fc2_out
  //   buffer2: max(m*K*I, m*K*H) * sizeof(T)    → act_out / sorted_hidden
  // W4A8 omits buffer2 and instead reuses one INT8 input buffer of m*K*max(H,I).
  //   topk_scores:    m * K * sizeof(float)
  //   topk_indices:   m * K * sizeof(int)
  //   block_stat:     64 * E * sizeof(int32_t)   // assume max 64 clusters
  //   moe_index:      m * K * sizeof(int)
  //   expert_m:       E * sizeof(int)
  //   lod:            (E+1) * sizeof(int)
  const size_t m = max_token_num_;
  const size_t K = expert_topk_;
  const size_t H = expert_hidden_size_;
  const size_t I = expert_inter_size_;
  const size_t E = expert_num_per_node_;
  const size_t E_total = expert_num_total_;
  const size_t type_size = (inter_data_type_ == DataType::TYPE_FP32) ? 4 : 2;

  // ncluster upper bound (Kunlun KL3 P800 has 8 clusters typically)
  const size_t max_ncluster = 64;

  size_t buffer1_size = std::max(m * K * 2 * I, m * K * H) * type_size;
  size_t buffer2_size = is_w4a8_quantized_ ? 0 : std::max(m * K * I, m * K * H) * type_size;
  size_t topk_scores_size = m * K * sizeof(float);
  size_t topk_indices_size = m * K * sizeof(int);
  size_t block_stat_size = max_ncluster * E_total * sizeof(int32_t);
  // VL per-token routing: one int32 flag per token (image span), see XpuMoeImageMask.
  size_t image_mask_size = m * sizeof(int32_t);
  size_t moe_index_size = m * K * sizeof(int);
  size_t expert_m_size = E_total * sizeof(int);
  size_t lod_size = (E + 1) * sizeof(int);

  workspace_size_ = buffer1_size + buffer2_size + topk_scores_size + topk_indices_size + block_stat_size +
                    image_mask_size + moe_index_size + expert_m_size + lod_size;

  // Quantized activations and per-token scales for either W8A8 or W4A8 experts.
  // Reserve once for max_token_num_; Forward only slices this persistent buffer.
  if (enable_moe_int8_ || is_w4a8_quantized_ || is_w8a8_quantized_) {
    workspace_size_ = GetMoeQuantWorkspaceLayout(workspace_size_, m, K, H, I, is_w4a8_quantized_).end;
  }

  // Align to 256 bytes
  workspace_size_ = (workspace_size_ + 255) & ~255;

  KLLM_LOG_DEBUG << fmt::format("KunlunMoeLayer workspace_size={} bytes (m={} K={} H={} I={} E={})", workspace_size_, m,
                                K, H, I, E);
  return workspace_size_;
}

Status KunlunMoeLayer::SetWorkspaceBuffer(const std::shared_ptr<Tensor>& workspace_buffer) {
  workspace_buffer_ = workspace_buffer;
  return Status();
}

Status KunlunMoeLayer::Forward(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1,
                               const Tensor* w2, const Tensor* shared_output, Tensor* output, Tensor* workspace,
                               const Tensor* e_score_bias, const Tensor* input_ids, const LayerExecContext& exec_ctx) {
  // Adapt the typed BaseMoeLayer interface to the vector-based ForwardT below.
  // The unused eplb_map slot carries shared_output for fused finalize.
  // Kunlun ignores input_ids for hash gating, but it DOES support the sigmoid-routing
  // e-score-correction bias and — for the sqrtsoftplus gate — per-token VL (image-span) routing.
  // ForwardT reads the text bias from input_tensors[5] (with [4] the expert_map placeholder slot),
  // so when a bias is supplied it must be appended here. Previously the wrapper built only 4
  // elements, so ForwardT's `input_tensors.size() > 5` guard never fired and e_score_bias stayed
  // nullptr — silently disabling e-score correction and corrupting DeepSeek/Kimi grouped-topk
  // routing (garbage output).
  //
  // VL routing is forwarded out-of-band (input_ids + exec_ctx) rather than through input_tensors,
  // because the image mask is derived per token from the token ids, not from a weight tensor.
  if (exec_ctx.vl_correction_bias != nullptr) {
    KLLM_CHECK_WITH_INFO(scoring_func_ == "sqrtsoftplus" && use_e_score_correction_bias_,
                         "KunlunMoeLayer: VL routing requires sqrtsoftplus and text correction bias");
    KLLM_CHECK_WITH_INFO(input_ids != nullptr && input_ids->dtype == TYPE_INT32 && input_ids->shape.size() == 1 &&
                             input_ids->shape[0] == gating_output->shape[0],
                         "KunlunMoeLayer: VL input_ids must be int32 and token-aligned");
    KLLM_CHECK_WITH_INFO(exec_ctx.image_token_id >= 0 && exec_ctx.image_token_id <= INT32_MAX,
                         "KunlunMoeLayer: invalid image_token_id");
    KLLM_CHECK_WITH_INFO(exec_ctx.vl_correction_bias->dtype == TYPE_FP32 &&
                             exec_ctx.vl_correction_bias->shape.size() == 1 &&
                             exec_ctx.vl_correction_bias->shape[0] == expert_num_total_,
                         "KunlunMoeLayer: VL correction bias must be FP32 and match the expert count");
  }
  std::vector<Tensor> input_tensors = {*hidden_states, *gating_output, *w1, *w2};
  if (use_e_score_correction_bias_ && e_score_bias != nullptr) {
    input_tensors.emplace_back();            // [4] expert_map (unused)
    input_tensors.push_back(*e_score_bias);  // [5] e_score_correction_bias
  }
  std::vector<Tensor> output_tensors = {*output};

  Status status;
  switch (inter_data_type_) {
    case DataType::TYPE_FP16:
      status = ForwardT<float16>(input_tensors, output_tensors, input_ids, shared_output, exec_ctx);
      break;
    case DataType::TYPE_BF16:
      status = ForwardT<bfloat16>(input_tensors, output_tensors, input_ids, shared_output, exec_ctx);
      break;
    case DataType::TYPE_FP32:
      status = ForwardT<float>(input_tensors, output_tensors, input_ids, shared_output, exec_ctx);
      break;
    default:
      KLLM_THROW(fmt::format("{}: Unsupported Dtype type: {}.", __PRETTY_FUNCTION__, inter_data_type_));
  }
  // Propagate the shape/dtype ForwardT set on the local output tensor back to the caller.
  *output = output_tensors[0];
  return status;
}

template <typename T>
Status KunlunMoeLayer::ForwardT(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                                const Tensor* input_ids, const Tensor* shared_output_tensor,
                                const LayerExecContext& exec_ctx) {
  // Input tensors:
  //   [0] hidden_states [num_tokens, hidden_units]
  //   [1] gating_output [num_tokens, num_experts]
  //   [2] up_gate_proj_weight [num_experts, 2*inter_size, hidden_units(/2 if W4)]
  //   [3] down_proj_weight [num_experts, hidden_units, inter_size(/2 if W4)]
  //   [4] expert_map (ignored for kunlun)
  //   [5] e_score_correction_bias [num_experts] (optional, only when use_e_score_correction_bias_)
  // Output tensors:
  //   [0] output [num_tokens, hidden_units]
  //   [1] workspace tensor

  const int64_t m = static_cast<int64_t>(input_tensors[0].shape[0]);  // num_tokens
  const int64_t H = static_cast<int64_t>(expert_hidden_size_);
  const int64_t I = static_cast<int64_t>(expert_inter_size_);
  const int64_t E = static_cast<int64_t>(expert_num_per_node_);     // local experts (weight batch dim)
  const int64_t E_total = static_cast<int64_t>(expert_num_total_);  // total experts (routing dim)
  const int64_t K = static_cast<int64_t>(expert_topk_);
  const size_t type_size = sizeof(T);

  // Skip if no tokens
  if (m == 0) {
    output_tensors[0].shape = {0, static_cast<size_t>(H)};
    output_tensors[0].dtype = input_tensors[0].dtype;
    return Status();
  }

  KLLM_CHECK_WITH_INFO(workspace_buffer_ != nullptr, "KunlunMoeLayer: workspace buffer must be set before Forward");

  // Get device pointers
  const T* hidden_states = input_tensors[0].GetPtr<T>();
  const T* gating_output = input_tensors[1].GetPtr<T>();
  T* output = output_tensors[0].GetPtr<T>();

  // Expert weights (may be BF16 or INT8-packed-INT4)
  const void* w1_ptr = input_tensors[2].GetPtr<void>();
  const void* w2_ptr = input_tensors[3].GetPtr<void>();

  // Expert weight scales (for W4A8 path, accessed via weight_scales pointer)
  const float* w1_scale = nullptr;
  const float* w2_scale = nullptr;
  if (is_w4a8_quantized_) {
    KLLM_CHECK_WITH_INFO(input_tensors[2].weight_scales != nullptr,
                         "W4A8 MoE: up_gate_proj weight must have weight_scales bound");
    KLLM_CHECK_WITH_INFO(input_tensors[3].weight_scales != nullptr,
                         "W4A8 MoE: down_proj weight must have weight_scales bound");
    w1_scale = input_tensors[2].weight_scales->GetPtr<float>();
    w2_scale = input_tensors[3].weight_scales->GetPtr<float>();
  }

  // E-score correction bias (optional)
  const float* e_score_bias = nullptr;
  if (use_e_score_correction_bias_ && input_tensors.size() > 5) {
    KLLM_CHECK_WITH_INFO(input_tensors[5].dtype == TYPE_FP32,
                         "KunlunMoeLayer: correction bias must be FP32 (weight loader casts it at load time)");
    e_score_bias = input_tensors[5].GetPtr<float>();
  }

  xdnn::Context* ctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(GetComputeStream(exec_ctx)));
  const int64_t ncluster = ctx->ncluster();

  const T* shared_output = shared_output_tensor != nullptr ? shared_output_tensor->GetPtr<T>() : nullptr;

  // Activation type and gated-ness, validated and cached in Init (params_ never changes after Init).
  const ActivationType act_type = act_type_;
  const bool is_gated = is_gated_;
  // gpt_moe only (the sole non-gated GELU MoE): the ep==1 MoE epilogue consumes the float routing scores
  // directly, with no float->T cast, via XpuMoeFfnPostFusionFloatScore (moe_ffn_post_fusion's score dtype
  // is a separate template parameter, so this needs no change to the TopK or the score buffer). Read
  // only by the ep==1 post-fusion call below. EP uses float scores; gated W4A8 keeps the
  // activation-dtype score cast on ep==1, so other models retain their score precision.
  const bool no_cast_post_fusion = (act_type == ActivationType::Gelu);
  // Expert FC1 output width: gated SwiGLU emits a fused gate|up projection (2*I), non-gated GELU emits
  // a single up-projection (I). Computed once here and reused by both the ep==1 and ep>1 FC1 calls.
  const int64_t fc1_out_dim = is_gated ? 2 * I : I;
  // Workspace layout (carve out from workspace_buffer_)
  char* ws_base = workspace_buffer_->GetPtr<char>();
  size_t offset = 0;

  size_t buffer1_bytes = std::max(m * K * 2 * I, m * K * H) * type_size;
  size_t buffer2_bytes = is_w4a8_quantized_ ? 0 : std::max(m * K * I, m * K * H) * type_size;
  size_t topk_scores_bytes = m * K * sizeof(float);
  size_t topk_indices_bytes = m * K * sizeof(int);
  size_t block_stat_bytes = ncluster * E_total * sizeof(int32_t);
  size_t image_mask_bytes = m * sizeof(int32_t);
  size_t moe_index_bytes = m * K * sizeof(int);
  size_t expert_m_bytes = E_total * sizeof(int);
  size_t lod_bytes = (E + 1) * sizeof(int);

  T* buffer1 = reinterpret_cast<T*>(ws_base + offset);
  offset += buffer1_bytes;
  T* buffer2 = buffer2_bytes == 0 ? nullptr : reinterpret_cast<T*>(ws_base + offset);
  offset += buffer2_bytes;
  float* topk_scores = reinterpret_cast<float*>(ws_base + offset);
  offset += topk_scores_bytes;
  int* topk_indices = reinterpret_cast<int*>(ws_base + offset);
  offset += topk_indices_bytes;
  int32_t* block_stat = reinterpret_cast<int32_t*>(ws_base + offset);
  offset += block_stat_bytes;
  // VL per-token flags (0 = text, 1 = image span). Only written and consumed by the sqrtsoftplus
  // VL path; carved out unconditionally, like the other regions.
  int32_t* image_mask = reinterpret_cast<int32_t*>(ws_base + offset);
  offset += image_mask_bytes;
  int* moe_index = reinterpret_cast<int*>(ws_base + offset);
  offset += moe_index_bytes;
  int* expert_m = reinterpret_cast<int*>(ws_base + offset);
  offset += expert_m_bytes;
  int* lod = reinterpret_cast<int*>(ws_base + offset);
  offset += lod_bytes;

  int8_t* sorted_int8 = nullptr;
  int8_t* act_int8 = nullptr;
  float* act_scale1 = nullptr;
  float* act_scale2 = nullptr;
  if (enable_moe_int8_ || is_w4a8_quantized_ || is_w8a8_quantized_) {
    const auto quant_ws = GetMoeQuantWorkspaceLayout(offset, m, K, H, I, is_w4a8_quantized_);
    KLLM_CHECK_WITH_INFO(workspace_buffer_->GetTotalBytes() >= quant_ws.end,
                         "KunlunMoeLayer: workspace buffer is too small for quantized experts");
    sorted_int8 = reinterpret_cast<int8_t*>(ws_base + quant_ws.sorted_int8);
    act_int8 = reinterpret_cast<int8_t*>(ws_base + quant_ws.act_int8);
    act_scale1 = reinterpret_cast<float*>(ws_base + quant_ws.act_scale1);
    act_scale2 = reinterpret_cast<float*>(ws_base + quant_ws.act_scale2);
  }

  // Assign buffer roles
  // Single-card W4A8 quantizes the sorted BF16 rows before FC1 reuses buffer1.
  T* sorted_hidden = is_w4a8_quantized_ ? buffer1 : buffer2;
  T* fc1_out = buffer1;
  T* act_out = buffer2;
  T* fc2_out = buffer1;

  auto finalize = [&](const T* expert_output) {
    if (shared_output != nullptr) {
      Stream& stream = exec_ctx.stream ? *exec_ctx.stream : context_->device->GetPrimaryComputeStream();
      StreamWaitEvent(stream, context_->device->GetComputeSyncEvent());
    }
    if (ep_size_ > 1) {
      return XpuMoeEpFfnPostFusion<T, int>(ctx, expert_output, moe_index, topk_scores, output, m, H, K, shared_output);
    }
    if (no_cast_post_fusion) {
      return XpuMoeFfnPostFusionFloatScore<T, int>(ctx, expert_output, moe_index, topk_scores, output, m, H, K,
                                                   shared_output);
    }
    return XpuMoeFfnPostFusionF32Score<T, int>(ctx, expert_output, moe_index, topk_scores, output, m, H, K,
                                               shared_output);
  };

  int ret;

  // ═══ Step 1: Scoring + TopK routing ═══
  if (scoring_func_ == "sqrtsoftplus") {
    // Shape guard before the SDK call: a width mismatch must fail here, not as an out-of-bounds
    // kernel read that taints the card.
    KLLM_CHECK_WITH_INFO(
        input_tensors[1].shape.size() == 2 && static_cast<int64_t>(input_tensors[1].shape[1]) == E_total,
        fmt::format("KunlunMoeLayer: gate logits are [{}x{}] but the routing width is {}", input_tensors[1].shape[0],
                    input_tensors[1].shape.size() > 1 ? input_tensors[1].shape[1] : 0, E_total));
    // DeepSeek-V4: score = sqrt(softplus(logits)) → top-k → renormalize → × routed_scaling_factor.
    // Falling through to the softmax branches below (what used to happen) replaced this with
    // softmax routing and cost ~2.3% on every layer's FFN output.
    // The reference calls `moe_topk_softplus_sqrt`, and the SDK exports the bf16-input form, so
    // the logits go in as they are: no widening, no scratch buffer, nothing that could disagree
    // with the tensor the gate GEMM just wrote. The checkpoint has no e_score_correction_bias, so
    // the correction bias is nullptr (topk path).
    // `block_stat` is not just an output: `XpuMoeFfnPreSorted` reads it below, so this gate has to
    // fill it exactly like the sigmoid/softmax branches (which is why passing nullptr here made the
    // pre-sort kernel walk a garbage histogram and fault the card).
    //
    // VL (image-span) routing: when exec_ctx carries a VL bias, image-span rows select experts with
    // it instead of the text bias. The image mask is computed on device from the token ids first.
    // The image-mask compare runs on the xpukernel context, fetched here next to its only use.
    const float* vl_bias = nullptr;
    const int32_t* vl_mask = nullptr;
    if (exec_ctx.vl_correction_bias != nullptr) {
      xpytorch::xpu::api::Context* xpuctx = static_cast<xpytorch::xpu::api::Context*>(
          context_->device->ext->GetXpuKernelContext(GetComputeStream(exec_ctx)));
      ret = XpuMoeImageMask(xpuctx, ctx, input_ids->GetPtr<int32_t>(), image_mask,
                            static_cast<int32_t>(exec_ctx.image_token_id), m);
      if (ret != 0) {
        return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: VL image mask failed (ret={})", ret));
      }
      vl_bias = exec_ctx.vl_correction_bias->GetPtr<float>();
      vl_mask = image_mask;
    }
    ret = XpuMoeTopkSoftplusSqrt<T, float, int, float>(
        ctx, gating_output, e_score_bias, topk_scores, topk_indices, block_stat, m, E_total, K, norm_topk_prob_,
        routed_scaling_factor_, /*block_num=*/ncluster, /*shared_num=*/0, /*vocab_size=*/-1, vl_bias, vl_mask);
  } else if (scoring_func_ == "sigmoid") {
    if (use_e_score_correction_bias_) {
      // Kimi-K2.6: sigmoid + grouped_topk + norm + scale bake
      // Aligned with xsglang: infer_ops::moe_sigmoid_topk_norm_fusion
      // Called when use_grouped_topk=true && correction_bias exists (xsglang always sets use_grouped_topk=true)
      const float* bias_fp32 = (input_tensors.size() > 5) ? input_tensors[5].GetPtr<float>() : nullptr;
      ret = XpuMoeSigmoidTopkNorm<T, float, int>(ctx, gating_output, bias_fp32, routed_scaling_factor_, topk_scores,
                                                 topk_indices, block_stat, m, E_total, num_expert_group_, topk_group_,
                                                 K, ncluster);
    } else {
      // Sigmoid scoring without correction_bias (fallback)
      ret =
          XpuMoeFusedGateKimiK2<T, float, int>(ctx, gating_output, e_score_bias, topk_scores, topk_indices, m, E_total,
                                               K, norm_topk_prob_, routed_scaling_factor_, block_stat, ncluster);
    }
  } else if (scoring_func_ != "softmax") {
    KLLM_LOG_WARNING << fmt::format(
        "KunlunMoeLayer: layer {} has unknown scoring_func '{}'; falling back to softmax routing. "
        "Only softmax / sigmoid / sqrtsoftplus are implemented on this backend.",
        layer_idx_, scoring_func_);
    ret = norm_topk_prob_ ? XpuMoeSoftmaxTopkNorm<T, float, int>(ctx, gating_output, topk_scores, topk_indices,
                                                                 block_stat, m, E_total, K, ncluster, /*stable=*/true)
                          : XpuMoeSoftmaxTopk<T, float, int>(ctx, gating_output, topk_scores, topk_indices, block_stat,
                                                             m, E_total, K, ncluster);
  } else if (norm_topk_prob_) {
    // Softmax + TopK + Normalization (Qwen3-MoE style)
    ret = XpuMoeSoftmaxTopkNorm<T, float, int>(ctx, gating_output, topk_scores, topk_indices, block_stat, m, E_total, K,
                                               ncluster, /*stable=*/true);
  } else {
    // Softmax + TopK only (Qwen2-MoE style)
    ret = XpuMoeSoftmaxTopk<T, float, int>(ctx, gating_output, topk_scores, topk_indices, block_stat, m, E_total, K,
                                           ncluster);
  }
  if (ret != 0) {
    return Status(RET_RUNTIME_FAILED,
                  fmt::format("KunlunMoeLayer: Scoring/TopK failed (scoring={}, ret={})", scoring_func_, ret));
  }

  // ═══ Step 2~6: Expert computation (pre-sort → FC1 → act → FC2 → post-fusion) ═══
  // Each branch calls its own EP-aware pre-sort variant.
  //
  // INT8 (W8A8) experts: setting.global.enable_moe_int8, with the weights converted at load time by
  // GptMoeWeightLoader. Detected from the weights themselves (TYPE_INT8) in addition to the switch, so
  // a model whose loader left its experts in fp16/bf16 can never be fed to an int8 GEMM even if the
  // switch is set globally. `!is_w4a8_quantized_` keeps W4A8 (INT4 packed into INT8 storage, which
  // also tags its weights TYPE_INT8) on its own path.
  const bool int8_experts = (enable_moe_int8_ || is_w8a8_quantized_) && !is_w4a8_quantized_ &&
                            input_tensors[2].dtype == DataType::TYPE_INT8 &&
                            input_tensors[3].dtype == DataType::TYPE_INT8;

  if (int8_experts && is_gated) {
    // ─── INT8 (W8A8) gated SwiGLU expert path ───
    // hy_v3 w8a8_int8: per-expert INT8 weights with per-channel max-abs scales, activations
    // quantized dynamically per token. ep==1 uses the non-EP pre-sort, ep>1 fuses the EP
    // pre-sort with the activation quantization (same split as the BF16 and W4A8 paths).
    if constexpr (std::is_same_v<T, float>) {
      return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: INT8 MoE not supported for fp32 dtype");
    } else {
      KLLM_CHECK_WITH_INFO(input_tensors[2].weight_scales != nullptr,
                           "INT8 MoE: up_gate_proj weight must have weight_scales bound");
      KLLM_CHECK_WITH_INFO(input_tensors[3].weight_scales != nullptr,
                           "INT8 MoE: down_proj weight must have weight_scales bound");
      const int8_t* w1_int8 = static_cast<const int8_t*>(w1_ptr);
      const int8_t* w2_int8 = static_cast<const int8_t*>(w2_ptr);
      const float* w1_int8_scale = input_tensors[2].weight_scales->GetPtr<float>();
      const float* w2_int8_scale = input_tensors[3].weight_scales->GetPtr<float>();

      // MoeDesc tokens/topk: ep==1 keeps (m, K); ep>1 flattens the pre-sorted topk dimension.
      const int64_t fc_tokens = (ep_size_ > 1) ? m * K : m;
      const int64_t fc_topk = (ep_size_ > 1) ? 1 : K;

      // Step 2+3a: sort the gathered tokens and quantize them to INT8 for FC1.
      if (ep_size_ == 1) {
        ret = XpuMoeFfnPreSorted<T, int>(ctx, hidden_states, topk_indices, block_stat, sorted_hidden, moe_index,
                                         expert_m, lod, m, H, E, K, ncluster);
        if (ret != 0)
          return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: INT8 FfnPreSorted failed (ret={})", ret));
        ret = XpuPerTokenQuantInt8<T>(ctx, sorted_hidden, sorted_int8, act_scale1, m * K, H);
        if (ret != 0)
          return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: INT8 FC1-input quant failed (ret={})", ret));
      } else {
        ret =
            XpuMoeEpPreSortedQuant2d<T, int>(ctx, hidden_states, topk_indices, block_stat, sorted_int8, moe_index,
                                             expert_m, lod, act_scale1, m, H, E_total, K, ncluster, ep_size_, ep_rank_);
        if (ret != 0)
          return Status(RET_RUNTIME_FAILED,
                        fmt::format("KunlunMoeLayer: INT8 EpPreSortedQuant2d failed (ret={})", ret));
      }

      // Step 3b: Expert FC1 (gate|up), output width 2*I.
      ret = XpuMoeFcFusionInt8<T, int>(ctx, sorted_int8, w1_int8, fc1_out, act_scale1, w1_int8_scale, fc_tokens,
                                       fc_topk, m * K, 2 * I, H, E, moe_index, lod, /*apply_gelu=*/false);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: INT8 FC1 failed (ret={})", ret));

      // Step 4+5a: Fused SwiGLU + INT8 quantization for FC2.
      ret = XpuSiluAndMulQuantUnt<T>(ctx, fc1_out, act_int8, act_scale2, m * K, 2 * I, m * K, lod + E,
                                     params_.swiglu_limit > 0.f ? params_.swiglu_limit : 0.f);
      if (ret != 0)
        return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: INT8 SiluAndMulQuantUnt failed (ret={})", ret));

      // Step 5b: Expert FC2 (down projection), output width H; fc1_out is dead and reused as the
      // destination, exactly as in the BF16 and legacy INT8 paths.
      ret = XpuMoeFcFusionInt8<T, int>(ctx, act_int8, w2_int8, fc2_out, act_scale2, w2_int8_scale, fc_tokens, fc_topk,
                                       m * K, H, I, E, moe_index, lod, /*apply_gelu=*/false);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: INT8 FC2 failed (ret={})", ret));

      ret = finalize(fc2_out);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: INT8 PostFusion failed");
    }
  } else if (int8_experts) {
    // Scoped to ep_size=1 non-gated GELU, i.e. exactly gpt_moe: that is the only configuration whose
    // loader quantizes the experts (GptMoeWeightLoader), and the only Kunlun MoE model with non-gated
    // GELU experts. Fail loudly rather than silently misreading the int8 weights anywhere else.
    if (ep_size_ != 1 || is_gated) {
      return Status(RET_RUNTIME_FAILED,
                    "KunlunMoeLayer: INT8 experts are only supported for ep_size=1 non-gated GELU (gpt_moe)");
    }
    if constexpr (std::is_same_v<T, float>) {
      return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: INT8 MoE not supported for fp32 dtype");
    } else {
      KLLM_CHECK_WITH_INFO(input_tensors[2].weight_scales != nullptr,
                           "INT8 MoE: up_gate_proj weight must have weight_scales bound");
      KLLM_CHECK_WITH_INFO(input_tensors[3].weight_scales != nullptr,
                           "INT8 MoE: down_proj weight must have weight_scales bound");
      const int8_t* w1_int8 = static_cast<const int8_t*>(w1_ptr);
      const int8_t* w2_int8 = static_cast<const int8_t*>(w2_ptr);
      const float* w1_int8_scale = input_tensors[2].weight_scales->GetPtr<float>();
      const float* w2_int8_scale = input_tensors[3].weight_scales->GetPtr<float>();

      // Step 2: Pre-sort — identical layout to the bf16 ep==1 path (sorted_hidden == buffer2).
      ret = XpuMoeFfnPreSorted<T, int>(ctx, hidden_states, topk_indices, block_stat, sorted_hidden, moe_index, expert_m,
                                       lod, m, H, E, K, ncluster);
      if (ret != 0)
        return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: INT8 FfnPreSorted failed (ret={})", ret));

      // Step 3a: per-token INT8 quantization of the gathered activations (FC1 input).
      ret = XpuPerTokenQuantInt8<T>(ctx, sorted_hidden, sorted_int8, act_scale1, m * K, H);
      if (ret != 0)
        return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: INT8 FC1-input quant failed (ret={})", ret));

      // Step 3b: Expert FC1 (non-gated GELU → single up-projection, output width I), with the GELU folded
      // into the epilogue: FC1 writes the activated result straight into fc1_out, so there is no separate
      // GELU kernel and no Step 4. The int8 input is a dedicated scratch buffer, so the FC1 output buffer
      // never aliases it and the fused form is safe.
      ret = XpuMoeFcFusionInt8<T, int>(ctx, sorted_int8, w1_int8, fc1_out, act_scale1, w1_int8_scale, m, K, m * K, I, H,
                                       E, moe_index, lod, /*apply_gelu=*/true);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: INT8 FC1 failed (ret={})", ret));

      // Step 5a: per-token INT8 quantization of the GELU output (FC2 input).
      ret = XpuPerTokenQuantInt8<T>(ctx, fc1_out, act_int8, act_scale2, m * K, I);
      if (ret != 0)
        return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: INT8 FC2-input quant failed (ret={})", ret));

      // Step 5b: Expert FC2 (down projection, output width H). Never folds an activation.
      ret = XpuMoeFcFusionInt8<T, int>(ctx, act_int8, w2_int8, fc2_out, act_scale2, w2_int8_scale, m, K, m * K, H, I, E,
                                       moe_index, lod, /*apply_gelu=*/false);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: INT8 FC2 failed (ret={})", ret));

      // Step 6: Post-fusion — gpt_moe consumes the float routing scores directly (no cast).
      ret = finalize(fc2_out);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: INT8 PostFusion failed");
    }  // end if constexpr (!float)
  } else if (is_w4a8_quantized_) {
    // ─── W4A8 INT4 quantized expert path (aligned with klx_ep_moe.cc) ───
    // (W4A8 + non-gated GELU is rejected in Init)
    if constexpr (std::is_same_v<T, float>) {
      return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: W4A8 MoE not supported for fp32 dtype");
    } else {
      if (ep_size_ == 1) {
        // Single card follows klx_fused_moe: sort the bf16 tokens, then quant2d.
        // moe_ep_pre_sorted_quant2d is the multi-card kernel and rejects ep_size == 1.
        ret = XpuMoeFfnPreSorted<T, int>(ctx, hidden_states, topk_indices, block_stat, sorted_hidden, moe_index,
                                         expert_m, lod, m, H, E, K, ncluster);
        if (ret != 0) {
          return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: W4A8 FfnPreSorted failed (ret={})", ret));
        }
        ret = XpuPerTokenQuantInt8<T>(ctx, sorted_hidden, sorted_int8, act_scale1, m * K, H);
        if (ret != 0) {
          return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: W4A8 quant2d failed (ret={})", ret));
        }
      } else {
        // Step 2+3a: EP fused pre-sort + INT8 quantization
        ret =
            XpuMoeEpPreSortedQuant2d<T, int>(ctx, hidden_states, topk_indices, block_stat, sorted_int8, moe_index,
                                             expert_m, lod, act_scale1, m, H, E_total, K, ncluster, ep_size_, ep_rank_);
        if (ret != 0) {
          return Status(RET_RUNTIME_FAILED,
                        fmt::format("KunlunMoeLayer: W4A8 EpPreSortedQuant2d failed (ret={})", ret));
        }
      }

      // MoeDesc tokens/topk: EP mode flattens topk dimension (matches klx_ep_moe.cc)
      // ep_size==1: tokens=m, topk=K (matches klx_fused_moe.cc)
      // ep_size>1:  tokens=m*K, topk=1 (matches klx_ep_moe.cc, pre_sorted already expanded)
      const int64_t fc_tokens = (ep_size_ > 1) ? m * K : m;
      const int64_t fc_topk = (ep_size_ > 1) ? 1 : K;

      // Step 3b: Expert FC1 (gate_up projection) via wrapper
      ret = XpuMoeW4A8FcFusion<T, int>(ctx, sorted_int8, w1_ptr, fc1_out, act_scale1, w1_scale, fc_tokens, fc_topk,
                                       m * K, 2 * I, H, E, moe_index, lod);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: W4A8 FC1 failed (ret={})", ret));

      // Step 4+5a: SwiGLU + INT8 quant via the wrapper. The wrapper forwards limit to
      // infer_ops::silu_and_mul_quant_unt with limit_mode=1 when limit > 0 (xsglang's swiglu_limit
      // semantics: silu(min(gate, limit)) * clamp(up, -limit, limit), no product clamp)
      ret = XpuSiluAndMulQuantUnt<T>(ctx, fc1_out, act_int8, act_scale2, m * K, 2 * I, m * K, lod + E,
                                     params_.swiglu_limit > 0.f ? params_.swiglu_limit : 0.f);
      if (ret != 0)
        return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: W4A8 SiluAndMulQuantUnt failed (ret={})", ret));

      // Step 5b: Expert FC2 (down projection) via wrapper
      ret = XpuMoeW4A8FcFusion<T, int>(ctx, act_int8, w2_ptr, fc2_out, act_scale2, w2_scale, fc_tokens, fc_topk, m * K,
                                       H, I, E, moe_index, lod);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: W4A8 FC2 failed (ret={})", ret));

      // Step 6: weighted reduce, optionally seeded with the shared output.
      ret = finalize(fc2_out);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: W4A8 PostFusion failed");
    }  // end if constexpr (!float)
  } else {
    // ─── BF16 expert path ───
    const T* w1 = static_cast<const T*>(w1_ptr);
    const T* w2 = static_cast<const T*>(w2_ptr);

    if (ep_size_ == 1) {
      // ─── klx_fused_moe 流程 (ep=1, single-node) ───
      // Aligned with xsglang klx_fused_moe.cc: uses moe_ffn_pre_sorted + fixed params + moe_ffn_post_fusion

      // Step 2: Pre-sort (非EP版本，固定参数)
      ret = XpuMoeFfnPreSorted<T, int>(ctx, hidden_states, topk_indices, block_stat, sorted_hidden, moe_index, expert_m,
                                       lod, m, H, E, K, ncluster);
      if (ret != 0)
        return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: BF16 FfnPreSorted failed (ret={})", ret));

      // Step 3: Expert FC1 via the V5 entry (swiglu: fused gate|up → 2*I; gelu: single up-proj → I).
      // Non-gated GELU is folded into the epilogue, so FC1 writes the activated result straight into
      // fc1_out and Step 4 is skipped; gated SwiGLU keeps a LINEAR epilogue and runs Step 4.
      //
      // Buffer roles (see the workspace layout above): sorted_hidden == act_out == buffer2, while
      // fc1_out == fc2_out == buffer1. A fused FC1 must NOT write back into the buffer it reads from,
      // so when fusing we reverse FC2's direction instead: FC1 buffer2→buffer1 (activated),
      // FC2 buffer1→buffer2, post-fusion reads buffer2. Without fusion the roles are as before
      // (FC1 buffer2→buffer1, activation buffer1→buffer2, FC2 buffer2→buffer1).
      const bool fuse_gelu = (act_type == ActivationType::Gelu);
      T* fc2_src = fuse_gelu ? fc1_out : act_out;
      T* fc2_dst = fuse_gelu ? act_out : fc2_out;
      ret = XpuMoeFcFusionV5<T, int>(ctx, sorted_hidden, w1, fc1_out, m, K, m * K, fc1_out_dim, H, E, moe_index, lod,
                                     fuse_gelu);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: BF16 FC1 failed");

      // Step 4: activation. Only reachable for gated SwiGLU: fuse_gelu is exactly the non-gated case, and
      // a non-gated expert's GELU was folded into the FC1 epilogue above.
      if (!fuse_gelu) {
        // Gated SwiGLU: fc1_out [m*K, 2*I] → act_out [m*K, I]
        ret = XpuSwiglu<T>(ctx, fc1_out, act_out, m * K, I, params_.swiglu_limit, /*limit_mode=*/1);
        if (ret != 0) return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: SwiGLU failed");
      }

      // Step 5: Expert FC2 (down projection, tokens=m, topk=K 固定)
      ret = XpuMoeFcFusion<T, int>(ctx, fc2_src, w2, fc2_dst, m, K, m * K, H, I, E, moe_index, lod);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: BF16 FC2 failed");

      // Step 6: Post-fusion. gpt_moe consumes the float scores directly (no float->T cast, no scratch);
      // every other model keeps the shared cast-based wrapper (klx_fused_moe版本，处理float score).
      ret = finalize(fc2_dst);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: BF16 PostFusion failed");

    } else {
      // ─── klx_ep_moe 流程 (ep>1, expert parallel) ───
      // Aligned with xsglang klx_ep_moe.cc: uses moe_ep_ffn_pre_sorted + dynamic params + moe_ep_ffn_post_fusion

      // Step 2: EP pre-sort (动态参数，支持多节点专家并行)
      ret = XpuMoeEpFfnPreSorted<T, int>(ctx, hidden_states, topk_indices, block_stat, sorted_hidden, moe_index,
                                         expert_m, lod, m, H, E_total, K, ncluster, ep_size_, ep_rank_);
      if (ret != 0)
        return Status(RET_RUNTIME_FAILED, fmt::format("KunlunMoeLayer: BF16 EpFfnPreSorted failed (ret={})", ret));

      // EP模式下tokens/topk固定为 m*K / 1 (pre_sorted已展开topk维度)
      const int64_t bf16_fc_tokens = m * K;
      const int64_t bf16_fc_topk = 1;

      // Step 3: Expert FC1 via the V5 entry (swiglu: 2*I; gelu: I). Same fused-GELU / buffer-role swap
      // as the ep==1 path above.
      const bool fuse_gelu = (act_type == ActivationType::Gelu);
      T* fc2_src = fuse_gelu ? fc1_out : act_out;
      T* fc2_dst = fuse_gelu ? act_out : fc2_out;
      ret = XpuMoeFcFusionV5<T, int>(ctx, sorted_hidden, w1, fc1_out, bf16_fc_tokens, bf16_fc_topk, m * K, fc1_out_dim,
                                     H, E, moe_index, lod, fuse_gelu);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: BF16 FC1 failed");

      // Step 4: activation. Only reachable for gated SwiGLU (see the ep==1 path).
      if (!fuse_gelu) {
        ret = XpuSwiglu<T>(ctx, fc1_out, act_out, m * K, I, params_.swiglu_limit, /*limit_mode=*/1);
        if (ret != 0) return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: SwiGLU failed");
      }

      // Step 5: Expert FC2 (down projection, EP参数)
      ret = XpuMoeFcFusion<T, int>(ctx, fc2_src, w2, fc2_dst, bf16_fc_tokens, bf16_fc_topk, m * K, H, I, E, moe_index,
                                   lod);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: BF16 FC2 failed");

      // Step 6: EP post-fusion (weighted scatter-add)
      ret = finalize(fc2_dst);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, "KunlunMoeLayer: BF16 PostFusion failed");
    }
  }

  // Set output shape
  output_tensors[0].shape = {static_cast<size_t>(m), static_cast<size_t>(H)};
  output_tensors[0].dtype = input_tensors[0].dtype;

  return Status();
}

}  // namespace ksana_llm
