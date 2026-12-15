/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "distributed/expert_parallel/expert_parallel_manager.h"
#include "layers/base_layer.h"

#ifdef ENABLE_CUDA
#  include "layers/nvidia/expert_load_monitor.h"
#endif

namespace ksana_llm {

class SharedExpertLayer;
class ForwardingContext;
// The moe experts norm mode.
enum class MoeScaleNormMode { NO_NORM = 0, RE_NORM = 1 };

struct MoeLayerParameters : public BaseLayerParameters {
  // Normalization mode for expert routing weights after top-k selection:
  // NO_NORM keeps raw probabilities; RE_NORM renormalizes selected weights to sum to 1.
  MoeScaleNormMode moe_scale_norm_mode{MoeScaleNormMode::NO_NORM};
  // Max tokens handled in one forward pass; used to size workspace buffers.
  size_t max_token_num{0};
  // Index of this MoE layer within the model; used for hash-gating checks.
  int layer_idx{0};
  // Number of experts local to this node after expert-parallel sharding.
  size_t expert_num_per_node{0};
  // Hidden dim of routed experts; equals model hidden_units, or the latent dim for LatentMoE.
  size_t expert_hidden_size{0};
  // Per-rank intermediate (FFN) size of each expert (moe_inter_size / moe_tensor_para_size).
  size_t expert_inter_size{0};
  // Number of experts selected per token (a.k.a. num_experts_per_tok).
  size_t expert_topk{0};
  // Tensor-parallel size used by the MoE layer.
  int tp_size{0};
  // Whether to use the vLLM-style grouped MoE path (InvokeGroupedTopk) instead of the default kernel.
  bool use_vllm_moe{false};
  // Grouped top-k routing (GLM4-MoE): num_expert_group = number of expert groups (n_group),
  // expert_groups_topk = number of groups selected per token (topk_group).
  uint32_t num_expert_group{1};
  uint32_t expert_groups_topk{1};
  // Router scoring function: "softmax" or "sigmoid".
  std::string scoring_func{"softmax"};
  // Expert selection method: "greedy", "fast", or "noaux_tc".
  std::string topk_method{"greedy"};
  // Whether to normalize the selected top-k routing probabilities to sum to 1.
  bool norm_topk_prob{false};
  // Scaling factor applied to routed expert output (e.g. GLM4-MoE 2.5).
  float routed_scaling_factor{1.0f};
  // Whether to apply e_score_correction_bias in top-k selection (DeepSeek-V3 / GLM4-MoE).
  bool use_e_score_correction_bias{false};
  // Whether shared experts run in full (unsharded) mode across all ranks.
  bool enable_full_shared_expert{false};
  // Quantization dtype of expert weights: fp8_weight_dtype for FP8 (FP8_E4M3 / BLOCK_FP8_E4M3),
  // int_weight_dtype for Int4/FP4 (UINT4x2, INT4x2, I4_GROUP, FP4_E2M1FN_x2); TYPE_INVALID if not quantized.
  DataType fp8_weight_dtype{DataType::TYPE_INVALID};
  DataType int_weight_dtype{DataType::TYPE_INVALID};
  // Quantization group size for int4/fp4 expert weights.
  int group_size{0};
  // Whether to multiply each expert's output by its routing weight; Llama4 uses true, most others false.
  bool apply_weight{false};
  // SwiGLU clamp limit; when >0, gate clamped to [..,limit] and up to [-limit,limit] before SiLU*Mul (DeepSeek-V4).
  float swiglu_limit{0.0f};
  // Hash-based gating (DeepSeek-V4): num_hash_layers leading layers use hash routing
  // (layer_idx < num_hash_layers); vocab_size is the model vocab used for hashing.
  uint32_t num_hash_layers{0};
  uint32_t vocab_size{0};
  // SiTU activation params (Kimi K3): when situ_beta > 0, SiTU replaces SwiGLU.
  float situ_beta{0.0f};
  float situ_linear_beta{0.0f};
  // Activation function for MoE experts: "swiglu" (default) or "gelu".
  std::string activation_function{"swiglu"};

  std::string ToString() const {
    return fmt::format(
        "moe_scale_norm_mode:{}, max_token_num:{}, layer_idx:{}, "
        "expert_num_per_node:{}, expert_hidden_size:{}, expert_inter_size:{}, "
        "expert_topk:{}, tp_size:{}, use_vllm_moe:{}, num_expert_group:{}, "
        "expert_groups_topk:{}, scoring_func:{}, topk_method:{}, "
        "norm_topk_prob:{}, routed_scaling_factor:{}, "
        "use_e_score_correction_bias:{}, enable_full_shared_expert:{}, "
        "fp8_weight_dtype:{}, int_weight_dtype:{}, group_size:{}, "
        "apply_weight:{}, swiglu_limit:{}, num_hash_layers:{}, "
        "vocab_size:{}, situ_beta:{}, situ_linear_beta:{}, "
        "activation_function:{}",
        static_cast<int>(moe_scale_norm_mode), max_token_num, layer_idx, expert_num_per_node, expert_hidden_size,
        expert_inter_size, expert_topk, tp_size, use_vllm_moe, num_expert_group, expert_groups_topk, scoring_func,
        topk_method, norm_topk_prob, routed_scaling_factor, use_e_score_correction_bias, enable_full_shared_expert,
        static_cast<int>(fp8_weight_dtype), static_cast<int>(int_weight_dtype), group_size, apply_weight, swiglu_limit,
        num_hash_layers, vocab_size, situ_beta, situ_linear_beta, activation_function);
  }
};

inline size_t TokenParallelChunkSize(size_t num_tokens, size_t tp_size) {
  return (num_tokens + tp_size - 1) / tp_size;  // ceil, so every rank gets an equal chunk
}

inline size_t TokenParallelTokenOffset(int rank, size_t num_tokens, size_t tp_size) {
  return (static_cast<size_t>(rank) % tp_size) * TokenParallelChunkSize(num_tokens, tp_size);
}

// AllGather every rank's chunk into `workspace` (holds chunk*tp rows), then copy the real
// tokens back and truncate to `original_num_tokens`.
Status TokenParallelAllGather(Tensor* inout, Tensor* workspace, size_t original_num_tokens,
                              const std::shared_ptr<Context>& context, int rank);

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN) || defined(ENABLE_DCU)
// Abstract base class for all MoE layer implementations.
// Provides a unified typed Forward interface so callers can invoke it without
// knowing the concrete subtype.
class BaseMoeLayer : public BaseLayer {
 public:
  void SetModelPerfForwardingContext(ForwardingContext* forwarding_context) {
    model_perf_forwarding_context_ = forwarding_context;
  }
  // Optional device-side weight layout conversion, performed once after loading
  // and before the first forward/graph capture. Backends without one keep the weights unchanged.
  virtual Status PreprocessWeights(Tensor* w1, Tensor* w2) { return Status(); }

  // Unified typed Forward for all MoE layer variants.
  // eplb_map, e_score_bias, input_ids may be nullptr when unused (e.g., Marlin path).
  virtual Status Forward(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1, const Tensor* w2,
                         const Tensor* eplb_map, Tensor* output, Tensor* workspace,
                         const Tensor* e_score_bias = nullptr, const Tensor* input_ids = nullptr,
                         const LayerExecContext& exec_ctx = {}) = 0;

  // Only backends that consume LayerExecContext::vl_correction_bias may opt in.
  virtual bool SupportsVlRouting() const { return false; }

  // Shared output is consumed after all expert GEMMs.
  virtual bool SupportsSharedOutputFusion() const { return false; }

  // True if this MoE backend supports absorbing one quantized shared expert
  // (stored at expert slot params_.expert_num_per_node) during Decode for `hidden_states`
  // using weights `w1`/`w2`.
  virtual bool SupportsAbsorbSharedExpert(const Tensor* hidden_states, const Tensor* w1, const Tensor* w2) const {
    return false;
  }
  // Optional backend hook for treating one shared expert as an extra expert in
  // the routed MoE GEMMs. The router logits still cover routed experts only;
  // shared_expert_gate is the already-activated per-token weight [tokens, 1].
  virtual Status ForwardFusedSharedExpert(const Tensor* hidden_states, const Tensor* gating_output,
                                          const Tensor* shared_expert_gate, const Tensor* w1, const Tensor* w2,
                                          Tensor* output, Tensor* workspace, const LayerExecContext& exec_ctx = {}) {
    return Status(RET_UNDEFINED_REFERENCE, "This MoE backend does not support shared-expert fusion.");
  }

  // Default no-op. Subclasses with expert parallel support override this.
  virtual void SetExpertParallelManager(std::shared_ptr<ExpertParallelManager> expert_parallel_manager) {}

  // ─── SBO Dispatch-Overlap support (shared by all MoE subclasses) ────────────
  // Register an externally-owned SharedExpertLayer so the operator can co-schedule
  // it on the secondary stream right after Dispatch is enqueued, hiding the
  // all-to-all latency behind SharedExpert compute.
  //
  // Lifecycle:
  //   - AttachSharedExpertForOverlap(): one-shot wiring (owner is the model layer).
  //   - BindOverlapForwardContext(): per-Forward bind of transient state.
  //   - ClearOverlapForwardContext(): per-Forward unbind (must be called by caller).
  //
  // All overlap behavior is gated by (subclass's using_deepep_ &&
  // shared_expert_for_overlap_ && overlap_forwarding_context_), so missing any wiring means we
  // silently fall back to the original Forward path.
  void AttachSharedExpertForOverlap(SharedExpertLayer* shared_expert) { shared_expert_for_overlap_ = shared_expert; }

  void BindOverlapForwardContext(ForwardingContext* forwarding_ctx, std::vector<Tensor>* hidden_in,
                                 std::vector<Tensor>* reduce_buffer, bool is_multi_token_forward) {
    overlap_forwarding_context_ = forwarding_ctx;
    overlap_hidden_in_ = hidden_in;
    overlap_reduce_buffer_ = reduce_buffer;
    overlap_is_multi_token_forward_ = is_multi_token_forward;
  }

  void ClearOverlapForwardContext() {
    overlap_forwarding_context_ = nullptr;
    overlap_hidden_in_ = nullptr;
    overlap_reduce_buffer_ = nullptr;
    overlap_is_multi_token_forward_ = false;
  }

  // True only under DeepEP token-parallel MoE; subclasses opt in via SupportsTokenParallelMoe().
  bool IsTokenParallelMoeEnabled() const {
    return SupportsTokenParallelMoe() && dp_size_ == 1 && using_deepep_ &&
           context_->global->GetTensorParallelSize() > 1;
  }

 protected:
  void SaveModelPerfTensor(const Tensor& tensor, const std::string& tensor_name);

  // Helper: launches SharedExpert on secondary stream (host-async). Called at most
  // once per Forward(), only when all overlap preconditions are met. Implementation
  // lives in base_moe_layer.cpp to keep this header free of heavy includes.
  Status DispatchOverlapLaunchSharedExpert();

  // ─── SBO Dispatch-Overlap state ───────────────────────────────────────────────
  // Non-owning. Owner is the model layer (e.g., DeepSeekV3DecoderLayer /
  // DeepSeekV4DecoderLayer), which outlives this operator. nullptr when SBO is
  // not enabled.
  SharedExpertLayer* shared_expert_for_overlap_ = nullptr;
  // Per-Forward transient state. All four are reset to null/false by
  // ClearOverlapForwardContext() to prevent stale-pointer reuse.
  ForwardingContext* overlap_forwarding_context_ = nullptr;
  std::vector<Tensor>* overlap_hidden_in_ = nullptr;
  std::vector<Tensor>* overlap_reduce_buffer_ = nullptr;
  bool overlap_is_multi_token_forward_ = false;
  ForwardingContext* model_perf_forwarding_context_ = nullptr;

  MoeLayerParameters params_;

  virtual bool SupportsTokenParallelMoe() const { return false; }

  bool using_deepep_ = false;
  bool low_latency_mode_ = false;
  bool enable_full_shared_expert_ = false;

  // Split along the token dim into equal zero-padded chunks (ncclAllGather requirement).
  void SplitMoEInputByToken(const Tensor* hidden_states, const Tensor* gating_output, Tensor& local_hidden,
                            Tensor& local_gating);

  // Real (non-padding) tokens this rank owns after SplitMoEInputByToken; returns
  // num_tokens unchanged when token-parallel MoE is off. Valid only after that split.
  size_t LocalTokenNum(size_t num_tokens) const;

#ifdef ENABLE_CUDA
  // Expert load monitor (setting.expert_load_monitor). MoeLayer and Humming
  // override Init without BaseLayer::Init, so derive the attn-DP fields here.
  void InitAttentionDataParallelFields(const RuntimeConfig& runtime_config);
  // Shared wiring: config, reporter choice (DP head) and layer registration; no-op if disabled.
  void InitExpertLoadMonitor(const RuntimeConfig& runtime_config, size_t expert_num, size_t ep_size);
  // Once per Forward: rotates the TP-group aggregation before this forward's records.
  void AggregateExpertLoadMonitor();
  // Records this rank's logical topk ids; padding rows are excluded here.
  void RecordExpertLoadMonitor(const int32_t* topk_ids, size_t num_tokens);

  // Non-null on the ranks that record when setting.expert_load_monitor.enable.
  std::shared_ptr<ExpertLoadMonitor> expert_load_monitor_;
#endif

  Status GatherMoEOutput(Tensor* output, Tensor* workspace);

  // Token count before padding, set by SplitMoEInputByToken.
  size_t original_num_tokens_ = 0;

  // Dispatch recv capacity in rows, set by subclasses (0 = unchecked).
  size_t dispatch_recv_capacity_rows_ = 0;

  Status CheckDispatchRecvRows(size_t recv_rows, size_t layer_idx) const;

  friend class TokenParallelMoeScope;
};

// RAII token-parallel split: while active, repoints hidden_states/gating_output at the local
// chunks owned by this guard, so they outlive the Forward() body. No-op when disabled.
class TokenParallelMoeScope {
 public:
  TokenParallelMoeScope(BaseMoeLayer* layer, const Tensor*& hidden_states, const Tensor*& gating_output)
      : active_(layer->IsTokenParallelMoeEnabled()) {
    if (!active_) {
      return;
    }
    layer->SplitMoEInputByToken(hidden_states, gating_output, local_hidden_, local_gating_);
    hidden_states = &local_hidden_;
    gating_output = &local_gating_;
  }

  TokenParallelMoeScope(const TokenParallelMoeScope&) = delete;
  TokenParallelMoeScope& operator=(const TokenParallelMoeScope&) = delete;

  bool IsActive() const { return active_; }

 private:
  bool active_ = false;
  Tensor local_hidden_;
  Tensor local_gating_;
};
#endif

}  // namespace ksana_llm
