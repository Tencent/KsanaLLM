/* Copyright 2024 Tencent Inc.  All rights reserved.
==============================================================================*/
#pragma once
#include <type_traits>

#ifndef ENABLE_DCU
#  include "csrc/utils/nvidia/workspace.h"
#endif
#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/cutlass_extensions/gemm_configs.h"
#  include "csrc/kernels/nvidia/moe/expert_map/expert_map.h"
#endif
#include "distributed/expert_parallel/expert_parallel_manager.h"
#include "layers/base_moe_layer.h"
#include "layers/grouped_topk_layer.h"
#include "layers/topk_softplus_sqrt_layer.h"
#include "models/base/base_weight.h"

namespace ksana_llm {

struct WorkspaceInfo {
  void* workspace{};
  void* scale_probs{};
  void* fc2_output{};
  void* src_to_dest_map{};
  void* selected_experts{};
  void* lora_workspace{};
  size_t size{};
  std::vector<size_t> workspace_sizes;
};
#ifdef ENABLE_CUDA
class MoeLayer : public BaseMoeLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  // Set expert parallel manager (should be called after Init)
  virtual void SetExpertParallelManager(std::shared_ptr<ExpertParallelManager> expert_parallel_manager) override;

  virtual size_t GetWorkspaceSize() override;

  virtual Status SetWorkspaceBuffer(const std::shared_ptr<Tensor>& workspace_buffer) override;

  virtual Status Preprocess(const LayerCreateInfo& layer_info, const RuntimeConfig& runtime_config) override;

  // eplb_map/e_score_bias/input_ids are nullptr when unused.
  virtual Status Forward(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1, const Tensor* w2,
                         const Tensor* eplb_map, Tensor* output, Tensor* workspace,
                         const Tensor* e_score_bias = nullptr, const Tensor* input_ids = nullptr,
                         const LayerExecContext& exec_ctx = {}) override;

  // Test-only observability: true iff Init picked the sqrt+softplus gate.
  bool IsUsingTopkSoftplusSqrt() const { return use_topk_softplus_sqrt_; }

 private:
  // Whether the hpc-ops fused MoE is the branch this layer actually runs, for a bf16 activation
  // type. Shared by three places that must agree: the Init log, the GetWorkspaceSizeT trimming, and
  // ForwardT's dispatch. The trimming is the reason it has to be one predicate — it zeroes the
  // Triton fused-MoE buffers, so if dispatch ever falls back to InvokeFusedMoe for a configuration
  // this returns true for, that path writes into buffers of size zero.
  //
  // `hidden_states_ptr` mirrors the dispatch condition: ForwardT passes nullptr under DeepEP with
  // blockwise FP8, where the activations arrive pre-quantized and hpc is not used. Callers that have
  // no pointer yet (Init, GetWorkspaceSizeT) pass the widest case — see the comment at the call.
  template <typename T>
  bool IsHpcFusedMoeActive(const void* hidden_states_ptr) const {
    return std::is_same_v<T, __nv_bfloat16> && use_hpc_moe_ && hidden_states_ptr != nullptr &&
           (weight_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3 || weight_dtype_ == DataType::TYPE_FP8_E4M3) &&
           compute_dtype_ == weight_dtype_;
  }

  // The hidden_states_ptr ForwardT will pass for this layer's configuration, without having the
  // tensor in hand: nullptr exactly when the DeepEP blockwise path would null it out. Lets Init and
  // GetWorkspaceSizeT ask IsHpcFusedMoeActive the same question ForwardT asks.
  const void* HpcFusedMoeDispatchProbe() const {
    static constexpr int kNonNull = 0;
    return (using_deepep_ && compute_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3) ? nullptr : &kNonNull;
  }

  // 执行 GroupedTopk 计算与 Dispatch 分发
  template <typename T>
  Status ExecuteGroupedTopk(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* eplb_map,
                            Tensor* workspace, const Tensor* e_score_bias, Tensor* a1_q, Tensor* a1_scale,
                            Tensor* fp8_workspace);

  // Softplus+sqrt gating used by DeepSeek V4 (parallel to ExecuteGroupedTopk).
  template <typename T>
  Status ExecuteTopkSoftplusSqrt(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* eplb_map,
                                 Tensor* workspace, const Tensor* e_score_bias, const Tensor* input_ids, Tensor* a1_q,
                                 Tensor* a1_scale, Tensor* fp8_workspace);

  // Used for distributing and gathering topk_ids and hidden_buffer in Expert-Parallel scenarios
  Status Dispatch(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors);
  Status Combine(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors);

  Status DumpEplbData(Tensor& topk_ids);

  template <typename T>
  Status InitT(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
               std::shared_ptr<Context> context, int rank);

  template <typename T>
  size_t GetWorkspaceSizeT();

  template <typename T>
  Status PreprocessT(const LayerCreateInfo& layer_info, const RuntimeConfig& runtime_config);

  template <typename T>
  Status ForwardT(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1, const Tensor* w2,
                  const Tensor* eplb_map, Tensor* output, Tensor* workspace, const Tensor* e_score_bias,
                  const Tensor* input_ids);

 protected:
  bool SupportsTokenParallelMoe() const override { return true; }

  bool set_workspace_buffer_info_ = true;
  bool run_topk_ = true;

  size_t max_ws_bytes_;
  size_t global_expert_para_size_;  // expert_para_size* expert_world_size
  bool use_lora_ = false;

  size_t scale_probabilities_size_;
  size_t src_to_dest_map_size_;
  size_t selected_expert_size_;
  size_t lora_workspace_size_;
  size_t moe_workspace_size_;

  W4AFP8_MOE_BACKEND w4afp8_moe_backend_;

  // Normal-mode DeepEP recv hidden states. Placed at workspace offset 0 so the
  // capacity check bounds the buffer Dispatch actually writes.
  void* dispatch_recv_ = nullptr;
  size_t dispatch_recv_size = 0;

  void* topk_weights_ptr_;
  size_t topk_weights_ptr_size;
  void* topk_ids_ptr_;
  size_t topk_ids_ptr_size;
  void* intermediate_cache1_;
  size_t intermediate_cache1_size;
  void* intermediate_cache2_;
  size_t intermediate_cache2_size;
  void* intermediate_cache3_;
  size_t intermediate_cache3_size;

  // buffer_of_ids_in_kernel
  void* fused_id_buffer_;
  size_t max_fused_id_buffer_size;

  // shared space size
  size_t intermediate_cache1_and_cache3_size;

  DataType weight_dtype_;
  DataType compute_dtype_;
  std::vector<int> block_shape_;
  void* a1_q_;
  void* a2_q_;
  void* a1_scale_;
  void* a2_scale_;
  size_t a1_q_size;
  size_t a2_q_size;
  size_t a1_scale_size;
  size_t a2_scale_size;
  size_t a1_and_a2_q_size;
  size_t a1_and_a2_scale_size;

  size_t dequant_workspace_size;
  void* dequant_workspace_;

  // Low Latency mode specific buffers
  void* ll_output_ = nullptr;
  size_t ll_output_size = 0;
  void* expert_num_tokens_ = nullptr;
  size_t expert_num_tokens_size = 0;

  // InvokeFusedBatchedMoe intermediate buffers (for LL mode)
  void* batched_intermediate_output_ = nullptr;  // [num_experts, max_num_tokens, n*2]
  size_t batched_intermediate_output_size = 0;
  void* batched_silu_output_ = nullptr;  // [num_experts, max_num_tokens, n]
  size_t batched_silu_output_size = 0;

  // The vector of the best config index for every tokens number
  std::vector<size_t> config_map_;
  WorkspaceInfo workspace_info_;

  // GroupedTopk layer for handling topk computation
  std::shared_ptr<GroupedTopkLayer> grouped_topk_layer_;

  // Set from params_.scoring_func == "sqrtsoftplus". When true, topk_softplus_sqrt_layer_
  // is used for gating instead of grouped_topk_layer_.
  bool use_topk_softplus_sqrt_ = false;

  // Derived at Init: params_.layer_idx < params_.num_hash_layers. Only meaningful when
  // use_topk_softplus_sqrt_ is true.
  bool use_hash_ = false;

  // Size of the inner gate's workspace (only set when use_topk_softplus_sqrt_).
  size_t softplus_sqrt_workspace_size_ = 0;

  // Alternate gate used when use_topk_softplus_sqrt_ is true.
  std::shared_ptr<TopKSoftplusSqrtLayer> topk_softplus_sqrt_layer_;

  std::vector<llm_kernels::nvidia::cutlass_extensions::CutlassGemmConfig> tactics_;

  size_t low_latency_max_tokens_ = 0;

  // Cached at Init from the moe_impl=hpc switch; hot path (AutoInvoke) reads this instead of
  // going through GetRuntimeConfig() on every MoE call.
  bool use_hpc_moe_ = false;

  // Used for Expert-Parallel load balancer.
  bool enable_load_eplb_config_ = false;
  bool enable_dump_eplb_data_ = false;
  int eplb_dump_step_ = 0;
  std::string eplb_dump_path_;

  std::shared_ptr<llm_kernels::nvidia::moe::ExpertMap> expert_map_;

  std::shared_ptr<ExpertParallelManager> expert_parallel_manager_;
};
#endif

#ifdef ENABLE_DCU
// DCU keeps the same public MoeLayer contract as CUDA, while the private
// implementation is AITER-specific and intentionally contains no NVIDIA
// types. The DCU implementation supports the fp16, softmax/top-k, GELU expert
// layout used by gpt_moe.
class MoeLayer : public BaseMoeLayer {
 public:
  Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
              std::shared_ptr<Context> context, int rank) override;
  void SetExpertParallelManager(std::shared_ptr<ExpertParallelManager> expert_parallel_manager) override;
  size_t GetWorkspaceSize() override;
  Status SetWorkspaceBuffer(const std::shared_ptr<Tensor>& workspace_buffer) override;
  Status Preprocess(const LayerCreateInfo& layer_info, const RuntimeConfig& runtime_config) override;
  Status PreprocessWeights(Tensor* w1, Tensor* w2) override;
  Status Forward(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1, const Tensor* w2,
                 const Tensor* eplb_map, Tensor* output, Tensor* workspace, const Tensor* e_score_bias = nullptr,
                 const Tensor* input_ids = nullptr, const LayerExecContext& exec_ctx = {}) override;

  Status ForwardFusedSharedExpert(const Tensor* hidden_states, const Tensor* gating_output,
                                  const Tensor* shared_expert_gate, const Tensor* w1, const Tensor* w2, Tensor* output,
                                  Tensor* workspace, const LayerExecContext& exec_ctx = {}) override;

 private:
  std::shared_ptr<ExpertParallelManager> expert_parallel_manager_;
  bool weights_shuffled_{false};
};
#endif
}  // namespace ksana_llm
