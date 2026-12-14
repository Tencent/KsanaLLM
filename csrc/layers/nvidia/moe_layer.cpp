/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/moe_layer.h"

#include <algorithm>
#include <type_traits>

#include "configure/environment.h"
#include "csrc/kernels/nvidia/asymmetric_gemm/cutlass_preprocessors.h"
#include "csrc/kernels/nvidia/moe/hpc_moe/hpc_moe.h"
#include "kernels/nvidia/basic_kernel_wrapper.h"
#include "kernels/nvidia/kernel_wrapper.h"
#include "kernels/nvidia/moe_kernel_wrapper.h"
#include "layers/grouped_topk_layer.h"
#include "layers/topk_softplus_sqrt_layer.h"
#include "utils/singleton.h"
#include "utils/utils.h"

namespace ksana_llm {

Status MoeLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) {
  inter_data_type_ = runtime_config.inter_data_type;
  DISPATCH_BY_3_DTYPE(inter_data_type_, InitT, parameters, runtime_config, context, rank);
}

size_t MoeLayer::GetWorkspaceSize() { DISPATCH_BY_3_DTYPE(inter_data_type_, GetWorkspaceSizeT); }

Status MoeLayer::Preprocess(const LayerCreateInfo& layer_info, const RuntimeConfig& runtime_config) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, PreprocessT, layer_info, runtime_config);
}

template <typename T>
Status MoeLayer::InitT(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                       std::shared_ptr<Context> context, int rank) {
  context_ = context;
  rank_ = rank;
  dp_size_ = runtime_config.parallel_basic_config.attn_data_parallel_size;

  params_ = std::any_cast<MoeLayerParameters>(parameters.front());

  KLLM_LOG_INFO << fmt::format("Rank[{}] MoeLayer Init with {}", rank_, params_.ToString());

  w4afp8_moe_backend_ = runtime_config.w4afp8_moe_backend;
  use_hpc_moe_ = runtime_config.moe_backend_config.use_hpc_moe;

  // 权重&计算类型处理
  weight_dtype_ = GetDataType<T>();
  compute_dtype_ = GetDataType<T>();
  if (params_.fp8_weight_dtype == DataType::TYPE_BLOCK_FP8_E4M3) {
    weight_dtype_ = DataType::TYPE_BLOCK_FP8_E4M3;
    compute_dtype_ = DataType::TYPE_BLOCK_FP8_E4M3;
  } else if (params_.fp8_weight_dtype == DataType::TYPE_FP8_E4M3 && use_hpc_moe_) {
    // Per-tensor (static activation scale) FP8 experts. The hpc-ops fused MoE is the only
    // per-tensor path MoeLayer has — the Triton fallback below has no such kernel — so the dtype
    // only switches when hpc is on; otherwise these parameters build an Fp8MoeLayer (cutlass),
    // which drives its own Forward and leaves both members at the activation dtype, as before.
    // use_vllm_moe is what puts the model on this fused-MoE branch; the [gate, up] up_gate_proj
    // packing the hpc kernel needs is emitted by Fp8E4m3Method::process_experts_proj, keyed off
    // moe_backend_config.use_hpc_moe (cutlass gets [up, gate]).
    KLLM_CHECK_WITH_INFO(params_.use_vllm_moe, "MoeLayer: hpc-ops per-tensor FP8 MoE requires use_vllm_moe=true.");
    weight_dtype_ = DataType::TYPE_FP8_E4M3;
    compute_dtype_ = DataType::TYPE_FP8_E4M3;
  } else if (params_.int_weight_dtype == DataType::TYPE_UINT4x2 || params_.int_weight_dtype == DataType::TYPE_INT4x2) {
    weight_dtype_ = params_.int_weight_dtype;
    compute_dtype_ = (w4afp8_moe_backend_ == W4AFP8_MOE_BACKEND::GroupTriton ||
                      w4afp8_moe_backend_ == W4AFP8_MOE_BACKEND::TensorTriton)
                         ? DataType::TYPE_BLOCK_FP8_E4M3
                         : compute_dtype_;
  } else if (params_.int_weight_dtype == DataType::TYPE_FP4_E2M1FN_x2) {
    weight_dtype_ = DataType::TYPE_FP4_E2M1FN_x2;
    compute_dtype_ = DataType::TYPE_BLOCK_FP8_E4M3;
  }

  // fp8 blockwise处理
  block_shape_.resize(2);
  if (weight_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3) {
    block_shape_ = {128, 128};
  } else if (weight_dtype_ == DataType::TYPE_UINT4x2 || weight_dtype_ == DataType::TYPE_INT4x2) {
    block_shape_ = {0, params_.group_size};
  } else if (weight_dtype_ == DataType::TYPE_FP4_E2M1FN_x2) {
    block_shape_ = {0, 128};  // group_size=128 for merged FP4 scales
  }

  // 计算全局ep_size和ep_rank
  global_expert_para_size_ = runtime_config.parallel_basic_config.expert_parallel_size *
                             runtime_config.parallel_basic_config.expert_world_size;
  size_t global_expert_para_rank_ =
      context_->global->GetExpertParallelExpertNodeRank() * runtime_config.parallel_basic_config.expert_parallel_size +
      rank_;

  // 从 runtime_config 获取 MoE all-to-all 通信模式
  using_deepep_ = (runtime_config.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_NORMAL ||
                   runtime_config.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_LOW_LATENCY);
  low_latency_mode_ = (runtime_config.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_LOW_LATENCY);
  if (low_latency_mode_) {
    low_latency_max_tokens_ = runtime_config.deepep_low_latency_max_tokens;
  }

  use_topk_softplus_sqrt_ = (params_.scoring_func == "sqrtsoftplus");
  if (use_topk_softplus_sqrt_) {
    KLLM_CHECK_WITH_INFO(params_.use_vllm_moe,
                         "MoeLayer: scoring_func='sqrtsoftplus' requires use_vllm_moe=true "
                         "(non-vllm Cutlass MoE path does not support sqrt+softplus gating)");
    use_hash_ = (params_.layer_idx < static_cast<int>(params_.num_hash_layers));
    TopKSoftplusSqrtLayerParameters softplus_sqrt_params{};
    softplus_sqrt_params.topk = static_cast<uint32_t>(params_.expert_topk);
    softplus_sqrt_params.num_experts = static_cast<uint32_t>(params_.expert_num_per_node * global_expert_para_size_);
    softplus_sqrt_params.max_token_num = static_cast<uint32_t>(params_.max_token_num);
    softplus_sqrt_params.renormalize = params_.norm_topk_prob;
    softplus_sqrt_params.routed_scaling_factor = params_.routed_scaling_factor;
    softplus_sqrt_params.use_hash = use_hash_;
    softplus_sqrt_params.use_correction_bias = !use_hash_ && params_.use_e_score_correction_bias;
    softplus_sqrt_params.topk_ids_dtype = TYPE_INT32;

    topk_softplus_sqrt_layer_ = std::make_shared<TopKSoftplusSqrtLayer>();
    topk_softplus_sqrt_layer_->Init({softplus_sqrt_params}, runtime_config, context, rank);
    softplus_sqrt_workspace_size_ = topk_softplus_sqrt_layer_->GetWorkspaceSize();
  } else {
    // Initialize GroupedTopkLayer (existing V3/GLM4/Qwen3-MoE path).
    grouped_topk_layer_ = std::make_shared<GroupedTopkLayer>();
    GroupedTopkLayerParameters grouped_topk_params{
        .topk = static_cast<int>(params_.expert_topk),
        .renormalize = params_.norm_topk_prob,
        .num_expert_group = static_cast<int>(params_.num_expert_group),
        .topk_group = static_cast<int>(params_.expert_groups_topk),
        .scoring_func = params_.scoring_func,
        .routed_scaling_factor = params_.routed_scaling_factor,
        .use_e_score_correction_bias = params_.use_e_score_correction_bias,
        .score_threshold =
            0.f  // NOTE: Disable score thresholding (set to 0) as this MoE kernel lacks handling for -1 indices
    };
    grouped_topk_layer_->Init({grouped_topk_params}, runtime_config, context, rank);
  }

  // EPLB data dump configuration from runtime_config
  enable_dump_eplb_data_ = runtime_config.enable_dump_eplb_data;
  if (enable_dump_eplb_data_) {
    eplb_dump_path_ = runtime_config.dump_eplb_path;
  }

  // When EPLB acceleration is enabled, initialize the expert_map_.
  enable_load_eplb_config_ = runtime_config.enable_load_eplb_config;
  if (enable_load_eplb_config_ || !using_deepep_) {
    expert_map_ = std::make_shared<llm_kernels::nvidia::moe::ExpertMap>(
        global_expert_para_size_, global_expert_para_rank_, params_.expert_num_per_node * global_expert_para_size_);
  }

  InitExpertLoadMonitor(runtime_config, params_.expert_num_per_node * global_expert_para_size_,
                        global_expert_para_size_);
  if (runtime_config.enable_expert_load_monitor && !params_.use_vllm_moe) {
    static std::atomic<bool> non_vllm_monitor_warned{false};
    if (!non_vllm_monitor_warned.exchange(true)) {
      KLLM_LOG_WARNING << "ExpertLoadMonitor is enabled, but use_vllm_moe=false uses the fused Cutlass MoE path "
                          "which does not record topk routes; no metrics will be reported.";
    }
  }

  KLLM_LOG_INFO << fmt::format("Rank[{}] MoeLayer Init with weight_dtype:{} compute_dtype:{}", rank_, weight_dtype_,
                               compute_dtype_);

  // Keep the config-level "moe_impl=... using the hpc-ops fused MoE" line honest. ResolveUseHpcMoe
  // decides from the model/quant/parallelism config; the branch that actually runs is the
  // `hpc_fp8_moe` predicate in ForwardT. If the two disagree, the resolve log is a lie and the
  // fallback is silent, so report it here. This only reports — nothing below changes behaviour.
  if (use_hpc_moe_) {
    // Report on the same predicate ForwardT dispatches on, so this line cannot claim hpc for a layer
    // that will fall back, nor warn about one that will not.
    if (IsHpcFusedMoeActive<T>(HpcFusedMoeDispatchProbe()) && params_.use_vllm_moe) {
      KLLM_LOG_INFO << fmt::format("Rank[{}] Layer[{}] MoE backend: hpc-ops fused MoE ({})", rank_, params_.layer_idx,
                                   weight_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3 ? "blockwise-128x128 FP8"
                                                                                  : "per-tensor FP8");
    } else {
      KLLM_LOG_WARNING << fmt::format(
          "Rank[{}] Layer[{}] moe_impl resolved to hpc-ops but this layer falls back to the default MoE: "
          "activation_is_bf16={} use_vllm_moe={} weight_dtype={} compute_dtype={} deepep_prequantized={}",
          rank_, params_.layer_idx, std::is_same_v<T, __nv_bfloat16>, params_.use_vllm_moe, weight_dtype_,
          compute_dtype_, HpcFusedMoeDispatchProbe() == nullptr);
    }
  }
  return Status();
}

void MoeLayer::SetExpertParallelManager(std::shared_ptr<ExpertParallelManager> expert_parallel_manager) {
  expert_parallel_manager_ = expert_parallel_manager;
}

#define VLLM_FUSED_MOE_CHUNK_SIZE ((size_t)(32 * 1024))

inline size_t AlignAddress(size_t size) { return (size + 255) & (~255); }

template <typename T>
size_t MoeLayer::GetWorkspaceSizeT() {
  if (params_.use_vllm_moe) {
    size_t m = std::min(VLLM_FUSED_MOE_CHUNK_SIZE, params_.max_token_num);
    topk_weights_ptr_size = AlignAddress(params_.max_token_num * params_.expert_topk * sizeof(float));
    topk_ids_ptr_size = AlignAddress(params_.max_token_num * params_.expert_topk * sizeof(int64_t));

    // 当使用DeepEP且为FP8时，调整m值
    if (compute_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3 && using_deepep_ && low_latency_mode_) {
      // 提前传输fp8量化后的数据，空间大小按照params_.max_token_num计算
      // TODO(zakwang): 优化空间使用，复用已有的空间
      m = std::max(m, params_.max_token_num);
      KLLM_LOG_INFO << fmt::format("using_deepep_, m = {}", m);
    }
    if (using_deepep_ && !low_latency_mode_) {
      // Normal mode batches by chunk_size, so m covers min(CHUNK, global_ep_size x sent rows).
      const size_t comm_tp = context_->global->GetTensorParallelSize();
      const size_t send_tokens =
          IsTokenParallelMoeEnabled() ? ((params_.max_token_num + comm_tp - 1) / comm_tp) : params_.max_token_num;
      const size_t worst_recv_tokens = global_expert_para_size_ * send_tokens;
      m = std::max(m, std::min(VLLM_FUSED_MOE_CHUNK_SIZE, worst_recv_tokens));
      // Recv can exceed max_token_num (every rank may send here). dispatch_m sizes the
      // recv hidden buffer and the topk metadata DeepEP copies back into.
      const size_t dispatch_m = std::max(params_.max_token_num, worst_recv_tokens);
      topk_weights_ptr_size = AlignAddress(dispatch_m * params_.expert_topk * sizeof(float));
      topk_ids_ptr_size = AlignAddress(dispatch_m * params_.expert_topk * sizeof(int64_t));
      // Same layout as HummingFusedWfp4Afp8MoeLayer: recv region at workspace offset 0,
      // up to dispatch_m * expert_topk hidden rows. Capacity is that region's row count.
      dispatch_recv_size = AlignAddress(dispatch_m * params_.expert_topk * params_.expert_hidden_size * sizeof(T));
      dispatch_recv_capacity_rows_ = dispatch_recv_size / (params_.expert_hidden_size * sizeof(T));
      KLLM_LOG_INFO << fmt::format(
          "DeepEP normal: m = {} dispatch_m = {} capacity_rows = {} (worst_recv_tokens={}, "
          "params_.max_token_num={}, global_ep_size={}, tp={})",
          m, dispatch_m, dispatch_recv_capacity_rows_, worst_recv_tokens, params_.max_token_num,
          global_expert_para_size_, comm_tp);
    }

    if (low_latency_mode_) {
      // LL模式：不需要fused_id_buffer和intermediate_cache，但需要LL特定的输出buffer
      // low_latency_max_tokens_ is the per-rank cap (tokens on one card). Packed recv on this
      // card is [local_experts, num_ranks, tokens_per_rank, hidden]: every rank may fill that
      // many slots of each local expert. max_dispatch_token_num is that slot count.
      const size_t max_tokens_per_rank = low_latency_max_tokens_;
      const size_t max_dispatch_token_num =
          params_.expert_num_per_node * global_expert_para_size_ * max_tokens_per_rank;

      // DeepEP writes packed_recv_x here. Do not use the model shared buffer: its LL sizing
      // only scales with expert_world_size, which is short by expert_para_size.
      ll_output_size = AlignAddress(max_dispatch_token_num * params_.expert_hidden_size * sizeof(T));
      dispatch_recv_capacity_rows_ = max_dispatch_token_num;

      // expert_num_tokens: [params_.expert_num_per_node] (int32)
      expert_num_tokens_size = AlignAddress(params_.expert_num_per_node * sizeof(int32_t));

      // InvokeFusedBatchedMoe scratch, indexed by the same packed slots.
      // intermediate_output: [local_experts, tokens_per_expert, inter_size * 2]
      batched_intermediate_output_size =
          AlignAddress(max_dispatch_token_num * params_.expert_inter_size * 2 * sizeof(T));
      // silu_output: [local_experts, tokens_per_expert, inter_size]
      batched_silu_output_size = AlignAddress(max_dispatch_token_num * params_.expert_inter_size * sizeof(T));

      if (compute_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3) {
        a1_q_size = AlignAddress(m * params_.expert_hidden_size * sizeof(char));
        a1_scale_size = AlignAddress(m * params_.expert_hidden_size / 128 * sizeof(float));
      }

      max_ws_bytes_ = topk_weights_ptr_size + topk_ids_ptr_size + ll_output_size + expert_num_tokens_size +
                      batched_intermediate_output_size + batched_silu_output_size + a1_q_size + a1_scale_size;

      KLLM_LOG_DEBUG << fmt::format(
          "Rank[{}] LL mode workspace: topk_weights={} topk_ids={} ll_output={} "
          "expert_num_tokens={} batched_intermediate={} batched_silu={} a1_q={} a1_scale={} total={}",
          rank_, topk_weights_ptr_size, topk_ids_ptr_size, ll_output_size, expert_num_tokens_size,
          batched_intermediate_output_size, batched_silu_output_size, a1_q_size, a1_scale_size, max_ws_bytes_);
    } else {
      // Normal模式：需要fused_id_buffer和intermediate_cache
      // fused_id_buffer layout (matching moe_kernel_wrapper.cpp InvokeFusedMoe):
      //   [fill_info(4)] [sorted_ids(max_num_tokens_padded)] [expert_ids(max_num_m_blocks)]
      //   [num_tokens_post_pad(1)] [cumsum(num_experts+1)]
      constexpr int max_block_size_m = 64;
      size_t numel = m * params_.expert_topk;
      size_t max_num_tokens_padded = numel + params_.expert_num_per_node * (max_block_size_m - 1);
      size_t max_num_m_blocks = (max_num_tokens_padded + max_block_size_m - 1) / max_block_size_m;
      max_fused_id_buffer_size = AlignAddress(
          (4 + max_num_tokens_padded + max_num_m_blocks + 1 + params_.expert_num_per_node + 1) * sizeof(int32_t));
      intermediate_cache1_size = AlignAddress(m * params_.expert_topk * params_.expert_inter_size * 2 * sizeof(T));
      // When T is __nv_fp8e4m3, we fuse silu_mul into group quant,
      // and intermediate_cache2 is not needed
      bool fuse_silu_mul =
          (weight_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3 && compute_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3);
      intermediate_cache2_size =
          fuse_silu_mul ? 0 : AlignAddress(m * params_.expert_topk * params_.expert_inter_size * sizeof(T));
      intermediate_cache3_size = AlignAddress(m * params_.expert_topk * params_.expert_hidden_size * sizeof(T));
      intermediate_cache1_and_cache3_size = std::max(intermediate_cache1_size, intermediate_cache3_size);  // 共享

      if (compute_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3) {
        a1_q_size = AlignAddress(m * params_.expert_hidden_size * sizeof(char));
        a2_q_size = AlignAddress(m * params_.expert_topk * params_.expert_inter_size * sizeof(char));
        a1_scale_size = AlignAddress(m * params_.expert_hidden_size / 128 * sizeof(float));
        a2_scale_size = AlignAddress(m * params_.expert_topk * params_.expert_inter_size / 128 * sizeof(float));
        a1_and_a2_q_size = std::max(a1_q_size, a2_q_size);              // 共享
        a1_and_a2_scale_size = std::max(a1_scale_size, a2_scale_size);  // 共享
        if (weight_dtype_ == DataType::TYPE_UINT4x2 || weight_dtype_ == DataType::TYPE_INT4x2) {
          // TODO(jinxcwu) too large
          dequant_workspace_size = AlignAddress(params_.expert_num_per_node * params_.expert_hidden_size *
                                                params_.expert_inter_size * 2 * sizeof(char));
        }
      } else if (compute_dtype_ == DataType::TYPE_FP8_E4M3) {
        // Per-tensor FP8 (hpc-ops): only the fp8 activation buffer is needed — its scale is a
        // scalar weight, and the intermediate requantization uses the fused kernel's own scratch.
        a1_q_size = AlignAddress(m * params_.expert_hidden_size * sizeof(char));
        a1_and_a2_q_size = a1_q_size;
      }
      if (weight_dtype_ == DataType::TYPE_FP4_E2M1FN_x2) {
        // FP4 dequant output: FP8 weights + BF16 merged scales
        size_t fp4_elements = params_.expert_num_per_node * params_.expert_inter_size * 2 * params_.expert_hidden_size;
        size_t fp4_fp8_size = fp4_elements * sizeof(uint8_t);
        size_t fp4_scale_size = (fp4_elements / 128) * sizeof(uint16_t);
        dequant_workspace_size = AlignAddress(fp4_fp8_size + fp4_scale_size);
      }

      // The hpc-ops fused MoE carves its own scratch arena inside InvokeHpc*Fp8Moe and reads only
      // topk_weights / topk_ids / a1_q (+ a1_scale for blockwise) from this workspace. The buffers
      // above are the Triton fused-MoE's, and they scale with max_token_num * expert_topk *
      // inter/hidden — around 1 GB per rank that would otherwise be KV cache. Release them when
      // hpc is the path that will actually run.
      //
      // Trim only when hpc is the branch that will actually run: the fallback (InvokeFusedMoe /
      // InvokeFusedBatchedMoe) does need these buffers and would write into ones of size zero.
      // IsHpcFusedMoeActive is the predicate ForwardT dispatches on — note it is narrower than the
      // !using_deepep_ this used to test, which also declined to trim under DeepEP with per-tensor
      // FP8, a configuration where hpc does in fact run. Low-latency mode is out of scope either
      // way: it sizes a different set of buffers in the branch above this one.
      if (IsHpcFusedMoeActive<T>(HpcFusedMoeDispatchProbe())) {
        max_fused_id_buffer_size = 0;
        intermediate_cache1_size = 0;
        intermediate_cache2_size = 0;
        intermediate_cache3_size = 0;
        intermediate_cache1_and_cache3_size = 0;
        a2_q_size = 0;
        a2_scale_size = 0;
        a1_and_a2_q_size = a1_q_size;
        a1_and_a2_scale_size = a1_scale_size;
        dequant_workspace_size = 0;
      }

      max_ws_bytes_ = dispatch_recv_size + topk_weights_ptr_size + topk_ids_ptr_size + max_fused_id_buffer_size +
                      intermediate_cache1_and_cache3_size + intermediate_cache2_size + a1_and_a2_q_size +
                      a1_and_a2_scale_size + dequant_workspace_size;
    }
    const size_t softplus_sqrt_ws_aligned = use_topk_softplus_sqrt_ ? AlignAddress(softplus_sqrt_workspace_size_) : 0;
    max_ws_bytes_ += softplus_sqrt_ws_aligned;
  } else {
    llm_kernels::nvidia::ActivationType activation_type = (params_.activation_function == "gelu")
                                                              ? llm_kernels::nvidia::ActivationType::Gelu
                                                              : llm_kernels::nvidia::ActivationType::Swiglu;
    GetMoeGemmWorkspaceSize<T, T, T>(params_.max_token_num, params_.expert_num_per_node, params_.expert_hidden_size,
                                     params_.expert_inter_size, params_.expert_topk, params_.tp_size, rank_, use_lora_,
                                     max_ws_bytes_, workspace_info_.workspace_sizes, activation_type);
  }
  KLLM_LOG_DEBUG << fmt::format("Rank[{}] Request {} for MoeLayer", rank_, max_ws_bytes_);
  return max_ws_bytes_;
}

Status MoeLayer::SetWorkspaceBuffer(const std::shared_ptr<Tensor>& workspace_buffer) {
  workspace_buffer_ = workspace_buffer;
  scale_probabilities_size_ = params_.max_token_num * params_.expert_num_per_node * sizeof(float);
  src_to_dest_map_size_ = params_.expert_topk * params_.max_token_num * sizeof(int);
  selected_expert_size_ = params_.expert_topk * params_.max_token_num * sizeof(int);
  lora_workspace_size_ = 0;  // NO support for lora
  // These four slices only back the non-vllm cutlass path (workspace_info_); on the use_vllm_moe
  // path the pointers are computed but never dereferenced. Clamp instead of letting the subtraction
  // wrap: when the hpc-ops fused MoE trims the workspace (see GetWorkspaceSizeT) max_ws_bytes_ can
  // legitimately be smaller than their sum, and a size_t underflow would push scale_probs far out
  // of the buffer.
  const size_t reserved_tail_size =
      scale_probabilities_size_ + src_to_dest_map_size_ + selected_expert_size_ + lora_workspace_size_;
  // Executable form of the invariant above: off the use_vllm_moe path these four ARE dereferenced, so
  // there the workspace has to be large enough to hold them past everything else. Fail here rather
  // than let the cutlass path's slices overlap the fused path's buffers.
  KLLM_CHECK_WITH_INFO(params_.use_vllm_moe || max_ws_bytes_ > reserved_tail_size,
                       fmt::format("MoeLayer: workspace of {} bytes cannot hold the {} bytes of cutlass-path tail "
                                   "slices; the 'tail is unused on use_vllm_moe' invariant no longer holds.",
                                   max_ws_bytes_, reserved_tail_size));
  if (max_ws_bytes_ <= reserved_tail_size) {
    KLLM_LOG_INFO << fmt::format(
        "Rank[{}] Layer[{}] MoeLayer: workspace ({} bytes) is at or below the {} bytes of cutlass-path tail slices, "
        "so the fused-MoE workspace offset is 0. Expected once the hpc-ops fused MoE has trimmed it.",
        rank_, params_.layer_idx, max_ws_bytes_, reserved_tail_size);
  }
  moe_workspace_size_ = (max_ws_bytes_ > reserved_tail_size) ? (max_ws_bytes_ - reserved_tail_size) : 0;

  if (use_topk_softplus_sqrt_ && softplus_sqrt_workspace_size_ > 0) {
    // Carve a slice off the end of the main workspace for the inner gate.
    // The main workspace's other consumers (topk_weights_ptr_ / topk_ids_ptr_ /
    // fused_id_buffer_ / intermediate_caches / a*_q / a*_scale / dequant) are
    // positioned by params_.use_vllm_moe pointer math inside ForwardT; we append our
    // slice strictly past their highest end-offset computed in GetWorkspaceSizeT.
    const size_t slice_offset = max_ws_bytes_ - AlignAddress(softplus_sqrt_workspace_size_);
    auto slice = std::make_shared<Tensor>(workspace_buffer_->location, TYPE_UINT8,
                                          std::vector<size_t>{softplus_sqrt_workspace_size_},
                                          reinterpret_cast<int8_t*>(workspace_buffer_->GetPtr<void>()) + slice_offset);
    topk_softplus_sqrt_layer_->SetWorkspaceBuffer(slice);
  }

  return Status();
}

template <typename T>
Status MoeLayer::PreprocessT(const LayerCreateInfo& layer_info, const RuntimeConfig& runtime_config) {
  config_map_.resize(runtime_config.max_batch_size + 1);
  for (size_t m = 1; m <= static_cast<size_t>(runtime_config.max_batch_size); m++) {
    size_t best_config_index = InvokeMoeGemmConfigProfile<T, T, T>(tactics_);
    config_map_[m] = best_config_index;
  }
  return Status();
}

template <typename T>
Status MoeLayer::ForwardT(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1, const Tensor* w2,
                          const Tensor* eplb_map, Tensor* output, Tensor* workspace, const Tensor* e_score_bias,
                          const Tensor* input_ids) {
  const size_t num_tokens = hidden_states->shape[0];
  KLLM_LOG_DEBUG << "MoeLayer::ForwardT rank=" << rank_ << " entry, num_tokens=" << num_tokens;
  AggregateExpertLoadMonitor();

  const size_t hidden_size = hidden_states->shape[1];
  size_t best_config_index = 0;  // TODO(winminkong): op optimization
  void* e_score_correction_bias_weight_void = nullptr;
  if (params_.use_e_score_correction_bias && e_score_bias != nullptr) {
    e_score_correction_bias_weight_void = e_score_bias->GetPtr<void>();
  }

  // SetWorkspaceBuffer只保证空间足够大，不能保证后续地址不发生改变，要写死就只能在Forward中做
  if (set_workspace_buffer_info_) {
    set_workspace_buffer_info_ = false;

    workspace_info_.size = max_ws_bytes_;
    workspace_info_.workspace = workspace_buffer_->GetPtr<void>();
    workspace_info_.scale_probs =
        llm_kernels::utils::nextWorkspacePtr(reinterpret_cast<int8_t*>(workspace_info_.workspace), moe_workspace_size_);
    workspace_info_.src_to_dest_map = llm_kernels::utils::nextWorkspacePtr(
        reinterpret_cast<int8_t*>(workspace_info_.scale_probs), scale_probabilities_size_);
    workspace_info_.selected_experts = llm_kernels::utils::nextWorkspacePtr(
        reinterpret_cast<int8_t*>(workspace_info_.src_to_dest_map), src_to_dest_map_size_);
    workspace_info_.lora_workspace = llm_kernels::utils::nextWorkspacePtr(
        reinterpret_cast<int8_t*>(workspace_info_.selected_experts), selected_expert_size_);

    if (params_.use_vllm_moe) {
      // Normal-mode DeepEP writes recv hidden states at offset 0. LL and non-DeepEP
      // paths have no such region (dispatch_recv_size == 0) and keep topk at offset 0.
      dispatch_recv_ = workspace_buffer_->GetPtr<void>();
      topk_weights_ptr_ = reinterpret_cast<uint8_t*>(dispatch_recv_) + dispatch_recv_size;
      topk_ids_ptr_ = reinterpret_cast<uint8_t*>(topk_weights_ptr_) + topk_weights_ptr_size;

      if (low_latency_mode_) {
        // LCOV_EXCL_START
        // LL模式：分配ll_output、expert_num_tokens和batched moe中间缓冲区
        ll_output_ = reinterpret_cast<uint8_t*>(topk_ids_ptr_) + topk_ids_ptr_size;
        expert_num_tokens_ = reinterpret_cast<uint8_t*>(ll_output_) + ll_output_size;
        batched_intermediate_output_ = reinterpret_cast<uint8_t*>(expert_num_tokens_) + expert_num_tokens_size;
        batched_silu_output_ =
            reinterpret_cast<uint8_t*>(batched_intermediate_output_) + batched_intermediate_output_size;

        if (compute_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3) {
          // LL模式只需要a1的量化
          a1_q_ = reinterpret_cast<uint8_t*>(batched_silu_output_) + batched_silu_output_size;
          a1_scale_ = reinterpret_cast<uint8_t*>(a1_q_) + a1_q_size;
        }
      } else {
        // Normal模式：分配fused_id_buffer和intermediate_cache
        fused_id_buffer_ = reinterpret_cast<uint8_t*>(topk_ids_ptr_) + topk_ids_ptr_size;
        intermediate_cache1_ = reinterpret_cast<uint8_t*>(fused_id_buffer_) + max_fused_id_buffer_size;
        intermediate_cache2_ = reinterpret_cast<uint8_t*>(intermediate_cache1_) + intermediate_cache1_and_cache3_size;
        intermediate_cache3_ = intermediate_cache1_;  // 共享
        if (compute_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3) {
          a1_q_ = reinterpret_cast<uint8_t*>(intermediate_cache2_) + intermediate_cache2_size;
          a2_q_ = a1_q_;  // 共享
          a1_scale_ = reinterpret_cast<uint8_t*>(a1_q_) + a1_and_a2_q_size;
          a2_scale_ = a1_scale_;  // 共享
          if (weight_dtype_ == DataType::TYPE_UINT4x2 || weight_dtype_ == DataType::TYPE_INT4x2 ||
              weight_dtype_ == DataType::TYPE_FP4_E2M1FN_x2) {
            dequant_workspace_ = reinterpret_cast<uint8_t*>(a1_scale_) + a1_and_a2_scale_size;
          }
        } else if (compute_dtype_ == DataType::TYPE_FP8_E4M3) {
          // Per-tensor FP8 (hpc-ops): a1_q only, no per-token scale plane.
          a1_q_ = reinterpret_cast<uint8_t*>(intermediate_cache2_) + intermediate_cache2_size;
        }
      }
      // LCOV_EXCL_STOP
    }
  }

  if (params_.use_vllm_moe) {
    void* w1_scale = nullptr;
    void* w2_scale = nullptr;
    if (weight_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3 || weight_dtype_ == DataType::TYPE_FP8_E4M3) {
      // Blockwise: [E, N/128, K/128] scale grid. Per-tensor: one [E] scale, already folded with
      // the activation input_scale by QuantWeight::BindFp8E4m3ScaleOfMoeWeight.
      w1_scale = w1->weight_scales->GetPtr<void>();
      w2_scale = w2->weight_scales->GetPtr<void>();
    } else if (weight_dtype_ == DataType::TYPE_UINT4x2 || weight_dtype_ == DataType::TYPE_INT4x2) {
      // W4A8AWQ method binds scales to weight_scales, fallback to legacy scales if weight_scales is null
      if (w1->weight_scales != nullptr) {
        w1_scale = w1->weight_scales->GetPtr<void>();
        w2_scale = w2->weight_scales->GetPtr<void>();
      } else if (w1->scales != nullptr) {
        w1_scale = w1->scales->GetPtr<void>();
        w2_scale = w2->scales->GetPtr<void>();
      }
    } else if (weight_dtype_ == DataType::TYPE_FP4_E2M1FN_x2) {
      // FP4: scales are E8M0 format, bound via weight_scales in PostProcess
      if (w1->weight_scales != nullptr) {
        w1_scale = w1->weight_scales->GetPtr<void>();
        w2_scale = w2->weight_scales->GetPtr<void>();
      }
    }
    void* w1_input_scale = w1->input_scales ? w1->input_scales->GetPtr<void>() : nullptr;
    void* w2_input_scale = w2->input_scales ? w2->input_scales->GetPtr<void>() : nullptr;
    void* w1_input_alpha = w1->input_alpha ? w1->input_alpha->GetPtr<void>() : nullptr;
    void* w2_input_alpha = w2->input_alpha ? w2->input_alpha->GetPtr<void>() : nullptr;

    // For deepep+FP8: create local tensor objects (avoid push_back to output_tensors)
    Tensor a1_q_tensor;
    Tensor a1_scale_tensor;
    Tensor fp8_workspace_tensor;
    Tensor* a1_q_ptr = nullptr;
    Tensor* a1_scale_ptr = nullptr;
    Tensor* fp8_workspace_ptr = nullptr;
    // Quantize-then-dispatch is only sound in low-latency mode; normal-mode experts quantize internally.
    if (using_deepep_ && low_latency_mode_ && compute_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3) {
      fp8_workspace_tensor =
          Tensor(gating_output->location, TYPE_FP8_E4M3, {num_tokens, hidden_size}, workspace_buffer_->GetPtr<void>());
      a1_q_tensor = Tensor(gating_output->location, TYPE_FP8_E4M3, {num_tokens, hidden_size}, a1_q_);
      a1_scale_tensor = Tensor(gating_output->location, TYPE_FP32, {num_tokens, hidden_size / 128}, a1_scale_);
      a1_q_ptr = &a1_q_tensor;
      a1_scale_ptr = &a1_scale_tensor;
      fp8_workspace_ptr = &fp8_workspace_tensor;
    }

    // 使用 GroupedTopkLayer 计算 topk
    if (use_topk_softplus_sqrt_) {
      STATUS_CHECK_RETURN(ExecuteTopkSoftplusSqrt<T>(hidden_states, gating_output, eplb_map, workspace, e_score_bias,
                                                     input_ids, a1_q_ptr, a1_scale_ptr, fp8_workspace_ptr));
    } else {
      STATUS_CHECK_RETURN(ExecuteGroupedTopk<T>(hidden_states, gating_output, eplb_map, workspace, e_score_bias,
                                                a1_q_ptr, a1_scale_ptr, fp8_workspace_ptr));
    }

    // LCOV_EXCL_START
    auto AutoInvoke = [&](auto template_param, void* hidden_states_ptr, void* output_hidden_states_ptr,
                          int num_tokens_arg) {
      // hpc-ops FP8 fused MoE, selected by `setting.moe_backend.moe_impl` ('auto' resolves it from
      // the model + quantization config, 'hpc'/'default' force it either way; see ResolveUseHpcMoe).
      // Covers both FP8 expert formats with bf16 compute — blockwise-128x128 and per-tensor; any
      // other model/dtype falls through to the default MoE unchanged. This is the shared per-node
      // compute chokepoint, so single-card and expert-parallel multi-card are both covered by
      // construction — the surrounding dispatch / expert-map / Combine still run in the EP branches.
      // EP params follow hpc's convention (local experts on this rank, global pool, ep rank).
      // NOTE: single-card is validated; EP/multi-card correctness (rank_ep semantics, deepep's
      // pre-dispatched layout, expert_map-remapped topk_ids) is operator-verified.
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        // Shape prerequisite: hpc-ops requires params_.expert_hidden_size and params_.expert_inter_size both to be
        // multiples of 128 (the blockwise-FP8 block size, also the group-GEMM tile). E.g. Qwen3-30B
        // moe_inter=768 works at TP=1/2, but TP=4 leaves moe_inter/tp=192 which is not a multiple of
        // 128. moe_impl=auto checks this (ResolveUseHpcMoe); moe_impl=hpc trusts the deployer.
        // The predicate GetWorkspaceSizeT trimmed on. Where this is true, the buffers that trimming
        // zeroed must not be touched below.
        const bool hpc_fp8_moe = IsHpcFusedMoeActive<T>(hidden_states_ptr);
        if (hpc_fp8_moe) {
          cudaStream_t hpc_stream = context_->device->GetPrimaryComputeStream().Get();
          const int local_e = static_cast<int>(params_.expert_num_per_node);
          const int total_e = static_cast<int>(params_.expert_num_per_node * global_expert_para_size_);
          // hpc-ops uses ep_rank as the base expert offset:
          //   start_expert = ep_rank * num_experts_local
          //   end_expert   = (ep_rank + 1) * num_experts_local
          // so it must be the EXPERT-parallel rank, not the tensor-parallel rank_. In pure-TP mode
          // (expert_parallel_size == expert_world_size == 1) all experts are local on every rank
          // and topk_ids reference [0, local_e); passing rank_ would shift start_expert to
          // rank_ * local_e and zero the output on rank_>0. In EP mode the caller's expert_map
          // already remaps topk_ids to the local [0, local_e) range, so ep_rank must again be 0
          // from hpc-ops' point of view. The only case where a nonzero ep_rank could be right is
          // if hpc-ops were used *without* the expert_map remap — which the layer never does. So
          // ep_rank is always 0 at this call site.
          const int ep_rank = 0;
          if (weight_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3) {
            // Quantize hidden_states -> a1_q_ (fp8) + a1_scale_ (fp32, row-major [T, hidden/128]).
            InvokePerTokenGroupQuantFp8E4m3<T>(hidden_states_ptr, a1_q_, a1_scale_, num_tokens_arg,
                                               static_cast<int>(params_.expert_hidden_size),
                                               /*is_column_major=*/false, hpc_stream);
            llm_kernels::nvidia::InvokeHpcBlockwiseFp8Moe(
                a1_q_, a1_scale_, w1->GetPtr<void>(), w1_scale, w2->GetPtr<void>(), w2_scale, topk_ids_ptr_,
                topk_weights_ptr_, output_hidden_states_ptr, num_tokens_arg,
                static_cast<int>(params_.expert_hidden_size), static_cast<int>(params_.expert_inter_size), local_e,
                total_e,
                // routed_scaling_factor is already folded into topk_weights by the gate above, so pass
                // 1.0f (no extra scaling); the param is kept for forward-compat with gates that don't fold.
                ep_rank, static_cast<int>(params_.expert_topk), /*routed_scaling_factor=*/1.0f, hpc_stream);
          } else {
#ifdef ENABLE_FP8
            // Per-tensor FP8: hidden_states / w1.input_scale -> a1_q_ (is_static=true reads the
            // scale instead of recomputing it). The GEMM output scales and the intermediate
            // requant scale are pre-folded weights, see InvokeHpcPerTensorFp8Moe's contract.
            Fp8E4m3Quantize<T>(/*num_channels=*/1, num_tokens_arg * static_cast<int>(params_.expert_hidden_size),
                               static_cast<const T*>(hidden_states_ptr), a1_q_, static_cast<float*>(w1_input_scale),
                               /*is_static=*/true, hpc_stream);
            llm_kernels::nvidia::InvokeHpcPerTensorFp8Moe(
                a1_q_, w1->GetPtr<void>(), w1_scale, w2_input_scale, w2->GetPtr<void>(), w2_scale, topk_ids_ptr_,
                topk_weights_ptr_, output_hidden_states_ptr, num_tokens_arg,
                static_cast<int>(params_.expert_hidden_size), static_cast<int>(params_.expert_inter_size), local_e,
                total_e, ep_rank, static_cast<int>(params_.expert_topk), /*use_bf16_mul=*/false, hpc_stream);
#else
            KLLM_THROW("MoeLayer: per-tensor FP8 MoE requires an FP8-enabled build (CUDA >= 11.8).");
#endif
          }
          return;
        }
      }
      // 当启用 low_latency 模式时，使用 InvokeFusedBatchedMoe
      if (low_latency_mode_) {
        void* input_scale = (compute_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3) ? a1_scale_ : nullptr;
        InvokeFusedBatchedMoe<T>(
            output_hidden_states_ptr,                         // output
            hidden_states_ptr,                                // input (batched by expert)
            w1->GetPtr<void>(),                               // weight1
            w2->GetPtr<void>(),                               // weight2
            input_scale,                                      // input_scale
            w1_scale,                                         // weight1_scale
            w2_scale,                                         // weight2_scale
            params_.expert_num_per_node,                      // num_experts
            expert_num_tokens_,                               // expert_num_tokens
            num_tokens_arg,                                   // max_num_tokens
            params_.expert_hidden_size,                       // k (hidden_size)
            params_.expert_inter_size,                        // n (inter_size)
            static_cast<int>(params_.expert_topk),            // topk
            compute_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3,  // use_fp8
            false,                                            // use_int8_w8a8
            weight_dtype_ == DataType::TYPE_UINT4x2 || weight_dtype_ == DataType::TYPE_INT4x2,  // use_int4
            block_shape_[1],                                                                    // group_size
            batched_intermediate_output_,                        // intermediate_output buffer
            batched_silu_output_,                                // silu_output buffer
            context_->device->GetPrimaryComputeStream().Get());  // stream
      } else {
        // 标准模式：使用原有的 InvokeFusedMoe
        InvokeFusedMoe<T, template_param>(hidden_states_ptr,              // hidden_states
                                          w1->GetPtr<void>(),             // w1
                                          w2->GetPtr<void>(),             // w2
                                          params_.expert_topk,            // topk
                                          weight_dtype_,                  // weight_dtype
                                          compute_dtype_,                 // compute_dtype
                                          false,                          // is_marlin
                                          false,                          // use_triton
                                          w1_scale,                       // w1_scale
                                          w2_scale,                       // w2_scale
                                          nullptr,                        // w1_zp
                                          nullptr,                        // w2_zp
                                          a1_q_,                          // a1_q
                                          a2_q_,                          // a2_q
                                          w1_input_scale,                 // w1_input_scale
                                          w2_input_scale,                 // w2_input_scale
                                          a1_scale_,                      // a1_scale
                                          a2_scale_,                      // a2_scale
                                          w1_input_alpha,                 // w1_input_alpha
                                          w2_input_alpha,                 // w2_input_alpha
                                          block_shape_,                   // block_shape
                                          topk_weights_ptr_,              // topk_weights_ptr
                                          topk_ids_ptr_,                  // topk_ids_ptr
                                          params_.routed_scaling_factor,  // routed_scaling_factor
                                          output_hidden_states_ptr,       // output_hidden_states
                                          intermediate_cache1_,           // intermediate_cache1
                                          intermediate_cache2_,           // intermediate_cache2
                                          intermediate_cache3_,           // intermediate_cache3
                                          fused_id_buffer_,               // buffer_of_ids_in_kernel
                                          num_tokens_arg,                 // num_tokens
                                          params_.expert_num_per_node,    // num_experts_per_node
                                          params_.expert_hidden_size,     // hidden_size
                                          params_.expert_inter_size,      // inter_size
                                          global_expert_para_size_,       // expert_para_size * expert_world_size
                                          dequant_workspace_,             // dequant_workspace
                                          w4afp8_moe_backend_,            // w4afp8_moe_backend
                                          rank_,                          // rank
                                          params_.swiglu_limit,           // swiglu_limit
                                          context_->device->GetPrimaryComputeStream().Get());  // stream
      }
    };

    if (global_expert_para_size_ == 1) {  // 单卡情况
      AutoInvoke(std::false_type{}, hidden_states->GetPtr<void>(), output->GetPtr<void>(), num_tokens);
    } else if (!using_deepep_) {  // EP但不使用deepep
      expert_map_->InvokeExpertMapInplace(static_cast<int32_t*>(topk_ids_ptr_), num_tokens * params_.expert_topk,
                                          context_->device->GetPrimaryComputeStream().Get());
      AutoInvoke(std::true_type{}, hidden_states->GetPtr<void>(), output->GetPtr<void>(), num_tokens);
    } else {  // EP使用deepep
      // LL模式下，workspace的shape是3D: [num_experts_per_node, max_tokens_per_rank, hidden_size]
      // Normal模式下，workspace的shape是2D: [recv_num_tokens, hidden_size]
      size_t dispatch_num_tokens;
      if (low_latency_mode_) {
        dispatch_num_tokens = workspace->shape[1];
      } else {
        dispatch_num_tokens = workspace->shape[0];
      }
      KLLM_LOG_DEBUG << fmt::format("MoeLayer::ForwardT rank={} DeepEP path, dispatch_num_tokens={}, compute_dtype={}",
                                    rank_, dispatch_num_tokens, static_cast<int>(compute_dtype_));
      if (dispatch_num_tokens > 0) {
        // Low-latency uses the pre-quantized a1_q (hs_ptr=nullptr). Otherwise read the buffer
        // Dispatch actually filled: ll_output_ for LL, the private recv region for normal mode.
        void* hs_ptr = low_latency_mode_ ? ll_output_ : dispatch_recv_;
        void* out_ptr = low_latency_mode_ ? ll_output_ : workspace->GetPtr<void>();
        if (using_deepep_ && low_latency_mode_ && compute_dtype_ == DataType::TYPE_BLOCK_FP8_E4M3) {
          hs_ptr = nullptr;
        }
        AutoInvoke(std::true_type{}, hs_ptr, out_ptr, dispatch_num_tokens);
      }

      KLLM_LOG_DEBUG << fmt::format("MoeLayer::ForwardT rank={} combine start, ws_shape=[{},{}]", rank_,
                                    workspace->shape.empty() ? 0 : workspace->shape[0],
                                    workspace->shape.size() > 1 ? workspace->shape[1] : 0);
      std::vector<Tensor> combine_outputs = {*output};
      if (low_latency_mode_) {
        // Expert output stays in the packed recv buffer. Combine requires
        // [local_experts, tokens_per_expert, hidden].
        Tensor expert_out(workspace_buffer_->location, inter_data_type_,
                          {params_.expert_num_per_node, dispatch_num_tokens, params_.expert_hidden_size}, ll_output_);
        Combine({expert_out}, combine_outputs);
      } else {
        Combine({*workspace}, combine_outputs);
      }
      *output = combine_outputs[0];
      KLLM_LOG_DEBUG << fmt::format("MoeLayer::ForwardT rank={} combine done", rank_);
      // LCOV_EXCL_STOP
    }
  } else {
    KLLM_CHECK_WITH_INFO(!use_topk_softplus_sqrt_,
                         "MoeLayer: sqrt+softplus gate is only supported on the use_vllm_moe path");
    KLLM_CHECK_WITH_INFO(params_.activation_function == "swiglu" || params_.activation_function == "gelu",
                         fmt::format("Unsupported activation function: {}", params_.activation_function));

#define INVOKE_MOE_CUTLASS_GEMM(NT, activation_type)                                                                  \
  InvokeMoeCutlassGemm<T, T, T, NT>(                                                                                  \
      hidden_states->GetPtr<void>(), gating_output->GetPtr<void>(), w1->GetPtr<void>(), w2->GetPtr<void>(),           \
      e_score_correction_bias_weight_void, num_tokens, params_.expert_hidden_size, params_.expert_inter_size,         \
      params_.expert_num_per_node, params_.expert_topk, workspace_info_.workspace_sizes,                              \
      static_cast<char*>(workspace_info_.workspace), output->GetPtr<void>(), workspace_info_.scale_probs,             \
      static_cast<int*>(workspace_info_.src_to_dest_map), static_cast<int*>(workspace_info_.selected_experts),        \
      params_.tp_size, rank_, use_lora_, best_config_index, tactics_, params_.use_vllm_moe, params_.num_expert_group, \
      params_.expert_groups_topk, params_.scoring_func, params_.topk_method, params_.norm_topk_prob,                  \
      params_.routed_scaling_factor, params_.use_e_score_correction_bias,                                             \
      context_->device->GetPrimaryComputeStream().Get(), false, nullptr, nullptr, nullptr, params_.apply_weight,      \
      activation_type);
    if (params_.moe_scale_norm_mode == MoeScaleNormMode::RE_NORM) {
      if (params_.activation_function == "swiglu") {
        INVOKE_MOE_CUTLASS_GEMM(llm_kernels::nvidia::MOEExpertScaleNormalizationMode::RENORMALIZE,
                                llm_kernels::nvidia::ActivationType::Swiglu);
      } else {
        INVOKE_MOE_CUTLASS_GEMM(llm_kernels::nvidia::MOEExpertScaleNormalizationMode::RENORMALIZE,
                                llm_kernels::nvidia::ActivationType::Gelu);
      }
    } else if (params_.moe_scale_norm_mode == MoeScaleNormMode::NO_NORM) {
      if (params_.activation_function == "swiglu") {
        INVOKE_MOE_CUTLASS_GEMM(llm_kernels::nvidia::MOEExpertScaleNormalizationMode::NONE,
                                llm_kernels::nvidia::ActivationType::Swiglu);
      } else {
        INVOKE_MOE_CUTLASS_GEMM(llm_kernels::nvidia::MOEExpertScaleNormalizationMode::NONE,
                                llm_kernels::nvidia::ActivationType::Gelu);
      }
#undef INVOKE_MOE_CUTLASS_GEMM
    }
  }
  output->shape = hidden_states->shape;
  output->dtype = hidden_states->dtype;
  return Status();
}

template <typename T>
Status MoeLayer::ExecuteGroupedTopk(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* eplb_map,
                                    Tensor* workspace, const Tensor* e_score_bias, Tensor* a1_q, Tensor* a1_scale,
                                    Tensor* fp8_workspace) {
  const size_t num_tokens = hidden_states->shape[0];
  Tensor topk_weights_tensor(gating_output->location, TYPE_FP32, {num_tokens, params_.expert_topk}, topk_weights_ptr_);
  Tensor topk_ids_tensor(gating_output->location, TYPE_INT32, {num_tokens, params_.expert_topk}, topk_ids_ptr_);
  Status status = grouped_topk_layer_->Forward(gating_output, &topk_weights_tensor, &topk_ids_tensor, e_score_bias);
  if (!status.OK()) {
    KLLM_LOG_ERROR << fmt::format("ExecuteGroupedTopk ERROR: failed to forward grouped_topk_layer");
    return status;
  }

  SaveModelPerfTensor(topk_weights_tensor, "topk_expert_weights");
  SaveModelPerfTensor(topk_ids_tensor, "topk_expert_ids");

  if (enable_dump_eplb_data_) {
    DumpEplbData(topk_ids_tensor);
  }

  // Count while ids are still global: the EPLB remap / DeepEP dispatch below rewrite them.
  RecordExpertLoadMonitor(static_cast<const int32_t*>(topk_ids_ptr_), num_tokens);

  if (enable_load_eplb_config_ && eplb_map->shape[0] > static_cast<size_t>(params_.layer_idx)) {
    size_t num_experts = eplb_map->shape[1];
    void* layer_expert_ptr =
        reinterpret_cast<uint8_t*>(eplb_map->GetPtr<void>()) + params_.layer_idx * num_experts * sizeof(int);
    expert_map_->InvokeExpertMapInplace(static_cast<int32_t*>(topk_ids_ptr_), num_tokens * params_.expert_topk,
                                        reinterpret_cast<int32_t*>(layer_expert_ptr),
                                        context_->device->GetPrimaryComputeStream().Get());
  }

  if (using_deepep_) {
    // LCOV_EXCL_START
    std::vector<Tensor> deepep_input_tensors = {*hidden_states, topk_ids_tensor, topk_weights_tensor};
    // Normal mode writes the private recv region at offset 0. LL writes ll_output_, sized to
    // max_dispatch_token_num hidden rows (local_experts * num_ranks * per-rank token cap).
    std::vector<Tensor> deepep_output_tensors;
    if (low_latency_mode_) {
      Tensor ll_recv(
          workspace_buffer_->location, inter_data_type_,
          {params_.expert_num_per_node, global_expert_para_size_ * low_latency_max_tokens_, params_.expert_hidden_size},
          ll_output_);
      deepep_output_tensors = {ll_recv, ll_recv};
    } else {
      Tensor dispatch_tensor(
          workspace_buffer_->location, inter_data_type_,
          {dispatch_recv_size / (params_.expert_hidden_size * sizeof(T)), params_.expert_hidden_size}, dispatch_recv_);
      deepep_output_tensors = {dispatch_tensor, dispatch_tensor};
    }

    if (a1_q != nullptr) {
      InvokePerTokenGroupQuantFp8E4m3<T>(hidden_states->GetPtr<void>(), a1_q->GetPtr<void>(), a1_scale->GetPtr<void>(),
                                         num_tokens, params_.expert_hidden_size, false,
                                         context_->device->GetPrimaryComputeStream().Get());
      deepep_input_tensors.push_back(*a1_q);
      deepep_input_tensors.push_back(*a1_scale);
      deepep_input_tensors.push_back(*fp8_workspace);
    }

    if (low_latency_mode_) {
      deepep_output_tensors.emplace_back(gating_output->location, TYPE_INT32,
                                         std::vector<size_t>{params_.expert_num_per_node}, expert_num_tokens_);
    }

    KLLM_LOG_DEBUG << fmt::format("MoeLayer::Dispatch rank={} n_tokens={}", rank_, hidden_states->shape[0]);
    Dispatch(deepep_input_tensors, deepep_output_tensors);
    // LL packed layout is [local_experts, tokens_per_expert, hidden]; the hidden-row count is the product.
    const size_t recv_rows = (low_latency_mode_ && deepep_output_tensors[1].shape.size() >= 2)
                                 ? deepep_output_tensors[1].shape[0] * deepep_output_tensors[1].shape[1]
                                 : deepep_output_tensors[1].shape[0];
    STATUS_CHECK_RETURN(CheckDispatchRecvRows(recv_rows, params_.layer_idx));
    KLLM_LOG_DEBUG << fmt::format("MoeLayer::Dispatch rank={} done, recv_rows={}", rank_, recv_rows);

    if (!low_latency_mode_) {
      topk_ids_tensor.shape[0] = deepep_output_tensors[1].shape[0];
      topk_weights_tensor.shape[0] = deepep_output_tensors[1].shape[0];
    }
    workspace->shape = deepep_output_tensors[1].shape;
    // LCOV_EXCL_STOP
  }
  return Status();
}

template <typename T>
Status MoeLayer::ExecuteTopkSoftplusSqrt(const Tensor* hidden_states, const Tensor* gating_output,
                                         const Tensor* eplb_map, Tensor* workspace, const Tensor* e_score_bias,
                                         const Tensor* input_ids, Tensor* a1_q, Tensor* a1_scale,
                                         Tensor* fp8_workspace) {
  const size_t num_tokens = hidden_states->shape[0];

  // aux1: input_ids (hash) or correction_bias; aux2: tid2eid (hash only).
  const Tensor* aux1_ptr = nullptr;
  const Tensor* aux2_ptr = nullptr;
  if (use_hash_) {
    KLLM_CHECK_WITH_INFO(input_ids != nullptr, "MoeLayer: hash path requires input_ids and e_score_bias (tid2eid)");
    aux1_ptr = input_ids;     // input_ids
    aux2_ptr = e_score_bias;  // tid2eid
  } else if (params_.use_e_score_correction_bias) {
    aux1_ptr = e_score_bias;  // correction_bias
  }

  Tensor topk_weights_tensor(gating_output->location, TYPE_FP32, {num_tokens, static_cast<size_t>(params_.expert_topk)},
                             topk_weights_ptr_);
  Tensor topk_ids_tensor(gating_output->location, TYPE_INT32, {num_tokens, static_cast<size_t>(params_.expert_topk)},
                         topk_ids_ptr_);
  Status status =
      topk_softplus_sqrt_layer_->Forward(gating_output, &topk_weights_tensor, &topk_ids_tensor, aux1_ptr, aux2_ptr);
  if (!status.OK()) {
    KLLM_LOG_ERROR << "ExecuteTopkSoftplusSqrt ERROR: forward failed";
    return status;
  }

  SaveModelPerfTensor(topk_weights_tensor, "topk_expert_weights");
  SaveModelPerfTensor(topk_ids_tensor, "topk_expert_ids");

  if (enable_dump_eplb_data_) {
    DumpEplbData(topk_ids_tensor);
  }

  RecordExpertLoadMonitor(static_cast<const int32_t*>(topk_ids_ptr_), num_tokens);

  if (enable_load_eplb_config_ && eplb_map->shape[0] > static_cast<size_t>(params_.layer_idx)) {
    size_t num_experts = eplb_map->shape[1];
    void* layer_expert_ptr =
        reinterpret_cast<uint8_t*>(eplb_map->GetPtr<void>()) + params_.layer_idx * num_experts * sizeof(int);
    expert_map_->InvokeExpertMapInplace(static_cast<int32_t*>(topk_ids_ptr_), num_tokens * params_.expert_topk,
                                        reinterpret_cast<int32_t*>(layer_expert_ptr),
                                        context_->device->GetPrimaryComputeStream().Get());
  }

  if (using_deepep_) {
    std::vector<Tensor> deepep_input_tensors = {*hidden_states, topk_ids_tensor, topk_weights_tensor};
    std::vector<Tensor> deepep_output_tensors;
    if (low_latency_mode_) {
      Tensor ll_recv(
          workspace_buffer_->location, inter_data_type_,
          {params_.expert_num_per_node, global_expert_para_size_ * low_latency_max_tokens_, params_.expert_hidden_size},
          ll_output_);
      deepep_output_tensors = {ll_recv, ll_recv};
    } else {
      Tensor dispatch_tensor(
          workspace_buffer_->location, inter_data_type_,
          {dispatch_recv_size / (params_.expert_hidden_size * sizeof(T)), params_.expert_hidden_size}, dispatch_recv_);
      deepep_output_tensors = {dispatch_tensor, dispatch_tensor};
    }

    if (a1_q != nullptr) {
      InvokePerTokenGroupQuantFp8E4m3<T>(hidden_states->GetPtr<void>(), a1_q->GetPtr<void>(), a1_scale->GetPtr<void>(),
                                         num_tokens, params_.expert_hidden_size, false,
                                         context_->device->GetPrimaryComputeStream().Get());
      deepep_input_tensors.push_back(*a1_q);
      deepep_input_tensors.push_back(*a1_scale);
      deepep_input_tensors.push_back(*fp8_workspace);
    }
    KLLM_LOG_DEBUG << fmt::format("ExecuteTopkSoftplusSqrt: Dispatch shape {} {}", deepep_input_tensors[0].shape[0],
                                  deepep_input_tensors[1].shape[0]);
    Dispatch(deepep_input_tensors, deepep_output_tensors);
    const size_t recv_rows = (low_latency_mode_ && deepep_output_tensors[1].shape.size() >= 2)
                                 ? deepep_output_tensors[1].shape[0] * deepep_output_tensors[1].shape[1]
                                 : deepep_output_tensors[1].shape[0];
    STATUS_CHECK_RETURN(CheckDispatchRecvRows(recv_rows, params_.layer_idx));
    KLLM_LOG_DEBUG << fmt::format("ExecuteTopkSoftplusSqrt: Dispatch output recv_rows {}", recv_rows);
    topk_ids_tensor.shape[0] = deepep_output_tensors[1].shape[0];
    topk_weights_tensor.shape[0] = deepep_output_tensors[1].shape[0];
    workspace->shape = deepep_output_tensors[1].shape;
  }

  return Status();
}

Status MoeLayer::Dispatch(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
  // 调用 ExpertParallelManager 的 Dispatch 方法
  // input_tensors:
  //   0: hidden_states (num_tokens, hidden_size)
  //   1: topk_ids (num_tokens, topk)
  //   2: topk_weights (num_tokens, topk)
  //   [optional] 3: a1_q (num_tokens, hidden_size) - FP8量化后的hidden_states
  //   [optional] 4: a1_scale (num_tokens, hidden_size/128) - FP8量化的scale
  //   [optional] 5: workspace - 工作空间
  return expert_parallel_manager_->Dispatch(input_tensors, output_tensors, context_->device->GetPrimaryComputeStream());
}

Status MoeLayer::Combine(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
  // 调用 ExpertParallelManager 的 Combine 方法
  // input_tensors:
  //   0: expert_output (recv_num_tokens_, hidden_size) - 专家计算后的输出
  // output_tensors:
  //   0: combined_output (original_num_tokens, hidden_size) - 合并后的输出
  return expert_parallel_manager_->Combine(input_tensors, output_tensors, context_->device->GetPrimaryComputeStream());
}

Status MoeLayer::DumpEplbData(Tensor& topk_ids) {
  // TODO(zezhao): 高并发的 SaveToNpyFile 会出现
  topk_ids.SaveToNpyFile(
      fmt::format("{}/layer_{}/topk_ids_{}_{}.npy", eplb_dump_path_, params_.layer_idx, eplb_dump_step_, rank_));
  eplb_dump_step_ += 1;
  return Status();
}

Status MoeLayer::Forward(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1, const Tensor* w2,
                         const Tensor* eplb_map, Tensor* output, Tensor* workspace, const Tensor* e_score_bias,
                         const Tensor* input_ids, const LayerExecContext& exec_ctx) {
  // DP==1 + DeepEP: split tokens across TP ranks so each rank computes fewer tokens.
  TokenParallelMoeScope split_scope(this, hidden_states, gating_output);
  KLLM_LOG_DEBUG << "MoeLayer::Forward rank=" << rank_ << " n_tokens=" << hidden_states->shape[0]
                 << " token_parallel=" << split_scope.IsActive() << " dp=" << dp_size_ << " tp=" << tp_size_;

  // The hash gate (scoring_func=sqrtsoftplus, layer_idx < num_hash_layers) indexes tid2eid by
  // token id. Token-parallel MoE slices the token dim, so input_ids must be sliced with the same
  // offset; otherwise every rank but 0 looks up the hash table with the first chunk's token ids
  // and routes to the wrong experts on all hash layers. input_ids is always the flat per-token id
  // array (ModelInput::input_ids is 1-D, length = num_tokens).
  Tensor local_input_ids;
  if (split_scope.IsActive() && input_ids != nullptr) {
    const size_t effective_tp = context_->global->GetTensorParallelSize();
    const size_t num_tokens = original_num_tokens_;
    const size_t chunk_size = TokenParallelChunkSize(num_tokens, effective_tp);
    const size_t token_offset = TokenParallelTokenOffset(rank_, num_tokens, effective_tp);
    if (token_offset + chunk_size <= num_tokens) {
      // Full chunk: zero-copy view over the original buffer. Covers every rank when num_tokens is
      // divisible by tp, and all but the tail ranks otherwise.
      local_input_ids = input_ids->GetView({chunk_size}, token_offset);
    } else {
      // Tail chunk: copy the valid tokens and zero-fill the padding, mirroring SplitMoEInputByToken.
      const size_t valid_tokens = (token_offset < num_tokens) ? std::min(chunk_size, num_tokens - token_offset) : 0;
      const size_t id_dtype_size = input_ids->GetDTypeSize();
      Stream& stream = context_->device->GetPrimaryComputeStream();
      local_input_ids = Tensor(input_ids->location, input_ids->dtype, {chunk_size});
      if (valid_tokens > 0) {
        MemcpyAsync(local_input_ids.GetPtr<void>(),
                    reinterpret_cast<const uint8_t*>(input_ids->GetPtr<void>()) + token_offset * id_dtype_size,
                    valid_tokens * id_dtype_size, MEMCPY_DEVICE_TO_DEVICE, stream);
      }
      if (valid_tokens < chunk_size) {
        MemsetAsync(reinterpret_cast<uint8_t*>(local_input_ids.GetPtr<void>()) + valid_tokens * id_dtype_size, 0,
                    (chunk_size - valid_tokens) * id_dtype_size, stream);
      }
    }
    input_ids = &local_input_ids;
  }

  Status status;
  switch (inter_data_type_) {
    case DataType::TYPE_FP16:
      status =
          ForwardT<float16>(hidden_states, gating_output, w1, w2, eplb_map, output, workspace, e_score_bias, input_ids);
      break;
    case DataType::TYPE_BF16:
      status = ForwardT<bfloat16>(hidden_states, gating_output, w1, w2, eplb_map, output, workspace, e_score_bias,
                                  input_ids);
      break;
    case DataType::TYPE_FP32:
      status =
          ForwardT<float>(hidden_states, gating_output, w1, w2, eplb_map, output, workspace, e_score_bias, input_ids);
      break;
    default:
      KLLM_THROW(fmt::format("{}: Unsupported Dtype type: {}.", __PRETTY_FUNCTION__, inter_data_type_));
  }
  if (!status.OK()) {
    return status;
  }

  if (split_scope.IsActive()) {
    return GatherMoEOutput(output, workspace);
  }
  return Status();
}

}  // namespace ksana_llm
