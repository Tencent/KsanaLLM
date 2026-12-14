/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/humming_fused_wfp4afp8_moe_layer.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <unordered_map>

#include "configure/moe_parallel_utils.h"
#include "csrc/kernels/nvidia/moe/humming_wfp4afp8_decode_moe/humming_wfp4afp8_decode_moe.h"
#include "csrc/kernels/nvidia/moe_utils/moe_utils.h"
#include "csrc/kernels/nvidia/others/humming/jit/humming_jit_compiler.h"
#include "csrc/kernels/nvidia/others/humming/launcher/launcher.h"
#include "csrc/kernels/nvidia/others/humming/ops/ops.h"
#include "csrc/kernels/nvidia/others/humming/ops/wrapper.h"
#include "csrc/kernels/nvidia/others/humming/preprocess/humming_preprocess.h"
#include "csrc/utils/nvidia/cuda_utils.h"
#include "device/nvidia/cuda_utils.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "layers/nvidia/humming_jit_cache.h"
#include "layers/nvidia/humming_search_cache.h"
#include "layers/nvidia/humming_search_schedule.h"
#include "layers/topk_softplus_sqrt_layer.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"
#include "utils/utils.h"

namespace ksana_llm {

using llm_kernels::nvidia::moe::CanDecodeMoeFuseResidual;
using llm_kernels::nvidia::moe::DecodeMoeLaunchParams;
using llm_kernels::nvidia::moe::GetDecodeMoeMinScratchBytes;
using llm_kernels::nvidia::moe::GetDecodeMoeRequiredScratchBytes;
using llm_kernels::nvidia::moe::kDecodeMoeMaxExperts;
using llm_kernels::nvidia::moe::kDecodeMoeMaxPairs;
using llm_kernels::nvidia::moe::kDecodeMoeMaxTokens;
using llm_kernels::nvidia::moe::LaunchHummingWfp4Afp8DecodeMoe;
using llm_kernels::nvidia::moe::SelectDecodeTileM;
using llm_kernels::nvidia::moe::SelectDecodeTileMForGemm2;

namespace {

template <typename T>
struct DecodeCudaScalar {
  using type = T;
};
template <>
struct DecodeCudaScalar<float16> {
  using type = __half;
};
template <>
struct DecodeCudaScalar<bfloat16> {
  using type = __nv_bfloat16;
};

int32_t AnalyticDecodeMaxM(int64_t inter_size, int64_t hidden_size, int64_t num_experts) {
  (void)inter_size;
  (void)hidden_size;
  (void)num_experts;
  return 128;
}

std::string DecodeCrossoverCacheDir() {
  const char* env_dir = std::getenv("KSANA_HUMMING_KERNEL_PATH");
  std::filesystem::path base =
      (env_dir && env_dir[0] != '\0')
          ? std::filesystem::path(env_dir)
          : (std::filesystem::path(std::getenv("HOME") ? std::getenv("HOME") : "/tmp") / ".cache" / "KsanaLLM" /
             "humming_kernel_files");
  return (base / "humming_search_cache").string();
}

}  // namespace

// Minimum moe_block_size for workspace pre-allocation (fallback when no JIT kernels compiled).
// The actual max block_m is determined at runtime by iterating the JIT kernel table in
#if (defined(HAS_SM120) || defined(HAS_SM120A))
// GetWorkspaceSizeT(). 0.1.13 heuristics cap block_m at 176 (H200 generic Sm90; H20 64,
// sm120 128) and humming_tool's large-tile injection adds 200/224/256 candidates when the
// heuristic reaches >=152, so the align buffer must be sized for the actual max block_m
// rather than a hardcoded constant.
#else
// GetWorkspaceSizeT(). On H200 the generic Sm90 heuristic may produce block_m up to 176
// (vs 64 on H20 where Sm90H20Heuristics is used), so the align buffer must be sized for
// the actual max block_m rather than a hardcoded constant.
#endif
static constexpr int64_t kHummingMoeMaxBlockSize = 8;

Status HummingFusedWfp4Afp8MoeLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                          std::shared_ptr<Context> context, int rank) {
  inter_data_type_ = runtime_config.inter_data_type;
  DISPATCH_BY_3_DTYPE(inter_data_type_, InitT, parameters, runtime_config, context, rank);
}

template <typename T>
Status HummingFusedWfp4Afp8MoeLayer::InitT(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                           std::shared_ptr<Context> context, int rank) {
  context_ = context;
  rank_ = rank;

  params_ = std::any_cast<MoeLayerParameters>(parameters.front());

  has_swiglu_limit_ = (params_.swiglu_limit > 0.0f);

  // Compute global EP size and rank
  global_expert_para_size_ = runtime_config.parallel_basic_config.expert_parallel_size *
                             runtime_config.parallel_basic_config.expert_world_size;

  // Init bypasses BaseLayer::Init; set dp_size_ here (IsTokenParallelMoeEnabled reads it).
  dp_size_ = runtime_config.parallel_basic_config.attn_data_parallel_size;

  using_deepep_ = (runtime_config.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_NORMAL ||
                   runtime_config.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_LOW_LATENCY);
  // DeepEP low-latency not supported here; leave low_latency_mode_ false (base default).
  low_latency_mode_ = false;

  KLLM_CHECK_WITH_INFO(
      params_.scoring_func == "sqrtsoftplus",
      fmt::format("HummingFusedWfp4Afp8MoeLayer requires scoring_func='sqrtsoftplus', got '{}'", params_.scoring_func));

  use_hash_ = (params_.layer_idx < static_cast<int>(params_.num_hash_layers));
  InitTopkSoftplusSqrt(runtime_config, rank);

  // EPLB data dump configuration
  enable_dump_eplb_data_ = runtime_config.enable_dump_eplb_data;
  if (enable_dump_eplb_data_) {
    eplb_dump_path_ = runtime_config.dump_eplb_path;
  }

  // EPLB acceleration or EP requires expert_map
  enable_load_eplb_config_ = runtime_config.enable_load_eplb_config;
  if (enable_load_eplb_config_ || !using_deepep_) {
    // ExpertMap maps global expert ids to this rank's local slot range, keyed by the GLOBAL expert
    // rank (node_rank*ep + rank) so multi-node EP lands each rank on its own shard.
    const size_t global_expert_para_rank =
        MoeGlobalExpertRank(rank_, runtime_config.parallel_basic_config.expert_parallel_size,
                            context_->global->GetExpertParallelExpertNodeRank());
    KLLM_LOG_INFO << fmt::format("MoE topology rank={} ep_rank={} moe_tp_rank={} EP={} MoE_TP={} E={} I={} topk={}",
                                 rank_, global_expert_para_rank,
                                 rank_ / runtime_config.parallel_basic_config.expert_parallel_size,
                                 global_expert_para_size_, runtime_config.parallel_basic_config.moe_tensor_para_size,
                                 params_.expert_num_per_node, params_.expert_inter_size, params_.expert_topk);
    expert_map_ = std::make_shared<llm_kernels::nvidia::moe::ExpertMap>(
        global_expert_para_size_, global_expert_para_rank, params_.expert_num_per_node * global_expert_para_size_);
    if (!using_deepep_ && global_expert_para_size_ > 1) {
      local_expert_start_ = static_cast<int32_t>(global_expert_para_rank * params_.expert_num_per_node);
    }
  }

  InitExpertLoadMonitor(runtime_config, params_.expert_num_per_node * global_expert_para_size_,
                        global_expert_para_size_);

  // W4A8: FP8 compute dtype (hardcoded — no runtime routing)
  humming_compute_dtype_ = llm_kernels::nvidia::humming::ComputeDtype::FP8;

  // Read profiling iteration count once here (default 15).  When 0, profiling is
  // disabled and only heuristic kernels are compiled (no extend/variant configs).
  // Preprocess() reuses profile_iters_/warmup_iters_ instead of re-reading the env.
  profile_iters_ = static_cast<size_t>(GetEnvAsPositiveInt("QUANT_PROFILE", 15));
  warmup_iters_ = std::max(1UL, profile_iters_ / 3);
  profile_m_thresh1_ = static_cast<size_t>(GetEnvAsPositiveInt("FP4_PROFILE_M_THRESH1", 512));
  const bool compile_extend = (profile_iters_ != 0) && GetEnvAsPositiveInt("FP4_COMPILE_EXTEND", 1) != 0;

  // Initialize JIT compiler (lazy singleton with mutex).
  // W4A16 and W4A8 share the same compiler but need different compute_dtype kernels.
  // The first Init creates the compiler; subsequent Inits add their own kernels.
  {
    auto& jit_compiler = GetHummingFp4JitCompiler();
    std::lock_guard<std::mutex> lock(GetHummingFp4JitMutex());
    if (!jit_compiler) {
      jit_compiler = std::make_shared<llm_kernels::nvidia::humming::HummingJitCompiler>();
      llm_kernels::nvidia::humming::SetJitCompiler(jit_compiler.get());
    }
  }
  // JIT compiler handles shape-level dedup internally — no layer-side flag needed.
  int64_t n1 = params_.expert_inter_size * 2, k1 = params_.expert_hidden_size;  // w1: gate+up
  int64_t n2 = params_.expert_hidden_size, k2 = params_.expert_inter_size;      // w2: down
  auto gemm_type = llm_kernels::nvidia::humming::GemmType::INDEXED;

  auto& jit_compiler = GetHummingFp4JitCompiler();
  jit_compiler->CompileKernels(n1, k1, static_cast<int64_t>(params_.expert_num_per_node), humming_compute_dtype_,
                               gemm_type, compile_extend);
  jit_compiler->CompileKernels(n2, k2, static_cast<int64_t>(params_.expert_num_per_node), humming_compute_dtype_,
                               gemm_type, compile_extend);

  enable_decode_shared_absorption_ = ResolveDecodeSharedExpertAbsorption(runtime_config);
  enable_decode_moe_residual_fusion_ = ResolveDecodeMoeResidualFusion(runtime_config);
  sm_count_ = std::max(1, llm_kernels::utils::GetSMCount());
  const int32_t resolved_decode_max_tokens = ResolveDecodeFastMoeMaxTokens(runtime_config);
  if (resolved_decode_max_tokens == 0) {
    decode_max_m_ = 0;
    decode_max_m_overridden_ = true;
  } else if (resolved_decode_max_tokens > 0) {
    decode_max_m_ = std::min<int32_t>(resolved_decode_max_tokens, kDecodeMoeMaxTokens);
    decode_max_m_overridden_ = true;
  } else {
    decode_max_m_ =
        AnalyticDecodeMaxM(params_.expert_inter_size, params_.expert_hidden_size, params_.expert_num_per_node);
    decode_max_m_overridden_ = false;
  }

  KLLM_LOG_INFO << fmt::format(
      "Rank[{}] HummingFusedWfp4Afp8MoeLayer Init (decode_max_m={} overridden={} decode_shared_absorption={} "
      "decode_residual_fusion={})",
      rank_, decode_max_m_, decode_max_m_overridden_, enable_decode_shared_absorption_,
      enable_decode_moe_residual_fusion_);
  return Status();
}

void HummingFusedWfp4Afp8MoeLayer::InitTopkSoftplusSqrt(const RuntimeConfig& runtime_config, int rank) {
  TopKSoftplusSqrtLayerParameters softplus_sqrt_params{
      .topk = static_cast<uint32_t>(params_.expert_topk),
      .num_experts = static_cast<uint32_t>(params_.expert_num_per_node * global_expert_para_size_),
      .max_token_num = static_cast<uint32_t>(params_.max_token_num),
      .renormalize = params_.norm_topk_prob,
      .routed_scaling_factor = params_.routed_scaling_factor,
      .use_hash = use_hash_,
      .use_correction_bias = !use_hash_ && params_.use_e_score_correction_bias,
      .topk_ids_dtype = TYPE_INT32,
  };

  topk_softplus_sqrt_layer_ = std::make_shared<TopKSoftplusSqrtLayer>();
  topk_softplus_sqrt_layer_->Init({softplus_sqrt_params}, runtime_config, context_, rank);
  softplus_sqrt_workspace_size_ = topk_softplus_sqrt_layer_->GetWorkspaceSize();
}

void HummingFusedWfp4Afp8MoeLayer::SetExpertParallelManager(
    std::shared_ptr<ExpertParallelManager> expert_parallel_manager) {
  expert_parallel_manager_ = expert_parallel_manager;
}

size_t HummingFusedWfp4Afp8MoeLayer::GetWorkspaceSize() { DISPATCH_BY_3_DTYPE(inter_data_type_, GetWorkspaceSizeT); }

template <typename T>
size_t HummingFusedWfp4Afp8MoeLayer::GetWorkspaceSizeT() {
  size_t m = params_.max_token_num;

  // DeepEP: experts process recv rows, so m must cover worst_recv_tokens, not just max_token_num.
  if (using_deepep_) {
    const size_t comm_tp = context_->global->GetTensorParallelSize();
    const size_t send_tokens =
        IsTokenParallelMoeEnabled() ? ((params_.max_token_num + comm_tp - 1) / comm_tp) : params_.max_token_num;
    const size_t worst_recv_tokens = global_expert_para_size_ * send_tokens;
    m = std::max(m, worst_recv_tokens);
    KLLM_LOG_DEBUG << fmt::format("DeepEP normal: m = {} (worst_recv_tokens={}, params_.max_token_num={}, "
                                  "global_ep_size={}, tp={})",
                                  m, worst_recv_tokens, params_.max_token_num, global_expert_para_size_, comm_tp);
  }

  // DeepEP dispatch recv buffer at workspace offset 0: up to m * expert_topk (token, expert) rows.
  ws_.dispatch.size = RoundUp(m * params_.expert_topk * params_.expert_hidden_size * sizeof(T), 256);
  dispatch_recv_capacity_rows_ = ws_.dispatch.size / (params_.expert_hidden_size * sizeof(T));

  ws_.gating.topk_weights_size = RoundUp(m * params_.expert_topk * sizeof(float), 256);
  ws_.gating.topk_ids_size = RoundUp(m * params_.expert_topk * sizeof(int32_t), 256);

  // fused_id_buffer: fill_info_vec(4) + sorted_ids + expert_ids + num_tokens_post_pad + cumsum
  // At small max_token_num (<=512, e.g. unit tests), also reserve headroom for 1 absorbed shared expert slot
  // when decode shared-expert absorption is enabled.
  const size_t decode_max_m = std::min<size_t>(m, static_cast<size_t>(kDecodeMoeMaxTokens));
  const size_t extra_shared_slot = enable_decode_shared_absorption_ ? 1 : 0;
  const size_t decode_abs_numel = enable_decode_shared_absorption_ ? (decode_max_m * (params_.expert_topk + 1)) : 0;
  const size_t numel = m * params_.expert_topk;
  const size_t effective_numel = std::max(numel, decode_abs_numel);
  const size_t effective_experts = params_.expert_num_per_node + extra_shared_slot;

  // Determine the max BLOCK_SHAPE_M from compiled JIT kernels.
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // 0.1.13 heuristics cap block_m at 176 (H200 generic Sm90; H20 64, sm120 128), and
  // humming_tool's large-tile injection adds 200/224/256 candidates when the heuristic
  // reaches >=152 — so the table may contain block_m up to 256.  The align buffer must
  // be sized for the worst-case block_m, otherwise InvokeAlignBlockSize /
  // InvokeSglMoeAlignBlockSize will overflow the pre-allocated buffer at runtime,
  // causing an illegal memory access.
#else
  // The heuristic may produce block_m values larger than kHummingMoeMaxBlockSize (e.g. up to
  // 176 on H200 with the generic Sm90 heuristic).  The align buffer must be sized for the
  // worst-case block_m, otherwise InvokeAlignBlockSize / InvokeSglMoeAlignBlockSize will
  // overflow the pre-allocated buffer at runtime, causing an illegal memory access.
#endif
  int64_t max_block_m = kHummingMoeMaxBlockSize;
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  int64_t min_block_m = kHummingMoeMaxBlockSize;
#endif
  // Raw-table scan (intentionally NOT filtered by n/k): the buffer must cover the
  // worst case across ALL compiled shapes — see GetHummingKernelCandidates note.
  if (const auto* table = GetJitKernelTable(); table != nullptr) {
    for (const auto& meta : *table) {
      if (meta.compute_dtype != humming_compute_dtype_) continue;
      if (meta.gemm_type != llm_kernels::nvidia::humming::GemmType::INDEXED) continue;
      max_block_m = std::max(max_block_m, static_cast<int64_t>(meta.block_m));
#if (defined(HAS_SM120) || defined(HAS_SM120A))
      min_block_m = std::min(min_block_m, static_cast<int64_t>(meta.block_m));
#endif
    }
  }

  size_t max_num_tokens_padded = effective_numel + effective_experts * (max_block_m - 1);
  int64_t block_m_for_ids = max_block_m;
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // The largest tile maximizes padding; the smallest tile maximizes the
  // expert-ID block count. SM120's extended small tiles can run at large M
  // during real-input calibration, so both capacities must be covered.
  if (context_->device->ext->GetComputeCapacity() == 120) block_m_for_ids = min_block_m;
#endif
  size_t max_num_m_blocks = (max_num_tokens_padded + block_m_for_ids - 1) / block_m_for_ids;
  // fill_info(4) + sorted_ids(max_num_tokens_padded) + expert_ids(max_num_m_blocks) + num_tokens_post_pad(1) +
  // cumsum(effective_experts+1)
  ws_.align_gemm1.total_size = RoundUp(
      (SGL_MOE_ALIGN_BLOCK_VEC_SIZE + max_num_tokens_padded + max_num_m_blocks + 1 + effective_experts + 1) *
          sizeof(int32_t),
      256);

  // GEMM2 fused_id_buffer: same sizing as GEMM1 (max_block_m covers both GEMMs)
  ws_.align_gemm2.total_size = ws_.align_gemm1.total_size;

  // Intermediate caches
  // cache1: [m * topk, inter_size * 2] — output of w1 GEMM (gate+up)
  ws_.cache.gemm1_size = RoundUp(effective_numel * params_.expert_inter_size * 2 * sizeof(T), 256);
  // cache2: [m * topk, inter_size] — output of SiluAndMul
  ws_.cache.silu_size = RoundUp(effective_numel * params_.expert_inter_size * sizeof(T), 256);
  // cache3: [m * topk, hidden_size] — output of w2 GEMM
  // NOTE: cache3 reuses cache1's memory (P5 optimization) since their lifetimes don't overlap:
  //   cache1 is consumed by SiluAndMul before cache3 is produced by GEMM2.
  ws_.cache.gemm2_size = RoundUp(effective_numel * params_.expert_hidden_size * sizeof(T), 256);

  // Humming workspace: sized for the larger of the two GEMMs
  int64_t max_n = std::max(params_.expert_inter_size * 2, params_.expert_hidden_size);
  int64_t max_k = std::max(params_.expert_hidden_size, params_.expert_inter_size);
  ws_.kernel.locks_size = RoundUp(llm_kernels::nvidia::humming::get_locks_size(effective_numel, max_n, max_k,
                                                                               humming_compute_dtype_) *
                                      sizeof(int32_t),
                                  256);

  // Compute workspace size based on actual max num_ctas_per_sm from compiled kernels.
  // The humming heuristic may produce kernels with num_ctas_per_sm > 3 (e.g. 4 for
  // small-K, large-N MoE GEMMs), which the hardcoded get_workspace_size() doesn't account for.
  // Locks buffer has 4x over-provision so it's safe, but the TMA descriptor buffer is exact-sized.
  int max_ctas_per_sm = 3;  // FP8
  // Raw-table scan (intentionally NOT filtered by n/k): worst case across ALL
  // compiled shapes — see GetHummingKernelCandidates note.
  if (const auto* table = GetJitKernelTable(); table != nullptr) {
    for (const auto& meta : *table) {
      if (meta.compute_dtype != humming_compute_dtype_) continue;
      if (meta.gemm_type != llm_kernels::nvidia::humming::GemmType::INDEXED) continue;
      max_ctas_per_sm = std::max(max_ctas_per_sm, meta.num_ctas_per_sm);
    }
  }
  int32_t sm_count = llm_kernels::utils::GetSMCount();
  int64_t total_ctas = static_cast<int64_t>(max_ctas_per_sm) * sm_count;
  ws_.kernel.tma_size = RoundUp(total_ctas * 128, 256);

  // FP8 activation buffers (W4A8)
  ws_.fp8.activation_size =
      RoundUp(std::max(static_cast<int64_t>(m * params_.expert_hidden_size),
                       static_cast<int64_t>(effective_numel * params_.expert_inter_size)) *
                  sizeof(uint8_t),
              256);
  ws_.fp8.scale_size = RoundUp(static_cast<int64_t>(effective_numel) * sizeof(float), 256);

  ws_.softplus_sqrt_size = RoundUp(softplus_sqrt_workspace_size_, 256);

  // Total workspace: cache1 is shared with cache3, so we use max(cache1, cache3) instead of sum.
  // Decode workspace aliases the [align_gemm1 .. kernel.tma_descriptors] shared execution window.
  size_t cache13_size = std::max(ws_.cache.gemm1_size, ws_.cache.gemm2_size);
  size_t shared_exec_size = ws_.align_gemm1.total_size + ws_.align_gemm2.total_size + cache13_size +
                            ws_.cache.silu_size + ws_.kernel.locks_size + ws_.kernel.tma_size;
  const size_t min_decode_scratch =
      GetDecodeMoeMinScratchBytes(params_.expert_inter_size, params_.expert_topk + extra_shared_slot,
                                  GetTypeSize(inter_data_type_));
  ws_.decode_shared_exec_size = std::max(shared_exec_size, min_decode_scratch);
  ws_.decode.size = ws_.decode_shared_exec_size;

  ws_.total_size = ws_.dispatch.size + ws_.gating.topk_weights_size + ws_.gating.topk_ids_size +
                   ws_.decode_shared_exec_size + ws_.softplus_sqrt_size + ws_.fp8.activation_size +
                   ws_.fp8.scale_size;

  KLLM_LOG_DEBUG << fmt::format("Rank[{}] Request {} for HummingFusedWfp4Afp8MoeLayer", rank_, ws_.total_size);
  return ws_.total_size;
}

Status HummingFusedWfp4Afp8MoeLayer::Preprocess(const LayerCreateInfo& layer_info,
                                                const RuntimeConfig& runtime_config) {
  // Reuse profile_iters_/warmup_iters_ read in Init() to avoid inconsistent reads of QUANT_PROFILE.
  if (profile_iters_ == 0) {
    KLLM_LOG_DEBUG << "QUANT_PROFILE==0, skipping humming profiling";
    return Status();
  }

  static std::mutex g_mtx;  // process-level serialization, mirrors cutlass
  std::lock_guard<std::mutex> guard(g_mtx);

  const int dt = static_cast<int>(humming_compute_dtype_);
  const int gt = static_cast<int>(llm_kernels::nvidia::humming::GemmType::INDEXED);
  const int64_t E = params_.expert_num_per_node;
  HummingMoeSearchCache file_cache;
  auto search_or_load = [&](int index, int64_t n, int64_t k, int64_t top_k, int64_t mult, const char* tag) {
    const auto candidates =
        GetHummingKernelCandidates(n, k, humming_compute_dtype_, llm_kernels::nvidia::humming::GemmType::INDEXED, E);
    const HummingSearchIdentity identity{
        .n = n,
        .k = k,
        .e = E,
        .dt = dt,
        .gt = gt,
        .top_k = top_k,
        .size_m_multiplier = mult,
        .ep_size = static_cast<int64_t>(global_expert_para_size_),
        .using_deepep = using_deepep_,
        .gpu_name = context_->device->ext->GetDeviceName(),
        .sm_count = context_->device->ext->GetSmCount(),
        .measurement_policy =
            context_->device->ext->GetComputeCapacity() == 120 ? "sm120-w4a8-median-v1" : "indexed-w4a8-v1",
        .profile_iters = profile_iters_,
        .warmup_iters = warmup_iters_,
        .m_thresh1 = profile_m_thresh1_,
        .rank = rank_,
        .cc = fmt::format("{}", context_->device->ext->GetComputeCapacity()),
        .parallel_group_key = context_->device->ext->GetNCCLGroupKey(),
    };
    auto profile = [&](int shard_rank, int shard_world_size) {
      return ProfileAllBuckets(n, k, E, top_k, warmup_iters_, profile_iters_, mult, shard_rank, shard_world_size);
    };
    search_schedules_[index] = humming_search_internal::LoadHummingSearchSchedule(
        *Singleton<HummingMoeSearchStatus>::GetInstance(), file_cache, identity, candidates,
        static_cast<int>(context_->global->GetTensorParallelSize()), humming_search_internal::GetMultirankSearchWait(),
        profile, tag);
  };
  search_or_load(0, params_.expert_inter_size * 2, params_.expert_hidden_size, params_.expert_topk, 1, "GEMM1");
  search_or_load(1, params_.expert_hidden_size, params_.expert_inter_size, 1, params_.expert_topk, "GEMM2");

  if (!decode_max_m_overridden_) {
    decode_max_m_ = CalibrateDecodeMaxM();
  }
  return Status();
}

Status HummingFusedWfp4Afp8MoeLayer::SetWorkspaceBuffer(const std::shared_ptr<Tensor>& workspace_buffer) {
  {
    std::lock_guard<std::mutex> lock(ws_ptr_mutex_);
    workspace_buffer_ = workspace_buffer;
    set_workspace_buffer_info_ = true;
    cached_ws_ptr_ = nullptr;
    cached_ws_size_ = 0;
  }
  EnsureWorkspacePointers();
  return Status();
}

bool HummingFusedWfp4Afp8MoeLayer::EnsureWorkspacePointers() const {
  std::lock_guard<std::mutex> lock(ws_ptr_mutex_);
  if (workspace_buffer_ == nullptr || workspace_buffer_->GetPtr<void>() == nullptr) {
    return false;
  }
  void* raw_ptr = workspace_buffer_->GetPtr<void>();
  const size_t raw_size = workspace_buffer_->GetTotalBytes();
  if (!set_workspace_buffer_info_ && cached_ws_ptr_ == raw_ptr && cached_ws_size_ == raw_size) {
    return true;
  }
  uint8_t* p = reinterpret_cast<uint8_t*>(raw_ptr);
  // DeepEP dispatch recv output lands at the workspace base, so ws_.dispatch starts at offset 0.
  ws_.dispatch.base = p;
  p += ws_.dispatch.size;
  ws_.gating.topk_weights = p;
  p += ws_.gating.topk_weights_size;
  ws_.gating.topk_ids = p;
  p += ws_.gating.topk_ids_size;
  uint8_t* shared_exec_base = p;
  ws_.decode.base = shared_exec_base;
  ws_.decode.size = ws_.decode_shared_exec_size;
  ws_.align_gemm1.base = p;
  p += ws_.align_gemm1.total_size;
  ws_.align_gemm2.base = p;
  p += ws_.align_gemm2.total_size;
  ws_.cache.gemm1_output = p;
  ws_.cache.gemm2_output = p;  // cache3 shares cache1 memory (non-overlapping lifetimes)
  p += std::max(ws_.cache.gemm1_size, ws_.cache.gemm2_size);
  ws_.cache.silu_output = p;
  p += ws_.cache.silu_size;
  ws_.kernel.locks = reinterpret_cast<int32_t*>(p);
  p += ws_.kernel.locks_size;
  ws_.kernel.tma_descriptors = p;
  p += ws_.kernel.tma_size;
  p = shared_exec_base + ws_.decode_shared_exec_size;
  // FP8 activation buffers (after kernel workspace)
  ws_.fp8.activation = p;
  p += ws_.fp8.activation_size;
  ws_.fp8.scales = reinterpret_cast<float*>(p);
  p += ws_.fp8.scale_size;

  if (ws_.softplus_sqrt_size > 0 && topk_softplus_sqrt_layer_ != nullptr) {
    const size_t slice_offset = ws_.total_size - ws_.softplus_sqrt_size;
    auto slice = std::make_shared<Tensor>(workspace_buffer_->location, TYPE_UINT8,
                                          std::vector<size_t>{ws_.softplus_sqrt_size},
                                          reinterpret_cast<int8_t*>(raw_ptr) + slice_offset);
    topk_softplus_sqrt_layer_->SetWorkspaceBuffer(slice);
  }
  cached_ws_ptr_ = raw_ptr;
  cached_ws_size_ = raw_size;
  set_workspace_buffer_info_ = false;
  return true;
}

Status HummingFusedWfp4Afp8MoeLayer::PreprocessWeights(Tensor* w1, Tensor* w2) {
  if (w1 != nullptr && w1->weight_global_scale != nullptr) {
    w1_global_scale_ = w1->weight_global_scale->GetPtr<float>();
  }
  if (w2 != nullptr && w2->weight_global_scale != nullptr) {
    w2_global_scale_ = w2->weight_global_scale->GetPtr<float>();
  }
  return Status();
}

bool HummingFusedWfp4Afp8MoeLayer::CanUseDecodePath(size_t total_tokens, size_t hidden_size,
                                                     bool absorb_shared_expert, bool check_global_scales) const {
  if (!EnsureWorkspacePointers()) return false;
  if (decode_max_m_ <= 0 || total_tokens == 0) return false;
  if (total_tokens > static_cast<size_t>(decode_max_m_) || total_tokens > static_cast<size_t>(kDecodeMoeMaxTokens)) {
    return false;
  }
  if (enable_load_eplb_config_) {
    return false;
  }
  if (absorb_shared_expert && (global_expert_para_size_ > 1 || local_expert_start_ != 0)) {
    return false;
  }
  const size_t eff_topk = params_.expert_topk + (absorb_shared_expert ? 1 : 0);
  const size_t eff_experts = params_.expert_num_per_node + (absorb_shared_expert ? 1 : 0);
  if (params_.expert_topk == 0 || static_cast<int64_t>(total_tokens) * eff_topk > kDecodeMoeMaxPairs) return false;
  if (eff_experts == 0 || eff_experts > kDecodeMoeMaxExperts) return false;
  const int cc = context_->device->ext->GetComputeCapacity();
  if (cc < 89) return false;
#if defined(HAS_SM90A)
  const bool can_sm90a_64 = (cc == 90);
#else
  const bool can_sm90a_64 = false;
#endif
  const bool inter_aligned =
      (params_.expert_inter_size % 128 == 0) || (can_sm90a_64 && params_.expert_inter_size % 64 == 0);
  if (hidden_size % 128 != 0 || !inter_aligned) return false;
  const size_t required_scratch = GetDecodeMoeRequiredScratchBytes(
      static_cast<int64_t>(total_tokens), static_cast<int64_t>(params_.expert_inter_size),
      static_cast<int64_t>(eff_topk), GetTypeSize(inter_data_type_));
  if (ws_.decode.base == nullptr || ws_.decode.size < required_scratch) return false;
  if (check_global_scales && (w1_global_scale_ == nullptr || w2_global_scale_ == nullptr)) return false;
  return true;
}

bool HummingFusedWfp4Afp8MoeLayer::SupportsAbsorbSharedExpert(const Tensor* hidden_states, const Tensor* w1,
                                                                const Tensor* w2) const {
  if (!enable_decode_shared_absorption_) return false;
  if (hidden_states == nullptr || w1 == nullptr || w2 == nullptr) return false;
  if (hidden_states->shape.size() < 2) return false;
  if (hidden_states->shape[1] != params_.expert_hidden_size) return false;
  if (global_expert_para_size_ > 1 || local_expert_start_ != 0) return false;
  if (using_deepep_ || enable_dump_eplb_data_ || enable_load_eplb_config_) return false;
  if ((params_.activation_function != "swiglu" && params_.activation_function != "silu") ||
      params_.situ_beta != 0.0f || params_.situ_linear_beta != 0.0f) {
    return false;
  }
  // Above M=192, dense DeepGEMM CommonShareMlp (~50-60us) outperforms absorbing an extra
  // all-token expert into routed MoE GEMMs (+16.7% FLOPs and MulSum buffer activation >1600 pairs).
  static constexpr size_t kDecodeAbsorbSharedMaxTokens = 192;
  if (hidden_states->shape[0] > kDecodeAbsorbSharedMaxTokens) {
    return false;
  }
  const size_t expected_absorbed_experts = params_.expert_num_per_node + 1;
  if (w1->shape.empty() || w2->shape.empty()) return false;
  if (w1->shape[0] < expected_absorbed_experts || w2->shape[0] < expected_absorbed_experts) return false;
  if (w1->weight_scales == nullptr || w2->weight_scales == nullptr) return false;
  if ((w1_global_scale_ == nullptr && w1->weight_global_scale == nullptr) ||
      (w2_global_scale_ == nullptr && w2->weight_global_scale == nullptr)) {
    return false;
  }
  return CanUseDecodePath(hidden_states->shape[0], hidden_states->shape[1], /*absorb_shared_expert=*/true,
                          /*check_global_scales=*/false);
}

template <typename T>
int32_t HummingFusedWfp4Afp8MoeLayer::CalibrateDecodeMaxMT(cudaStream_t stream) {
  const int64_t hidden_size = static_cast<int64_t>(params_.expert_hidden_size);
  const int64_t inter_size = static_cast<int64_t>(params_.expert_inter_size);
  const int64_t E = static_cast<int64_t>(params_.expert_num_per_node);
  const int64_t top_k = static_cast<int64_t>(params_.expert_topk);
  const int cc = context_->device->ext->GetComputeCapacity();
  const bool inter_aligned = (inter_size % 128 == 0) || (cc == 90 && inter_size % 64 == 0);

  if (hidden_size % 128 != 0 || !inter_aligned || E <= 0 || E > kDecodeMoeMaxExperts || top_k <= 0 || cc < 89) {
    return 0;
  }

  const std::string key_material = fmt::format(
      "decode-moe-v16|dt={}|inter={}|hidden={}|e={}|topk={}|ep={}|deepep={}|bias={}|gpu={}|sm={}|pi={}",
      static_cast<int>(inter_data_type_), inter_size, hidden_size, E, top_k, global_expert_para_size_, using_deepep_,
      params_.use_e_score_correction_bias, context_->device->ext->GetDeviceName(), sm_count_, profile_iters_);
  const std::string key_hex = HummingMoeSearchCache::Sha256Hex(key_material).substr(0, 16);

  static std::mutex s_cache_mtx;
  static std::unordered_map<std::string, int32_t> s_mem_cache;
  {
    std::lock_guard<std::mutex> lk(s_cache_mtx);
    auto it = s_mem_cache.find(key_hex);
    if (it != s_mem_cache.end() && !HummingMoeSearchCache::Regenerate()) {
      return it->second;
    }
  }

  const std::string cache_dir = DecodeCrossoverCacheDir();
  const std::string cache_file =
      fmt::format("{}/decode_crossover_{}_i{}_h{}_e{}.txt", cache_dir, key_hex, inter_size, hidden_size, E);
  if (HummingMoeSearchCache::Enabled() && !HummingMoeSearchCache::Regenerate()) {
    std::ifstream ifs(cache_file);
    int32_t cached_m = -1;
    if (ifs >> cached_m && cached_m >= 0 && cached_m <= kDecodeMoeMaxTokens) {
      std::lock_guard<std::mutex> lk(s_cache_mtx);
      s_mem_cache[key_hex] = cached_m;
      KLLM_LOG_INFO << fmt::format("Rank[{}] Loaded cached Decode MoE crossover decode_max_m={} ({})", rank_, cached_m,
                                   cache_file);
      return cached_m;
    }
  }

  // Run fast end-to-end calibration comparing Decode path vs Humming W4A8 path
  c10::cuda::CUDAStreamGuard stream_guard(
      at::cuda::getStreamFromExternal(stream, at::cuda::getCurrentCUDAStream().device_index()));

  const int64_t n1 = inter_size * 2;
  const int64_t k1 = hidden_size;
  const int64_t n2 = hidden_size;
  const int64_t k2 = inter_size;

  ProfWeights w1_dummy = PrepareDummyWeights(n1, k1, E, stream);
  ProfWeights w2_dummy = PrepareDummyWeights(n2, k2, E, stream);

  const int64_t max_m = std::min<int64_t>(kDecodeMoeMaxTokens, kDecodeMoeMaxPairs / top_k);
  const int64_t max_pairs = max_m * top_k;
  const bool use_ep = (global_expert_para_size_ > 1);
  const bool use_bias_calib = (!use_hash_ && params_.use_e_score_correction_bias);
  const int64_t num_global_experts = E * std::max<int64_t>(1, global_expert_para_size_);

  auto opt_u8 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8);
  auto opt_f32 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);
  auto opt_i32 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);
  auto torch_scalar_t = std::is_same_v<T, float>
                            ? torch::kFloat32
                            : (std::is_same_v<T, float16> ? torch::kFloat16 : torch::kBFloat16);

  torch::Tensor hs_buf = torch::randn({max_m, hidden_size}, opt_f32).to(torch_scalar_t);
  torch::Tensor out_buf = torch::empty({max_m, hidden_size}, opt_f32).to(torch_scalar_t);
  torch::Tensor weights_buf = torch::full({max_pairs}, 1.0f / static_cast<float>(top_k), opt_f32);

  // Build reproducible bias-skewed gate/bias inputs so calibration matches real DSv4.1 expert hotness.
  torch::Tensor gate_buf;
  torch::Tensor bias_buf;
  std::vector<float> host_gate;
  std::vector<float> host_bias;
  if (use_bias_calib) {
    std::mt19937 gate_rng(888);
    std::mt19937 bias_rng(999);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // Match real DSv4.1 checkpoint bias spread (std ~ 0.04) so TileM & crossover reflect real serving routing.
    std::normal_distribution<float> bias_nd(0.0f, 0.04f);
    host_gate.resize(static_cast<size_t>(max_m) * static_cast<size_t>(num_global_experts));
    for (float& v : host_gate) v = nd(gate_rng);
    host_bias.resize(static_cast<size_t>(num_global_experts));
    for (float& v : host_bias) v = bias_nd(bias_rng);
    torch::Tensor gate_f32 =
        torch::from_blob(host_gate.data(), {max_m, num_global_experts}, torch::TensorOptions().dtype(torch::kFloat32))
            .to(opt_f32);
    gate_buf = (torch_scalar_t == torch::kFloat32) ? gate_f32 : gate_f32.to(torch_scalar_t);
    bias_buf = torch::from_blob(host_bias.data(), {num_global_experts}, torch::TensorOptions().dtype(torch::kFloat32))
                   .to(opt_f32);
  }

  torch::Tensor topk_ws_buf;
  std::shared_ptr<Tensor> topk_ws_tensor;
  if (topk_softplus_sqrt_layer_ != nullptr && softplus_sqrt_workspace_size_ > 0) {
    const size_t ws_bytes =
        std::max<size_t>(softplus_sqrt_workspace_size_, static_cast<size_t>(max_pairs) * sizeof(int32_t));
    topk_ws_buf = torch::empty({static_cast<int64_t>(ws_bytes)}, opt_u8);
    topk_ws_tensor = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                              std::vector<size_t>{ws_bytes}, topk_ws_buf.data_ptr());
    topk_softplus_sqrt_layer_->SetWorkspaceBuffer(topk_ws_tensor);
  }

  const size_t min_scratch = GetDecodeMoeMinScratchBytes(inter_size, top_k, sizeof(T));
  const size_t mulsum_calib_scratch = GetDecodeMoeRequiredScratchBytes(
      max_m, inter_size, top_k, sizeof(T), /*include_mulsum=*/true, hidden_size);
  int64_t max_block_m = 64;
  if (const auto* table = GetJitKernelTable(); table != nullptr) {
    for (const auto& meta : *table) {
      if (meta.compute_dtype == humming_compute_dtype_ &&
          meta.gemm_type == llm_kernels::nvidia::humming::GemmType::INDEXED) {
        max_block_m = std::max(max_block_m, static_cast<int64_t>(meta.block_m));
      }
    }
  }
  const int64_t padded_cap = max_pairs + E * (max_block_m - 1);
  const int64_t blocks_cap = (padded_cap + 8 - 1) / 8;
  const size_t align_bytes =
      RoundUp((SGL_MOE_ALIGN_BLOCK_VEC_SIZE + padded_cap + blocks_cap + 1 + E + 1) * sizeof(int32_t), 256);
  const size_t cache13_bytes = RoundUp(max_pairs * std::max(n1, n2) * sizeof(T), 256);
  const size_t locks_count = llm_kernels::nvidia::humming::get_locks_size(
      max_pairs, std::max(n1, n2), std::max(k1, k2), humming_compute_dtype_);
  const size_t tma_bytes = RoundUp(static_cast<size_t>(sm_count_) * 6 * 128, 256);

  torch::Tensor align1_buf = torch::empty({static_cast<int64_t>(align_bytes)}, opt_u8);
  torch::Tensor align2_buf = torch::empty({static_cast<int64_t>(align_bytes)}, opt_u8);
  const size_t calib_scratch_bytes = std::max({cache13_bytes, min_scratch, mulsum_calib_scratch});
  torch::Tensor cache13_buf = torch::empty({static_cast<int64_t>(calib_scratch_bytes)}, opt_u8);
  torch::Tensor locks_buf = torch::zeros({static_cast<int64_t>(locks_count)}, opt_i32);
  torch::Tensor tma_buf = torch::empty({static_cast<int64_t>(tma_bytes)}, opt_u8);
  torch::Tensor fp8_act_buf = torch::empty({std::max(max_m * hidden_size, max_pairs * inter_size)}, opt_u8);
  torch::Tensor fp8_scale_buf = torch::empty({max_pairs}, opt_f32);

  static constexpr std::array<int32_t, 18> kCalibBuckets = {
      1, 2, 4, 6, 8, 12, 16, 24, 32, 42, 48, 64, 96, 128, 192, 256, 384, 512};
  const int warmup = 3;
  const int iters = 10;

  int32_t best_crossover_m = 0;
  int consecutive_losses = 0;

  using CudaT = typename DecodeCudaScalar<T>::type;

  for (int32_t m : kCalibBuckets) {
    if (m > max_m) break;
    const int64_t numel = static_cast<int64_t>(m) * top_k;
    torch::Tensor topk_ids_buf;
    torch::Tensor wts_m_buf = weights_buf.slice(0, 0, numel);
    if (use_bias_calib) {
      std::vector<int32_t> host_ids(static_cast<size_t>(numel));
      std::vector<float> host_wts(static_cast<size_t>(numel));
      std::vector<std::pair<float, int32_t>> cand(static_cast<size_t>(num_global_experts));
      for (int32_t tok = 0; tok < m; ++tok) {
        const size_t row_off = static_cast<size_t>(tok) * static_cast<size_t>(num_global_experts);
        for (int64_t e = 0; e < num_global_experts; ++e) {
          const float gv = host_gate[row_off + static_cast<size_t>(e)];
          const float sp = (gv > 20.0f) ? gv : std::log1p(std::exp(gv));
          cand[static_cast<size_t>(e)] = {std::sqrt(sp) + host_bias[static_cast<size_t>(e)], static_cast<int32_t>(e)};
        }
        std::partial_sort(cand.begin(), cand.begin() + top_k, cand.end(), [](const auto& a, const auto& b) {
          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        float sum_w = 0.0f;
        for (int64_t k = 0; k < top_k; ++k) {
          const int32_t ge = cand[static_cast<size_t>(k)].second;
          const float rw = cand[static_cast<size_t>(k)].first - host_bias[static_cast<size_t>(ge)];
          host_wts[static_cast<size_t>(tok) * top_k + static_cast<size_t>(k)] = rw;
          sum_w += rw;
          int32_t mapped = ge;
          if (use_ep) {
            mapped = (ge >= local_expert_start_ && ge < local_expert_start_ + E) ? (ge - local_expert_start_) : -1;
          }
          host_ids[static_cast<size_t>(tok) * top_k + static_cast<size_t>(k)] = mapped;
        }
        const float inv_sum = (params_.norm_topk_prob && sum_w > 0.0f) ? (params_.routed_scaling_factor / sum_w)
                                                                       : params_.routed_scaling_factor;
        for (int64_t k = 0; k < top_k; ++k) {
          host_wts[static_cast<size_t>(tok) * top_k + static_cast<size_t>(k)] *= inv_sum;
        }
      }
      topk_ids_buf =
          torch::from_blob(host_ids.data(), {numel}, torch::TensorOptions().dtype(torch::kInt32)).to(opt_i32);
      wts_m_buf = torch::from_blob(host_wts.data(), {numel}, torch::TensorOptions().dtype(torch::kFloat32)).to(opt_f32);
    } else {
      topk_ids_buf = MakeDummyTopkIds(m, top_k, E, use_ep ? global_expert_para_size_ : 1);
    }

    const bool can_use_fused_gate =
        use_bias_calib && !using_deepep_ && !use_ep && !enable_dump_eplb_data_ && !enable_load_eplb_config_ &&
        topk_softplus_sqrt_layer_ != nullptr && m <= kDecodeMoeMaxTokens && num_global_experts <= 512 && top_k <= 16;

    auto sel1 = SelectGemmMeta(n1, k1, m);
    auto sel2 = SelectGemmMeta(n2, k2, numel);
    int32_t bm1 = sel1.block_m;
    int32_t bm2 = sel2.block_m;

    int32_t* sorted1 = reinterpret_cast<int32_t*>(align1_buf.data_ptr()) + SGL_MOE_ALIGN_BLOCK_VEC_SIZE;
    int64_t padded1 = numel + E * (bm1 - 1);
    int64_t blocks1 = (padded1 + bm1 - 1) / bm1;
    int32_t* expert1 = sorted1 + padded1;
    int32_t* ntpp1 = expert1 + blocks1;
    int32_t* cumsum1 = ntpp1 + 1;

    int32_t* sorted2 = reinterpret_cast<int32_t*>(align2_buf.data_ptr()) + SGL_MOE_ALIGN_BLOCK_VEC_SIZE;
    int64_t padded2 = numel + E * (bm2 - 1);
    int64_t blocks2 = (padded2 + bm2 - 1) / bm2;
    int32_t* expert2 = sorted2 + padded2;
    int32_t* ntpp2 = expert2 + blocks2;
    int32_t* cumsum2 = ntpp2 + 1;

    void* gate_m_ptr = can_use_fused_gate ? gate_buf.data_ptr() : nullptr;

    auto humming_fn = [&]() {
      if (can_use_fused_gate) {
        Tensor gate_t(MemoryLocation::LOCATION_DEVICE, inter_data_type_,
                      {static_cast<size_t>(m), static_cast<size_t>(num_global_experts)}, gate_m_ptr);
        Tensor tw_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                    {static_cast<size_t>(m), static_cast<size_t>(top_k)}, wts_m_buf.data_ptr());
        Tensor ti_t(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                    {static_cast<size_t>(m), static_cast<size_t>(top_k)}, topk_ids_buf.data_ptr());
        Tensor bias_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(num_global_experts)},
                      bias_buf.data_ptr());
        topk_softplus_sqrt_layer_->Forward(&gate_t, &tw_t, &ti_t, &bias_t, nullptr, LayerExecContext{});
      }
      if (bm1 != bm2) {
        InvokeMergedAlignBlockSize(topk_ids_buf.data_ptr<int32_t>(), sorted1, expert1, ntpp1, sorted2, expert2, ntpp2,
                                   static_cast<int32_t>(padded1), static_cast<int32_t>(padded2), bm1, bm2,
                                   static_cast<size_t>(numel), cumsum1, cumsum2, use_ep, stream);
      } else {
        InvokeAlignBlockSize(topk_ids_buf.data_ptr<int32_t>(), sorted1, expert1, ntpp1, cumsum1,
                             static_cast<int32_t>(padded1), static_cast<size_t>(numel), bm1, use_ep, stream);
        sorted2 = sorted1;
        expert2 = expert1;
        ntpp2 = ntpp1;
      }
      Singleton<TritonWrapper>::GetInstance()->InvokeHummingFp8Quant<T>(
          reinterpret_cast<const T*>(hs_buf.data_ptr()), fp8_scale_buf.data_ptr<float>(), fp8_act_buf.data_ptr(),
          static_cast<int>(k1), m, stream);
      cudaMemsetAsync(locks_buf.data_ptr(), 0, locks_count * sizeof(int32_t), stream);
      llm_kernels::nvidia::humming::humming_moe_gemm(
          fp8_act_buf.data_ptr(), w1_dummy.b.data_ptr(), cache13_buf.data_ptr(), fp8_scale_buf.data_ptr<float>(),
          w1_dummy.b_scale.data_ptr(), w1_dummy.global_scale.data_ptr(), nullptr, nullptr, sorted1, expert1, ntpp1,
          nullptr, wts_m_buf.data_ptr<float>(), locks_buf.data_ptr<int32_t>(), tma_buf.data_ptr(),
          llm_kernels::nvidia::humming::GemmType::INDEXED, humming_compute_dtype_, m, n1, k1, E, top_k, 32, stream,
          sel1.required_block_m, sel1.meta);
      if (use_ep) {
        Singleton<TritonWrapper>::GetInstance()->InvokeHummingFusedSiluAndMulFp8QuantEp<T>(
            reinterpret_cast<const T*>(cache13_buf.data_ptr()), fp8_scale_buf.data_ptr<float>(), fp8_act_buf.data_ptr(),
            topk_ids_buf.data_ptr<int32_t>(), static_cast<int>(inter_size), static_cast<int>(numel),
            params_.swiglu_limit, stream);
      } else {
        Singleton<TritonWrapper>::GetInstance()->InvokeHummingFusedSiluAndMulFp8Quant<T>(
            reinterpret_cast<const T*>(cache13_buf.data_ptr()), fp8_scale_buf.data_ptr<float>(), fp8_act_buf.data_ptr(),
            static_cast<int>(inter_size), static_cast<int>(numel), params_.swiglu_limit, stream);
      }
      cudaMemsetAsync(locks_buf.data_ptr(), 0, locks_count * sizeof(int32_t), stream);
      llm_kernels::nvidia::humming::humming_moe_gemm(
          fp8_act_buf.data_ptr(), w2_dummy.b.data_ptr(), cache13_buf.data_ptr(), fp8_scale_buf.data_ptr<float>(),
          w2_dummy.b_scale.data_ptr(), w2_dummy.global_scale.data_ptr(), nullptr, nullptr, sorted2, expert2, ntpp2,
          nullptr, nullptr, locks_buf.data_ptr<int32_t>(), tma_buf.data_ptr(),
          llm_kernels::nvidia::humming::GemmType::INDEXED, humming_compute_dtype_, numel, n2, k2, E, 1, 32, stream,
          sel2.required_block_m, sel2.meta);
      Singleton<TritonWrapper>::GetInstance()->InvokeHummingMoeFusedMulSum<T>(
          cache13_buf.data_ptr(), wts_m_buf.data_ptr<float>(), topk_ids_buf.data_ptr<int32_t>(), out_buf.data_ptr(),
          m, static_cast<int>(top_k), static_cast<int>(hidden_size), use_ep, stream);
    };

    DecodeMoeLaunchParams<CudaT> dp;
    dp.hidden_states = reinterpret_cast<const CudaT*>(hs_buf.data_ptr());
    dp.output = reinterpret_cast<CudaT*>(out_buf.data_ptr());
    dp.topk_ids = topk_ids_buf.data_ptr<int32_t>();
    dp.topk_weights = wts_m_buf.data_ptr<float>();
    if (can_use_fused_gate) {
      dp.gating_output = gate_m_ptr;
      dp.gating_is_fp32 = (inter_data_type_ == DataType::TYPE_FP32);
      dp.e_score_bias = bias_buf.data_ptr<float>();
      dp.renormalize = params_.norm_topk_prob;
      dp.routed_scaling_factor = params_.routed_scaling_factor;
    }
    dp.w1 = w1_dummy.b.data_ptr();
    dp.w2 = w2_dummy.b.data_ptr();
    dp.w1_scales = w1_dummy.b_scale.data_ptr();
    dp.w2_scales = w2_dummy.b_scale.data_ptr();
    dp.w1_global_scale = w1_dummy.global_scale.data_ptr<float>();
    dp.w2_global_scale = w2_dummy.global_scale.data_ptr<float>();
    dp.total_tokens = m;
    dp.hidden_size = static_cast<int32_t>(hidden_size);
    dp.inter_size = static_cast<int32_t>(inter_size);
    dp.num_experts = static_cast<int32_t>(E);
    dp.topk = static_cast<int32_t>(top_k);
    dp.sm_count = sm_count_;
    dp.ep_size = static_cast<int32_t>(global_expert_para_size_);
    dp.local_expert_start = 0;
    dp.has_expert_bias = use_bias_calib;
    dp.swiglu_limit = has_swiglu_limit_ ? params_.swiglu_limit : 0.0f;
    dp.scratch_base = cache13_buf.data_ptr();
    dp.scratch_bytes = static_cast<size_t>(cache13_buf.nbytes());
    dp.fp8_activation = fp8_act_buf.data_ptr();
    dp.fp8_scales = fp8_scale_buf.data_ptr<float>();

    bool calib_launch_ok = true;
    auto decode_fn = [&]() {
      if (!LaunchHummingWfp4Afp8DecodeMoe<CudaT>(dp, stream)) {
        calib_launch_ok = false;
      }
    };

    float h_ms = MeasureCudaMinExecutionTime(humming_fn, stream, warmup, iters, /*flush_l2=*/true);
    float d_ms = MeasureCudaMinExecutionTime(decode_fn, stream, warmup, iters, /*flush_l2=*/true);
    if (!calib_launch_ok) {
      KLLM_LOG_WARNING << fmt::format("Rank[{}] Calib M={}: decode launch failed; stopping calibration", rank_, m);
      break;
    }

    KLLM_LOG_INFO << fmt::format("Rank[{}] Calib M={}: decode={:.4f}ms vs humming={:.4f}ms (N1={}, K1={}, E={}, ep={})",
                                 rank_, m, d_ms, h_ms, n1, k1, E, global_expert_para_size_);
    const float win_tol = (m <= 64) ? 0.995f : 0.985f;
    if (d_ms <= h_ms * win_tol) {
      best_crossover_m = m;
      consecutive_losses = 0;
    } else if (d_ms > h_ms * 1.15f) {
      consecutive_losses += 2;
      if (m > 64 && consecutive_losses >= 3) break;
    } else if (d_ms > h_ms * 1.03f) {
      ++consecutive_losses;
      if (m > 64 && consecutive_losses >= 3) break;
    } else {
      // Slightly behind (1.00x..1.03x) within measurement noise; decay streak slowly
      if (consecutive_losses > 0) --consecutive_losses;
    }
  }

  if (topk_softplus_sqrt_layer_ != nullptr && topk_ws_tensor != nullptr) {
    topk_softplus_sqrt_layer_->SetWorkspaceBuffer(nullptr);
    {
      std::lock_guard<std::mutex> lock(ws_ptr_mutex_);
      set_workspace_buffer_info_ = true;
    }
    EnsureWorkspacePointers();
  }

  {
    std::lock_guard<std::mutex> lk(s_cache_mtx);
    s_mem_cache[key_hex] = best_crossover_m;
  }

  if (HummingMoeSearchCache::Enabled()) {
    std::error_code ec;
    std::filesystem::create_directories(cache_dir, ec);
    if (!ec) {
      std::string tmp_path = cache_file + fmt::format(".tmp.{}", getpid());
      std::ofstream ofs(tmp_path);
      if (ofs) {
        ofs << best_crossover_m << "\n";
        ofs.close();
        std::filesystem::rename(tmp_path, cache_file, ec);
        if (ec) {
          std::filesystem::remove(tmp_path, ec);
        }
      }
    }
  }

  KLLM_LOG_INFO << fmt::format("Rank[{}] Calibrated Decode MoE crossover decode_max_m={} (N1={}, K1={}, E={})", rank_,
                               best_crossover_m, n1, k1, E);
  return best_crossover_m;
}

int32_t HummingFusedWfp4Afp8MoeLayer::CalibrateDecodeMaxM() {
  cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
  switch (inter_data_type_) {
    case DataType::TYPE_FP16:
      return CalibrateDecodeMaxMT<float16>(stream);
    case DataType::TYPE_BF16:
      return CalibrateDecodeMaxMT<bfloat16>(stream);
    case DataType::TYPE_FP32:
      return CalibrateDecodeMaxMT<float>(stream);
    default:
      return 0;
  }
}

HummingFusedWfp4Afp8MoeLayer::ProfAlignBuffers::ProfAlignBuffers(int64_t max_num_tokens_padded,
                                                                 int64_t max_num_m_blocks, int64_t num_experts) {
  auto opt_i32 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);
  sorted_ids = torch::empty({max_num_tokens_padded}, opt_i32);
  expert_ids = torch::empty({max_num_m_blocks}, opt_i32);
  num_tokens_post_pad = torch::empty({1}, opt_i32);
  cumsum = torch::empty({num_experts + 1}, opt_i32);
}

torch::Tensor HummingFusedWfp4Afp8MoeLayer::MakeDummyTopkIds(int64_t num_tokens, int64_t top_k, int64_t num_experts,
                                                             int64_t ep_size) {
  // Random uniform sampling with fixed seed — matches the benchmark's expert distribution
  // (benchmark uses torch::randn for gate values, then topk → random uniform expert assignment).
  // The previous round-robin distribution (i+j)%E was perfectly uniform, which is unrealistic:
  // at small M most experts get 0 tokens in practice, and at large M the distribution converges
  // to uniform only statistically. Random sampling naturally produces this behavior without
  // parameter tuning. Fixed seed ensures reproducibility across runs.
  //
  // EP -1 modeling: when ep_size > 1, each pair is set to -1 (non-local expert) with
  // probability (ep_size-1)/ep_size, mimicking the per-rank topk_ids after expert_map
  // remap in Forward (InvokeExpertMapInplace). ep_size=1 (TP) takes the original path
  // (0% -1, same rng consumption) so TP profile output is byte-identical to before.
  std::mt19937 rng(42);
  std::uniform_int_distribution<int32_t> dist(0, static_cast<int32_t>(num_experts - 1));
  std::vector<int32_t> host_ids(num_tokens * top_k);
  if (ep_size <= 1) {
    for (int64_t i = 0; i < num_tokens * top_k; ++i) {
      host_ids[i] = dist(rng);
    }
  } else {
    std::bernoulli_distribution nonlocal_dist(static_cast<double>(ep_size - 1) / static_cast<double>(ep_size));
    for (int64_t i = 0; i < num_tokens * top_k; ++i) {
      host_ids[i] = nonlocal_dist(rng) ? -1 : dist(rng);
    }
  }
  auto cpu_opts = torch::TensorOptions().dtype(torch::kInt32);
  auto gpu_opts = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);
  return torch::from_blob(host_ids.data(), {num_tokens * top_k}, cpu_opts).to(gpu_opts);
}

HummingFusedWfp4Afp8MoeLayer::ProfWeights HummingFusedWfp4Afp8MoeLayer::PrepareDummyWeights(int64_t size_n,
                                                                                            int64_t size_k,
                                                                                            int64_t num_experts,
                                                                                            cudaStream_t stream) {
  using namespace llm_kernels::nvidia::humming;

  auto opt_u8 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8);
  auto opt_f32 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);

  // Generate raw FP4 weights: random [0, 256)
  torch::Tensor b_raw = torch::empty({num_experts, size_n, size_k / 2}, opt_u8).random_(0, 256);
  // Generate raw scales: random [119, 123) — safe E8M0 range (matches test)
  torch::Tensor b_scale_raw = torch::empty({num_experts, size_n, size_k / 32}, opt_u8).random_(119, 123);

  ProfWeights out;
  out.b = torch::empty({num_experts, size_n, size_k / 2}, opt_u8);
  out.b_scale = torch::empty({num_experts, size_k / 32, size_n}, opt_u8);
  out.global_scale = torch::empty({num_experts}, opt_f32);

  // W4A8: process_mxfp4_w4a8 modifies weight+scale in-place, outputs global_scale
  torch::Tensor b_copy = b_raw.clone();
  torch::Tensor s_copy = b_scale_raw.clone();
  process_mxfp4_w4a8_weight(stream, b_copy.data_ptr(), s_copy.data_ptr(), out.global_scale.data_ptr<float>(),
                            num_experts, size_n, size_k, 32);
  repack_weight_wgmma(stream, b_copy.data_ptr(), out.b.data_ptr(), num_experts, size_n, size_k, humming_compute_dtype_);
  process_scales(stream, s_copy.data_ptr(), out.b_scale.data_ptr(), num_experts, size_n, size_k, 32,
                 humming_compute_dtype_);
  cudaStreamSynchronize(stream);
  return out;
}

// --- Deduplicated helpers ---

#if (defined(HAS_SM120) || defined(HAS_SM120A))
HummingFusedWfp4Afp8MoeLayer::GemmMetaSelection HummingFusedWfp4Afp8MoeLayer::SelectGemmMeta(
    int64_t size_n, int64_t size_k, int64_t size_m, int64_t heuristic_size_m) const {
#else
HummingFusedWfp4Afp8MoeLayer::GemmMetaSelection HummingFusedWfp4Afp8MoeLayer::SelectGemmMeta(int64_t size_n,
                                                                                             int64_t size_k,
                                                                                             int64_t size_m) const {
#endif
  GemmMetaSelection sel;
  const int index = size_n == static_cast<int64_t>(params_.expert_inter_size * 2) &&
                            size_k == static_cast<int64_t>(params_.expert_hidden_size)
                        ? 0
                        : 1;
  sel.meta = HummingMoeSearchStatus::GetProfiledMeta(search_schedules_[index], size_m);

  if (sel.meta != nullptr) {
    sel.block_m = sel.meta->block_m;
    sel.required_block_m = 0;
  } else {
    // Heuristic fallback keyed by heuristic_size_m (upstream valid_shape_m semantics,
    // NOT the profiled bucket key) — the heuristic's min/max_shape_m ranges are
    // calibrated against valid_shape_m = shape_m * top_k for INDEXED gemms.
    const llm_kernels::nvidia::humming::KernelMeta* heuristic_meta = nullptr;
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    sel.block_m = llm_kernels::nvidia::humming::get_kernel_block_m(
        heuristic_size_m, size_n, size_k, llm_kernels::nvidia::humming::GemmType::INDEXED, humming_compute_dtype_,
        &heuristic_meta, params_.expert_num_per_node);
#else
    sel.block_m = llm_kernels::nvidia::humming::get_kernel_block_m(
        size_m, size_n, size_k, llm_kernels::nvidia::humming::GemmType::INDEXED, humming_compute_dtype_,
        &heuristic_meta, params_.expert_num_per_node);
#endif
    sel.meta = heuristic_meta;
    // When SelectKernel returned no meta (all kernels range-based, size_m outside ranges),
    // fall back to required_block_m search in humming_moe_gemm (block_m-based loop lookup).
    sel.required_block_m = (heuristic_meta != nullptr) ? 0 : sel.block_m;
  }
  return sel;
}

void HummingFusedWfp4Afp8MoeLayer::InvokeAlignBlockSize(int32_t* topk_ids, int32_t* sorted_ids, int32_t* expert_ids,
                                                        int32_t* num_tokens_post_pad, int32_t* cumsum,
                                                        int32_t max_num_tokens_padded, size_t numel,
                                                        int32_t moe_block_size, bool use_expert_parallel,
                                                        cudaStream_t stream) {
  if (use_expert_parallel) {
    llm_kernels::nvidia::InvokeSglMoeAlignBlockSize<int32_t, true>(
        topk_ids, sorted_ids, expert_ids, num_tokens_post_pad, max_num_tokens_padded,
        static_cast<int32_t>(params_.expert_num_per_node), moe_block_size, numel, cumsum, stream);
  } else {
    llm_kernels::nvidia::InvokeSglMoeAlignBlockSize<int32_t, false>(
        topk_ids, sorted_ids, expert_ids, num_tokens_post_pad, max_num_tokens_padded,
        static_cast<int32_t>(params_.expert_num_per_node), moe_block_size, numel, cumsum, stream);
  }
}

void HummingFusedWfp4Afp8MoeLayer::InvokeMergedAlignBlockSize(
    int32_t* topk_ids, int32_t* sorted_ids1, int32_t* expert_ids1, int32_t* num_tokens_post_pad1, int32_t* sorted_ids2,
    int32_t* expert_ids2, int32_t* num_tokens_post_pad2, int32_t max_num_tokens_padded1, int32_t max_num_tokens_padded2,
    int32_t moe_block_size1, int32_t moe_block_size2, size_t numel, int32_t* cumsum1, int32_t* cumsum2,
    bool use_expert_parallel, cudaStream_t stream) {
  if (use_expert_parallel) {
    llm_kernels::nvidia::InvokeSglMoeAlignBlockSizeMerged<int32_t, true>(
        topk_ids, sorted_ids1, expert_ids1, num_tokens_post_pad1, sorted_ids2, expert_ids2, num_tokens_post_pad2,
        max_num_tokens_padded1, max_num_tokens_padded2, static_cast<int32_t>(params_.expert_num_per_node),
        moe_block_size1, moe_block_size2, numel, cumsum1, cumsum2, stream);
  } else {
    llm_kernels::nvidia::InvokeSglMoeAlignBlockSizeMerged<int32_t, false>(
        topk_ids, sorted_ids1, expert_ids1, num_tokens_post_pad1, sorted_ids2, expert_ids2, num_tokens_post_pad2,
        max_num_tokens_padded1, max_num_tokens_padded2, static_cast<int32_t>(params_.expert_num_per_node),
        moe_block_size1, moe_block_size2, numel, cumsum1, cumsum2, stream);
  }
}

template <typename T>
bool HummingFusedWfp4Afp8MoeLayer::QuantizeToFp8(const void* input, int size_k, int num_tokens, cudaStream_t stream,
                                                 const void*& out_a, const void*& out_a_scale) {
  if (humming_compute_dtype_ != llm_kernels::nvidia::humming::ComputeDtype::FP8) return false;
  Singleton<TritonWrapper>::GetInstance()->InvokeHummingFp8Quant<T>(reinterpret_cast<const T*>(input), ws_.fp8.scales,
                                                                    ws_.fp8.activation, size_k, num_tokens, stream);
  out_a = ws_.fp8.activation;
  out_a_scale = ws_.fp8.scales;
  return true;
}

const llm_kernels::nvidia::humming::KernelMeta* HummingFusedWfp4Afp8MoeLayer::ProfileSingleGemm(
    int64_t size_m, int64_t size_n, int64_t size_k, int64_t num_experts, int64_t top_k, size_t warmup,
    size_t profile_iters, cudaStream_t stream, const ProfWeights& weights) {
  using namespace llm_kernels::nvidia::humming;

  // 1. Candidates for this problem come pre-filtered by (N, K, gemm_type, dtype)
  // from GetHummingKernelCandidates. Additionally skip candidates whose
  // max_shape_m < size_m: this prevents small-M kernels (e.g. block_m=8 with
  // range [1,384]) from being selected at large M where they're suboptimal,
  // even if profiling noise makes them appear faster.
  std::vector<const KernelMeta*> candidates =
      GetHummingKernelCandidates(size_n, size_k, humming_compute_dtype_, GemmType::INDEXED, num_experts);
  candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                  [size_m](const KernelMeta* m) { return m->max_shape_m < size_m; }),
                   candidates.end());
  if (candidates.empty()) return nullptr;

  if (profile_iters <= 0 || num_experts <= 0 || size_m <= 0 || size_n <= 0 || size_k <= 0) {
    return nullptr;
  }

  // 2. Collect distinct block_m values among candidates
  std::set<int> distinct_block_ms;
  for (const auto* m : candidates) distinct_block_ms.insert(m->block_m);

  // Set torch stream to our compute stream so torch ops run on the right stream
  c10::cuda::CUDAStreamGuard stream_guard(
      at::cuda::getStreamFromExternal(stream, at::cuda::getCurrentCUDAStream().device_index()));

  auto opt_u8 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8);
  auto opt_f32 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);
  auto opt_i32 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);

  // Weights are pre-prepared by caller (PrepareDummyWeights), reused across buckets.
  void* b_ptr = weights.b.data_ptr();
  void* b_scale_ptr = weights.b_scale.data_ptr();
  void* global_scale_ptr = weights.global_scale.data_ptr();

  // 3. Allocate dummy activation + output buffers
  // FP8: 1 byte/element.
  int64_t a_bytes = size_m * size_k * 1;
  torch::Tensor a_buf = torch::zeros({a_bytes}, opt_u8);
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // Finite FP8 encodings rather than all-zero operands for the SM120 search.
  if (context_->device->ext->GetComputeCapacity() == 120) a_buf.random_(0, 120);
#endif
  // Output C: must hold num_tokens_post_pad rows (after MoE alignment padding).
  // Output is always BF16 (2 bytes/element).
  int64_t numel = size_m * top_k;
  int max_block_m_for_c = 1;
  for (const auto* m : candidates) {
    max_block_m_for_c = std::max(max_block_m_for_c, m->block_m);
  }
  int64_t max_num_tokens_padded = numel + num_experts * (max_block_m_for_c - 1);
  torch::Tensor c_buf = torch::empty({max_num_tokens_padded, size_n * 2}, opt_u8);

  // Activation scale for W4A8: 1.0 (valid FP8 per-token scale)
  torch::Tensor a_scale_buf = torch::full({size_m}, 1.0f, opt_f32);

  // locks and workspace — sized for max num_ctas_per_sm among candidates
  int max_ctas_per_sm = 3;  // FP8
  for (const auto* m : candidates) {
    max_ctas_per_sm = std::max(max_ctas_per_sm, m->num_ctas_per_sm);
  }
  int32_t sm_count = llm_kernels::utils::GetSMCount();
  int64_t locks_count = get_locks_size(size_m, size_n, size_k, humming_compute_dtype_);
  int64_t total_ctas = static_cast<int64_t>(max_ctas_per_sm) * sm_count;
  int64_t workspace_size = RoundUp(total_ctas * 128, 256);
  torch::Tensor locks_buf = torch::zeros({locks_count}, opt_i32);
  torch::Tensor workspace_buf = torch::empty({workspace_size}, opt_u8);

  // 4. Prepare align buffers per distinct block_m
  // EP -1 modeling: mirror Forward's EP routing behavior so the profile's
  // num_tokens_post_pad matches the real workload (see MakeDummyTopkIds docs).
  const bool use_ep = (global_expert_para_size_ > 1);
  torch::Tensor topk_ids_buf = MakeDummyTopkIds(
      size_m, top_k, num_experts, use_ep ? static_cast<int64_t>(global_expert_para_size_) : 1);

  std::map<int, std::unique_ptr<ProfAlignBuffers>> align_map;
  for (int block_m : distinct_block_ms) {
    int64_t padded = numel + num_experts * (block_m - 1);
    int64_t max_m_blocks = (padded + block_m - 1) / block_m;
    auto ab = std::make_unique<ProfAlignBuffers>(padded, max_m_blocks, num_experts);

    InvokeAlignBlockSize(topk_ids_buf.data_ptr<int32_t>(), ab->sorted_ids.data_ptr<int32_t>(),
                         ab->expert_ids.data_ptr<int32_t>(), ab->num_tokens_post_pad.data_ptr<int32_t>(),
                         ab->cumsum.data_ptr<int32_t>(), static_cast<int32_t>(padded), static_cast<size_t>(numel),
                         static_cast<int32_t>(block_m), /*use_expert_parallel=*/use_ep, stream);
    align_map[block_m] = std::move(ab);
  }
  cudaStreamSynchronize(stream);

  // 5. Profile each candidate
  const KernelMeta* best_meta = nullptr;
  float best_latency = std::numeric_limits<float>::max();
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  const bool tune_sm120 = context_->device->ext->GetComputeCapacity() == 120;
  std::vector<std::pair<float, const KernelMeta*>> screened;
#endif

  void* a_ptr = a_buf.data_ptr();
  void* c_ptr = c_buf.data_ptr();
  void* a_scale_ptr = a_scale_buf.data_ptr();
  int32_t* locks_ptr = locks_buf.data_ptr<int32_t>();
  void* workspace_ptr = workspace_buf.data_ptr();

  for (const auto* meta : candidates) {
    auto& ab = align_map.at(meta->block_m);

    // Skip if actual tiles < num_ctas (stream-K deadlock)
    int64_t num_ctas = static_cast<int64_t>(meta->num_ctas_per_sm) * sm_count;
    int32_t host_ntpp = ab->num_tokens_post_pad.item<int32_t>();
    int64_t num_m_blocks = (host_ntpp + meta->block_m - 1) / meta->block_m;
    int64_t num_n_blocks = size_n / meta->block_n;
    int64_t actual_tiles = num_m_blocks * num_n_blocks;
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    if ((meta->use_stream_k || !tune_sm120) && actual_tiles < num_ctas) continue;
#else
    if (actual_tiles < num_ctas) continue;
#endif

    int32_t* sorted_ids_ptr = ab->sorted_ids.data_ptr<int32_t>();
    int32_t* expert_ids_ptr = ab->expert_ids.data_ptr<int32_t>();
    int32_t* ntpp_ptr = ab->num_tokens_post_pad.data_ptr<int32_t>();

    try {
      auto launch_fn = [&]() {
        // Zero locks before each launch (prevent stale lock deadlock)
        cudaMemsetAsync(locks_ptr, 0, locks_count * sizeof(int32_t), stream);
        launch_kernel(meta, a_ptr, b_ptr, c_ptr, a_scale_ptr, b_scale_ptr, global_scale_ptr,
                      /*b_zero_point=*/nullptr, /*bias=*/nullptr, sorted_ids_ptr, expert_ids_ptr, ntpp_ptr,
                      /*expert_layout=*/nullptr, locks_ptr, workspace_ptr, size_m, size_n, size_k, num_experts, top_k,
                      /*use_int64_expert_layout=*/false, stream);
      };

#if (defined(HAS_SM120) || defined(HAS_SM120A))
      float latency_ms;
      if (tune_sm120) {
        latency_ms = MeasureHummingMedian(launch_fn, stream, std::min(2, static_cast<int>(warmup)),
                                          std::min(5, static_cast<int>(profile_iters)));
        screened.emplace_back(latency_ms, meta);
      } else {
        latency_ms = MeasureCudaMinExecutionTime(launch_fn, stream, static_cast<int>(warmup),
                                                 static_cast<int>(profile_iters), false);
      }
#else
      float latency_ms = MeasureCudaMinExecutionTime(launch_fn, stream, static_cast<int>(warmup),
                                                     static_cast<int>(profile_iters), /*flush_l2=*/false);
#endif

      if (latency_ms < best_latency) {
        best_latency = latency_ms;
        best_meta = meta;
      }
    } catch (const std::exception& e) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
      // A failed context cannot be recovered by clearing the last-error flag.
      // Propagate the failure rather than persisting an incomplete schedule.
      if (tune_sm120) {
        CUDA_CHECK(cudaDeviceSynchronize());
        throw;
      }
      cudaDeviceSynchronize();
      cudaGetLastError();
#else
      // Preserve the existing SM90 candidate-failure handling.
      cudaDeviceSynchronize();
      cudaGetLastError();
#endif
    }
  }

#if (defined(HAS_SM120) || defined(HAS_SM120A))
  std::sort(screened.begin(), screened.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  if (tune_sm120) best_latency = std::numeric_limits<float>::max();
  for (size_t i = 0; i < std::min(size_t(5), screened.size()); ++i) {
    const auto* meta = screened[i].second;
    auto& ab = align_map.at(meta->block_m);
    auto launch_fn = [&]() {
      CUDA_CHECK(cudaMemsetAsync(locks_ptr, 0, locks_count * sizeof(int32_t), stream));
      launch_kernel(meta, a_ptr, b_ptr, c_ptr, a_scale_ptr, b_scale_ptr, global_scale_ptr, nullptr, nullptr,
                    ab->sorted_ids.data_ptr<int32_t>(), ab->expert_ids.data_ptr<int32_t>(),
                    ab->num_tokens_post_pad.data_ptr<int32_t>(), nullptr, locks_ptr, workspace_ptr, size_m, size_n,
                    size_k, num_experts, top_k, false, stream);
    };
    std::vector<float> times;
    for (int rep = 0; rep < 3; ++rep)
      times.push_back(
          MeasureHummingMedian(launch_fn, stream, static_cast<int>(warmup), static_cast<int>(profile_iters)));
    std::sort(times.begin(), times.end());
    if (times[1] < best_latency) {
      best_latency = times[1];
      best_meta = meta;
    }
  }
#endif

  return best_meta;
}

HummingMoeSearchStatus::ProfiledSchedule HummingFusedWfp4Afp8MoeLayer::ProfileAllBuckets(
    int64_t n, int64_t k, int64_t e, int64_t top_k, size_t warmup, size_t profile_iters, int64_t size_m_multiplier,
    int shard_rank, int shard_world_size) {
  using llm_kernels::nvidia::humming::FormatKernelMeta;
  HummingMoeSearchStatus::ProfiledSchedule result;
  cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();

  // Search points: mixed power-of-2 + intermediate values (× size_m_multiplier for GEMM2).
  // Intermediate values (3, 6, 12, 24, 48, 96) cover common decode batch sizes;
  // midpoints (192, 384, 768, 1536, 3072, 6144) halve the right-align gap.
  // Extended buckets (10240, 12288, 14336, 16384) cover 8K–16K token range for
  // accurate config selection at large batch sizes.
  // Search points are defined in humming_search_schedule.h (kSearchBuckets),
  // shared with MergeProfiledSchedules and SearchOrLoadSchedule for completeness
  // checks. When the list changes, kSearchCacheFormatVersion must be bumped.
  const auto& kBuckets = humming_search_internal::kSearchBuckets;
  int num_buckets = static_cast<int>(kBuckets.size());

  KLLM_LOG_INFO << fmt::format("Rank[{}] HummingFusedWfp4Afp8MoeLayer profiling bucket shard {}/{} for N={} K={}",
                               rank_, shard_rank, shard_world_size, n, k);

  // Prepare dummy weights once — repack/process is expensive and only depends on (N, K, E, dtype).
  ProfWeights weights = PrepareDummyWeights(n, k, e, stream);

  for (int bucket_index = 0; bucket_index < num_buckets; ++bucket_index) {
    // shard_rank < 0 means "no sharding — profile all buckets" (local full
    // search fallback). Otherwise only profile buckets assigned to this rank
    // by the descending snake distribution.
    if (shard_rank >= 0) {
      const int owner = humming_search_internal::GetBucketOwner(bucket_index, num_buckets, shard_world_size);
      if (owner != shard_rank) continue;
    }
    const int64_t bucket = kBuckets[bucket_index];
    // Record the raw bucket value as attempted (completeness evidence),
    // regardless of whether a kernel is selected below.
    result.attempted_buckets.push_back(bucket);
    int64_t rep_m = bucket * size_m_multiplier;

    // Tiered profile iters: full iters for small rep_m, reduced for large rep_m
    // where single-GEMM latency is high enough to measure stably with fewer samples.
    // Floor at warmup so iter >= warmup always holds.
    // Large-M tier uses 2/3 iters (rather than the old 1/2) — at high rep_m each
    // GEMM is large enough to measure stably with fewer samples, but 2/3 keeps
    // the min estimator well-conditioned while still cutting profile time vs full iters.
    size_t iter;
    if (rep_m <= static_cast<int64_t>(profile_m_thresh1_)) {
      iter = profile_iters;
    } else {
      iter = std::max(profile_iters * 2 / 3, warmup);
    }

    const llm_kernels::nvidia::humming::KernelMeta* best =
        ProfileSingleGemm(rep_m, n, k, e, top_k, warmup, iter, stream, weights);
    if (best != nullptr) {
      result.size_ms.push_back(rep_m);
      result.metas.push_back(best);
      result.block_ms.push_back(best->block_m);
    }
    KLLM_LOG_INFO << fmt::format("Rank[{}] HummingFusedWfp4Afp8MoeLayer rep_m={} done best={} iter={}", rank_, rep_m,
                                 (best != nullptr) ? FormatKernelMeta(*best) : std::string("none"), iter);
  }
  return result;
}

void HummingFusedWfp4Afp8MoeLayer::FlushPerfStats(size_t iterations) {
  if (perf_stats_ == nullptr || !defer_perf_flush_) {
    return;
  }
  // Single sync for the whole benchmark loop — the last Forward's MulSumEnd event
  // is guaranteed complete after this (all prior events on the same stream are too).
  cudaEventSynchronize(events_[static_cast<int>(Evt::MulSumEnd)]);

  // Read the LAST iteration's per-phase elapsed times, then scale by `iterations`
  // to maintain the "perf_stats fields are accumulated sums" contract.
  float scale = static_cast<float>(iterations);
  perf_stats_->gating_time_ms = ElapsedMs(Evt::GateStart, Evt::GateEnd) * scale;
  perf_stats_->align_time_ms =
      (ElapsedMs(Evt::Align1Start, Evt::Align1End) + ElapsedMs(Evt::Align2Start, Evt::Align2End)) * scale;
  perf_stats_->quant_time_ms =
      (ElapsedMs(Evt::Quant1Start, Evt::Quant1End) + ElapsedMs(Evt::Quant2Start, Evt::Quant2End)) * scale;
  perf_stats_->gemm1_time_ms = ElapsedMs(Evt::Gemm1Start, Evt::Gemm1End) * scale;
  perf_stats_->silu_time_ms = ElapsedMs(Evt::SiluStart, Evt::SiluEnd) * scale;
  perf_stats_->gemm2_time_ms = ElapsedMs(Evt::Gemm2Start, Evt::Gemm2End) * scale;
  perf_stats_->mulsum_time_ms = ElapsedMs(Evt::MulSumStart, Evt::MulSumEnd) * scale;
}

template <typename T>
Status HummingFusedWfp4Afp8MoeLayer::ForwardT(const Tensor* hidden_states, const Tensor* gating_output,
                                              const Tensor* w1, const Tensor* w2, const Tensor* eplb_map,
                                              Tensor* output, Tensor* workspace, const Tensor* e_score_bias,
                                              const Tensor* input_ids, const LayerExecContext& exec_ctx) {
  // Lazy creation of profiling CUDA events (created once, reused across forwards)
  bool do_profile = (perf_stats_ != nullptr);
  if (do_profile) {
    EnsureProfilingEvents();
  }

  AggregateExpertLoadMonitor();

  // Assign workspace pointers on first call (or after workspace reallocation)
  EnsureWorkspacePointers();

  // W4A8: Ensure per-expert global_scale pointers are populated before checking CanUseDecodePath.
  if (w1->weight_global_scale != nullptr) {
    w1_global_scale_ = w1->weight_global_scale->GetPtr<float>();
  }
  if (w2->weight_global_scale != nullptr) {
    w2_global_scale_ = w2->weight_global_scale->GetPtr<float>();
  }

  const size_t num_tokens = hidden_states->shape[0];
  const size_t hidden_size = hidden_states->shape[1];
  const bool absorb_shared = exec_ctx.absorb_shared_expert && SupportsAbsorbSharedExpert(hidden_states, w1, w2);
  if (exec_ctx.absorb_shared_expert && !absorb_shared) {
    return Status(RET_INVALID_ARGUMENT,
                  "HummingFusedWfp4Afp8MoeLayer: absorb_shared_expert requested without valid absorbed weights "
                  "or Decode fast-path support");
  }
  const size_t total_global_experts = static_cast<size_t>(params_.expert_num_per_node) *
                                      static_cast<size_t>(std::max<size_t>(1, global_expert_para_size_));
  const bool use_fused_decode_gate =
      CanUseDecodePath(num_tokens, hidden_size, absorb_shared) && !use_hash_ && !using_deepep_ &&
      exec_ctx.vl_correction_bias == nullptr && !enable_dump_eplb_data_ && !enable_load_eplb_config_ &&
      num_tokens <= kDecodeMoeMaxTokens && total_global_experts <= 512 && params_.expert_topk <= 16 &&
      gating_output != nullptr &&
      (gating_output->dtype == inter_data_type_ || gating_output->dtype == TYPE_FP32) &&
      (!params_.use_e_score_correction_bias || e_score_bias != nullptr);

  if (exec_ctx.residual_fused_out != nullptr) {
    *exec_ctx.residual_fused_out = false;
  }

  // Execute TopK gating (sqrtsoftplus only; fused directly into DecodePrepAndQuant1Kernel when eligible)
  if (do_profile) {
    cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
    RecordEvent(Evt::GateStart, stream);
  }
  if (!use_fused_decode_gate) {
    STATUS_CHECK_RETURN(ExecuteTopkSoftplusSqrt<T>(hidden_states, gating_output, eplb_map, workspace, e_score_bias,
                                                   input_ids, exec_ctx));
  }
  if (do_profile) {
    cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
    RecordEvent(Evt::GateEnd, stream);
  }

#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // ─── SBO: Dispatch-Overlap launch point ─────────────────────────────────────
  // At this point, when using_deepep_=true, the Dispatch (all-to-all) kernels have
  // already been enqueued onto comm_stream by ExecuteTopkSoftplusSqrt. The primary
  // stream is about to stall on stream_wait(compute, comm) before ProcessTokens.
  // Launching SharedExpert on secondary stream NOW lets it run in parallel with
  // the Dispatch comm window — without ever contending for SMs against the
  // upcoming GEMMs on primary.
  if (using_deepep_ && shared_expert_for_overlap_ != nullptr && overlap_forwarding_context_ != nullptr) {
    DispatchOverlapLaunchSharedExpert();
  }

#endif
  // Get weight pointers
  void* w1_ptr = w1->GetPtr<void>();
  void* w2_ptr = w2->GetPtr<void>();
  void* w1_scales = (w1->weight_scales != nullptr) ? w1->weight_scales->GetPtr<void>() : nullptr;
  void* w2_scales = (w2->weight_scales != nullptr) ? w2->weight_scales->GetPtr<void>() : nullptr;

  // W4A8: Get per-expert global_scale from weight tensors
  if (w1->weight_global_scale != nullptr) {
    w1_global_scale_ = w1->weight_global_scale->GetPtr<float>();
  }
  if (w2->weight_global_scale != nullptr) {
    w2_global_scale_ = w2->weight_global_scale->GetPtr<float>();
  }

  auto RunLocalTokens = [&](void* hidden_states_ptr, void* output_ptr, size_t total_tokens,
                            const void* residual_ptr = nullptr, Tensor* fused_target = nullptr,
                            bool* residual_fused_flag = nullptr,
                            const llm_kernels::nvidia::humming::KernelMeta* forced1 = nullptr,
                            const llm_kernels::nvidia::humming::KernelMeta* forced2 = nullptr) -> Status {
    if (total_tokens == 0) {
      return Status();
    }
    cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
    // DeepEP recv topk_ids contain -1 for non-local experts; the EP template skips them.
    const bool use_expert_parallel = (global_expert_para_size_ > 1);

    // No chunking needed — humming uses stream-K internally, process all tokens at once
    void* curr_topk_ids = ws_.gating.topk_ids;
    void* curr_topk_weights = ws_.gating.topk_weights;

    if (forced1 == nullptr && forced2 == nullptr && CanUseDecodePath(total_tokens, hidden_size, absorb_shared)) {
      using CudaT = typename DecodeCudaScalar<T>::type;
      const bool has_expert_bias = (!use_hash_ && params_.use_e_score_correction_bias);
      const size_t eff_topk = absorb_shared ? (params_.expert_topk + 1) : params_.expert_topk;
      const size_t eff_experts = absorb_shared ? (params_.expert_num_per_node + 1) : params_.expert_num_per_node;
      if (do_profile) {
        perf_stats_->last_gemm1_meta = nullptr;
        perf_stats_->last_gemm2_meta = nullptr;
        const int32_t tile_m = SelectDecodeTileM(static_cast<int32_t>(total_tokens),
                                                 static_cast<int32_t>(eff_topk),
                                                 static_cast<int32_t>(eff_experts),
                                                 static_cast<int32_t>(global_expert_para_size_), has_expert_bias);
        const int32_t tile_m2 = SelectDecodeTileMForGemm2(
            static_cast<int32_t>(total_tokens), static_cast<int32_t>(eff_topk),
            static_cast<int32_t>(eff_experts), static_cast<int32_t>(global_expert_para_size_),
            has_expert_bias);
        perf_stats_->last_moe_block_size_1 = tile_m;
        perf_stats_->last_moe_block_size_2 = tile_m2;
      }

      DecodeMoeLaunchParams<CudaT> dp;
      dp.hidden_states = reinterpret_cast<const CudaT*>(hidden_states_ptr);
      dp.output = reinterpret_cast<CudaT*>(output_ptr);
      dp.topk_ids = reinterpret_cast<const int32_t*>(curr_topk_ids);
      dp.topk_weights = reinterpret_cast<const float*>(curr_topk_weights);
      if (use_fused_decode_gate) {
        dp.gating_output = gating_output->GetPtr<void>();
        dp.gating_is_fp32 = (gating_output->dtype == TYPE_FP32);
        dp.e_score_bias = params_.use_e_score_correction_bias ? e_score_bias->GetPtr<float>() : nullptr;
        dp.renormalize = params_.norm_topk_prob;
        dp.routed_scaling_factor = params_.routed_scaling_factor;
      }
      dp.w1 = w1_ptr;
      dp.w2 = w2_ptr;
      dp.w1_scales = w1_scales;
      dp.w2_scales = w2_scales;
      dp.w1_global_scale = w1_global_scale_;
      dp.w2_global_scale = w2_global_scale_;
      dp.total_tokens = static_cast<int32_t>(total_tokens);
      dp.hidden_size = static_cast<int32_t>(hidden_size);
      dp.inter_size = static_cast<int32_t>(params_.expert_inter_size);
      dp.num_experts = static_cast<int32_t>(params_.expert_num_per_node);
      dp.topk = static_cast<int32_t>(params_.expert_topk);
      dp.sm_count = sm_count_;
      dp.ep_size = static_cast<int32_t>(global_expert_para_size_);
      dp.local_expert_start = (!using_deepep_ && global_expert_para_size_ > 1) ? local_expert_start_ : 0;
      dp.has_expert_bias = has_expert_bias;
      dp.swiglu_limit = has_swiglu_limit_ ? params_.swiglu_limit : 0.0f;
      dp.absorb_shared_expert = absorb_shared;
      dp.scratch_base = ws_.decode.base;
      dp.scratch_bytes = ws_.decode.size;
      dp.fp8_activation = ws_.fp8.activation;
      dp.fp8_scales = ws_.fp8.scales;
      bool will_fuse_residual = false;
      if (residual_ptr != nullptr && fused_target != nullptr) {
        DecodeMoeLaunchParams<CudaT> probe_dp = dp;
        probe_dp.output = reinterpret_cast<CudaT*>(fused_target->GetPtr<void>());
        probe_dp.residual = reinterpret_cast<const CudaT*>(residual_ptr);
        if (CanDecodeMoeFuseResidual<CudaT>(probe_dp)) {
          dp = probe_dp;
          will_fuse_residual = true;
        }
      }
      if (do_profile) {
        dp.evt_prep_start = events_[static_cast<int>(Evt::Quant1Start)];
        dp.evt_prep_end = events_[static_cast<int>(Evt::Quant1End)];
        dp.evt_gemm1_start = events_[static_cast<int>(Evt::Gemm1Start)];
        dp.evt_gemm1_end = events_[static_cast<int>(Evt::Gemm1End)];
        dp.evt_silu_start = events_[static_cast<int>(Evt::SiluStart)];
        dp.evt_silu_end = events_[static_cast<int>(Evt::SiluEnd)];
        dp.evt_gemm2_start = events_[static_cast<int>(Evt::Gemm2Start)];
        dp.evt_gemm2_end = events_[static_cast<int>(Evt::Gemm2End)];
      }
      if (LaunchHummingWfp4Afp8DecodeMoe<CudaT>(dp, stream)) {
        if (will_fuse_residual && residual_fused_flag != nullptr) {
          *residual_fused_flag = true;
        }
        // Record zero-duration unused phase markers AFTER launch; FlushPerfStats syncs on MulSumEnd.
        if (do_profile) {
          RecordEvent(Evt::Align1Start, stream);
          RecordEvent(Evt::Align1End, stream);
          RecordEvent(Evt::Align2Start, stream);
          RecordEvent(Evt::Align2End, stream);
          RecordEvent(Evt::Quant2Start, stream);
          RecordEvent(Evt::Quant2End, stream);
          RecordEvent(Evt::MulSumStart, stream);
          RecordEvent(Evt::MulSumEnd, stream);
        }

        if (do_profile && !defer_perf_flush_) {
          cudaEventSynchronize(events_[static_cast<int>(Evt::MulSumEnd)]);
          perf_stats_->gating_time_ms += ElapsedMs(Evt::GateStart, Evt::GateEnd);
          perf_stats_->align_time_ms += 0.0f;
          perf_stats_->quant_time_ms += ElapsedMs(Evt::Quant1Start, Evt::Quant1End);
          perf_stats_->gemm1_time_ms += ElapsedMs(Evt::Gemm1Start, Evt::Gemm1End);
          perf_stats_->silu_time_ms += ElapsedMs(Evt::SiluStart, Evt::SiluEnd);
          perf_stats_->gemm2_time_ms += ElapsedMs(Evt::Gemm2Start, Evt::Gemm2End);
          perf_stats_->mulsum_time_ms += 0.0f;
        }
        return Status();
      }
      KLLM_LOG_WARNING << fmt::format(
          "Rank[{}] Decode MoE launch rejected (tokens={}, scratch={}); falling back to baseline W4A8 path",
          rank_, total_tokens, dp.scratch_bytes);
      if (absorb_shared) {
        return Status(RET_RUNTIME_FAILED, "Decode MoE launch failed with absorb_shared_expert=true");
      }
      if (use_fused_decode_gate) {
        STATUS_CHECK_RETURN(ExecuteTopkSoftplusSqrt<T>(hidden_states, gating_output, eplb_map, workspace,
                                                       e_score_bias, input_ids, exec_ctx));
      } else if (!using_deepep_ && global_expert_para_size_ > 1 && expert_map_ != nullptr) {
        expert_map_->InvokeExpertMapInplace(static_cast<int32_t*>(ws_.gating.topk_ids),
                                            total_tokens * params_.expert_topk, stream);
      }
    }

    // ----- Determine moe_block_size from GEMM1's kernel BLOCK_SHAPE_M -----
    int64_t size_n_w1 = static_cast<int64_t>(params_.expert_inter_size * 2);
    int64_t size_k_w1 = static_cast<int64_t>(hidden_size);

    // Profiled kernel selection: right-align lookup (smallest profiled size_m >= actual).
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    // Profiled key stays in token units (self-consistent with the GEMM1 buckets); the
    // heuristic fallback key is tokens*topk (upstream valid_shape_m for INDEXED).
    auto sel1 = SelectGemmMeta(size_n_w1, size_k_w1, static_cast<int64_t>(total_tokens),
                                static_cast<int64_t>(total_tokens) * params_.expert_topk);
#else
    auto sel1 = SelectGemmMeta(size_n_w1, size_k_w1, static_cast<int64_t>(total_tokens));
#endif
    if (forced1) sel1 = {forced1, forced1->block_m, 0};
    int32_t moe_block_size_i32 = sel1.block_m;
    int64_t moe_block_size = static_cast<int64_t>(moe_block_size_i32);

    // Pre-compute GEMM2's block_m to enable merged align
    int64_t size_n_w2 = static_cast<int64_t>(hidden_size);
    int64_t size_k_w2 = static_cast<int64_t>(params_.expert_inter_size);
    int64_t size_m_gemm2 = static_cast<int64_t>(total_tokens * params_.expert_topk);
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    auto sel2 = SelectGemmMeta(size_n_w2, size_k_w2, size_m_gemm2, size_m_gemm2);
#else
    auto sel2 = SelectGemmMeta(size_n_w2, size_k_w2, size_m_gemm2);
#endif
    if (forced2) sel2 = {forced2, forced2->block_m, 0};
    int32_t moe_block_size_gemm2 = sel2.block_m;
    if (do_profile) {
      perf_stats_->last_moe_block_size_1 = moe_block_size_i32;
      perf_stats_->last_moe_block_size_2 = moe_block_size_gemm2;
    }

    int64_t numel = static_cast<int64_t>(total_tokens * params_.expert_topk);
    int64_t max_num_tokens_padded = numel + params_.expert_num_per_node * (moe_block_size - 1);
    int64_t max_num_m_blocks = (max_num_tokens_padded + moe_block_size - 1) / moe_block_size;

    // Layout within fused_id_buffer: [fill_info(4)] [sorted_ids] [expert_ids] [num_tokens_post_pad] [cumsum]
    void* fill_info_buffer_on_device = ws_.align_gemm1.base;
    void* curr_fused_id_buffer =
        static_cast<char*>(fill_info_buffer_on_device) + SGL_MOE_ALIGN_BLOCK_VEC_SIZE * sizeof(int32_t);
    int id_buffer_offset = 0;

    int32_t* sorted_ids_ptr = reinterpret_cast<int32_t*>(curr_fused_id_buffer) + id_buffer_offset;

    // Declare GEMM1 align output pointers (used by both merged and non-merged paths)
    int32_t* expert_ids_ptr = nullptr;
    int32_t* num_tokens_post_pad_ptr = nullptr;
    int32_t* cumsum_ptr = nullptr;

    // Prepare GEMM2 align buffers (needed if block_m differs)
    int64_t max_num_tokens_padded_g2 = numel + params_.expert_num_per_node * (moe_block_size_gemm2 - 1);
    int64_t max_num_m_blocks_g2 = (max_num_tokens_padded_g2 + moe_block_size_gemm2 - 1) / moe_block_size_gemm2;

    void* fill_info_g2 = ws_.align_gemm2.base;
    void* curr_fused_g2 = static_cast<char*>(fill_info_g2) + SGL_MOE_ALIGN_BLOCK_VEC_SIZE * sizeof(int32_t);
    int id_off_g2 = 0;
    int32_t* sorted_ids_gemm2 = reinterpret_cast<int32_t*>(curr_fused_g2) + id_off_g2;
    int32_t* expert_ids_gemm2;
    int32_t* num_tokens_post_pad_gemm2;
    int32_t* cumsum_g2;

    const bool use_merged_align = (moe_block_size_gemm2 != moe_block_size_i32);

    if (use_merged_align) {
      // Merged align: compute both GEMM1 and GEMM2 alignment in one launch
      if (do_profile) RecordEvent(Evt::Align1Start, stream);
      id_buffer_offset += max_num_tokens_padded;
      expert_ids_ptr = reinterpret_cast<int32_t*>(curr_fused_id_buffer) + id_buffer_offset;
      id_buffer_offset += max_num_m_blocks;
      num_tokens_post_pad_ptr = reinterpret_cast<int32_t*>(curr_fused_id_buffer) + id_buffer_offset;
      cumsum_ptr = reinterpret_cast<int32_t*>(curr_fused_id_buffer) + id_buffer_offset + 1;

      id_off_g2 += max_num_tokens_padded_g2;
      expert_ids_gemm2 = reinterpret_cast<int32_t*>(curr_fused_g2) + id_off_g2;
      id_off_g2 += max_num_m_blocks_g2;
      num_tokens_post_pad_gemm2 = reinterpret_cast<int32_t*>(curr_fused_g2) + id_off_g2;
      cumsum_g2 = reinterpret_cast<int32_t*>(curr_fused_g2) + id_off_g2 + 1;

      InvokeMergedAlignBlockSize(
          reinterpret_cast<int32_t*>(curr_topk_ids), sorted_ids_ptr, expert_ids_ptr, num_tokens_post_pad_ptr,
          sorted_ids_gemm2, expert_ids_gemm2, num_tokens_post_pad_gemm2, static_cast<int32_t>(max_num_tokens_padded),
          static_cast<int32_t>(max_num_tokens_padded_g2), moe_block_size_i32, moe_block_size_gemm2,
          static_cast<size_t>(numel), cumsum_ptr, cumsum_g2, use_expert_parallel, stream);
      if (do_profile) RecordEvent(Evt::Align1End, stream);
      if (do_profile) RecordEvent(Evt::Align2Start, stream);
      if (do_profile) RecordEvent(Evt::Align2End, stream);
    } else {
      // Original path: separate align for GEMM1, GEMM2 align deferred
      if (do_profile) RecordEvent(Evt::Align1Start, stream);
      id_buffer_offset += max_num_tokens_padded;
      expert_ids_ptr = reinterpret_cast<int32_t*>(curr_fused_id_buffer) + id_buffer_offset;
      id_buffer_offset += max_num_m_blocks;
      num_tokens_post_pad_ptr = reinterpret_cast<int32_t*>(curr_fused_id_buffer) + id_buffer_offset;
      cumsum_ptr = reinterpret_cast<int32_t*>(curr_fused_id_buffer) + id_buffer_offset + 1;

      InvokeAlignBlockSize(reinterpret_cast<int32_t*>(curr_topk_ids), sorted_ids_ptr, expert_ids_ptr,
                           num_tokens_post_pad_ptr, cumsum_ptr, static_cast<int32_t>(max_num_tokens_padded),
                           static_cast<size_t>(numel), static_cast<int32_t>(moe_block_size), use_expert_parallel,
                           stream);
      if (do_profile) RecordEvent(Evt::Align1End, stream);
#if (defined(HAS_SM120) || defined(HAS_SM120A))
      // GEMM2 reuses GEMM1's align buffers (block_m equal — see GEMM2 alignment below)
#else
      // GEMM2 align will be done later if block_m differs
#endif
      sorted_ids_gemm2 = sorted_ids_ptr;
#if (defined(HAS_SM120) || defined(HAS_SM120A))
      expert_ids_gemm2 = nullptr;  // set in the GEMM2 alignment block below
#else
      expert_ids_gemm2 = nullptr;  // will be set in deferred align
#endif
      num_tokens_post_pad_gemm2 = nullptr;
    }

    // ----- GEMM 1: hidden_states × w1 → intermediate_cache1 [tokens*topk, inter_size*2] -----

    // W4A8: Quantize activations to FP8 before GEMM1
    const void* gemm1_a = hidden_states_ptr;
    const void* gemm1_a_scale = nullptr;
    const void* gemm1_global_scale = nullptr;

    if (do_profile) RecordEvent(Evt::Quant1Start, stream);
    if (QuantizeToFp8<T>(hidden_states_ptr, static_cast<int>(size_k_w1), static_cast<int>(total_tokens), stream,
                         gemm1_a, gemm1_a_scale)) {
      gemm1_global_scale = w1_global_scale_;
    }
    if (do_profile) RecordEvent(Evt::Quant1End, stream);

    // Zero locks buffer before kernel launch to prevent deadlock from stale lock values
    cudaMemsetAsync(ws_.kernel.locks, 0, ws_.kernel.locks_size, stream);

    if (do_profile) {
      RecordEvent(Evt::Gemm1Start, stream);
      perf_stats_->last_gemm1_meta = sel1.meta;
    }

    llm_kernels::nvidia::humming::humming_moe_gemm(
        gemm1_a,                                            // a
        w1_ptr,                                             // b (FP4 WGMMA layout)
        ws_.cache.gemm1_output,                             // c
        gemm1_a_scale,                                      // a_scale (FP8 per-token scale)
        w1_scales,                                          // b_scale
        gemm1_global_scale,                                 // global_scale
        nullptr,                                            // b_zero_point
        nullptr,                                            // bias
        sorted_ids_ptr,                                     // sorted_ids
        expert_ids_ptr,                                     // expert_ids
        num_tokens_post_pad_ptr,                            // num_tokens_padded
        nullptr,                                            // expert_layout (INDEXED uses sorted_ids)
        reinterpret_cast<const float*>(curr_topk_weights),  // topk_weights
        ws_.kernel.locks,                                   // locks
        ws_.kernel.tma_descriptors,                         // workspace
        llm_kernels::nvidia::humming::GemmType::INDEXED, humming_compute_dtype_,
        static_cast<int64_t>(total_tokens),                 // size_m
        size_n_w1,                                          // size_n
        size_k_w1,                                          // size_k
        static_cast<int64_t>(params_.expert_num_per_node),  // num_experts
        static_cast<int64_t>(params_.expert_topk),          // top_k
        32,                                                 // group_size
        stream,
        sel1.required_block_m,  // >0 falls back to block_m search when no meta
        sel1.meta);             // forced_meta (profiled/selected, or nullptr)

    if (do_profile) RecordEvent(Evt::Gemm1End, stream);

    if (do_profile) RecordEvent(Evt::SiluStart, stream);
    // W4A8: fused SiluAndMul + FP8 Quant in one Triton kernel.
    // Reads [M*topk, inter*2] BF16, writes [M*topk, inter] FP8 + [M*topk] FP32 scale.
    const int num_silu_tokens = static_cast<int>(total_tokens * params_.expert_topk);
    if (use_expert_parallel) {
      // EP: use variant with topk_ids skip to avoid processing -1 (non-local) rows.
      Singleton<TritonWrapper>::GetInstance()->InvokeHummingFusedSiluAndMulFp8QuantEp<T>(
          reinterpret_cast<const T*>(ws_.cache.gemm1_output), ws_.fp8.scales, ws_.fp8.activation,
          reinterpret_cast<const int32_t*>(curr_topk_ids), static_cast<int>(params_.expert_inter_size), num_silu_tokens,
          params_.swiglu_limit, stream);
    } else {
      Singleton<TritonWrapper>::GetInstance()->InvokeHummingFusedSiluAndMulFp8Quant<T>(
          reinterpret_cast<const T*>(ws_.cache.gemm1_output), ws_.fp8.scales, ws_.fp8.activation,
          static_cast<int>(params_.expert_inter_size), num_silu_tokens, params_.swiglu_limit, stream);
    }
    if (do_profile) RecordEvent(Evt::SiluEnd, stream);

    // ----- GEMM 2: intermediate_cache2 × w2 → intermediate_cache3 [tokens*topk, hidden_size] -----
    // size_k_w2, size_n_w2, size_m_gemm2, sel2, moe_block_size_gemm2 already computed above

    // GEMM2 alignment: if merged align was used, buffers are already set.
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    // Otherwise the block_m values are equal (use_merged_align is exactly the
    // block_m difference), so GEMM2 reuses GEMM1's align buffers.
#else
    // If not merged and block_m differs, do deferred align now.
#endif
    if (!use_merged_align) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
      KLLM_CHECK(moe_block_size_gemm2 == moe_block_size_i32);
#endif
      if (do_profile) RecordEvent(Evt::Align2Start, stream);
#if (defined(HAS_SM120) || defined(HAS_SM120A))
      sorted_ids_gemm2 = sorted_ids_ptr;
      expert_ids_gemm2 = expert_ids_ptr;
      num_tokens_post_pad_gemm2 = num_tokens_post_pad_ptr;
#else
      if (moe_block_size_gemm2 != moe_block_size_i32) {
        int64_t numel_g2 = static_cast<int64_t>(total_tokens * params_.expert_topk);
        int64_t max_num_tokens_padded_g2_def = numel_g2 + params_.expert_num_per_node * (moe_block_size_gemm2 - 1);
        int64_t max_num_m_blocks_g2_def =
            (max_num_tokens_padded_g2_def + moe_block_size_gemm2 - 1) / moe_block_size_gemm2;

        void* fill_info_g2_def = ws_.align_gemm2.base;
        void* curr_fused_g2_def = static_cast<char*>(fill_info_g2_def) + SGL_MOE_ALIGN_BLOCK_VEC_SIZE * sizeof(int32_t);
        int id_off_g2_def = 0;

        sorted_ids_gemm2 = reinterpret_cast<int32_t*>(curr_fused_g2_def) + id_off_g2_def;

        id_off_g2_def += max_num_tokens_padded_g2_def;

        expert_ids_gemm2 = reinterpret_cast<int32_t*>(curr_fused_g2_def) + id_off_g2_def;
        id_off_g2_def += max_num_m_blocks_g2_def;

        num_tokens_post_pad_gemm2 = reinterpret_cast<int32_t*>(curr_fused_g2_def) + id_off_g2_def;
        int32_t* cumsum_g2_def = reinterpret_cast<int32_t*>(curr_fused_g2_def) + id_off_g2_def + 1;

        InvokeAlignBlockSize(reinterpret_cast<int32_t*>(curr_topk_ids), sorted_ids_gemm2, expert_ids_gemm2,
                             num_tokens_post_pad_gemm2, cumsum_g2_def,
                             static_cast<int32_t>(max_num_tokens_padded_g2_def), static_cast<size_t>(numel_g2),
                             static_cast<int32_t>(moe_block_size_gemm2), use_expert_parallel, stream);
      } else {
        // block_m same: reuse GEMM1's buffers
        sorted_ids_gemm2 = sorted_ids_ptr;
        expert_ids_gemm2 = expert_ids_ptr;
        num_tokens_post_pad_gemm2 = num_tokens_post_pad_ptr;
      }
#endif
      if (do_profile) RecordEvent(Evt::Align2End, stream);
    }

    // W4A8: Quantize activations to FP8 before GEMM2
    const void* gemm2_a = ws_.fp8.activation;  // fused path: SiluAndMul + FP8 quant already done
    const void* gemm2_a_scale = ws_.fp8.scales;
    const void* gemm2_global_scale = w2_global_scale_;
    if (do_profile) RecordEvent(Evt::Quant2Start, stream);
    if (do_profile) RecordEvent(Evt::Quant2End, stream);

    // Zero locks buffer before kernel launch to prevent deadlock from stale lock values
    cudaMemsetAsync(ws_.kernel.locks, 0, ws_.kernel.locks_size, stream);

    if (do_profile) {
      RecordEvent(Evt::Gemm2Start, stream);
      perf_stats_->last_gemm2_meta = sel2.meta;
    }

    // NOTE: For GEMM2, top_k must be 1 (not params_.expert_topk). The activation tensor
    // intermediate_cache2 is already expanded to [tokens*topk, inter_size] — each row is
    // one token-expert pair. With top_k=1, the kernel uses sorted_ids[i] directly as the
    // row index into intermediate_cache2 (no division by top_k). Using params_.expert_topk here
    // would cause the kernel to divide sorted_ids by topk, reading only 1/topk of the rows.

    llm_kernels::nvidia::humming::humming_moe_gemm(
        gemm2_a,                     // a
        w2_ptr,                      // b (FP4 WGMMA layout)
        ws_.cache.gemm2_output,      // c
        gemm2_a_scale,               // a_scale (FP8 per-token scale)
        w2_scales,                   // b_scale
        gemm2_global_scale,          // global_scale
        nullptr,                     // b_zero_point
        nullptr,                     // bias
        sorted_ids_gemm2,            // sorted_ids (GEMM2-specific)
        expert_ids_gemm2,            // expert_ids (GEMM2-specific)
        num_tokens_post_pad_gemm2,   // num_tokens_padded (GEMM2-specific)
        nullptr,                     // expert_layout (INDEXED uses sorted_ids)
        nullptr,                     // topk_weights (not used by humming kernel)
        ws_.kernel.locks,            // locks
        ws_.kernel.tma_descriptors,  // workspace
        llm_kernels::nvidia::humming::GemmType::INDEXED, humming_compute_dtype_,
        static_cast<int64_t>(total_tokens * params_.expert_topk),  // size_m (already expanded)
        size_n_w2,                                                 // size_n
        size_k_w2,                                                 // size_k
        static_cast<int64_t>(params_.expert_num_per_node),         // num_experts
        1,                                                         // top_k = 1 (data already expanded)
        32,                                                        // group_size
        stream,
        sel2.required_block_m,  // >0 falls back to block_m search when no meta
        sel2.meta);             // forced_meta (profiled/selected, or nullptr)

    if (do_profile) RecordEvent(Evt::Gemm2End, stream);

    // ----- Fused MulTopkWeight + Sum: intermediate_cache3 → output [tokens, hidden_size] -----
    if (do_profile) RecordEvent(Evt::MulSumStart, stream);
    Singleton<TritonWrapper>::GetInstance()->InvokeHummingMoeFusedMulSum<T>(
        ws_.cache.gemm2_output, reinterpret_cast<const float*>(curr_topk_weights), curr_topk_ids, output_ptr,
        static_cast<int>(total_tokens), static_cast<int>(params_.expert_topk), static_cast<int>(hidden_size),
        use_expert_parallel, stream);
    if (do_profile) RecordEvent(Evt::MulSumEnd, stream);

    // Per-Forward flush: sync + read elapsed times. When defer_perf_flush_ is true
    // (test mode), skip this — the test driver calls FlushPerfStats(iterations) once
    // after the benchmark loop to read the last iteration's markers and scale.
    if (do_profile && !defer_perf_flush_) {
      cudaEventSynchronize(events_[static_cast<int>(Evt::MulSumEnd)]);
      perf_stats_->gating_time_ms += ElapsedMs(Evt::GateStart, Evt::GateEnd);
      perf_stats_->align_time_ms +=
          ElapsedMs(Evt::Align1Start, Evt::Align1End) + ElapsedMs(Evt::Align2Start, Evt::Align2End);
      perf_stats_->quant_time_ms +=
          ElapsedMs(Evt::Quant1Start, Evt::Quant1End) + ElapsedMs(Evt::Quant2Start, Evt::Quant2End);
      perf_stats_->gemm1_time_ms += ElapsedMs(Evt::Gemm1Start, Evt::Gemm1End);
      perf_stats_->silu_time_ms += ElapsedMs(Evt::SiluStart, Evt::SiluEnd);
      perf_stats_->gemm2_time_ms += ElapsedMs(Evt::Gemm2Start, Evt::Gemm2End);
      perf_stats_->mulsum_time_ms += ElapsedMs(Evt::MulSumStart, Evt::MulSumEnd);
    }
    return Status();
  };

  bool residual_fused = false;
  auto is_compatible_location = [&](MemoryLocation loc) {
    return loc == hidden_states->location || loc == MemoryLocation::LOCATION_DEVICE ||
           loc == MemoryLocation::LOCATION_DEVICE_IPC || loc == MemoryLocation::LOCATION_MULTICAST;
  };
  const bool residual_eligible =
      enable_decode_moe_residual_fusion_ && decode_max_m_ > 0 && !using_deepep_ &&
      exec_ctx.residual_input != nullptr && exec_ctx.residual_fused_out != nullptr &&
      is_compatible_location(exec_ctx.residual_input->location) &&
      exec_ctx.residual_input->dtype == hidden_states->dtype &&
      exec_ctx.residual_input->shape == hidden_states->shape &&
      exec_ctx.residual_input->GetPtr<void>() != nullptr &&
      (exec_ctx.fused_output_target == nullptr ||
       (is_compatible_location(exec_ctx.fused_output_target->location) &&
        exec_ctx.fused_output_target->GetPtr<void>() != nullptr));
  Tensor* fused_target =
      residual_eligible ? (exec_ctx.fused_output_target != nullptr ? exec_ctx.fused_output_target : output) : nullptr;
  const void* residual_ptr = residual_eligible ? exec_ctx.residual_input->GetPtr<void>() : nullptr;

  auto ProcessTokens = [&](void* hidden_states_ptr, void* output_ptr, size_t total_tokens) -> Status {
    return RunLocalTokens(hidden_states_ptr, output_ptr, total_tokens, residual_ptr, fused_target, &residual_fused);
  };

  if (using_deepep_) {
    // LCOV_EXCL_START
    const size_t dispatch_num_tokens = workspace->shape[0];
    if (dispatch_num_tokens > 0) {
      // Recv output is already local expert ids; process the ws_.dispatch buffer, not workspace.
      STATUS_CHECK_RETURN(ProcessTokens(ws_.dispatch.base, workspace->GetPtr<void>(), dispatch_num_tokens));
    }
    std::vector<Tensor> combine_outputs = {*output};
    Combine({*workspace}, combine_outputs);
    *output = combine_outputs[0];
    // LCOV_EXCL_STOP
  } else if (global_expert_para_size_ > 1) {
    // EP without deepep: Decode fast-path fuses expert mapping into DecodePrepAndQuant1Kernel.
    if (!CanUseDecodePath(num_tokens, hidden_size) && !use_fused_decode_gate) {
      expert_map_->InvokeExpertMapInplace(static_cast<int32_t*>(ws_.gating.topk_ids), num_tokens * params_.expert_topk,
                                          context_->device->GetPrimaryComputeStream().Get());
    }
    STATUS_CHECK_RETURN(ProcessTokens(hidden_states->GetPtr<void>(), output->GetPtr<void>(), num_tokens));
  } else {
    // Single-node, no EP
    STATUS_CHECK_RETURN(ProcessTokens(hidden_states->GetPtr<void>(), output->GetPtr<void>(), num_tokens));
  }

  if (residual_fused && fused_target != nullptr) {
    fused_target->shape = hidden_states->shape;
    fused_target->dtype = hidden_states->dtype;
    if (exec_ctx.residual_fused_out != nullptr) {
      *exec_ctx.residual_fused_out = true;
    }
  } else {
    output->shape = hidden_states->shape;
    output->dtype = hidden_states->dtype;
  }
  return Status();
}

template <typename T>
Status HummingFusedWfp4Afp8MoeLayer::ExecuteTopkSoftplusSqrt(const Tensor* hidden_states, const Tensor* gating_output,
                                                             const Tensor* eplb_map, Tensor* workspace,
                                                             const Tensor* e_score_bias, const Tensor* input_ids,
                                                             const LayerExecContext& exec_ctx) {
  const size_t num_tokens = hidden_states->shape[0];

  // aux1: input_ids (hash) or correction_bias; aux2: tid2eid (hash only).
  const Tensor* aux1_ptr = nullptr;
  const Tensor* aux2_ptr = nullptr;
  if (use_hash_) {
    KLLM_CHECK_WITH_INFO(input_ids != nullptr,
                         "HummingFusedWfp4Afp8MoeLayer: hash path requires input_ids and e_score_bias (tid2eid)");
    aux1_ptr = input_ids;     // input_ids
    aux2_ptr = e_score_bias;  // tid2eid
  } else if (params_.use_e_score_correction_bias) {
    aux1_ptr = e_score_bias;  // correction_bias
    if (exec_ctx.vl_correction_bias != nullptr) {
      aux2_ptr = input_ids;  // token ids used to select text/VL bias per row
    }
  }

  Tensor topk_weights_tensor(gating_output->location, TYPE_FP32, {num_tokens, static_cast<size_t>(params_.expert_topk)},
                             ws_.gating.topk_weights);
  Tensor topk_ids_tensor(gating_output->location, TYPE_INT32, {num_tokens, static_cast<size_t>(params_.expert_topk)},
                         ws_.gating.topk_ids);
  Status status = topk_softplus_sqrt_layer_->Forward(gating_output, &topk_weights_tensor, &topk_ids_tensor, aux1_ptr,
                                                      aux2_ptr, exec_ctx);
  if (!status.OK()) {
    KLLM_LOG_ERROR << "HummingFusedWfp4Afp8MoeLayer::ExecuteTopkSoftplusSqrt ERROR: forward failed";
    return status;
  }

  if (enable_dump_eplb_data_) {
    DumpEplbData(topk_ids_tensor);
  }

  // Count while ids are still global: the EPLB remap / DeepEP dispatch below rewrite them.
  RecordExpertLoadMonitor(static_cast<const int32_t*>(ws_.gating.topk_ids), num_tokens);

  if (enable_load_eplb_config_ && eplb_map->shape[0] > static_cast<size_t>(params_.layer_idx)) {
    size_t num_experts = eplb_map->shape[1];
    void* layer_expert_ptr =
        reinterpret_cast<uint8_t*>(eplb_map->GetPtr<void>()) + params_.layer_idx * num_experts * sizeof(int);
    expert_map_->InvokeExpertMapInplace(static_cast<int32_t*>(ws_.gating.topk_ids), num_tokens * params_.expert_topk,
                                        reinterpret_cast<int32_t*>(layer_expert_ptr),
                                        context_->device->GetPrimaryComputeStream().Get());
  }

  if (using_deepep_) {
    // LCOV_EXCL_START
    std::vector<Tensor> deepep_input_tensors = {*hidden_states, topk_ids_tensor, topk_weights_tensor};
    // Dispatch writes recv output to output_tensors[1]; pass two so the slot exists.
    Tensor dispatch_tensor(
        workspace_buffer_->location, inter_data_type_,
        {ws_.dispatch.size / (params_.expert_hidden_size * sizeof(T)), params_.expert_hidden_size}, ws_.dispatch.base);
    std::vector<Tensor> deepep_output_tensors = {dispatch_tensor, dispatch_tensor};
    Dispatch(deepep_input_tensors, deepep_output_tensors);
    STATUS_CHECK_RETURN(CheckDispatchRecvRows(deepep_output_tensors[1].shape[0], params_.layer_idx));
    topk_ids_tensor.shape[0] = deepep_output_tensors[1].shape[0];
    topk_weights_tensor.shape[0] = deepep_output_tensors[1].shape[0];
    workspace->shape = deepep_output_tensors[1].shape;
    // LCOV_EXCL_STOP
  }

  return Status();
}

Status HummingFusedWfp4Afp8MoeLayer::Dispatch(const std::vector<Tensor>& input_tensors,
                                              std::vector<Tensor>& output_tensors) {
  return expert_parallel_manager_->Dispatch(input_tensors, output_tensors, context_->device->GetPrimaryComputeStream());
}

Status HummingFusedWfp4Afp8MoeLayer::Combine(const std::vector<Tensor>& input_tensors,
                                             std::vector<Tensor>& output_tensors) {
  return expert_parallel_manager_->Combine(input_tensors, output_tensors, context_->device->GetPrimaryComputeStream());
}

Status HummingFusedWfp4Afp8MoeLayer::DumpEplbData(Tensor& topk_ids) {
  topk_ids.SaveToNpyFile(
      fmt::format("{}/layer_{}/topk_ids_{}_{}.npy", eplb_dump_path_, params_.layer_idx, eplb_dump_step_, rank_));
  eplb_dump_step_ += 1;
  return Status();
}

Status HummingFusedWfp4Afp8MoeLayer::Forward(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1,
                                          const Tensor* w2, const Tensor* eplb_map, Tensor* output, Tensor* workspace,
                                          const Tensor* e_score_bias, const Tensor* input_ids,
                                          const LayerExecContext& exec_ctx) {
  if (hidden_states->shape[0] == 0 && !using_deepep_) {
    output->shape = hidden_states->shape;
    output->dtype = hidden_states->dtype;
    return Status();
  }
  TokenParallelMoeScope split_scope(this, hidden_states, gating_output);

  Status status;
  switch (inter_data_type_) {
    case DataType::TYPE_FP16:
      status = ForwardT<float16>(hidden_states, gating_output, w1, w2, eplb_map, output, workspace, e_score_bias,
                                 input_ids, exec_ctx);
      break;
    case DataType::TYPE_BF16:
      status = ForwardT<bfloat16>(hidden_states, gating_output, w1, w2, eplb_map, output, workspace, e_score_bias,
                                  input_ids, exec_ctx);
      break;
    case DataType::TYPE_FP32:
      status = ForwardT<float>(hidden_states, gating_output, w1, w2, eplb_map, output, workspace, e_score_bias,
                               input_ids, exec_ctx);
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
