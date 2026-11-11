/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/humming_fused_wfp4afp8_moe_layer.h"
#include "layers/nvidia/humming_jit_cache.h"
#include "layers/nvidia/humming_search_cache.h"
#include "layers/nvidia/humming_search_schedule.h"

#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <set>

#include "csrc/kernels/nvidia/moe_utils/moe_utils.h"
#include "csrc/kernels/nvidia/others/humming/jit/humming_jit_compiler.h"
#include "csrc/kernels/nvidia/others/humming/launcher/launcher.h"
#include "csrc/kernels/nvidia/others/humming/ops/ops.h"
#include "csrc/kernels/nvidia/others/humming/ops/wrapper.h"
#include "csrc/kernels/nvidia/others/humming/preprocess/humming_preprocess.h"
#include "csrc/utils/nvidia/cuda_utils.h"
#include "device/nvidia/cuda_utils.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "layers/topk_softplus_sqrt_layer.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"
#include "utils/utils.h"

namespace ksana_llm {

// Minimum moe_block_size for workspace pre-allocation (fallback when no JIT kernels compiled).
// The actual max block_m is determined at runtime by iterating the JIT kernel table in
// GetWorkspaceSizeT(). On H200 the generic Sm90 heuristic may produce block_m up to 176
// (vs 64 on H20 where Sm90H20Heuristics is used), so the align buffer must be sized for
// the actual max block_m rather than a hardcoded constant.
static constexpr int64_t kHummingMoeMaxBlockSize = 8;

// Total budget for the entire multirank search (all three rendezvous stages
// share this single deadline, not 3×). Configurable via env for debugging.
static std::chrono::milliseconds GetMultirankSearchWait() {
  const char* v = std::getenv("HUMMING_MULTIRANK_SEARCH_WAIT_SEC");
  if (v) {
    try {
      int sec = std::stoi(v);
      if (sec > 0) return std::chrono::seconds(sec);
    } catch (...) {
    }
  }
  return std::chrono::minutes(10);
}

namespace humming_search_internal {

int GetBucketOwner(int bucket_index, int num_buckets, int shard_world_size) {
  assert(shard_world_size > 0);
  const int descending_index = num_buckets - 1 - bucket_index;
  const int snake_pos = descending_index % (2 * shard_world_size);
  return snake_pos < shard_world_size ? snake_pos : 2 * shard_world_size - 1 - snake_pos;
}

HummingMoeSearchStatus::ProfiledSchedule MergeProfiledSchedules(
    const std::vector<HummingMoeSearchStatus::ProfiledSchedule>& shards) {
  std::map<int64_t, const llm_kernels::nvidia::humming::KernelMeta*> entries;
  std::set<int64_t> attempted_union;
  for (const auto& shard : shards) {
    if (shard.size_ms.size() != shard.metas.size()) return {};
    for (size_t i = 0; i < shard.size_ms.size(); ++i) {
      auto [it, inserted] = entries.emplace(shard.size_ms[i], shard.metas[i]);
      if (!inserted && it->second != shard.metas[i]) return {};
    }
    for (int64_t b : shard.attempted_buckets) attempted_union.insert(b);
  }

  // Completeness: the union of all shards' attempted_buckets must cover the
  // full kSearchBuckets set. A partial merge (missing owners) returns empty
  // so the caller falls back to a local full search.
  for (auto b : kSearchBuckets) {
    if (attempted_union.find(b) == attempted_union.end()) return {};
  }

  HummingMoeSearchStatus::ProfiledSchedule merged;
  merged.size_ms.reserve(entries.size());
  merged.metas.reserve(entries.size());
  merged.block_ms.reserve(entries.size());
  merged.attempted_buckets.assign(kSearchBuckets.begin(), kSearchBuckets.end());
  for (const auto& [size_m, meta] : entries) {
    if (meta == nullptr) continue;
    merged.size_ms.push_back(size_m);
    merged.metas.push_back(meta);
    merged.block_ms.push_back(meta->block_m);
  }
  return merged;
}

HummingMoeSearchStatus::ProfiledSchedule SearchOrLoadSchedule(HummingMoeSearchCache& cache,
                                                              const HummingSearchCacheKeyParams& params,
                                                              const HummingMoeSearchCache::KernelCandidates& candidates,
                                                              int world_size, std::chrono::milliseconds wait,
                                                              const ProfileBuckets& profile, const char* tag) {
  const int rank = params.rank;

  // Log bucket count and save only non-empty schedules — never persist an
  // empty schedule, it would poison the cache for all future loads.
  auto save_profiled = [&](const HummingMoeSearchStatus::ProfiledSchedule& schedule) {
    if (schedule.size_ms.empty()) {
      KLLM_LOG_WARNING << fmt::format("Rank[{}] {} profiled 0 buckets (N={},K={}), skipping cache save", rank, tag,
                                      params.n, params.k);
    } else {
      KLLM_LOG_INFO << fmt::format("Rank[{}] {} profiled {} buckets (N={},K={})", rank, tag, schedule.size_ms.size(),
                                   params.n, params.k);
      if (!candidates.empty() && cache.Enabled()) cache.Save(params, candidates, schedule);
    }
  };

  // Verify attempted_buckets covers the full kSearchBuckets set.
  auto is_complete = [](const std::vector<int64_t>& attempted) {
    if (attempted.size() != kSearchBuckets.size()) return false;
    auto sorted = attempted;
    std::sort(sorted.begin(), sorted.end());
    for (size_t i = 0; i < kSearchBuckets.size(); ++i) {
      if (sorted[i] != static_cast<int64_t>(kSearchBuckets[i])) return false;
    }
    return true;
  };

  // 1. Try persistent cache (this rank first, then peers).
  HummingMoeSearchStatus::ProfiledSchedule cached_schedule;
  int cached_rank = -1;
  if (cache.TryLoadAnyRank(params, candidates, world_size, cached_schedule, cached_rank)) {
    if (is_complete(cached_schedule.attempted_buckets)) {
      if (cached_rank != rank) cache.Save(params, candidates, cached_schedule);
      KLLM_LOG_INFO << fmt::format("Rank[{}] {} search cache hit from rank {} (N={},K={})", rank, tag, cached_rank,
                                   params.n, params.k);
      return cached_schedule;
    }
    KLLM_LOG_WARNING << fmt::format("Rank[{}] {} incomplete cache ({} of {} buckets), re-searching (N={},K={})", rank,
                                    tag, cached_schedule.attempted_buckets.size(), kSearchBuckets.size(), params.n,
                                    params.k);
  }

  const bool use_multirank = cache.Enabled() && !candidates.empty() && world_size > 1 && rank >= 0 && rank < world_size;
  if (!use_multirank) {
    auto schedule = profile(-1, 1);
    save_profiled(schedule);
    return schedule;
  }

  // Total budget shared across all three rendezvous stages (not 3× wait).
  const auto start = std::chrono::steady_clock::now();
  auto remaining = [&]() {
    const auto used =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    return std::max(std::chrono::milliseconds(0), wait - used);
  };

  KLLM_LOG_INFO << fmt::format("Rank[{}] {} multirank rendezvous: key_prefix={} candidates={} (N={},K={})", rank, tag,
                               cache.ComputeCacheKey(params, candidates).substr(0, 16), candidates.size(), params.n,
                               params.k);

  HummingMultirankSearchSession session;
  if (!cache.StartOrJoinMultirankSession(params, candidates, world_size, remaining(), session) ||
      !cache.PublishMultirankCacheStatus(session, params, candidates)) {
    KLLM_LOG_WARNING << fmt::format("Rank[{}] {} multirank rendezvous failed; falling back to local search", rank, tag);
    auto schedule = profile(-1, 1);
    save_profiled(schedule);
    return schedule;
  }

  // Arrival barrier: wait for all ranks to publish their status.
  if (!cache.WaitForMultirankCacheStatuses(session, params, candidates, remaining())) {
    KLLM_LOG_WARNING << fmt::format("Rank[{}] {} cache-status wait failed; falling back to local search", rank, tag);
    auto schedule = profile(-1, 1);
    save_profiled(schedule);
    return schedule;
  }

  auto local_shard = profile(rank, world_size);
  if (!cache.PublishMultirankShard(session, params, candidates, local_shard)) {
    KLLM_LOG_WARNING << fmt::format("Rank[{}] {} failed to publish shard; falling back to local search", rank, tag);
    auto schedule = profile(-1, 1);
    save_profiled(schedule);
    return schedule;
  }

  std::vector<HummingMoeSearchStatus::ProfiledSchedule> shards;
  std::vector<bool> present;
  const bool all_shards = cache.CollectMultirankShards(session, params, candidates, remaining(), shards, present);
  if (!all_shards) {
    KLLM_LOG_WARNING << fmt::format("Rank[{}] {} shard wait timed out; profiling missing owners locally", rank, tag);
    for (int owner = 0; owner < world_size; ++owner) {
      if (!present[owner]) shards[owner] = profile(owner, world_size);
    }
  }
  auto schedule = MergeProfiledSchedules(shards);
  if (schedule.size_ms.empty()) {
    KLLM_LOG_WARNING << fmt::format("Rank[{}] {} shard merge failed; falling back to local search", rank, tag);
    schedule = profile(-1, 1);
  }
  save_profiled(schedule);
  return schedule;
}

}  // namespace humming_search_internal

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
    size_t global_expert_para_rank = context_->global->GetExpertParallelExpertNodeRank() *
                                         runtime_config.parallel_basic_config.expert_parallel_size +
                                     rank_;
    expert_map_ = std::make_shared<llm_kernels::nvidia::moe::ExpertMap>(
        global_expert_para_size_, global_expert_para_rank, params_.expert_num_per_node * global_expert_para_size_);
  }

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

  KLLM_LOG_INFO << fmt::format("Rank[{}] HummingFusedWfp4Afp8MoeLayer Init", rank_);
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
  size_t numel = m * params_.expert_topk;

  // Determine the max BLOCK_SHAPE_M from compiled JIT kernels.
  // The heuristic may produce block_m values larger than kHummingMoeMaxBlockSize (e.g. up to
  // 176 on H200 with the generic Sm90 heuristic).  The align buffer must be sized for the
  // worst-case block_m, otherwise InvokeAlignBlockSize / InvokeSglMoeAlignBlockSize will
  // overflow the pre-allocated buffer at runtime, causing an illegal memory access.
  int64_t max_block_m = kHummingMoeMaxBlockSize;
  // Raw-table scan (intentionally NOT filtered by n/k): the buffer must cover the
  // worst case across ALL compiled shapes — see GetHummingKernelCandidates note.
  if (const auto* table = GetJitKernelTable(); table != nullptr) {
    for (const auto& meta : *table) {
      if (meta.compute_dtype != humming_compute_dtype_) continue;
      if (meta.gemm_type != llm_kernels::nvidia::humming::GemmType::INDEXED) continue;
      max_block_m = std::max(max_block_m, static_cast<int64_t>(meta.block_m));
    }
  }

  size_t max_num_tokens_padded = numel + params_.expert_num_per_node * (max_block_m - 1);
  size_t max_num_m_blocks = (max_num_tokens_padded + max_block_m - 1) / max_block_m;
  // fill_info(4) + sorted_ids(max_num_tokens_padded) + expert_ids(max_num_m_blocks) + num_tokens_post_pad(1) +
  // cumsum(expert_num_per_node+1)
  ws_.align_gemm1.total_size = RoundUp(
      (SGL_MOE_ALIGN_BLOCK_VEC_SIZE + max_num_tokens_padded + max_num_m_blocks + 1 + params_.expert_num_per_node + 1) *
          sizeof(int32_t),
      256);

  // GEMM2 fused_id_buffer: same sizing as GEMM1 (max_block_m covers both GEMMs)
  ws_.align_gemm2.total_size = ws_.align_gemm1.total_size;

  // Intermediate caches
  // cache1: [m * topk, inter_size * 2] — output of w1 GEMM (gate+up)
  ws_.cache.gemm1_size = RoundUp(m * params_.expert_topk * params_.expert_inter_size * 2 * sizeof(T), 256);
  // cache2: [m * topk, inter_size] — output of SiluAndMul
  ws_.cache.silu_size = RoundUp(m * params_.expert_topk * params_.expert_inter_size * sizeof(T), 256);
  // cache3: [m * topk, hidden_size] — output of w2 GEMM
  // NOTE: cache3 reuses cache1's memory (P5 optimization) since their lifetimes don't overlap:
  //   cache1 is consumed by SiluAndMul before cache3 is produced by GEMM2.
  ws_.cache.gemm2_size = RoundUp(m * params_.expert_topk * params_.expert_hidden_size * sizeof(T), 256);

  // Humming workspace: sized for the larger of the two GEMMs
  int64_t max_n = std::max(params_.expert_inter_size * 2, params_.expert_hidden_size);
  int64_t max_k = std::max(params_.expert_hidden_size, params_.expert_inter_size);
  ws_.kernel.locks_size = RoundUp(llm_kernels::nvidia::humming::get_locks_size(numel, max_n, max_k,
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
                       static_cast<int64_t>(m * params_.expert_topk * params_.expert_inter_size)) *
                  sizeof(uint8_t),
              256);
  ws_.fp8.scale_size = RoundUp(static_cast<int64_t>(m * params_.expert_topk) * sizeof(float), 256);

  ws_.softplus_sqrt_size = RoundUp(softplus_sqrt_workspace_size_, 256);

  // Total workspace: cache1 is shared with cache3, so we use max(cache1, cache3) instead of sum
  size_t cache13_size = std::max(ws_.cache.gemm1_size, ws_.cache.gemm2_size);
  ws_.total_size = ws_.dispatch.size + ws_.gating.topk_weights_size + ws_.gating.topk_ids_size +
                   ws_.align_gemm1.total_size + ws_.align_gemm2.total_size + cache13_size + ws_.cache.silu_size +
                   ws_.kernel.locks_size + ws_.kernel.tma_size + ws_.softplus_sqrt_size + ws_.fp8.activation_size +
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

  int dt = static_cast<int>(humming_compute_dtype_);
  int gt = static_cast<int>(llm_kernels::nvidia::humming::GemmType::INDEXED);
  size_t E = params_.expert_num_per_node;

  // Device identity cached by the device context extension at Initialize().
  const std::string& gpu_name = context_->device->ext->GetDeviceName();
  const int sm_count = context_->device->ext->GetSmCount();

  // Three-level lookup per GEMM: memory singleton → file cache → real search.
  auto search_or_load = [&](int64_t n, int64_t k, int64_t top_k, int64_t mult, const char* tag) {
    if (Singleton<HummingMoeSearchStatus>::GetInstance()->IsProfiled(n, k, E, dt, gt)) {
      KLLM_LOG_INFO << fmt::format("Rank[{}] Reusing profiled {} (N={},K={})", rank_, tag, n, k);
      return;
    }

    const auto candidates =
        GetHummingKernelCandidates(n, k, humming_compute_dtype_, llm_kernels::nvidia::humming::GemmType::INDEXED);
    HummingMoeSearchCache search_cache;
    const HummingSearchCacheKeyParams kp{
        .n = n,
        .k = k,
        .e = static_cast<int64_t>(E),
        .dt = dt,
        .gt = gt,
        .top_k = top_k,
        .size_m_multiplier = mult,
        .ep_size = static_cast<int64_t>(global_expert_para_size_),
        .using_deepep = using_deepep_,
        .gpu_name = gpu_name,
        .sm_count = sm_count,
        .rank = rank_,
        .profile_iters = profile_iters_,
        .warmup_iters = warmup_iters_,
        .m_thresh1 = profile_m_thresh1_,
        .cc = fmt::format("{}", context_->device->ext->GetComputeCapacity()),
    };

    const int search_world_size = static_cast<int>(context_->global->GetTensorParallelSize());
    auto profile = [&](int shard_rank, int shard_world_size) {
      return ProfileAllBuckets(n, k, E, top_k, warmup_iters_, profile_iters_, mult, shard_rank, shard_world_size);
    };
    auto schedule = humming_search_internal::SearchOrLoadSchedule(search_cache, kp, candidates, search_world_size,
                                                                  GetMultirankSearchWait(), profile, tag);
    if (!schedule.size_ms.empty()) {
      Singleton<HummingMoeSearchStatus>::GetInstance()->AddProfiledSchedule(n, k, E, dt, gt, schedule);
    }
  };

  // GEMM1: N=inter*2, K=hidden, top_k=expert_topk, size_m=tokens
  search_or_load(static_cast<int64_t>(params_.expert_inter_size * 2), static_cast<int64_t>(params_.expert_hidden_size),
                 params_.expert_topk, 1, "GEMM1");

  // GEMM2: N=hidden, K=inter, top_k=1, size_m=tokens*topk
  search_or_load(static_cast<int64_t>(params_.expert_hidden_size), static_cast<int64_t>(params_.expert_inter_size), 1,
                 params_.expert_topk, "GEMM2");
  return Status();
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

HummingFusedWfp4Afp8MoeLayer::GemmMetaSelection HummingFusedWfp4Afp8MoeLayer::SelectGemmMeta(int64_t size_n,
                                                                                             int64_t size_k,
                                                                                             int64_t size_m) const {
  GemmMetaSelection sel;
  sel.meta = Singleton<HummingMoeSearchStatus>::GetInstance()->GetProfiledMeta(
      size_n, size_k, params_.expert_num_per_node, static_cast<int>(humming_compute_dtype_),
      static_cast<int>(llm_kernels::nvidia::humming::GemmType::INDEXED), size_m);

  if (sel.meta != nullptr) {
    sel.block_m = sel.meta->block_m;
    sel.required_block_m = 0;
  } else {
    const llm_kernels::nvidia::humming::KernelMeta* heuristic_meta = nullptr;
    sel.block_m = llm_kernels::nvidia::humming::get_kernel_block_m(size_m, size_n, size_k,
                                                                   llm_kernels::nvidia::humming::GemmType::INDEXED,
                                                                   humming_compute_dtype_, &heuristic_meta);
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
      GetHummingKernelCandidates(size_n, size_k, humming_compute_dtype_, GemmType::INDEXED);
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
  auto original_stream = at::cuda::getCurrentCUDAStream();
  at::cuda::setCurrentCUDAStream(at::cuda::getStreamFromExternal(stream, original_stream.device_index()));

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
    if (actual_tiles < num_ctas) continue;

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

      float latency_ms = MeasureCudaMinExecutionTime(launch_fn, stream, static_cast<int>(warmup),
                                                     static_cast<int>(profile_iters), /*flush_l2=*/false);

      if (latency_ms < best_latency) {
        best_latency = latency_ms;
        best_meta = meta;
      }
    } catch (const std::exception& e) {
      // Launch failed (smem exceeded, illegal memory access, etc.) — skip this candidate.
      // Must clear the sticky CUDA error so subsequent candidate tests are not affected.
      cudaDeviceSynchronize();
      cudaGetLastError();
    }
  }

  // Restore original torch stream
  at::cuda::setCurrentCUDAStream(original_stream);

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

  // Assign workspace pointers on first call
  if (set_workspace_buffer_info_) {
    set_workspace_buffer_info_ = false;
    uint8_t* p = reinterpret_cast<uint8_t*>(workspace_buffer_->GetPtr<void>());

    // DeepEP dispatch recv output lands at the workspace base, so ws_.dispatch starts at offset 0.
    ws_.dispatch.base = p;
    p += ws_.dispatch.size;
    ws_.gating.topk_weights = p;
    p += ws_.gating.topk_weights_size;
    ws_.gating.topk_ids = p;
    p += ws_.gating.topk_ids_size;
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
    // FP8 activation buffers (after kernel workspace)
    ws_.fp8.activation = p;
    p += ws_.fp8.activation_size;
    ws_.fp8.scales = reinterpret_cast<float*>(p);
    p += ws_.fp8.scale_size;

    if (ws_.softplus_sqrt_size > 0) {
      const size_t slice_offset = ws_.total_size - ws_.softplus_sqrt_size;
      auto slice =
          std::make_shared<Tensor>(workspace_buffer_->location, TYPE_UINT8, std::vector<size_t>{ws_.softplus_sqrt_size},
                                   reinterpret_cast<int8_t*>(workspace_buffer_->GetPtr<void>()) + slice_offset);
      topk_softplus_sqrt_layer_->SetWorkspaceBuffer(slice);
    }
  }

  const size_t num_tokens = hidden_states->shape[0];
  const size_t hidden_size = hidden_states->shape[1];

  // Execute TopK gating (sqrtsoftplus only)
  if (do_profile) {
    cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
    RecordEvent(Evt::GateStart, stream);
  }
  STATUS_CHECK_RETURN(ExecuteTopkSoftplusSqrt<T>(hidden_states, gating_output, eplb_map, workspace, e_score_bias,
                                                 input_ids, exec_ctx));
  if (do_profile) {
    cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
    RecordEvent(Evt::GateEnd, stream);
  }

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

  auto ProcessTokens = [&](void* hidden_states_ptr, void* output_ptr, size_t total_tokens) {
    cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
    // DeepEP recv topk_ids contain -1 for non-local experts; the EP template skips them.
    const bool use_expert_parallel = (global_expert_para_size_ > 1);

    // No chunking needed — humming uses stream-K internally, process all tokens at once
    void* curr_topk_ids = ws_.gating.topk_ids;
    void* curr_topk_weights = ws_.gating.topk_weights;

    // ----- Determine moe_block_size from GEMM1's kernel BLOCK_SHAPE_M -----
    int64_t size_n_w1 = static_cast<int64_t>(params_.expert_inter_size * 2);
    int64_t size_k_w1 = static_cast<int64_t>(hidden_size);

    // Profiled kernel selection: right-align lookup (smallest profiled size_m >= actual).
    auto sel1 = SelectGemmMeta(size_n_w1, size_k_w1, static_cast<int64_t>(total_tokens));
    int32_t moe_block_size_i32 = sel1.block_m;
    int64_t moe_block_size = static_cast<int64_t>(moe_block_size_i32);

    // Pre-compute GEMM2's block_m to enable merged align
    int64_t size_n_w2 = static_cast<int64_t>(hidden_size);
    int64_t size_k_w2 = static_cast<int64_t>(params_.expert_inter_size);
    int64_t size_m_gemm2 = static_cast<int64_t>(total_tokens * params_.expert_topk);
    auto sel2 = SelectGemmMeta(size_n_w2, size_k_w2, size_m_gemm2);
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
      // GEMM2 align will be done later if block_m differs
      sorted_ids_gemm2 = sorted_ids_ptr;
      expert_ids_gemm2 = nullptr;  // will be set in deferred align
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
    // If not merged and block_m differs, do deferred align now.
    if (!use_merged_align) {
      if (do_profile) RecordEvent(Evt::Align2Start, stream);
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
  };

  if (using_deepep_) {
    // LCOV_EXCL_START
    const size_t dispatch_num_tokens = workspace->shape[0];
    if (dispatch_num_tokens > 0) {
      // Recv output is already local expert ids; process the ws_.dispatch buffer, not workspace.
      ProcessTokens(ws_.dispatch.base, workspace->GetPtr<void>(), dispatch_num_tokens);
    }
    std::vector<Tensor> combine_outputs = {*output};
    Combine({*workspace}, combine_outputs);
    *output = combine_outputs[0];
    // LCOV_EXCL_STOP
  } else if (global_expert_para_size_ > 1) {
    // EP without deepep
    expert_map_->InvokeExpertMapInplace(static_cast<int32_t*>(ws_.gating.topk_ids), num_tokens * params_.expert_topk,
                                        context_->device->GetPrimaryComputeStream().Get());
    ProcessTokens(hidden_states->GetPtr<void>(), output->GetPtr<void>(), num_tokens);
  } else {
    // Single-node, no EP
    ProcessTokens(hidden_states->GetPtr<void>(), output->GetPtr<void>(), num_tokens);
  }

  output->shape = hidden_states->shape;
  output->dtype = hidden_states->dtype;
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
