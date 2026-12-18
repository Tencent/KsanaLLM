/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/humming_grouped_wfp4a4_moe_layer.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>

#include <algorithm>
#include <memory>
#include <random>
#include <vector>

#include "configure/moe_parallel_utils.h"
#include "csrc/kernels/nvidia/moe/humming_fp4_moe_ops/humming_fp4_moe_ops.h"
#include "csrc/kernels/nvidia/moe_utils/moe_utils.h"
#include "csrc/kernels/nvidia/others/humming/jit/humming_jit_compiler.h"
#include "csrc/kernels/nvidia/others/humming/launcher/launcher.h"
#include "csrc/kernels/nvidia/others/humming/ops/ops.h"
#include "csrc/kernels/nvidia/others/humming/ops/wrapper.h"
#include "csrc/kernels/nvidia/others/humming/preprocess/humming_preprocess.h"
#include "csrc/utils/nvidia/cuda_utils.h"
#include "device/nvidia/cuda_utils.h"
#include "layers/nvidia/humming_jit_cache.h"
#include "layers/nvidia/humming_search_cache.h"
#include "layers/nvidia/humming_search_schedule.h"
#include "layers/topk_softplus_sqrt_layer.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"
#include "utils/utils.h"

namespace ksana_llm {

namespace {
inline int64_t Align4(int64_t v) { return (v + 3) / 4 * 4; }
}  // namespace

using namespace llm_kernels::nvidia::moe;

Status HummingGroupedWfp4A4MoeLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                        std::shared_ptr<Context> context, int rank) {
  inter_data_type_ = runtime_config.inter_data_type;
  KLLM_CHECK_WITH_INFO(inter_data_type_ == TYPE_BF16, "Humming W4A4 requires BF16 activations");
  DISPATCH_BY_3_DTYPE(inter_data_type_, InitT, parameters, runtime_config, context, rank);
}

template <typename T>
Status HummingGroupedWfp4A4MoeLayer::InitT(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                         std::shared_ptr<Context> context, int rank) {
  context_ = context;
  rank_ = rank;
  dp_size_ = runtime_config.parallel_basic_config.attn_data_parallel_size;

  params_ = std::any_cast<MoeLayerParameters>(parameters.front());

  has_swiglu_limit_ = (params_.swiglu_limit > 0.0f);

  // Compute global EP size and rank
  global_expert_para_size_ = runtime_config.parallel_basic_config.expert_parallel_size *
                             runtime_config.parallel_basic_config.expert_world_size;

  using_deepep_ = (runtime_config.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_NORMAL ||
                   runtime_config.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_LOW_LATENCY);

  quantize_selected_rows_ =
      global_expert_para_size_ >= 8 && GetGemmType() == llm_kernels::nvidia::humming::GemmType::GROUPED_CONTIGUOUS;
  require_single_k_slice_ = GetGemmType() == llm_kernels::nvidia::humming::GemmType::INDEXED;
  if (require_single_k_slice_) {
    KLLM_LOG_INFO << "Humming indexed W4A4 uses single K slice (Stream-K disabled)";
  }

  KLLM_CHECK_WITH_INFO(
      params_.scoring_func == "sqrtsoftplus",
      fmt::format("HummingGroupedWfp4A4MoeLayer requires scoring_func='sqrtsoftplus', got '{}'", params_.scoring_func));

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
  }

  // W4A4: FP4 compute dtype (MXMMA, sm120+)
  humming_compute_dtype_ = llm_kernels::nvidia::humming::ComputeDtype::FP4;

  // Read profiling iteration count once here (default 15).  When 0, profiling
  // is disabled and only heuristic kernels are compiled (no extend/variant
  // configs).  Preprocess() reuses profile_iters_/warmup_iters_.
  profile_iters_ = static_cast<size_t>(GetEnvAsPositiveInt("QUANT_PROFILE", 15));
  warmup_iters_ = std::max(1UL, profile_iters_ / 3);
  profile_m_thresh1_ = static_cast<size_t>(GetEnvAsPositiveInt("FP4_PROFILE_M_THRESH1", 512));
  const bool compile_extend = (profile_iters_ != 0) && GetEnvAsPositiveInt("FP4_COMPILE_EXTEND", 1) != 0;

  // Initialize JIT compiler (lazy singleton with mutex; shared with the
  // W4A16/W4A8 layers — see humming_jit_cache.h).
  {
    auto& jit_compiler = GetHummingFp4JitCompiler();
    std::lock_guard<std::mutex> lock(GetHummingFp4JitMutex());
    if (!jit_compiler) {
      jit_compiler = std::make_shared<llm_kernels::nvidia::humming::HummingJitCompiler>();
      llm_kernels::nvidia::humming::SetJitCompiler(jit_compiler.get());
    }
  }
  int64_t n1 = params_.expert_inter_size * 2, k1 = params_.expert_hidden_size;  // w1: gate+up
  int64_t n2 = params_.expert_hidden_size, k2 = params_.expert_inter_size;      // w2: down
  auto gemm_type = GetGemmType();

  auto& jit_compiler = GetHummingFp4JitCompiler();
  jit_compiler->CompileKernels(n1, k1, static_cast<int64_t>(params_.expert_num_per_node), humming_compute_dtype_,
                               gemm_type, compile_extend);
  jit_compiler->CompileKernels(n2, k2, static_cast<int64_t>(params_.expert_num_per_node), humming_compute_dtype_,
                               gemm_type, compile_extend);

  KLLM_LOG_INFO << fmt::format("Rank[{}] Humming{}Wfp4A4MoeLayer Init", rank_,
                               GetGemmType() == llm_kernels::nvidia::humming::GemmType::INDEXED ? "Fused" : "Grouped");
  return Status();
}

void HummingGroupedWfp4A4MoeLayer::InitTopkSoftplusSqrt(const RuntimeConfig& runtime_config, int rank) {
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

void HummingGroupedWfp4A4MoeLayer::SetExpertParallelManager(
    std::shared_ptr<ExpertParallelManager> expert_parallel_manager) {
  expert_parallel_manager_ = expert_parallel_manager;
}

size_t HummingGroupedWfp4A4MoeLayer::GetWorkspaceSize() { DISPATCH_BY_3_DTYPE(inter_data_type_, GetWorkspaceSizeT); }

template <typename T>
size_t HummingGroupedWfp4A4MoeLayer::GetWorkspaceSizeT() {
  size_t m = params_.max_token_num;
  if (using_deepep_) {
    // W4A4 does not split inputs by token; cover all ranks' full send batches.
    m = std::max(m, global_expert_para_size_ * params_.max_token_num);
  }
  size_t topk = params_.expert_topk;
  size_t E = params_.expert_num_per_node;
  size_t inter = params_.expert_inter_size;
  size_t hidden = params_.expert_hidden_size;
  size_t numel = m * topk;
  // Worst-case contiguous rows: every NON-EMPTY expert's segment padded to 4
  // (mirrors the runtime bound in ForwardT).
  size_t max_total_m =
      Align4(static_cast<int64_t>(numel) + 3 * std::min(static_cast<int64_t>(E), static_cast<int64_t>(numel)));

  ws_.dispatch.size = using_deepep_ ? RoundUp(m * topk * hidden * sizeof(T), 256) : 0;
  dispatch_recv_capacity_rows_ = ws_.dispatch.size / (hidden * sizeof(T));
  ws_.gating.topk_weights_size = RoundUp(m * topk * sizeof(float), 256);
  ws_.gating.topk_ids_size = RoundUp(m * topk * sizeof(int32_t), 256);

  ws_.contig.expert_layout_size = RoundUp((E + 1) * sizeof(int32_t), 256);
  ws_.contig.rank_ctr_size = RoundUp(E * sizeof(int32_t), 256);
  ws_.contig.src_pair_size = RoundUp(max_total_m * sizeof(int32_t), 256);
  ws_.contig.pair_to_row_size = RoundUp(numel * sizeof(int32_t), 256);

  // Intermediate caches in expert-contiguous order.
  ws_.cache.gemm1_size = RoundUp(max_total_m * inter * 2 * sizeof(T), 256);
  // NOTE: cache2 (GEMM2 output) reuses cache1's memory since their lifetimes don't
  // overlap: gemm1_output is consumed by the fused SiluAndMul+FP4-quant before GEMM2
  // writes gemm2_output (same-stream ordering; the SBO shared expert runs on the
  // secondary stream with its own buffers). Mirrors the a16/afp8 cache1/cache3
  // sharing — total uses max(gemm1, gemm2) instead of the sum.
  ws_.cache.gemm2_size = RoundUp(max_total_m * hidden * sizeof(T), 256);

  // FP4 quantization buffers. Dense routing quantizes each source token once.
  ws_.fp4.packed_src_size = quantize_selected_rows_ ? 0 : RoundUp(m * hidden / 2, 256);
  ws_.fp4.sf_src_size = quantize_selected_rows_ ? 0 : RoundUp((hidden / 128) * Align4(m) * 4, 256);
  ws_.fp4.packed1_size = RoundUp(max_total_m * hidden / 2, 256);
  ws_.fp4.sf1_size = RoundUp((hidden / 128) * max_total_m * 4, 256);
  ws_.fp4.packed2_size = RoundUp(max_total_m * inter / 2, 256);
  ws_.fp4.sf2_size = RoundUp((inter / 128) * max_total_m * 4, 256);

  if (GetGemmType() == llm_kernels::nvidia::humming::GemmType::INDEXED) {
    ws_.contig.expert_layout_size = ws_.contig.rank_ctr_size = 0;
    ws_.contig.src_pair_size = ws_.contig.pair_to_row_size = 0;
    ws_.fp4.packed1_size = ws_.fp4.sf1_size = 0;
    int min_bm = 16, max_bm = 128;
    for (const auto* meta : GetHummingKernelCandidates(hidden, inter, humming_compute_dtype_, GetGemmType(),
                                                       params_.expert_num_per_node)) {
      min_bm = std::min(min_bm, meta->block_m);
      max_bm = std::max(max_bm, meta->block_m);
    }
    for (const auto* meta : GetHummingKernelCandidates(inter * 2, hidden, humming_compute_dtype_, GetGemmType(),
                                                       params_.expert_num_per_node)) {
      min_bm = std::min(min_bm, meta->block_m);
      max_bm = std::max(max_bm, meta->block_m);
    }
    size_t padded = numel + E * (max_bm - 1);
    for (auto& align : ws_.indexed_align)
      align.size = RoundUp((padded + (padded + min_bm - 1) / min_bm + E + 2) * 4, 256);
  }

  // Humming workspace: sized for the larger of the two GEMMs.
  int64_t max_n = std::max(params_.expert_inter_size * 2, params_.expert_hidden_size);
  int64_t max_k = std::max(params_.expert_hidden_size, params_.expert_inter_size);
  ws_.kernel.locks_size =
      RoundUp(llm_kernels::nvidia::humming::get_locks_size(numel, max_n, max_k,
                                                           humming_compute_dtype_) *
                  sizeof(int32_t),
              256);

  // TMA descriptor buffer sized from the max num_ctas_per_sm among compiled
  // FP4 GROUPED_CONTIGUOUS kernels (raw-table scan: worst case across ALL
  // compiled shapes — see GetHummingKernelCandidates note).
  int max_ctas_per_sm = 2;  // FP4 fallback
  if (const auto* table = GetJitKernelTable(); table != nullptr) {
    for (const auto& meta : *table) {
      if (meta.compute_dtype != humming_compute_dtype_) continue;
      if (meta.gemm_type != GetGemmType()) continue;
      max_ctas_per_sm = std::max(max_ctas_per_sm, meta.num_ctas_per_sm);
    }
  }
  int32_t sm_count = llm_kernels::utils::GetSMCount();
  int64_t total_ctas = static_cast<int64_t>(max_ctas_per_sm) * sm_count;
  ws_.kernel.tma_size = RoundUp(total_ctas * 128, 256);

  ws_.softplus_sqrt_size = RoundUp(softplus_sqrt_workspace_size_, 256);

  ws_.total_size = ws_.indexed_align[0].size + ws_.indexed_align[1].size + ws_.dispatch.size +
                   ws_.gating.topk_weights_size + ws_.gating.topk_ids_size + ws_.contig.expert_layout_size +
                   ws_.contig.rank_ctr_size + ws_.contig.src_pair_size + ws_.contig.pair_to_row_size +
                   std::max(ws_.cache.gemm1_size, ws_.cache.gemm2_size) + ws_.fp4.packed_src_size +
                   ws_.fp4.sf_src_size + ws_.fp4.packed1_size + ws_.fp4.sf1_size + ws_.fp4.packed2_size +
                   ws_.fp4.sf2_size + ws_.kernel.locks_size + ws_.kernel.tma_size + ws_.softplus_sqrt_size;

  KLLM_LOG_DEBUG << fmt::format("Rank[{}] Request {} for HummingGroupedWfp4A4MoeLayer", rank_, ws_.total_size);
  return ws_.total_size;
}

Status HummingGroupedWfp4A4MoeLayer::Preprocess(const LayerCreateInfo& layer_info,
                                               const RuntimeConfig& runtime_config) {
  // Reuse profile_iters_/warmup_iters_ read in Init() to avoid inconsistent
  // reads of QUANT_PROFILE.
  if (profile_iters_ == 0) {
    KLLM_LOG_DEBUG << "QUANT_PROFILE==0, skipping humming profiling";
    return Status();
  }

  static std::mutex g_mtx;  // process-level serialization, mirrors cutlass
  std::lock_guard<std::mutex> guard(g_mtx);

  const int dt = static_cast<int>(humming_compute_dtype_);
  const int gt = static_cast<int>(GetGemmType());
  const int64_t E = params_.expert_num_per_node;
  HummingMoeSearchCache file_cache;
  auto search_or_load = [&](int index, int64_t n, int64_t k, int64_t top_k, int64_t mult, const char* tag) {
    const auto candidates = GetEligibleCandidates(n, k, E);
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
        .measurement_policy = require_single_k_slice_ ? (runtime_config.parallel_basic_config.moe_tensor_para_size > 1
                                                             ? "sm120-w4a4-indexed-tp-single-k-v2"
                                                             : "sm120-w4a4-indexed-single-k-v2")
                                                      : "sm120-w4a4-median-v1",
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
  search_or_load(0, params_.expert_inter_size * 2, params_.expert_hidden_size,
                 GetGemmType() == llm_kernels::nvidia::humming::GemmType::INDEXED ? params_.expert_topk : 1,
                 params_.expert_topk, "GEMM1");
  search_or_load(1, params_.expert_hidden_size, params_.expert_inter_size, 1, params_.expert_topk, "GEMM2");
  return Status();
}

torch::Tensor HummingGroupedWfp4A4MoeLayer::MakeDummyTopkIds(int64_t num_pairs, int64_t top_k, int64_t num_experts,
                                                           int64_t ep_size) {
  // Random uniform sampling with fixed seed + EP -1 modeling — identical to
  // the W4A8 layer's helper (see its docs there).
  std::mt19937 rng(42);
  std::uniform_int_distribution<int32_t> dist(0, static_cast<int32_t>(num_experts - 1));
  std::vector<int32_t> host_ids(num_pairs);
  if (ep_size <= 1) {
    for (int64_t i = 0; i < num_pairs; ++i) {
      host_ids[i] = dist(rng);
    }
  } else {
    std::bernoulli_distribution nonlocal_dist(static_cast<double>(ep_size - 1) / static_cast<double>(ep_size));
    for (int64_t i = 0; i < num_pairs; ++i) {
      host_ids[i] = nonlocal_dist(rng) ? -1 : dist(rng);
    }
  }
  auto cpu_opts = torch::TensorOptions().dtype(torch::kInt32);
  auto gpu_opts = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);
  return torch::from_blob(host_ids.data(), {num_pairs}, cpu_opts).to(gpu_opts);
}

HummingGroupedWfp4A4MoeLayer::ProfWeights HummingGroupedWfp4A4MoeLayer::PrepareDummyWeights(int64_t size_n,
                                                                                          int64_t size_k,
                                                                                          int64_t num_experts,
                                                                                          cudaStream_t stream) {
  using namespace llm_kernels::nvidia::humming;

  auto opt_u8 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8);
  auto opt_i32 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);

  // Generate raw FP4 weights: random [0, 256); scales: safe E8M0 range.
  torch::Tensor b_raw = torch::empty({num_experts, size_n, size_k / 2}, opt_u8).random_(0, 256);
  torch::Tensor b_scale_raw = torch::empty({num_experts, size_n, size_k / 32}, opt_u8).random_(119, 123);

  ProfWeights out;
  // W4A4 (MX recipe): no process_mxfp4_w4a8_weight / global_scale — both
  // sides are symmetric per-32 E8M0. repack -> [E, K/64, N*8] uint32;
  // process_scales(FP4) -> [E, K/128, N] uint32 (MXMMA packed BS).
  out.b = torch::empty({num_experts, size_k / 64, size_n * 8}, opt_i32);
  repack_weight_wgmma(stream, b_raw.data_ptr(), out.b.data_ptr(), num_experts, size_n, size_k,
                      humming_compute_dtype_);
  out.b_scale = torch::empty({num_experts, size_k / 128, size_n}, opt_i32);
  process_scales(stream, b_scale_raw.data_ptr(), out.b_scale.data_ptr(), num_experts, size_n, size_k, 32,
                 humming_compute_dtype_);
  cudaStreamSynchronize(stream);
  return out;
}

// --- Deduplicated helpers ---

std::vector<const HummingGroupedWfp4A4MoeLayer::Meta*> HummingGroupedWfp4A4MoeLayer::GetEligibleCandidates(
    int64_t size_n, int64_t size_k, int64_t num_experts) const {
  auto candidates = GetHummingKernelCandidates(size_n, size_k, humming_compute_dtype_, GetGemmType(), num_experts);
  if (require_single_k_slice_) {
    // Stream-K's >3-slice epilogue atomically sums rounded BF16 partials in
    // arrival order. Small differences can change the following FP4 activation
    // quantization. Keep each local K reduction inside one CTA instead.
    candidates.erase(
        std::remove_if(candidates.begin(), candidates.end(), [](const Meta* meta) { return meta->use_stream_k; }),
        candidates.end());
  }
  return candidates;
}

HummingGroupedWfp4A4MoeLayer::GemmMetaSelection HummingGroupedWfp4A4MoeLayer::SelectGemmMeta(int64_t size_n,
                                                                                          int64_t size_k,
                                                                                          int64_t size_m) const {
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
    const llm_kernels::nvidia::humming::KernelMeta* heuristic_meta = nullptr;
    sel.block_m = llm_kernels::nvidia::humming::get_kernel_block_m(
        size_m, size_n, size_k, GetGemmType(), humming_compute_dtype_, &heuristic_meta, params_.expert_num_per_node);
    sel.meta = heuristic_meta;
    sel.required_block_m = (heuristic_meta != nullptr) ? 0 : sel.block_m;
  }
  if (require_single_k_slice_ && (!sel.meta || sel.meta->use_stream_k)) {
    const auto candidates = GetEligibleCandidates(size_n, size_k, params_.expert_num_per_node);
    // No profiling (QUANT_PROFILE=0), a missing bucket or a legacy heuristic
    // must obey the same correctness constraint as the offline search.
    const auto fallback = std::find_if(candidates.begin(), candidates.end(), [size_m](const Meta* meta) {
      return meta->min_shape_m <= size_m && size_m <= meta->max_shape_m;
    });
    KLLM_CHECK_WITH_INFO(fallback != candidates.end(), "No single-K indexed W4A4 kernel for this local shape");
    sel = {*fallback, (*fallback)->block_m, 0};
  }
  return sel;
}

const llm_kernels::nvidia::humming::KernelMeta* HummingGroupedWfp4A4MoeLayer::ProfileSingleGemm(
    int64_t size_m, int64_t size_n, int64_t size_k, int64_t num_experts, int64_t top_k, size_t warmup,
    size_t profile_iters, cudaStream_t stream, const ProfWeights& weights) {
  using namespace llm_kernels::nvidia::humming;

  // size_m is the flat pair count; top_k describes the indexed source rows.
  // Candidates are pre-filtered by (N, K, gemm_type, dtype); skip those
  // whose max_shape_m < size_m.
  std::vector<const KernelMeta*> candidates = GetEligibleCandidates(size_n, size_k, num_experts);
  candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                  [size_m](const KernelMeta* m) { return m->max_shape_m < size_m; }),
                   candidates.end());
  if (candidates.empty()) return nullptr;

  if (profile_iters <= 0 || num_experts <= 0 || size_m <= 0 || size_n <= 0 || size_k <= 0) {
    return nullptr;
  }

  // Set torch stream to our compute stream so torch ops run on the right stream
  c10::cuda::CUDAStreamGuard stream_guard(
      at::cuda::getStreamFromExternal(stream, at::cuda::getCurrentCUDAStream().device_index()));

  auto opt_u8 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8);
  auto opt_i32 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);

  void* b_ptr = weights.b.data_ptr();
  void* b_scale_ptr = weights.b_scale.data_ptr();

  // --- Build the contiguous layout from the dummy pair distribution with
  // the production count/scan kernel, so the profiled segmentation (and its
  // align-4 padding) matches the real workload.
  torch::Tensor topk_ids_buf = MakeDummyTopkIds(size_m, params_.expert_topk, num_experts,
                                                static_cast<int64_t>(using_deepep_ ? 1 : global_expert_para_size_));
  torch::Tensor expert_layout = torch::empty({num_experts + 1}, opt_i32);
  torch::Tensor rank_ctr = torch::empty({num_experts}, opt_i32);
  InvokeHummingMoeCountScan(topk_ids_buf.data_ptr<int32_t>(), expert_layout.data_ptr<int32_t>(),
                            rank_ctr.data_ptr<int32_t>(), size_m, num_experts, stream);
  cudaStreamSynchronize(stream);
  std::vector<int32_t> host_layout(num_experts + 1);
  cudaMemcpy(host_layout.data(), expert_layout.data_ptr(), (num_experts + 1) * sizeof(int32_t),
             cudaMemcpyDeviceToHost);
  const int64_t total_m = host_layout[num_experts];
  if (total_m == 0) return nullptr;
  int active_experts = 0;
  for (int e = 0; e < num_experts; ++e) active_experts += host_layout[e + 1] > host_layout[e];
  KLLM_LOG_DEBUG << fmt::format("Rank[{}] W4A4 profile M={} active_experts={}", rank_, size_m, active_experts);

  // --- Dummy activation + output buffers.
  // A: zeros [total_m, K/2] uint8. AS: 0x7F (e8m0 1.0) in the m_major layout
  // [K/128 words, align4(total_m)] uint32. C: [total_m, N] bf16.
  const bool indexed = GetGemmType() == GemmType::INDEXED;
  const int64_t a_rows = indexed ? size_m / top_k : total_m;
  const int64_t c_rows = indexed ? size_m : total_m;
  torch::Tensor a_buf = torch::zeros({a_rows * size_k / 2}, opt_u8);
  torch::Tensor as_buf = torch::full({(size_k / 128) * Align4(a_rows) * 4}, 127, opt_u8);
  torch::Tensor c_buf = torch::empty({c_rows * size_n * 2}, opt_u8);

  // locks and workspace — sized for max num_ctas_per_sm among candidates
  int max_ctas_per_sm = 2;  // FP4
  for (const auto* m : candidates) {
    max_ctas_per_sm = std::max(max_ctas_per_sm, m->num_ctas_per_sm);
  }
  int32_t sm_count = llm_kernels::utils::GetSMCount();
  int64_t locks_count = get_locks_size(size_m, size_n, size_k, humming_compute_dtype_);
  int64_t total_ctas = static_cast<int64_t>(max_ctas_per_sm) * sm_count;
  int64_t workspace_size = RoundUp(total_ctas * 128, 256);
  torch::Tensor locks_buf = torch::zeros({locks_count}, opt_i32);
  torch::Tensor workspace_buf = torch::empty({workspace_size}, opt_u8);
  cudaStreamSynchronize(stream);

  void* a_ptr = a_buf.data_ptr();
  void* as_ptr = as_buf.data_ptr();
  void* c_ptr = c_buf.data_ptr();
  int32_t* locks_ptr = locks_buf.data_ptr<int32_t>();
  void* workspace_ptr = workspace_buf.data_ptr();
  const int32_t* expert_layout_ptr = expert_layout.data_ptr<int32_t>();

  const KernelMeta* best_meta = nullptr;
  float best_latency = std::numeric_limits<float>::max();

  for (const auto* meta : candidates) {
    // Skip if actual tiles < num_ctas (stream-K deadlock). Exact m_blocks
    // from the host copy of expert_layout.
    int64_t num_ctas = static_cast<int64_t>(meta->num_ctas_per_sm) * sm_count;
    int64_t num_m_blocks = 0;
    for (int64_t e = 0; e < num_experts; ++e) {
      int64_t tokens = host_layout[e + 1] - host_layout[e];
      num_m_blocks += (tokens + meta->block_m - 1) / meta->block_m;
    }
    int64_t num_n_blocks = size_n / meta->block_n;
    int64_t actual_tiles = num_m_blocks * num_n_blocks;
    if (meta->use_stream_k && actual_tiles < num_ctas) continue;

    torch::Tensor sorted, expert_ids, padded, cumsum;
    if (indexed) {
      const int64_t capacity = size_m + num_experts * (meta->block_m - 1);
      sorted = torch::empty({capacity}, opt_i32);
      expert_ids = torch::empty({(capacity + meta->block_m - 1) / meta->block_m}, opt_i32);
      padded = torch::empty({1}, opt_i32);
      cumsum = torch::empty({num_experts + 1}, opt_i32);
      llm_kernels::nvidia::InvokeSglMoeAlignBlockSize<int32_t, true>(
          topk_ids_buf.data_ptr<int32_t>(), sorted.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),
          padded.data_ptr<int32_t>(), capacity, num_experts, meta->block_m, size_m, cumsum.data_ptr<int32_t>(), stream);
    }

    auto launch_fn = [&]() {
      // Zero locks before each launch (prevent stale lock deadlock)
      cudaMemsetAsync(locks_ptr, 0, locks_count * sizeof(int32_t), stream);
      launch_kernel(meta, a_ptr, b_ptr, c_ptr, as_ptr, b_scale_ptr, nullptr, nullptr, nullptr,
                    indexed ? sorted.data_ptr<int32_t>() : nullptr, indexed ? expert_ids.data_ptr<int32_t>() : nullptr,
                    indexed ? padded.data_ptr<int32_t>() : nullptr, indexed ? nullptr : expert_layout_ptr, locks_ptr,
                    workspace_ptr, a_rows, size_n, size_k, num_experts, indexed ? top_k : 1, false, stream);
    };

    float latency_ms = MeasureHummingMedian(launch_fn, stream, static_cast<int>(warmup),
                                             static_cast<int>(profile_iters));

    if (latency_ms < best_latency) {
      best_latency = latency_ms;
      best_meta = meta;
    }
  }

  return best_meta;
}

HummingMoeSearchStatus::ProfiledSchedule HummingGroupedWfp4A4MoeLayer::ProfileAllBuckets(
    int64_t n, int64_t k, int64_t e, int64_t top_k, size_t warmup, size_t profile_iters, int64_t size_m_multiplier,
    int shard_rank, int shard_world_size) {
  using llm_kernels::nvidia::humming::FormatKernelMeta;
  HummingMoeSearchStatus::ProfiledSchedule result;
  cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();

  const auto& kBuckets = humming_search_internal::kSearchBuckets;
  int num_buckets = static_cast<int>(kBuckets.size());

  KLLM_LOG_INFO << fmt::format("Rank[{}] HummingGroupedWfp4A4MoeLayer profiling bucket shard {}/{} for N={} K={}",
                               rank_, shard_rank, shard_world_size, n, k);

  // Prepare dummy weights once — repack/process is expensive and only depends
  // on (N, K, E, dtype).
  ProfWeights weights = PrepareDummyWeights(n, k, e, stream);

  for (int bucket_index = 0; bucket_index < num_buckets; ++bucket_index) {
    if (shard_rank >= 0 &&
        humming_search_internal::GetBucketOwner(bucket_index, num_buckets, shard_world_size) != shard_rank) {
      continue;
    }
    const int64_t bucket = kBuckets[bucket_index];
    result.attempted_buckets.push_back(bucket);
    int64_t rep_m = bucket * size_m_multiplier;

    // Tiered profile iters (mirrors the W4A8 layer).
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
    KLLM_LOG_INFO << fmt::format("Rank[{}] HummingGroupedWfp4A4MoeLayer rep_m={} done best={} iter={}", rank_, rep_m,
                                 (best != nullptr) ? FormatKernelMeta(*best) : std::string("none"), iter);
  }
  return result;
}

void HummingGroupedWfp4A4MoeLayer::FlushPerfStats(size_t iterations) {
  if (perf_stats_ == nullptr || !defer_perf_flush_) {
    return;
  }
  // Single sync for the whole benchmark loop — the last Forward's MulSumEnd
  // event is guaranteed complete after this.
  cudaEventSynchronize(events_[static_cast<int>(Evt::MulSumEnd)]);

  // Read the LAST iteration's per-phase elapsed times, then scale by
  // `iterations` to maintain the "perf_stats fields are accumulated sums".
  float scale = static_cast<float>(iterations);
  perf_stats_->gating_time_ms = ElapsedMs(Evt::GateStart, Evt::GateEnd) * scale;
  perf_stats_->align_time_ms = ElapsedMs(Evt::Align1Start, Evt::Align1End) * scale;
  perf_stats_->quant_time_ms =
      (ElapsedMs(Evt::Quant1Start, Evt::Quant1End) + ElapsedMs(Evt::Quant2Start, Evt::Quant2End)) * scale;
  perf_stats_->gemm1_time_ms = ElapsedMs(Evt::Gemm1Start, Evt::Gemm1End) * scale;
  perf_stats_->silu_time_ms = ElapsedMs(Evt::SiluStart, Evt::SiluEnd) * scale;
  perf_stats_->gemm2_time_ms = ElapsedMs(Evt::Gemm2Start, Evt::Gemm2End) * scale;
  perf_stats_->mulsum_time_ms = ElapsedMs(Evt::MulSumStart, Evt::MulSumEnd) * scale;
}

void HummingGroupedWfp4A4MoeLayer::RunLocalTokens(void* hidden_states_ptr, void* output_ptr, size_t total_tokens,
                                                  const Tensor* w1, const Tensor* w2, const Meta* forced1,
                                                  const Meta* forced2, bool do_profile) {
  const size_t hidden_size = params_.expert_hidden_size;
  void* w1_ptr = w1->GetPtr<void>();
  void* w2_ptr = w2->GetPtr<void>();
  void* w1_scales = w1->weight_scales ? w1->weight_scales->GetPtr<void>() : nullptr;
  void* w2_scales = w2->weight_scales ? w2->weight_scales->GetPtr<void>() : nullptr;
  if (total_tokens == 0) return;
  cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();

  void* curr_topk_ids = ws_.gating.topk_ids;
  void* curr_topk_weights = ws_.gating.topk_weights;

  const int64_t E = static_cast<int64_t>(params_.expert_num_per_node);
  const int64_t topk = static_cast<int64_t>(params_.expert_topk);
  const int64_t numel = static_cast<int64_t>(total_tokens) * topk;
  const int64_t size_n_w1 = static_cast<int64_t>(params_.expert_inter_size) * 2;
  const int64_t size_k_w1 = static_cast<int64_t>(hidden_size);
  const int64_t size_n_w2 = static_cast<int64_t>(hidden_size);
  const int64_t size_k_w2 = static_cast<int64_t>(params_.expert_inter_size);
  // Fixed 4-aligned upper bound on the contiguous row count: every
  // NON-EMPTY expert's segment is padded to 4, so total_m <= numel +
  // 3*min(E, numel). Passed to the GEMM as size_m: the vendored scheduler
  // (source version 2) derives every expert's token count from
  // expert_layout on device, so the exact total never has to come back to
  // the host — the whole Forward stays launch-async. The m_major sf
  // buffers use this same value as their row stride, and the
  // gather/scatter grid sizes are bounded by it.
  const int64_t max_total_m = Align4(numel + 3 * std::min(E, numel));

  auto sel1 = SelectGemmMeta(size_n_w1, size_k_w1, numel);
  auto sel2 = SelectGemmMeta(size_n_w2, size_k_w2, numel);
  if (forced1) {
    sel1.meta = forced1;
    sel1.block_m = forced1->block_m;
    sel1.required_block_m = 0;
  }
    if (forced2) {
      sel2.meta = forced2;
      sel2.block_m = forced2->block_m;
      sel2.required_block_m = 0;
    }
    if (do_profile) RecordEvent(Evt::Align1Start, stream);
    InvokeHummingMoeBuildLayout(reinterpret_cast<const int32_t*>(curr_topk_ids), ws_.contig.expert_layout,
                                ws_.contig.rank_ctr, ws_.contig.src_pair, numel, E, max_total_m,
                                std::max(sel1.block_m, sel2.block_m), stream);
    InvokeHummingMoeAssignPairs(reinterpret_cast<const int32_t*>(curr_topk_ids), ws_.contig.rank_ctr,
                                ws_.contig.src_pair, ws_.contig.pair_to_row, numel, E, stream);
    if (do_profile) RecordEvent(Evt::Align1End, stream);

    // Quantize selected token rows straight into GROUPED_CONTIGUOUS order.
    // Keep the m-major stride fixed, but touch only active rows + one tail tile.
    if (do_profile) RecordEvent(Evt::Quant1Start, stream);
    if (quantize_selected_rows_) {
      InvokeHummingMoeFp4QuantContiguous(reinterpret_cast<const __nv_bfloat16*>(hidden_states_ptr), ws_.fp4.packed1,
          ws_.fp4.sf1, size_k_w1, max_total_m, false, 0.f, ws_.contig.expert_layout + E,
          ws_.contig.src_pair, topk, sel1.block_m, stream);
    } else {
      InvokeHummingMoeFp4Quant(reinterpret_cast<const __nv_bfloat16*>(hidden_states_ptr), ws_.fp4.packed_src,
          ws_.fp4.sf_src, size_k_w1, total_tokens, false, 0.f, nullptr, nullptr, stream);
      InvokeHummingMoeGatherFp4Padded(ws_.fp4.packed_src, ws_.fp4.packed1, ws_.fp4.sf_src, ws_.fp4.sf1,
          ws_.contig.src_pair, ws_.contig.expert_layout + E, topk, size_k_w1, Align4(total_tokens), max_total_m,
          sel1.block_m, stream);
    }
    if (do_profile) RecordEvent(Evt::Quant1End, stream);

    if (do_profile) {
      perf_stats_->last_moe_block_size_1 = sel1.block_m;
      perf_stats_->last_moe_block_size_2 = sel2.block_m;
    }

    // ----- GEMM 1: packed1 × w1 → gemm1_output [*, inter*2] -----
    cudaMemsetAsync(ws_.kernel.locks, 0, ws_.kernel.locks_size, stream);
    if (do_profile) {
      RecordEvent(Evt::Gemm1Start, stream);
      perf_stats_->last_gemm1_meta = sel1.meta;
    }

    llm_kernels::nvidia::humming::humming_moe_gemm(
        ws_.fp4.packed1,           // a (packed e2m1, contiguous rows)
        w1_ptr,                    // b (MXMMA repack [E, K/64, N*8] uint32)
        ws_.cache.gemm1_output,    // c
        ws_.fp4.sf1,               // a_scale (m_major mx-pack, stride max_total_m)
        w1_scales,                 // b_scale (MXMMA packed [E, K/128, N] uint32)
        nullptr,                   // global_scale (MX recipe: none)
        nullptr,                   // b_zero_point
        nullptr,                   // bias
        nullptr,                   // sorted_ids (GROUPED_CONTIGUOUS)
        nullptr,                   // expert_ids
        nullptr,                   // num_tokens_padded
        ws_.contig.expert_layout,  // expert_layout (source of per-expert rows)
        nullptr,                   // topk_weights (applied by MulSum)
        ws_.kernel.locks,          // locks
        ws_.kernel.tma_descriptors,  // workspace
        llm_kernels::nvidia::humming::GemmType::GROUPED_CONTIGUOUS, humming_compute_dtype_,
        max_total_m,                 // size_m (fixed upper bound; scheduler uses expert_layout)
        size_n_w1,                   // size_n
        size_k_w1,                   // size_k
        E,                           // num_experts
        1,                           // top_k = 1 (rows already expanded)
        32,                          // group_size
        stream,
        sel1.required_block_m,  // >0 falls back to block_m search when no meta
        sel1.meta);             // forced_meta (profiled/selected, or nullptr)

    if (do_profile) RecordEvent(Evt::Gemm1End, stream);

    // Fused activation and quantization; skip unused and align-4 padding
    // rows without a device-to-host row-count transfer.
    if (do_profile) RecordEvent(Evt::SiluStart, stream);
    InvokeHummingMoeFp4QuantContiguous(reinterpret_cast<const __nv_bfloat16*>(ws_.cache.gemm1_output), ws_.fp4.packed2,
                            ws_.fp4.sf2, params_.expert_inter_size, max_total_m, true, params_.swiglu_limit,
                            ws_.contig.expert_layout + E, ws_.contig.src_pair, 1, sel2.block_m, stream);
    if (do_profile) RecordEvent(Evt::SiluEnd, stream);

    // ----- GEMM 2: packed2 × w2 → gemm2_output [*, hidden] -----
    cudaMemsetAsync(ws_.kernel.locks, 0, ws_.kernel.locks_size, stream);
    if (do_profile) {
      RecordEvent(Evt::Quant2Start, stream);
      RecordEvent(Evt::Quant2End, stream);
      RecordEvent(Evt::Gemm2Start, stream);
      perf_stats_->last_gemm2_meta = sel2.meta;
    }

    llm_kernels::nvidia::humming::humming_moe_gemm(
        ws_.fp4.packed2,            // a
        w2_ptr,                     // b
        ws_.cache.gemm2_output,     // c
        ws_.fp4.sf2,                // a_scale (stride max_total_m)
        w2_scales,                  // b_scale
        nullptr,                    // global_scale
        nullptr,                    // b_zero_point
        nullptr,                    // bias
        nullptr,                    // sorted_ids
        nullptr,                    // expert_ids
        nullptr,                    // num_tokens_padded
        ws_.contig.expert_layout,   // expert_layout (same layout as GEMM1)
        nullptr,                    // topk_weights
        ws_.kernel.locks,           // locks
        ws_.kernel.tma_descriptors,  // workspace
        llm_kernels::nvidia::humming::GemmType::GROUPED_CONTIGUOUS, humming_compute_dtype_,
        max_total_m,                // size_m (fixed upper bound)
        size_n_w2,                  // size_n
        size_k_w2,                  // size_k
        E,                          // num_experts
        1,                          // top_k = 1
        32,                         // group_size
        stream,
        sel2.required_block_m, sel2.meta);

    if (do_profile) RecordEvent(Evt::Gemm2End, stream);

    // Reduce directly from contiguous rows, using the inverse permutation
    // produced alongside src_pair. Non-local EP pairs have inverse row -1.
    if (do_profile) RecordEvent(Evt::MulSumStart, stream);
    InvokeHummingFp4MoeMulSum(reinterpret_cast<const __nv_bfloat16*>(ws_.cache.gemm2_output),
                             reinterpret_cast<const float*>(curr_topk_weights), ws_.contig.pair_to_row,
                             reinterpret_cast<__nv_bfloat16*>(output_ptr), total_tokens, topk, hidden_size, stream);
    if (do_profile) RecordEvent(Evt::MulSumEnd, stream);

    // Per-Forward flush: sync + read elapsed times. When defer_perf_flush_ is
    // true (test mode), skip this — the test driver calls FlushPerfStats.
    if (do_profile && !defer_perf_flush_) {
      cudaEventSynchronize(events_[static_cast<int>(Evt::MulSumEnd)]);
      perf_stats_->gating_time_ms += ElapsedMs(Evt::GateStart, Evt::GateEnd);
      perf_stats_->align_time_ms += ElapsedMs(Evt::Align1Start, Evt::Align1End);
      perf_stats_->quant_time_ms +=
          ElapsedMs(Evt::Quant1Start, Evt::Quant1End) + ElapsedMs(Evt::Quant2Start, Evt::Quant2End);
      perf_stats_->gemm1_time_ms += ElapsedMs(Evt::Gemm1Start, Evt::Gemm1End);
      perf_stats_->silu_time_ms += ElapsedMs(Evt::SiluStart, Evt::SiluEnd);
      perf_stats_->gemm2_time_ms += ElapsedMs(Evt::Gemm2Start, Evt::Gemm2End);
      perf_stats_->mulsum_time_ms += ElapsedMs(Evt::MulSumStart, Evt::MulSumEnd);
    }
}

template <typename T>
Status HummingGroupedWfp4A4MoeLayer::ForwardT(const Tensor* hidden_states, const Tensor* gating_output,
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

    ws_.dispatch.base = p;
    p += ws_.dispatch.size;
    ws_.gating.topk_weights = p;
    p += ws_.gating.topk_weights_size;
    ws_.gating.topk_ids = p;
    p += ws_.gating.topk_ids_size;
    ws_.contig.expert_layout = reinterpret_cast<int32_t*>(p);
    p += ws_.contig.expert_layout_size;
    ws_.contig.rank_ctr = reinterpret_cast<int32_t*>(p);
    p += ws_.contig.rank_ctr_size;
    ws_.contig.src_pair = reinterpret_cast<int32_t*>(p);
    p += ws_.contig.src_pair_size;
    ws_.contig.pair_to_row = reinterpret_cast<int32_t*>(p);
    p += ws_.contig.pair_to_row_size;
    for (auto& align : ws_.indexed_align) {
      align.base = p;
      p += align.size;
    }
    ws_.cache.gemm1_output = p;
    ws_.cache.gemm2_output = p;  // shares gemm1 memory (non-overlapping lifetimes)
    p += std::max(ws_.cache.gemm1_size, ws_.cache.gemm2_size);
    ws_.fp4.packed_src = p;
    p += ws_.fp4.packed_src_size;
    ws_.fp4.sf_src = p;
    p += ws_.fp4.sf_src_size;
    ws_.fp4.packed1 = p;
    p += ws_.fp4.packed1_size;
    ws_.fp4.sf1 = p;
    p += ws_.fp4.sf1_size;
    ws_.fp4.packed2 = p;
    p += ws_.fp4.packed2_size;
    ws_.fp4.sf2 = p;
    p += ws_.fp4.sf2_size;
    ws_.kernel.locks = reinterpret_cast<int32_t*>(p);
    p += ws_.kernel.locks_size;
    ws_.kernel.tma_descriptors = p;
    p += ws_.kernel.tma_size;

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
  STATUS_CHECK_RETURN(
      ExecuteTopkSoftplusSqrt<T>(hidden_states, gating_output, eplb_map, workspace, e_score_bias, input_ids, exec_ctx));
  if (do_profile) {
    cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
    RecordEvent(Evt::GateEnd, stream);
  }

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

  // Get weight pointers
  void* w1_ptr = w1->GetPtr<void>();
  void* w2_ptr = w2->GetPtr<void>();
  auto RunLocalTokens = [&](void* input, void* result, size_t tokens, const Meta* first, const Meta* second) {
    this->RunLocalTokens(input, result, tokens, w1, w2, first, second, do_profile);
  };

  auto ProcessTokens = [&](void* input, void* result, size_t tokens) {
    RunLocalTokens(input, result, tokens, static_cast<const llm_kernels::nvidia::humming::KernelMeta*>(nullptr),
                   static_cast<const llm_kernels::nvidia::humming::KernelMeta*>(nullptr));
  };

  if (using_deepep_) {
    // LCOV_EXCL_START
    const size_t dispatch_num_tokens = workspace->shape[0];
    if (dispatch_num_tokens > 0) {
      // Dispatch already returns local expert IDs and owns a separate recv buffer.
      ProcessTokens(ws_.dispatch.base, workspace->GetPtr<void>(), dispatch_num_tokens);
    }
    std::vector<Tensor> combine_outputs = {*output};
    STATUS_CHECK_RETURN(Combine({*workspace}, combine_outputs));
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
Status HummingGroupedWfp4A4MoeLayer::ExecuteTopkSoftplusSqrt(const Tensor* hidden_states, const Tensor* gating_output,
                                                           const Tensor* eplb_map, Tensor* workspace,
                                                           const Tensor* e_score_bias, const Tensor* input_ids,
                                                           const LayerExecContext& exec_ctx) {
  const size_t num_tokens = hidden_states->shape[0];

  // aux1: input_ids (hash) or correction_bias; aux2: tid2eid (hash only).
  const Tensor* aux1_ptr = nullptr;
  const Tensor* aux2_ptr = nullptr;
  if (use_hash_) {
    KLLM_CHECK_WITH_INFO(input_ids != nullptr,
                         "HummingGroupedWfp4A4MoeLayer: hash path requires input_ids and e_score_bias (tid2eid)");
    aux1_ptr = input_ids;     // input_ids
    aux2_ptr = e_score_bias;  // tid2eid
  } else if (params_.use_e_score_correction_bias) {
    aux1_ptr = e_score_bias;  // correction_bias
    if (exec_ctx.vl_correction_bias != nullptr) {
      aux2_ptr = input_ids;  // choose text/VL correction bias per token
    }
  }

  Tensor topk_weights_tensor(gating_output->location, TYPE_FP32, {num_tokens, static_cast<size_t>(params_.expert_topk)},
                             ws_.gating.topk_weights);
  Tensor topk_ids_tensor(gating_output->location, TYPE_INT32, {num_tokens, static_cast<size_t>(params_.expert_topk)},
                         ws_.gating.topk_ids);
  Status status =
      topk_softplus_sqrt_layer_->Forward(gating_output, &topk_weights_tensor, &topk_ids_tensor, aux1_ptr, aux2_ptr,
                                        exec_ctx);
  if (!status.OK()) {
    KLLM_LOG_ERROR << "HummingGroupedWfp4A4MoeLayer::ExecuteTopkSoftplusSqrt ERROR: forward failed";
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
    Tensor dispatch_tensor(workspace_buffer_->location, inter_data_type_,
                           {dispatch_recv_capacity_rows_, params_.expert_hidden_size}, ws_.dispatch.base);
    // DeepEP normal writes the recv tensor into output slot 1.
    std::vector<Tensor> deepep_output_tensors = {dispatch_tensor, dispatch_tensor};
    STATUS_CHECK_RETURN(Dispatch(deepep_input_tensors, deepep_output_tensors));
    STATUS_CHECK_RETURN(CheckDispatchRecvRows(deepep_output_tensors[1].shape[0], params_.layer_idx));
    topk_ids_tensor.shape[0] = deepep_output_tensors[1].shape[0];
    topk_weights_tensor.shape[0] = deepep_output_tensors[1].shape[0];
    workspace->shape = deepep_output_tensors[1].shape;
    // LCOV_EXCL_STOP
  }

  return Status();
}

Status HummingGroupedWfp4A4MoeLayer::Dispatch(const std::vector<Tensor>& input_tensors,
                                            std::vector<Tensor>& output_tensors) {
  return expert_parallel_manager_->Dispatch(input_tensors, output_tensors, context_->device->GetPrimaryComputeStream());
}

Status HummingGroupedWfp4A4MoeLayer::Combine(const std::vector<Tensor>& input_tensors,
                                           std::vector<Tensor>& output_tensors) {
  return expert_parallel_manager_->Combine(input_tensors, output_tensors, context_->device->GetPrimaryComputeStream());
}

Status HummingGroupedWfp4A4MoeLayer::DumpEplbData(Tensor& topk_ids) {
  topk_ids.SaveToNpyFile(
      fmt::format("{}/layer_{}/topk_ids_{}_{}.npy", eplb_dump_path_, params_.layer_idx, eplb_dump_step_, rank_));
  eplb_dump_step_ += 1;
  return Status();
}

Status HummingGroupedWfp4A4MoeLayer::Forward(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1,
                                           const Tensor* w2, const Tensor* eplb_map, Tensor* output,
                                           Tensor* workspace, const Tensor* e_score_bias, const Tensor* input_ids,
                                           const LayerExecContext& exec_ctx) {
  // ExpertMap launches a CUDA grid even when the pair count is zero. Keep the
  // ordinary EP empty batch out of routing; DeepEP still needs its collective.
  if (hidden_states->shape[0] == 0 && !using_deepep_) {
    output->shape = hidden_states->shape;
    output->dtype = hidden_states->dtype;
    return Status();
  }
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, hidden_states, gating_output, w1, w2, eplb_map, output, workspace,
                      e_score_bias, input_ids, exec_ctx);
}

}  // namespace ksana_llm
