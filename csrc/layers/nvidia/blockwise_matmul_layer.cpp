/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#ifdef ENABLE_FP8
#  include "layers/blockwise_matmul_layer.h"

#  include <c10/cuda/CUDACachingAllocator.h>
#  include <fmt/ranges.h>

#  include <mutex>
#  include <unordered_set>

#  include "csrc/kernels/nvidia/bmm_fp8_prequant/bmm_fp8_prequant_kernels.h"
#  include "kernels/nvidia/kernel_wrapper.h"
#  include "profiler/timer.h"
#  include "utils/singleton.h"
#  include "utils/utils.h"

namespace ksana_llm {

Status BlockwiseMatMulLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                  std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_FAILURE(BaseLayer::Init(parameters, runtime_config, context, rank));

  size_t parameter_index = 0;
  max_m_ = std::any_cast<size_t>(parameters[parameter_index++]);
  n_ = std::any_cast<size_t>(parameters[parameter_index++]);
  k_ = std::any_cast<size_t>(parameters[parameter_index++]);
  block_size_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  weight_ = std::any_cast<Tensor>(parameters[parameter_index++]);
  if (parameters.size() >= parameter_index + 2) {
    skip_quant_ = std::any_cast<const bool>(parameters[parameter_index++]);
    swiglu_limit_ = std::any_cast<float>(parameters[parameter_index++]);
  }

  KLLM_CHECK_WITH_INFO(max_m_ % kAlignSize_ == 0,
                       fmt::format("max_m {} is not aligned to {}, please set it to a multiple of {}", max_m_,
                                   kAlignSize_, kAlignSize_));

  // The TRT-LLM wrapper is Hopper-only. The independent DeepSeek bridge also
  // supports SM120; block-32 weights must not be gated by the TRT-LLM build.
  constexpr bool kDeepGemmCompiled = (ENABLE_DEEPGEMM != 0);
  constexpr bool kBridgeDeepGemmCompiled = (ENABLE_DEEPSEEK_DEEPGEMM != 0);
  const bool use_deepgemm = inter_data_type_ == DataType::TYPE_BF16 && std::getenv("DISABLE_DEEPGEMM") == nullptr;
  deepgemm_enabled_ = kDeepGemmCompiled && use_deepgemm;
  bridge_deepgemm_enabled_ = kBridgeDeepGemmCompiled && use_deepgemm;
  if (deepgemm_enabled_) {
    trtllm_deepgemm_wrapper_ = std::make_shared<llm_kernels::nvidia::DeepGEMMWrapper>(rank);
  }
  if (bridge_deepgemm_enabled_) {
    bridge_deepgemm_wrapper_ = ksana_llm::nvidia::DeepSeekDeepGEMMWrapper::GetInstance();
  }
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
  // SM120 consumes UE8M0 scales. Round before quantizing the activations;
  // rounding only in the bridge would change their dequantized values.
  scale_ue8m0_ = block_size_ == 32 && context_->device->ext->GetComputeCapacity() == 120;
#  endif

  if (block_size_ == 128) {
    // No DeepGEMM at block 128: fix the Cutlass fallback.
    if (!deepgemm_enabled_) {
      SetGemmType(BlockwiseMatMulLayer::Fp8GemmType::Cutlass);
    }
  } else {
    // Non-128 blocks are forced onto the patched official DeepGEMM bridge.
    KLLM_CHECK_WITH_INFO(
        (block_size_ == 32) && bridge_deepgemm_enabled_ && (k_ % 32 == 0) && (n_ % 8 == 0),
        fmt::format("BlockwiseMatMulLayer: block size {} requires the patched DeepGEMM bridge kernel: block 32 with "
                    "bf16 compute type (got {}), ENABLE_DEEPSEEK_DEEPGEMM and no DISABLE_DEEPGEMM, "
                    "K % 32 == 0 (got K={}) and N % 8 == 0 (got N={})",
                    block_size_, GetTypeString(inter_data_type_), k_, n_));
    // Forced routing: no per-shape search, every m goes to the bridge kernel.
    SetGemmType(BlockwiseMatMulLayer::Fp8GemmType::BridgeDeepGemm);
  }

  KLLM_LOG_INFO << fmt::format("Rank[{}] BlockwiseMatMulLayer Init done, n={}, k={}", rank_, n_, k_);
  return Status();
}

size_t BlockwiseMatMulLayer::GetWorkspaceSize() { DISPATCH_BY_3_DTYPE(inter_data_type_, GetWorkspaceSizeT); }

template <typename T>
size_t BlockwiseMatMulLayer::GetCachedCutlassBufferSize() {
  auto cache = Singleton<std::unordered_map<std::string, size_t>>::GetInstance();
  std::string key = fmt::format("{}_{}", k_, n_);
  auto it = cache->find(key);
  if (it != cache->end()) {
    KLLM_LOG_DEBUG << fmt::format("Rank[{}] Using cached cutlass buffer size: {}", rank_, it->second);
    return it->second;
  }

  KLLM_LOG_DEBUG << fmt::format("Rank[{}] Computing cutlass buffer size for max_m={}, k={}, n={}", rank_, max_m_, k_,
                                n_);
  size_t cutlass_buffer_size = 0;
  for (size_t m = kAlignSize_; m <= max_m_; m += kAlignSize_) {
    cutlass_buffer_size = std::max(cutlass_buffer_size, InvokeGetBlockGemmWorkspaceSize<T>(m, k_, n_));
  }
  (*cache)[key] = cutlass_buffer_size;
  KLLM_LOG_DEBUG << fmt::format("Rank[{}] Cached cutlass buffer size: {}", rank_, cutlass_buffer_size);
  return cutlass_buffer_size;
}

Status BlockwiseMatMulLayer::Preprocess(const LayerCreateInfo& layer_info, const RuntimeConfig& runtime_config) {
  if (gemm_type_ == BlockwiseMatMulLayer::Fp8GemmType::BridgeDeepGemm) {
    // Block-32 skips the profiling search; pre-build the bridge kernels instead.
    // SM120 block-32 weights are static: pack their UE8M0 scales once and
    // reuse the immutable layout in every Forward.
    if (scale_ue8m0_) {
      packed_weight_scales_ = bridge_deepgemm_wrapper_->PrepareSm120Fp8BlockWeightScales(
          weight_.weight_scales->GetPtr<void>(), n_, k_, block_size_,
          context_->device->GetPrimaryComputeStream().Get());
    }
    BuildBridgeDeepGemmKernel();
    return Status();
  }
  if (gemm_type_ != BlockwiseMatMulLayer::Fp8GemmType::Dynamic) {
    // Init already fixed the routing; nothing to search.
    return Status();
  }

  const auto start_time = ProfileTimer::GetCurrentTimeInMs();
  const size_t kPerfIters = GetEnvAsPositiveInt("QUANT_PROFILE", 20);
  if (kPerfIters == 0) {
    // QUANT_PROFILE=0 requests no profiling: keep the search-free backends.
    // (blockwise_matmul_layer_test relies on SetGemmType overrides after this.)
    SetGemmType(BlockwiseMatMulLayer::Fp8GemmType::Cutlass);
    return Status();
  }
  const size_t kWarmupIters = std::max(1UL, kPerfIters / 2);

  static std::mutex g_mtx;
  std::lock_guard<std::mutex> guard(g_mtx);

  auto sel_cache = Singleton<std::unordered_map<std::string, GemmTuningResult>>::GetInstance();
  std::string sel_key = fmt::format("{}_{}_{}_{}", static_cast<int>(inter_data_type_), max_m_, k_, n_);
  auto sel_it = sel_cache->find(sel_key);
  if (sel_it != sel_cache->end()) {
    search_cache_ = sel_it->second;
    KLLM_LOG_DEBUG << fmt::format("Reusing Profile BlockwiseMatMulLayer in rank:{}, ({},{},{},{})", rank_,
                                  inter_data_type_, max_m_, k_, n_);
    SetGemmType(BlockwiseMatMulLayer::Fp8GemmType::Dynamic);
    return Status();
  }

  // Generate random input for profiling
  auto input = torch::randn({static_cast<int64_t>(max_m_), static_cast<int64_t>(k_)},
                            torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16));
  Tensor output_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_m_, n_});
  Tensor input_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_m_, k_},
                      static_cast<void*>(input.data_ptr<torch::BFloat16>()));

  // ===== Phase 1: threshold-based search for DeepGemm / SwapAB vs Cutlass =====
  // Strategy (validated in upstream):
  //   1. Start from m=kAlignSize_, increase step size adaptively
  //   2. For each m, measure Cutlass, DeepGemm, DeepGemmSwapAB
  //   3. Early termination: stop when Cutlass beats both DeepGEMM variants
  //   4. deepgemm_max_m_threshold = largest m where DeepGEMM is better
  //   5. swap_ab_max_m_thresholds: per-64-block threshold for SwapAB vs DeepGemm
  {
    auto profile_phase1_m = [&](size_t m) -> std::tuple<float, float, float> {
      input_tensor.shape = {m, k_};
      std::vector<Tensor> input_tensors = {input_tensor, weight_};
      std::vector<Tensor> output_tensors = {output_tensor};

      auto time_one = [&](Fp8GemmType type) -> float {
        SetGemmType(type);
        return MeasureCudaExecutionTime([&] { this->Forward(&input_tensor, &weight_, &output_tensor); },
                                        context_->device->GetPrimaryComputeStream().Get(), kWarmupIters, kPerfIters);
      };

      float ct = time_one(Fp8GemmType::Cutlass);
      float dt = time_one(Fp8GemmType::DeepGemm);
      float st = time_one(Fp8GemmType::DeepGemmSwapAB);
      return {ct, dt, st};
    };

    size_t m = kAlignSize_;
    while (m <= max_m_) {
      auto [cutlass_time, deepgemm_time, swap_ab_time] = profile_phase1_m(m);

      if (std::min(deepgemm_time, swap_ab_time) < cutlass_time) {
        search_cache_.deepgemm_max_m_threshold = m;
      } else {
        break;
      }
      if (m <= kPhase1StepThreshold_) {
        if ((m - kAlignSize_) / kWgmmaBlockM_ == search_cache_.swap_ab_max_m_thresholds.size()) {
          search_cache_.swap_ab_max_m_thresholds.push_back((m - kAlignSize_) / kWgmmaBlockM_ * kWgmmaBlockM_);
        }
        if (swap_ab_time < deepgemm_time) {
          search_cache_.swap_ab_max_m_thresholds.back() = m;
        }
      }

      m += m < kPhase1StepThreshold_ ? std::min(m, kPhase1Step_) : m;
    }
  }

  // ===== Phase 2: point-based search for Cutlass vs BridgeDeepGemm =====
  // From deepgemm_max_m_threshold to max_m_, profile only Cutlass vs BridgeDeepGemm.
  // Step: 512 for m < 8192, 1024 for m >= 8192.
  {
    size_t phase2_start;
    if (search_cache_.deepgemm_max_m_threshold == 0) {
      phase2_start = kAlignSize_;
    } else {
      size_t step =
          (search_cache_.deepgemm_max_m_threshold < kPhase2StepThreshold_) ? kPhase2StepSmall_ : kPhase2StepLarge_;
      phase2_start = ((search_cache_.deepgemm_max_m_threshold / step) + 1) * step;
    }

    auto profile_phase2_m = [&](size_t m) -> Fp8GemmType {
      input_tensor.shape = {m, k_};
      std::vector<Tensor> input_tensors = {input_tensor, weight_};
      std::vector<Tensor> output_tensors = {output_tensor};

      auto time_one = [&](Fp8GemmType type) -> float {
        SetGemmType(type);
        return MeasureCudaExecutionTime([&] { this->Forward(&input_tensor, &weight_, &output_tensor); },
                                        context_->device->GetPrimaryComputeStream().Get(), kWarmupIters, kPerfIters);
      };

      float ct = time_one(Fp8GemmType::Cutlass);
      float bt = time_one(Fp8GemmType::BridgeDeepGemm);
      return ct < bt ? Fp8GemmType::Cutlass : Fp8GemmType::BridgeDeepGemm;
    };

    for (size_t m = phase2_start; m <= max_m_;) {
      search_cache_.phase2_keys.push_back(m);
      search_cache_.phase2_types.push_back(profile_phase2_m(m));
      m += (m < kPhase2StepThreshold_) ? kPhase2StepSmall_ : kPhase2StepLarge_;
    }
  }

  // Cache the search results
  (*sel_cache)[sel_key] = search_cache_;

  std::vector<int32_t> types_int(search_cache_.phase2_types.size());
  for (size_t i = 0; i < search_cache_.phase2_types.size(); ++i)
    types_int[i] = static_cast<int32_t>(search_cache_.phase2_types[i]);
  KLLM_LOG_INFO << fmt::format(
      "Rank[{}] BlockwiseMatMulLayer search: threshold={}, swap_ab_thresholds={}, phase2_points={}, phase2_types={}, "
      "cost: {} ms",
      rank_, search_cache_.deepgemm_max_m_threshold, search_cache_.swap_ab_max_m_thresholds, search_cache_.phase2_keys,
      types_int, ProfileTimer::GetCurrentTimeInMs() - start_time);

  BuildDeepGemmKernels();
  SetGemmType(BlockwiseMatMulLayer::Fp8GemmType::Dynamic);
  return Status();
}

void BlockwiseMatMulLayer::BuildDeepGemmKernels() {
  if (!deepgemm_enabled_) {
    return;
  }

  const auto start_time = ProfileTimer::GetCurrentTimeInMs();

  // Build kernel
  static std::mutex g_mtx;
  std::lock_guard<std::mutex> guard(g_mtx);

  static_assert(kWgmmaBlockM_ % kAlignSize_ == 0);
  for (size_t begin_m = kAlignSize_; begin_m <= search_cache_.deepgemm_max_m_threshold; begin_m += kWgmmaBlockM_) {
    const size_t swap_ab_max_m_threshold =
        begin_m > search_cache_.swap_ab_max_m_thresholds.back()
            ? begin_m - kAlignSize_
            : search_cache_.swap_ab_max_m_thresholds[(begin_m - kAlignSize_) / kWgmmaBlockM_];
    // Build SwapAB kernel
    for (size_t m = begin_m; m <= swap_ab_max_m_threshold; m += kAlignSize_) {
      trtllm_deepgemm_wrapper_->BuildGemmSwapABKernel(m, n_, k_);
    }
    // Build regular kernel
    for (size_t m = swap_ab_max_m_threshold + kAlignSize_;
         m < begin_m + kWgmmaBlockM_ && m <= search_cache_.deepgemm_max_m_threshold; m += kAlignSize_) {
      trtllm_deepgemm_wrapper_->BuildGemmKernel(m, n_, k_);
    }
  }

  KLLM_LOG_INFO << fmt::format("Rank[{}] BlockwiseMatMulLayer BuildDeepGemmKernels cost time: {} ms", rank_,
                               ProfileTimer::GetCurrentTimeInMs() - start_time);
}

void BlockwiseMatMulLayer::EnablePitchedRowOutput(int output_outer_stride) {
  KLLM_CHECK_WITH_INFO(skip_quant_, "A pitched grouped output requires a pre-quantized activation");
  KLLM_CHECK_WITH_INFO(!scale_ue8m0_, "A pitched grouped output does not support SM120 UE8M0 scales");
  KLLM_CHECK_WITH_INFO(inter_data_type_ == DataType::TYPE_BF16,
                       "A pitched grouped output requires the bf16 DeepGEMM bridge output");
  KLLM_CHECK_WITH_INFO(output_outer_stride >= static_cast<int>(n_),
                       fmt::format("Pitched grouped output stride {} is narrower than N {}", output_outer_stride, n_));
  KLLM_CHECK_WITH_INFO(
      (static_cast<size_t>(output_outer_stride) * 2) % 16 == 0,
      fmt::format("Pitched grouped output stride {} must keep bf16 rows 16-byte aligned", output_outer_stride));
  output_outer_stride_ = output_outer_stride;
  real_row_output_ = true;
}

void BlockwiseMatMulLayer::BuildBridgeDeepGemmKernel() {
  if (!bridge_deepgemm_enabled_) {
    return;
  }

  const auto start_time = ProfileTimer::GetCurrentTimeInMs();

  // Build kernel
  static std::mutex g_mtx;
  std::lock_guard<std::mutex> guard(g_mtx);

  static std::unordered_set<std::string> built_shapes;
  if (!built_shapes.insert(fmt::format("{}_{}_{}_{}", rank_, block_size_, n_, k_)).second) {
    return;
  }

  cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
  // The bridge bakes N/K into the cubin ("nk" specialization) but the tile config
  // (block_m/block_n) still varies with m: the heuristic winner only flips at
  // m = 16, 32 (candidate set changes) and at multiples of kWgmmaBlockM_ (block
  // count flips, see DeepGEMM heuristics/sm90.hpp). Probe one m per region; repeat
  // configs hit the JIT cache.
  for (size_t m : {size_t(16), size_t(32)}) {
    if (m > max_m_) {
      break;
    }
    bridge_deepgemm_wrapper_->BuildFp8BlockGemmKernel(m, n_, k_, block_size_, stream);
  }
  for (size_t m = kWgmmaBlockM_; m <= max_m_; m += kWgmmaBlockM_) {
    bridge_deepgemm_wrapper_->BuildFp8BlockGemmKernel(m, n_, k_, block_size_, stream);
  }
  // 循环按递增值 m 为新 (n, k) 编译 JIT kernel 时，每次都会向 PyTorch caching
  // allocator 申请互不复用尺寸的临时输出缓冲区；编完即归还驱动，避免逐层累积数 GB 死缓存。
  c10::cuda::CUDACachingAllocator::emptyCache();

  KLLM_LOG_INFO << fmt::format("Rank[{}] BlockwiseMatMulLayer BuildBridgeDeepGemmKernel cost time: {} ms", rank_,
                               ProfileTimer::GetCurrentTimeInMs() - start_time);
}

void BlockwiseMatMulLayer::SetGemmType(BlockwiseMatMulLayer::Fp8GemmType gemm_type) { gemm_type_ = gemm_type; }

BlockwiseMatMulLayer::Fp8GemmType BlockwiseMatMulLayer::PickGemmType(size_t m) {
  if (gemm_type_ != BlockwiseMatMulLayer::Fp8GemmType::Dynamic) {
    return gemm_type_;
  }
  const size_t aligned_m = RoundUp(m, kAlignSize_);

  // Phase 1: small m — DeepGemm variants (threshold-based from search)
  if (aligned_m <= search_cache_.deepgemm_max_m_threshold) {
    if (aligned_m > search_cache_.swap_ab_max_m_thresholds.back() ||
        aligned_m > search_cache_.swap_ab_max_m_thresholds[(aligned_m - kAlignSize_) / kWgmmaBlockM_]) {
      return Fp8GemmType::DeepGemm;
    }
    return Fp8GemmType::DeepGemmSwapAB;
  }

  // Phase 2: large m — point-based from search (Cutlass vs BridgeDeepGemm)
  auto it = std::lower_bound(search_cache_.phase2_keys.begin(), search_cache_.phase2_keys.end(), aligned_m);
  if (it != search_cache_.phase2_keys.end()) {
    return search_cache_.phase2_types[it - search_cache_.phase2_keys.begin()];
  }
  return BlockwiseMatMulLayer::Fp8GemmType::Cutlass;
}

template <typename T>
size_t BlockwiseMatMulLayer::GetWorkspaceSizeT() {
  size_t input_size = max_m_ * k_ * GetTypeSize(TYPE_FP8_E4M3);
  size_t scale_size = max_m_ * DivRoundUp(k_, block_size_) * GetTypeSize(TYPE_FP32);
  input_buffer_size_ = input_size + scale_size;
  if (block_size_ == 32) {
    // The bridge JIT-compiles and caches its own kernels; no extra workspace
    // beyond the quant buffers is needed.
    workspace_size_ = input_buffer_size_;
  } else {
    cutlass_gemm_workspace_size_ = GetCachedCutlassBufferSize<T>();
    workspace_size_ = input_buffer_size_ + cutlass_gemm_workspace_size_;
  }
  KLLM_LOG_DEBUG << fmt::format("Rank[{}] Request {} for BlockwiseMatMulLayer", rank_, workspace_size_);
  return workspace_size_;
}

template <typename T>
Status BlockwiseMatMulLayer::ForwardT(const Tensor& input, const Tensor& weight, Tensor& output,
                                      const LayerExecContext& exec_ctx) {
  if (workspace_size_ > workspace_buffer_->GetTotalBytes()) {
    KLLM_THROW(fmt::format("workspace size {} > buffer size {}", workspace_size_, workspace_buffer_->GetTotalBytes()));
  }
  const bool group_major_input = input.shape.size() == 3 && input.outer_stride != 0;
  const size_t m = input.shape[group_major_input ? 1 : 0];
  const size_t k = group_major_input ? input.shape[0] * input.shape[2] : input.shape[1];
  KLLM_CHECK_WITH_INFO(!group_major_input || (SupportsGroupMajorInput() && input.dtype == TYPE_BF16 && k == k_ &&
                                              input.shape[2] % 32 == 0 && input.outer_stride % input.shape[2] == 0 &&
                                              input.outer_stride / input.shape[2] >= m),
                       "Group-major input requires a BF16 block-32 Linear and a valid [G, T, N] outer stride");
  BlockwiseMatMulLayer::Fp8GemmType gemm_type = PickGemmType(m);
  const size_t cur_m = RoundUp(m, kAlignSize_);
  T* a = static_cast<T*>(input.GetPtr<void>());
  void* a_q = workspace_buffer_->GetPtr<void>();
  void* a_s = a_q + GetTypeSize(TYPE_FP8_E4M3) * cur_m * k_;

  cudaStream_t compute_stream = GetComputeStream(exec_ctx);
  if (!skip_quant_) {
    if (group_major_input) {
      const auto src = reinterpret_cast<uintptr_t>(a);
      const auto dst = reinterpret_cast<uintptr_t>(a_q);
      const size_t src_bytes = ((input.shape[0] - 1) * input.outer_stride + m * input.shape[2]) * sizeof(T);
      const size_t quant_bytes = cur_m * k_ + cur_m * (k_ / block_size_) * sizeof(float);
      KLLM_CHECK_WITH_INFO(src >= dst + quant_bytes || src + src_bytes <= dst,
                           "Group-major input overlaps the Linear quantization workspace");
      llm_kernels::nvidia::InvokeBmmGroupedOutputQuantFp8E4m3(
          a, a_q, a_s, static_cast<int>(m), static_cast<int>(cur_m), static_cast<int>(input.shape[0]),
          static_cast<int>(input.shape[2]), static_cast<int>(input.outer_stride / input.shape[2]), compute_stream);
    } else {
      InvokePerTokenGroupQuantFp8E4m3<T>(a, a_q, a_s, cur_m, k_, /*is_column_major*/ true, compute_stream, block_size_,
                                         PerTokenGroupQuantFusionParams{
                                             .fuse_silu_mul = (k == 2 * k_),
                                             .scale_ue8m0 = scale_ue8m0_,
                                             .swiglu_limit = swiglu_limit_,
                                         });
    }
  }

  void* b = weight.GetPtr<void>();
  void* b_s = weight.weight_scales->GetPtr<void>();
  void* out = output.GetPtr<void>();

  // A decode-TP weight can be a zero-copy column shard of a wider checkpoint tensor, whose rows keep
  // the checkpoint pitch. Only the DeepGEMM bridge reads a pitch; every other backend would silently
  // consume the shard as if it were tightly packed.
  const int b_outer_stride = static_cast<int>(weight.outer_stride);
  const int b_s_outer_stride =
      weight.weight_scales != nullptr ? static_cast<int>(weight.weight_scales->outer_stride) : 0;
  if (b_outer_stride != 0 || b_s_outer_stride != 0 || real_row_output_) {
    KLLM_CHECK_WITH_INFO(gemm_type == BlockwiseMatMulLayer::Fp8GemmType::BridgeDeepGemm,
                         fmt::format("A strided (zero-copy sharded) weight or a pitched grouped output needs the "
                                     "DeepGEMM bridge kernel, got gemm type {} for n={}, k={}",
                                     static_cast<int>(gemm_type), n_, k_));
  }

  // A grouped output only stores the `m` real rows, but the quantized activation keeps the
  // RoundUp(m, 4) row count: DeepGEMM's scale TMA descriptor derives its row pitch as
  // align(m, 4), so the two must stay in lock-step (the pre-quant kernel zero-fills the tail).
  const int gemm_m = real_row_output_ ? static_cast<int>(m) : static_cast<int>(cur_m);
  const int a_s_pitch = real_row_output_ ? static_cast<int>(cur_m) : 0;

  switch (gemm_type) {
    case BlockwiseMatMulLayer::Fp8GemmType::DeepGemmSwapAB:
      trtllm_deepgemm_wrapper_->GemmSwapAB(a_q, a_s, b, b_s, out, cur_m, n_, k_, compute_stream);
      break;
    case BlockwiseMatMulLayer::Fp8GemmType::DeepGemm:
      trtllm_deepgemm_wrapper_->Gemm(a_q, a_s, b, b_s, out, cur_m, n_, k_, compute_stream);
      break;
    case BlockwiseMatMulLayer::Fp8GemmType::Cutlass: {
      void* cutlass_buffer = workspace_buffer_->GetPtr<void>() + input_buffer_size_;
      InvokeBlockGemm<T>(a_q, static_cast<float*>(a_s), b, static_cast<float*>(b_s), out, cur_m, k_, n_, compute_stream,
                         cutlass_buffer, cutlass_gemm_workspace_size_);
      break;
    }
    case BlockwiseMatMulLayer::Fp8GemmType::BridgeDeepGemm:
      bridge_deepgemm_wrapper_->Fp8BlockGemm(a_q, a_s, b, b_s, out, gemm_m, n_, k_, compute_stream,
                                             static_cast<int>(block_size_),
                                             packed_weight_scales_.defined() ? &packed_weight_scales_ : nullptr,
                                             b_outer_stride, b_s_outer_stride, output_outer_stride_, a_s_pitch);
      break;
    default:
      KLLM_THROW(fmt::format("Invalid or unsupported gemm type: {}", static_cast<int>(gemm_type)));
      break;
  }

  output.shape = {m, n_};
  output.dtype = input.dtype;
  return Status();
}

Status BlockwiseMatMulLayer::GetQuantizedInput(size_t rows, Tensor& quantized, Tensor& scales) {
  const size_t padded_rows = RoundUp(rows, kAlignSize_);
  KLLM_CHECK_WITH_INFO(
      padded_rows <= max_m_ && workspace_buffer_ != nullptr && workspace_buffer_->GetTotalBytes() >= input_buffer_size_,
      "Blockwise quantization workspace capacity exceeded");
  auto* base = workspace_buffer_->GetPtr<uint8_t>();
  quantized = Tensor(LOCATION_DEVICE, TYPE_FP8_E4M3, {padded_rows, k_}, base);
  scales = Tensor(LOCATION_DEVICE, TYPE_FP32, {k_ / block_size_, padded_rows}, base + padded_rows * k_);
  return Status();
}

Status BlockwiseMatMulLayer::QuantizeInput(const Tensor& input, Tensor& quantized, Tensor& scales,
                                           const LayerExecContext& exec_ctx) {
  KLLM_CHECK_WITH_INFO(input.shape.size() == 2 && input.shape[1] == k_ && input.dtype == inter_data_type_,
                       "Blockwise shared quantization input must match the GEMM K and dtype");
  STATUS_CHECK_RETURN(GetQuantizedInput(input.shape[0], quantized, scales));
  if (input.shape[0] == 0) return Status();
  auto stream = GetComputeStream(exec_ctx);
#  define QUANTIZE_SHARED(T)                                                                                  \
    InvokePerTokenGroupQuantFp8E4m3<T>(input.GetPtr<void>(), quantized.GetPtr<void>(), scales.GetPtr<void>(), \
                                       quantized.shape[0], k_, true, stream, block_size_,                     \
                                       PerTokenGroupQuantFusionParams{.scale_ue8m0 = scale_ue8m0_})
  if (input.dtype == TYPE_BF16) {
    QUANTIZE_SHARED(__nv_bfloat16);
  } else if (input.dtype == TYPE_FP16) {
    QUANTIZE_SHARED(__half);
  } else {
    return Status(RET_INVALID_ARGUMENT, "Shared FP8 quantization requires BF16 or FP16");
  }
#  undef QUANTIZE_SHARED
  return Status();
}

Status BlockwiseMatMulLayer::Forward(const Tensor* input, const Tensor* weight, Tensor* output,
                                     const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *input, *weight, *output, exec_ctx);
}

}  // namespace ksana_llm
#endif
