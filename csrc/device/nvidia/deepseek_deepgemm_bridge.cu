/*
 * Copyright 2025 Tencent Inc.  All rights reserved.
 */
#include "device/nvidia/deepseek_deepgemm_bridge.h"

#if ENABLE_DEEPSEEK_DEEPGEMM
// gcc13 (conda) toolchain: its sysroot lacks elfutils/openssl headers; pull
// them from the gcc13 prefix explicitly (host-compiler include path).
#  include <cstdio>
#  include <cstdlib>
#  include <exception>
#  include <mutex>
#  include <optional>
#  include <string>

#if (defined(HAS_SM120) || defined(HAS_SM120A))
// vllm-project DeepGEMM fork (SM120 port). New deep_jit runtime layout.
#  include "apis/attention.hpp"
#  include "apis/gemm.hpp"
#  include "apis/hyperconnection.hpp"
#  include "runtime/jit.hpp"
#else
#  include "jit/compiler.hpp"
#  include "jit/device_runtime.hpp"
#  include "jit/include_parser.hpp"
#  include "jit/kernel_runtime.hpp"
#endif

#  include "csrc/utils/nvidia/jit_cache_dir.h"

#if !defined(HAS_SM120) && !defined(HAS_SM120A)
#  include "jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp"
#  include "jit_kernels/impls/sm90_fp8_mqa_logits.hpp"
#  include "jit_kernels/impls/sm90_tf32_hc_prenorm_gemm.hpp"

#endif
namespace {

#if (defined(HAS_SM120) || defined(HAS_SM120A))
// Inject the default JIT cache dir for DeepGEMM via its own DG_JIT_CACHE_DIR
#else
// Inject the default JIT cache dir for official DeepGEMM via its own DG_JIT_CACHE_DIR
#endif
// env var (no third-party source change). Only applies when unset by the user; must run
#if (defined(HAS_SM120) || defined(HAS_SM120A))
// before the first lazy runtime construction (guaranteed by std::call_once below).
#else
// before the first lazy Compiler construction (guaranteed by std::call_once below).
#endif
void InjectDefaultJitCacheDir() {
  const char* existing = std::getenv("DG_JIT_CACHE_DIR");
  if (existing != nullptr && *existing != '\0') {
    return;
  }

  auto cache_dir =
      std::filesystem::path(llm_kernels::nvidia::GetJitKernelCacheBaseDir()) / "official_deepgemm_kernel_files";

  std::error_code ec;
  std::filesystem::create_directories(cache_dir, ec);
  setenv("DG_JIT_CACHE_DIR", cache_dir.c_str(), /*overwrite=*/0);
}

void InitializeRuntime() {
  InjectDefaultJitCacheDir();

  // The fork's init_jit takes the library root (contains include/).
  // DEEPGEMM_LIBRARY_ROOT_PATH is exported by cmake as <src>/deep_gemm.
  const char* env_path_str = std::getenv("DEEPGEMM_INCLUDE_DIR");
  if (env_path_str == nullptr || *env_path_str == '\0') {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    deep_gemm::init_jit(DEEPGEMM_LIBRARY_ROOT_PATH);
#else
    deep_gemm::Compiler::prepare_init(DEEPGEMM_LIBRARY_ROOT_PATH, DEEPGEMM_CUDA_HOME);
    deep_gemm::IncludeParser::prepare_init(DEEPGEMM_LIBRARY_ROOT_PATH);
#endif
  } else {
    std::filesystem::path deepseek_deepgemm_path = std::filesystem::absolute(env_path_str);
    deepseek_deepgemm_path /= "deepseek_deep_gemm";
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    deep_gemm::init_jit(deepseek_deepgemm_path.string());
#else
    deep_gemm::Compiler::prepare_init(deepseek_deepgemm_path, DEEPGEMM_CUDA_HOME);
    deep_gemm::IncludeParser::prepare_init(deepseek_deepgemm_path);
#endif
  }
#if !defined(HAS_SM120) && !defined(HAS_SM120A)
  deep_gemm::KernelRuntime::prepare_init(DEEPGEMM_CUDA_HOME);
#endif
}

void InitializeRuntimeWithDevice(int num_sms) {
  // 全局初始化只执行一次
  static std::once_flag common_flag;
  std::call_once(common_flag, InitializeRuntime);

  // 设备初始化每次都执行，支持多设备场景
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  deep_gemm::runtime->set_num_sms(num_sms);
  deep_gemm::jit->default_launch_options.enable_pdl = true;
#else
  deep_gemm::device_runtime->set_num_sms(num_sms);
  deep_gemm::device_runtime->set_pdl(true);
#endif
}
#if (defined(HAS_SM120) || defined(HAS_SM120A))

int CurrentArchMajor() { return deep_gemm::jit->device.get_arch_major(); }

void CheckMqaCallerOutput(const torch::Tensor& logits, const torch::Tensor& q, int minimum_stride) {
  TORCH_CHECK(logits.scalar_type() == torch::kFloat32 || logits.scalar_type() == torch::kBFloat16,
              "MQA logits require float32 or bfloat16 output");
  TORCH_CHECK(logits.device() == q.device() && logits.dim() == 2 && logits.stride(1) == 1 &&
                  logits.stride(0) >= minimum_stride &&
                  (logits.stride(0) * logits.element_size()) % 1024 == 0,
              "MQA logits require caller-owned output with 1024-byte aligned rows");
}
#endif

}  // namespace

namespace deepseek {

// 初始化 DeepGEMM 运行时环境
// 全局初始化只执行一次，设备初始化可以在不同设备上多次调用
void InitializeDeepGemm(int num_sms) { InitializeRuntimeWithDevice(num_sms); }

#if (defined(HAS_SM120) || defined(HAS_SM120A))
void FinalizeDeepGemm() {
  // The fork's deep_jit runtime owns its lifecycle; nothing to tear down here.
}

namespace {
template <typename Fn>
auto DgCall(const char* call, Fn&& fn) -> decltype(fn()) {
  try {
    return fn();
  } catch (const std::exception& e) {
    TORCH_CHECK(false, "DeepGEMM ", call, ": ", e.what());
  }
}

}  // namespace
#else
void FinalizeDeepGemm() { deep_gemm::device_runtime.reset(); }
#endif

void SmxxFp8MqaLogits(const torch::Tensor& q, const torch::Tensor& kv, const torch::Tensor& kv_scales,
                      const torch::Tensor& weights, const torch::Tensor& cu_seq_len_k_start,
                      const torch::Tensor& cu_seq_len_k_end, const torch::Tensor& logits, int seq_len, int seq_len_kv,
                      int max_seqlen_k, int stride_logits, int num_heads, int head_dim, int block_q, int block_kv) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // SM120 writes the caller's preallocated storage directly. Keep the existing
  // non-SM120 dispatch; untouched tails retain clean_logits=false semantics.
  const int arch = CurrentArchMajor();
  if (arch != 12) {
    auto out = DgCall("SmxxFp8MqaLogits", [&] {
      return deep_gemm::attention::fp8_fp4_mqa_logits(
          std::make_tuple(q, std::nullopt), std::make_pair(kv, kv_scales), weights, cu_seq_len_k_start,
          cu_seq_len_k_end, /*clean_logits=*/false, max_seqlen_k, torch::kFloat);
    });
    logits.narrow(0, 0, seq_len).narrow(1, 0, max_seqlen_k)
        .copy_(out.narrow(0, 0, seq_len).narrow(1, 0, max_seqlen_k));
    return;
  }
  TORCH_CHECK(head_dim == 32 || head_dim == 64 || head_dim == 128, "Unsupported MQA head dimension");
  TORCH_CHECK(num_heads == 16 || num_heads == 32 || num_heads == 64, "Unsupported SM120 MQA head count");
  CheckMqaCallerOutput(logits, q, stride_logits);
  // Wrapper validation happened before narrowing: padded rows and columns remain allocated.
  DgCall("SmxxFp8MqaLogits", [&] {
    deep_gemm::sm120_mqa_logits(
        q, std::nullopt, kv, kv_scales, weights, cu_seq_len_k_start, cu_seq_len_k_end, logits,
        logits.scalar_type(), seq_len, seq_len_kv, max_seqlen_k, static_cast<int>(logits.stride(0)),
        num_heads, head_dim, 128 / num_heads, deep_gemm::sm120::kMqaBlockKv,
        /*is_mx_sf=*/false, torch::kFloat8_e4m3fn);
  });
#  else
  deep_gemm::sm90_fp8_mqa_logits(q, kv, kv_scales, weights, cu_seq_len_k_start, cu_seq_len_k_end, logits,
                                 logits.scalar_type(), seq_len, seq_len_kv, max_seqlen_k, stride_logits, num_heads,
                                 head_dim, block_q, block_kv);
#  endif
}

void SmxxFp8PagedMqaLogits(const torch::Tensor& q, const torch::Tensor& kv_cache, const torch::Tensor& kv_cache_scales,
                           const torch::Tensor& weights, const torch::Tensor& context_lens, const torch::Tensor& logits,
                           const torch::Tensor& block_table, const torch::Tensor& schedule_meta, int batch_size,
                           int next_n, int num_heads, int head_dim, int num_kv_blocks, int block_kv,
                           bool is_context_lens_2d, int logits_stride, int block_table_stride, int num_sms,
                           int split_kv) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // The caller owns fused FP8/scales storage. Construct only a non-owning value
  // view here, then dispatch directly into the preallocated logits workspace.
  const int arch = CurrentArchMajor();
  if (arch != 12) {
    auto out = DgCall("SmxxFp8PagedMqaLogits", [&] {
      return deep_gemm::attention::fp8_paged_mqa_logits(
          q, kv_cache, weights, context_lens, block_table, schedule_meta,
          /*max_context_len=*/logits_stride, /*clean_logits=*/false, /*indices=*/std::nullopt);
    });
    const int64_t rows = logits.size(0);
    const int64_t cols = std::min<int64_t>(logits.size(1), out.size(1));
    logits.narrow(0, 0, rows).narrow(1, 0, cols).copy_(out.narrow(0, 0, rows).narrow(1, 0, cols));
    return;
  }
  TORCH_CHECK(block_kv == 64 || block_kv == 128 || block_kv == 256, "Unsupported SM120 paged MQA physical page size");
  TORCH_CHECK(num_heads == 16 || num_heads == 32 || num_heads == 64, "Unsupported SM120 paged MQA head count");
  TORCH_CHECK(head_dim == 32 || head_dim == 64 || head_dim == 128, "Unsupported paged MQA head dimension");
  TORCH_CHECK(logits.size(0) >= batch_size * next_n && next_n > 0,
              "Paged MQA output must hold all query rows");
  CheckMqaCallerOutput(logits, q, logits_stride);
  const int64_t cache_stride = kv_cache.stride(0);
  TORCH_CHECK(cache_stride % sizeof(float) == 0, "Fused KV cache must align float32 scales");
  auto values = torch::from_blob(kv_cache.data_ptr(), {num_kv_blocks, block_kv, head_dim},
                                  {cache_stride, head_dim, 1}, q.options());
  DgCall("SmxxFp8PagedMqaLogits", [&] {
    // Physical pages remain distinct from the 64-token compute tile and 128-token split.
    deep_gemm::sm120_fp8_paged_mqa_logits(
        q, values, kv_cache_scales, weights, context_lens, logits, block_table, torch::Tensor(),
        schedule_meta, logits.scalar_type(), batch_size, next_n, num_heads, head_dim, num_kv_blocks,
        block_kv, is_context_lens_2d, /*is_varlen=*/false, static_cast<int>(logits.stride(0)),
        block_table_stride, num_sms, deep_gemm::sm120::kPagedSplitKv);
  });
#  else
  deep_gemm::sm90_fp8_paged_mqa_logits(q, kv_cache, kv_cache_scales, weights, context_lens, logits, block_table,
                                       /*indices=*/torch::Tensor(), schedule_meta, logits.scalar_type(), batch_size,
                                       next_n, num_heads, head_dim, num_kv_blocks, block_kv, is_context_lens_2d,
                                       /*is_varlen=*/false, logits_stride, block_table_stride, num_sms, split_kv);
#  endif
}

void SmxxPagedMqaLogitsMetadata(const torch::Tensor& context_lens, const torch::Tensor& schedule_metadata,
                                int batch_size, int next_n, int block_kv, int num_sms, bool is_context_lens_2d) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  const int arch = CurrentArchMajor();
  if (arch != 12) {
    auto meta = deep_gemm::attention::get_paged_mqa_logits_metadata(context_lens, block_kv, num_sms, std::nullopt);
    auto dst_flat = schedule_metadata.view({-1});
    TORCH_CHECK(dst_flat.numel() >= meta.numel(), "schedule_metadata buffer too small for paged MQA metadata");
    dst_flat.narrow(0, 0, meta.numel()).copy_(meta.flatten());
    return;
  }
  TORCH_CHECK(schedule_metadata.scalar_type() == torch::kInt32 && schedule_metadata.is_contiguous() &&
                  schedule_metadata.numel() >= 2 * (num_sms + 1) &&
                  schedule_metadata.device() == context_lens.device(),
              "MQA schedule metadata requires a contiguous caller-owned int32 buffer");
  TORCH_CHECK(is_context_lens_2d ? (context_lens.dim() == 2 && next_n > 0) : context_lens.dim() == 1,
              "Paged MQA schedule metadata requires rank-1 or nonempty rank-2 context lengths");
  TORCH_CHECK(block_kv == 64 || block_kv == 128 || block_kv == 256, "Unsupported SM120 KV page size");
  // Rank-1 lengths describe one query per request. The legacy wrapper passes
  // next_n=0 for this layout, but the scheduler still needs one work atom.
  // Its false layout branch reads context_lens[request] directly.
  const int effective_next_n = is_context_lens_2d ? next_n : 1;
  const int next_n_atom = effective_next_n >= 2 ? 2 : 1;
  deep_gemm::sm120_paged_mqa_logits_metadata(
      context_lens, schedule_metadata, batch_size, effective_next_n, std::min(block_kv, 64), num_sms,
      is_context_lens_2d, (effective_next_n + next_n_atom - 1) / next_n_atom, /*is_varlen=*/false, nullptr);
#else
  deep_gemm::sm90_paged_mqa_logits_metadata(context_lens, schedule_metadata, batch_size, next_n, block_kv, num_sms,
                                            is_context_lens_2d, /*is_varlen=*/false, /*indices_ptr=*/nullptr);
#endif
}

void Sm90Tf32HcPreNormGemm(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                           const torch::Tensor& sqr_sum, const int& m, const int& n, const int& k,
                           const int& num_splits) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // Unified entry: dispatches sm90/sm100/sm120 by device arch.
  //
  // The fork keys the *layout* off whether `num_splits` is engaged: with a value it
  // requires d rank-3 [num_splits, m, n] and sqr_sum rank-2 [num_splits, m]; with
  // nullopt it requires d rank-2 [m, n] and sqr_sum rank-1 [m]. The caller builds the
  // 3-D/2-D layout only when num_splits > 1 (see DeepSeekDeepGEMMWrapper::Tf32HcPreNormGemm),
  // so a single split must be passed as nullopt — passing optional(1) instead makes the
  // fork demand rank 3 for a rank-2 tensor and it aborts with `t.dim() == N`.
  // Long-context requests (m ≈ 8k) hit the num_splits == 1 case and used to kill the executor.
  DgCall("Sm90Tf32HcPreNormGemm", [&] {
    deep_gemm::hyperconnection::tf32_hc_prenorm_gemm(
        a, b, d, sqr_sum, num_splits > 1 ? std::optional<int>(num_splits) : std::nullopt);
  });
#  else
  deep_gemm::sm90_tf32_hc_prenorm_gemm(a, b, d, sqr_sum, m, n, k, num_splits);
#  endif
}

void Sm90Fp8Gemm1D2D(const torch::Tensor& a, const torch::Tensor& sfa, const torch::Tensor& b, const torch::Tensor& sfb,
#if (defined(HAS_SM120) || defined(HAS_SM120A))
                     const torch::Tensor& d, const int& m, const int& n, const int& k,
                     const std::string& compiled_dims, const int sf_granularity) {
  // Unified entry: fp8_fp4_gemm_nt dispatches by arch and scale dtype.
  DgCall("Sm90Fp8Gemm1D2D", [&] {
    if (sfb.scalar_type() == torch::kInt) {
      // Prepacked weight scales have already expanded the N-block dimension.
      // Explicit recipes also preserve the bridge's small-M AB-swap handling.
      deep_gemm::gemm::fp8_fp4_gemm_nt(
          std::make_pair(a, sfa), std::make_pair(b, sfb), d, std::nullopt, std::nullopt,
          std::make_tuple(1, sf_granularity), std::make_tuple(1, sf_granularity),
          compiled_dims, false, std::nullopt);
    } else {
      deep_gemm::gemm::fp8_fp4_gemm_nt(std::make_pair(a, sfa), std::make_pair(b, sfb), d, std::nullopt,
                                 /*recipe=*/std::make_tuple(1, sf_granularity, sf_granularity), /*recipe_a=*/std::nullopt, /*recipe_b=*/std::nullopt,
                                 compiled_dims, /*disable_ue8m0_cast=*/false, /*alpha=*/std::nullopt);
    }
  });
#  else
                     const torch::Tensor& d, const int& m, const int& n, const int& k, const std::string& compiled_dims,
                     const int sf_granularity) {
  deep_gemm::sm90_fp8_gemm_1d2d(a, sfa, b, sfb, std::nullopt, d, m, n, k, cute::UMMA::Major::K, cute::UMMA::Major::K,
                                cute::UMMA::Major::K, compiled_dims, std::nullopt, sf_granularity);
#  endif
}

void Sm90MGroupedFp8GemmMasked1D2D(const torch::Tensor& a, const torch::Tensor& sfa, const torch::Tensor& b,
                                   const torch::Tensor& sfb, const torch::Tensor& d, const torch::Tensor& masked_m,
                                   int num_groups, int m, int n, int k, int expected_m,
                                   const std::string& compiled_dims, int sf_granularity) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // The SM120 fork exposes no masked M-grouped blockwise entry point.
  TORCH_CHECK(false, "Masked M-grouped block32 FP8 GEMM is only implemented on the SM90 bridge");
#else
  deep_gemm::sm90_m_grouped_fp8_gemm_masked_1d2d(a, sfa, b, sfb, d, masked_m, num_groups, m, n, k, expected_m,
                                                cute::UMMA::Major::K, cute::UMMA::Major::K, cute::UMMA::Major::K,
                                                compiled_dims, sf_granularity);
#endif
}

torch::Tensor Sm120PrepareFp8BlockWeightScales(const torch::Tensor& scales, int n, int k, int block_size) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  return deep_gemm::layout::transform_sf_into_required_layout(
      scales, n, k, std::make_tuple(block_size, block_size), std::nullopt, std::nullopt, false);
#else
  return {};
#endif
}

}  // namespace deepseek

#else   // ENABLE_DEEPSEEK_DEEPGEMM

namespace deepseek {

void InitializeDeepGemmOnce() {}
void FinalizeDeepGemm() {}
void SetDeepGemmNumSms(int) {}
void SmxxFp8MqaLogits(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                      const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, int, int, int, int, int, int,
                      int, int) {}
void SmxxFp8PagedMqaLogits(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                           const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                           int, int, int, int, int, int, bool, int, int, int, int) {}
void SmxxPagedMqaLogitsMetadata(const torch::Tensor&, const torch::Tensor&, int, int, int, int, bool) {}

void Sm90Tf32HcPreNormGemm(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                           const int&, const int&, const int&, const int&) {}

void Sm90Fp8Gemm1D2D(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                     const torch::Tensor&, const int&, const int&, const int&, const std::string&, const int) {}

void Sm90MGroupedFp8GemmMasked1D2D(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                                   const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, int, int, int,
                                   int, int, const std::string&, int) {}

torch::Tensor Sm120PrepareFp8BlockWeightScales(const torch::Tensor&, int, int, int) { return {}; }

}  // namespace deepseek
#endif  // ENABLE_DEEPSEEK_DEEPGEMM
