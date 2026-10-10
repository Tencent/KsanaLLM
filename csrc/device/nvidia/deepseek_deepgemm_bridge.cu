/*
 * Copyright 2025 Tencent Inc.  All rights reserved.
 */
#include "device/nvidia/deepseek_deepgemm_bridge.h"

#if ENABLE_DEEPSEEK_DEEPGEMM
#  include <cstdlib>
#  include <mutex>
#  include <optional>

#  include "jit/compiler.hpp"
#  include "jit/device_runtime.hpp"
#  include "jit/include_parser.hpp"
#  include "jit/kernel_runtime.hpp"

#  include "csrc/utils/nvidia/jit_cache_dir.h"

#  include "jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp"
#  include "jit_kernels/impls/sm90_fp8_mqa_logits.hpp"
#  include "jit_kernels/impls/sm90_tf32_hc_prenorm_gemm.hpp"

namespace {

// Inject the default JIT cache dir for official DeepGEMM via its own DG_JIT_CACHE_DIR
// env var (no third-party source change). Only applies when unset by the user; must run
// before the first lazy Compiler construction (guaranteed by std::call_once below).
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

  const char* env_path_str = std::getenv("DEEPGEMM_INCLUDE_DIR");
  if (env_path_str == nullptr || *env_path_str == '\0') {
    deep_gemm::Compiler::prepare_init(DEEPGEMM_LIBRARY_ROOT_PATH, DEEPGEMM_CUDA_HOME);
    deep_gemm::IncludeParser::prepare_init(DEEPGEMM_LIBRARY_ROOT_PATH);
  } else {
    std::filesystem::path deepseek_deepgemm_path = std::filesystem::absolute(env_path_str);
    deepseek_deepgemm_path /= "deepseek_deep_gemm";
    deep_gemm::Compiler::prepare_init(deepseek_deepgemm_path, DEEPGEMM_CUDA_HOME);
    deep_gemm::IncludeParser::prepare_init(deepseek_deepgemm_path);
  }
  deep_gemm::KernelRuntime::prepare_init(DEEPGEMM_CUDA_HOME);
}

void InitializeRuntimeWithDevice(int num_sms) {
  // 全局初始化只执行一次
  static std::once_flag common_flag;
  std::call_once(common_flag, InitializeRuntime);

  // 设备初始化每次都执行，支持多设备场景
  deep_gemm::device_runtime->set_num_sms(num_sms);
  deep_gemm::device_runtime->set_pdl(true);
}

}  // namespace

namespace deepseek {

// 初始化 DeepGEMM 运行时环境
// 全局初始化只执行一次，设备初始化可以在不同设备上多次调用
void InitializeDeepGemm(int num_sms) { InitializeRuntimeWithDevice(num_sms); }

void FinalizeDeepGemm() { deep_gemm::device_runtime.reset(); }

void SmxxFp8MqaLogits(const torch::Tensor& q, const torch::Tensor& kv, const torch::Tensor& kv_scales,
                      const torch::Tensor& weights, const torch::Tensor& cu_seq_len_k_start,
                      const torch::Tensor& cu_seq_len_k_end, const torch::Tensor& logits, int seq_len, int seq_len_kv,
                      int max_seqlen_k, int stride_logits, int num_heads, int head_dim, int block_q, int block_kv) {
  deep_gemm::sm90_fp8_mqa_logits(q, kv, kv_scales, weights, cu_seq_len_k_start, cu_seq_len_k_end, logits,
                                 logits.scalar_type(), seq_len, seq_len_kv, max_seqlen_k, stride_logits, num_heads,
                                 head_dim, block_q, block_kv);
}

void SmxxFp8PagedMqaLogits(const torch::Tensor& q, const torch::Tensor& kv_cache, const torch::Tensor& kv_cache_scales,
                           const torch::Tensor& weights, const torch::Tensor& context_lens, const torch::Tensor& logits,
                           const torch::Tensor& block_table, const torch::Tensor& schedule_meta, int batch_size,
                           int next_n, int num_heads, int head_dim, int num_kv_blocks, int block_kv,
                           bool is_context_lens_2d, int logits_stride, int block_table_stride, int num_sms,
                           int split_kv) {
  deep_gemm::sm90_fp8_paged_mqa_logits(q, kv_cache, kv_cache_scales, weights, context_lens, logits, block_table,
                                       /*indices=*/torch::Tensor(), schedule_meta, logits.scalar_type(), batch_size,
                                       next_n, num_heads, head_dim, num_kv_blocks, block_kv, is_context_lens_2d,
                                       /*is_varlen=*/false, logits_stride, block_table_stride, num_sms, split_kv);
}

void SmxxPagedMqaLogitsMetadata(const torch::Tensor& context_lens, const torch::Tensor& schedule_metadata,
                                int batch_size, int next_n, int block_kv, int num_sms, bool is_context_lens_2d) {
  deep_gemm::sm90_paged_mqa_logits_metadata(context_lens, schedule_metadata, batch_size, next_n, block_kv, num_sms,
                                            is_context_lens_2d, /*is_varlen=*/false, /*indices_ptr=*/nullptr);
}

void Sm90Tf32HcPreNormGemm(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                           const torch::Tensor& sqr_sum, const int& m, const int& n, const int& k,
                           const int& num_splits) {
  deep_gemm::sm90_tf32_hc_prenorm_gemm(a, b, d, sqr_sum, m, n, k, num_splits);
}

void Sm90Fp8Gemm1D2D(const torch::Tensor& a, const torch::Tensor& sfa, const torch::Tensor& b, const torch::Tensor& sfb,
                     const torch::Tensor& d, const int& m, const int& n, const int& k, const std::string& compiled_dims,
                     const int sf_granularity) {
  deep_gemm::sm90_fp8_gemm_1d2d(a, sfa, b, sfb, std::nullopt, d, m, n, k, cute::UMMA::Major::K, cute::UMMA::Major::K,
                                cute::UMMA::Major::K, compiled_dims, std::nullopt, sf_granularity);
}

}  // namespace deepseek

#else   // ENABLE_DEEPSEEK_DEEPGEMM

namespace deepseek {

void InitializeDeepGemmOnce() {}
void FinalizeDeepGemm() {}
void SetDeepGemmNumSms(int) {}
void SmxxFp8MqaLogits(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                      const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, int, int, int, int, int, int,
                      int) {}
void SmxxFp8PagedMqaLogits(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                           const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, int,
                           int, int, int, int, int, int, int, int, int, int, bool, int) {}
void SmxxPagedMqaLogitsMetadata(const torch::Tensor&, const torch::Tensor&, int, int, int) {}

void Sm90Tf32HcPreNormGemm(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                           const int&, const int&, const int&, const int&) {}

void Sm90Fp8Gemm1D2D(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                     const torch::Tensor&, const int&, const int&, const int&, const std::string&, const int) {}

}  // namespace deepseek
#endif  // ENABLE_DEEPSEEK_DEEPGEMM
