/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/nvidia/mhc_kernel_wrapper.h"

#include "kernels/nvidia/triton_args.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "utils/singleton.h"

namespace ksana_llm {

void InvokeMhcPreBigFuse(void* gemm_out_mul, void* gemm_out_sqrsum, void* mhc_scale, void* mhc_base, void* residual,
                         void* post_mix, void* comb_mix, void* layer_input, int num_tokens, int hidden_size,
                         float rms_eps, float mhc_pre_eps, float mhc_sinkhorn_eps, float mhc_post_mult_value,
                         int sinkhorn_repeat, int n_splits, int mhc_mult, cudaStream_t stream) {
  // TileLang lowers `T.prim_func` params in alphabetical order; mirror that.
  auto args = TritonArgs(&comb_mix, &gemm_out_mul, &gemm_out_sqrsum, &layer_input, &mhc_base, &mhc_scale, &post_mix,
                         &residual, &num_tokens);
  std::unordered_map<std::string, std::string> map = {{"hidden_size", ConvertToString(hidden_size)},
                                                      {"rms_eps", ConvertToString(rms_eps)},
                                                      {"mhc_pre_eps", ConvertToString(mhc_pre_eps)},
                                                      {"mhc_sinkhorn_eps", ConvertToString(mhc_sinkhorn_eps)},
                                                      {"mhc_post_mult_value", ConvertToString(mhc_post_mult_value)},
                                                      {"sinkhorn_repeat", ConvertToString(sinkhorn_repeat)},
                                                      {"n_splits", ConvertToString(n_splits)},
                                                      {"mhc_mult", ConvertToString(mhc_mult)}};
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("mhc_pre_big_fuse_kernel", args.data(), map, num_tokens,
                                                              1, 1, stream, /*allow_pdl=*/true, 96, 1, 1);
}

void InvokeMhcPreBigFuseWithNorm(void* gemm_out_mul, void* gemm_out_sqrsum, void* mhc_scale, void* mhc_base,
                                 void* residual, void* norm_weight, void* post_mix, void* comb_mix, void* layer_input,
                                 int num_tokens, int hidden_size, float rms_eps, float mhc_pre_eps,
                                 float mhc_sinkhorn_eps, float mhc_post_mult_value, int sinkhorn_repeat, int n_splits,
                                 int mhc_mult, cudaStream_t stream) {
  // TileLang lowers `T.prim_func` params in alphabetical order; mirror that.
  auto args = TritonArgs(&comb_mix, &gemm_out_mul, &gemm_out_sqrsum, &layer_input, &mhc_base, &mhc_scale, &norm_weight,
                         &post_mix, &residual, &num_tokens);
  std::unordered_map<std::string, std::string> map = {{"hidden_size", ConvertToString(hidden_size)},
                                                      {"rms_eps", ConvertToString(rms_eps)},
                                                      {"mhc_pre_eps", ConvertToString(mhc_pre_eps)},
                                                      {"mhc_sinkhorn_eps", ConvertToString(mhc_sinkhorn_eps)},
                                                      {"mhc_post_mult_value", ConvertToString(mhc_post_mult_value)},
                                                      {"sinkhorn_repeat", ConvertToString(sinkhorn_repeat)},
                                                      {"n_splits", ConvertToString(n_splits)},
                                                      {"mhc_mult", ConvertToString(mhc_mult)}};
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("mhc_pre_big_fuse_with_norm_kernel", args.data(), map,
                                                              num_tokens, 1, 1, stream, /*allow_pdl=*/true, 96, 1, 1);
}

void InvokeMhcHeadBigFuse(void* gemm_out_mul, void* gemm_out_sqrsum, void* mhc_scale, void* mhc_base, void* residual,
                          void* layer_input, int num_tokens, int hidden_size, float rms_eps, float mhc_pre_eps,
                          int n_splits, int mhc_mult, cudaStream_t stream) {
  // TileLang lowers `T.prim_func` params in alphabetical order; mirror that.
  auto args = TritonArgs(&gemm_out_mul, &gemm_out_sqrsum, &layer_input, &mhc_base, &mhc_scale, &residual, &num_tokens);
  std::unordered_map<std::string, std::string> map = {{"hidden_size", ConvertToString(hidden_size)},
                                                      {"rms_eps", ConvertToString(rms_eps)},
                                                      {"mhc_pre_eps", ConvertToString(mhc_pre_eps)},
                                                      {"n_splits", ConvertToString(n_splits)},
                                                      {"mhc_mult", ConvertToString(mhc_mult)}};
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("mhc_head_big_fuse_kernel", args.data(), map, num_tokens,
                                                              1, 1, stream, /*allow_pdl=*/true, 64, 1, 1);
}

void InvokeMhcReduceSinkhorn(void* gemm_out_mul, void* gemm_out_sqrsum, void* mhc_scale, void* mhc_base, void* pre_mix,
                             void* post_mix, void* comb_mix, int num_tokens, int hidden_size, float rms_eps,
                             float mhc_pre_eps, float mhc_sinkhorn_eps, float mhc_post_mult_value, int sinkhorn_repeat,
                             int n_splits, int mhc_mult, cudaStream_t stream) {
  // TileLang lowers `T.prim_func` params in alphabetical order; mirror that.
  auto args =
      TritonArgs(&comb_mix, &gemm_out_mul, &gemm_out_sqrsum, &mhc_base, &mhc_scale, &post_mix, &pre_mix, &num_tokens);
  std::unordered_map<std::string, std::string> map = {{"hidden_size", ConvertToString(hidden_size)},
                                                      {"rms_eps", ConvertToString(rms_eps)},
                                                      {"mhc_pre_eps", ConvertToString(mhc_pre_eps)},
                                                      {"mhc_sinkhorn_eps", ConvertToString(mhc_sinkhorn_eps)},
                                                      {"mhc_post_mult_value", ConvertToString(mhc_post_mult_value)},
                                                      {"sinkhorn_repeat", ConvertToString(sinkhorn_repeat)},
                                                      {"n_splits", ConvertToString(n_splits)},
                                                      {"mhc_mult", ConvertToString(mhc_mult)}};
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("mhc_reduce_sinkhorn_kernel", args.data(), map,
                                                              num_tokens, 1, 1, stream, /*allow_pdl=*/true, 32, 1, 1);
}

void InvokeMhcApplyPre(void* pre_mix, void* residual, void* layer_input, int num_tokens, int hidden_size, int mhc_mult,
                       cudaStream_t stream) {
  // TileLang lowers `T.prim_func` params in alphabetical order; mirror that.
  auto args = TritonArgs(&layer_input, &pre_mix, &residual, &num_tokens);
  std::unordered_map<std::string, std::string> map = {{"hidden_size", ConvertToString(hidden_size)},
                                                      {"mhc_mult", ConvertToString(mhc_mult)}};
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("mhc_apply_pre_kernel", args.data(), map, num_tokens, 1,
                                                              1, stream, /*allow_pdl=*/true, 64, 1, 1);
}

void InvokeMhcApplyPreWithNorm(void* pre_mix, void* residual, void* norm_weight, void* layer_input, int num_tokens,
                               int hidden_size, float norm_eps, int mhc_mult, cudaStream_t stream) {
  // TileLang lowers `T.prim_func` params in alphabetical order; mirror that.
  auto args = TritonArgs(&layer_input, &norm_weight, &pre_mix, &residual, &num_tokens);
  std::unordered_map<std::string, std::string> map = {{"hidden_size", ConvertToString(hidden_size)},
                                                      {"norm_eps", ConvertToString(norm_eps)},
                                                      {"mhc_mult", ConvertToString(mhc_mult)}};
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("mhc_apply_pre_with_norm_kernel", args.data(), map,
                                                              num_tokens, 1, 1, stream, /*allow_pdl=*/true, 64, 1, 1);
}

}  // namespace ksana_llm
