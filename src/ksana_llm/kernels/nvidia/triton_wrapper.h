/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/script.h>

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "ksana_llm/utils/common_device.h"
#include "ksana_llm/utils/status.h"

namespace ksana_llm {

struct TritonKernel {
  int shm_size;
  int grid_y;
  int grid_z;
  int block_x;
  int block_y;
  int block_z;
  int num_warps;
  std::string kernel_name;
  CUmodule module;
  CUfunction kernel;
};

static thread_local std::unordered_map<std::string, std::shared_ptr<TritonKernel>> kernel_map_;

class TritonWrapper {
 public:
  TritonWrapper();
  ~TritonWrapper() = default;

  template <typename T>
  void InvokePerTokenGroupQuantFP8(void* d_data, void* d_q, void* d_s, int m, int n, bool col_major_scale,
                                   cudaStream_t stream);
  template <typename T>
  void InvokeMlaAttenStage1(void* q, void* k_buffer, void* v_buffer, float sm_scale, void* req_to_tokens,
                            void* b_seqlen, void* att_out, int tokens_num, int num_heads, int kv_lora_rank,
                            int qk_rope_head_dim, int page_size, int max_tokens, cudaStream_t stream);
  template <typename T>
  void InvokeMlaAttenStage2(void* att_stage1, void* b_seqlen, void* output, int tokens_num, int num_heads,
                            int kv_lora_rank, cudaStream_t stream);

  template <typename T>
  void InvokeFusedMoeKernel(void* a, void* b, void* c, void* a_scale, void* b_scale, void* topk_weights,
                            void* sorted_token_ids, void* expert_ids, void* num_tokens_post_padded, int n, int k,
                            int max_num_tokens_padded, int numel, int a_stride0, int a_stride1, int b_stride0,
                            int b_stride2, int b_stride1, int c_stride1, int c_stride2, int a_scale_stride0,
                            int a_scale_stride1, int b_scale_stride0, int b_scale_stride2, int b_scale_stride1,
                            int block_shape0, int block_shape1, bool mul_routed_weight, int topk, bool use_fp8_w8a8,
                            bool use_int8_w8a16, std::unordered_map<std::string, int> config, cudaStream_t stream);
  /*
    CUresult InvokeMoeAlignBlockSizeStage1(void* curr_topk_ids, int32_t* token_cnts, int num_experts, int numel,
                                           int tokens_per_thread);

    CUresult InvokeMoeAlignBlockSizeStage2(int32_t* token_cnts, int num_experts);

    CUresult InvokeMoeAlignBlockSizeStage3(int32_t* num_tokens_post_pad, int32_t* token_cnts, int32_t* cumsum,
                                           int num_experts, int block_size);

    CUresult InvokeMoeAlignBlockSizeStage4(void* topk_ids, int32_t* sorted_ids, int32_t* expert_ids, int32_t*
    token_cnts, int32_t* cumsum, int num_experts, int block_size, int numel, int tokens_per_thread);

    template <typename T>
    CUresult InvokeWeightDequant(void* input, float* scale, T* output, int m, int n, cudaStream_t stream);

    CUresult InvokeGenerateScale(void* d_data, void* d_q, void* d_s, int m, int n, bool col_major_scale,
                                 cudaStream_t stream);
  */
 private:
  std::optional<std::string> ConstructKernelName(const std::string& kernel_base_name,
                                                 const std::unordered_map<std::string, std::string>& map);

  std::optional<std::shared_ptr<TritonKernel>> LoadTritonKernelJsonFile(const std::string& file_path,
                                                                        const std::string& kernel_name);

  CUresult LoadTritonKernelFromFile(const std::string& ptx_file_path, std::shared_ptr<TritonKernel>& triton_kernel);

  void InvokeTritonKernel(const std::string& kernel_base_name, void* args[],
                          const std::unordered_map<std::string, std::string>& map, size_t grid_x, size_t grid_y,
                          size_t grid_z, cudaStream_t stream);

  std::unordered_map<std::string, std::vector<std::string>> kernel_key_map_;
};

}  // namespace ksana_llm
