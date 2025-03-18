/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/kernels/nvidia/triton_wrapper.h"

#include <filesystem>
#include <iostream>

#include <nlohmann/json.hpp>

#include "ksana_llm/utils/logger.h"
#include "ksana_llm/utils/nvidia/cuda_utils.h"
#include "ksana_llm/utils/string_utils.h"

namespace fs = std::filesystem;

namespace ksana_llm {

#define CUDA_CHECK_WITH_LOG(call)                 \
  do {                                            \
    CUresult err = call;                          \
    if (err != CUDA_SUCCESS) {                    \
      const char* errStr;                         \
      cuGetErrorString(err, &errStr);             \
      KLLM_LOG_ERROR << "CUDA Error: " << errStr; \
      exit(EXIT_FAILURE);                         \
    }                                             \
  } while (0)

inline size_t CeilDiv(size_t a, size_t b) { return (a + b - 1) / b; }

template <typename T>
inline std::string GetComputeType() {
  if (std::is_same<T, float>::value) {
    return "FP32";
  } else if (std::is_same<T, half>::value) {
    return "FP16";
  } else if (std::is_same<T, nv_bfloat16>::value) {
    return "BF16";
  } else {
    return "Unknown";
  }
}

template <typename T>
inline std::string ConvertToString(const T& value) {
  if (std::is_same<T, int>::value) {
    return std::to_string(value);
  } else if (std::is_same<T, bool>::value) {
    return value ? "True" : "False";
  } else if (std::is_same<T, size_t>::value) {
    return std::to_string(value);
  } else {
    return "Unknown";
  }
}

TritonWrapper::TritonWrapper() {
  // 初始化,声明kernel关键key的组合顺序
  kernel_key_map_["fused_moe_kernel"] = {"group_n",      "group_k",      "BLOCK_SIZE_M",      "BLOCK_SIZE_N",
                                         "BLOCK_SIZE_K", "GROUP_SIZE_M", "MUL_ROUTED_WEIGHT", "top_k",
                                         "compute_type", "use_fp8_w8a8", "use_int8_w8a16"};
  kernel_key_map_["_per_token_group_quant_fp8"] = {"compute_type", "group_size", "colmajor"};
  kernel_key_map_["_per_token_group_quant_fp8_colmajor"] = {"compute_type", "group_size", "colmajor"};

  kernel_key_map_["decode_grouped_att_m_fwd_kernel"] = {"kv_group_num", "q_head_num", "BLOCK_DMODEL", "BLOCK_DPE",
                                                        "BLOCK_DV", "BLOCK_N", "BLOCK_H", "NUM_KV_SPLITS", "PAGE_SIZE",
                                                        "Lk", "Lv", "input_type"};
  kernel_key_map_["decode_softmax_reducev_fwd_kernel"] = {"BLOCK_DV", "NUM_KV_SPLITS", "Lv", "input_type"};
}

std::optional<std::string> TritonWrapper::ConstructKernelName(const std::string& kernel_base_name,
                                                              const std::unordered_map<std::string, std::string>& map) {
  // 根据关键 key 的组合顺序,获取本地文件的文件名
  if (kernel_key_map_.find(kernel_base_name) == kernel_key_map_.end()) {
    KLLM_LOG_ERROR << fmt::format("Could not get triton kernel [{}]'s config from local file!", kernel_base_name);
    return std::nullopt;
  }
  std::string kernel_name = kernel_base_name;
  for (auto& key : kernel_key_map_[kernel_base_name]) {
    if (map.find(key) == map.end()) {
      KLLM_LOG_ERROR << fmt::format("The necessary key {} is missing from the user's input.", key);
      return std::nullopt;
    }
    kernel_name += fmt::format("_{}_{}", key, map.at(key));
  }
  return kernel_name;
}

std::optional<std::shared_ptr<TritonKernel>> TritonWrapper::LoadTritonKernelJsonFile(const std::string& file_path,
                                                                                     const std::string& kernel_name) {
  std::ifstream file(file_path);
  if (!file.is_open()) {
    KLLM_LOG_ERROR << fmt::format("File {} does not exist.", file_path);
    return std::nullopt;
  }
  nlohmann::json json_data;
  file >> json_data;
  std::shared_ptr<TritonKernel> kernel = std::make_shared<TritonKernel>();
  try {
    kernel->shm_size = json_data.at("shm_size");
  } catch (const nlohmann::json::out_of_range& e) {
    std::cout << "Error: Missing key in JSON file." << std::endl;
    return std::nullopt;
  }
  kernel->num_warps = json_data.value("num_warps", 4);
  kernel->block_x = kernel->num_warps * 32;
  kernel->block_y = 1;
  kernel->block_z = 1;
  kernel->grid_y = 1;
  kernel->grid_z = 1;
  kernel->kernel_name = kernel_name;
  return kernel;
}

CUresult TritonWrapper::LoadTritonKernelFromFile(const std::string& file_path,
                                                 std::shared_ptr<TritonKernel>& triton_kernel) {
  fs::path file_full_path = fs::absolute(fs::path(file_path));
  KLLM_LOG_INFO << fmt::format("Try to load kernel {} from {}", triton_kernel->kernel_name, file_full_path.c_str());
  CUDA_CHECK_WITH_LOG(cuModuleLoad(&triton_kernel->module, file_full_path.c_str()));
  CUDA_CHECK_WITH_LOG(
      cuModuleGetFunction(&triton_kernel->kernel, triton_kernel->module, triton_kernel->kernel_name.c_str()));
  CUDA_CHECK_WITH_LOG(cuFuncSetAttribute(triton_kernel->kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                         triton_kernel->shm_size));
  KLLM_LOG_INFO << fmt::format("Load triton kernel from {} successd.", file_full_path.c_str());
  return CUDA_SUCCESS;
}

void TritonWrapper::InvokeTritonKernel(const std::string& kernel_base_name, void* args[],
                                       const std::unordered_map<std::string, std::string>& map, size_t grid_x,
                                       size_t grid_y, size_t grid_z, cudaStream_t stream) {
  auto kernel_name = ConstructKernelName(kernel_base_name, map);
  if (!kernel_name) {
    KLLM_LOG_ERROR << fmt::format("Failed to get kernel file name.");
    return;
  }

  std::string kernel_stream_name = fmt::format("{}_Stream_{}", *kernel_name, *reinterpret_cast<int64_t*>(stream));
  std::shared_ptr<TritonKernel> kernel;
  if (kernel_map_.find(kernel_stream_name) == kernel_map_.end()) {
    std::string config_path = fmt::format("./triton_kernel_files/{}.json", *kernel_name);
    auto triton_kernel = LoadTritonKernelJsonFile(config_path, kernel_base_name);
    if (!triton_kernel) {
      KLLM_LOG_ERROR << fmt::format("Failed to load triton kernel json file. {}", config_path);
      return;
    }

    std::string cubin_path = fmt::format("./triton_kernel_files/{}.cubin", *kernel_name);
    CUresult result = LoadTritonKernelFromFile(cubin_path, *triton_kernel);
    if (result != CUDA_SUCCESS) {
      KLLM_LOG_ERROR << fmt::format("Could not load kernel {}", cubin_path);
      return;
    }
    kernel_map_[kernel_stream_name] = *triton_kernel;
  }
  kernel = kernel_map_[kernel_stream_name];
  CUDA_CHECK_WITH_LOG(cuLaunchKernel(kernel->kernel, grid_x, grid_y, grid_z,                  // Grid dimensions
                                     kernel->block_x, kernel->block_y, kernel->block_z,       // Block dimensions
                                     kernel->shm_size,                                        // Shared memory size
                                     stream,                                                  // Stream
                                     args,                                                    // Kernel parameters
                                     nullptr));                                               // Extra options
}

template <typename T>
void TritonWrapper::InvokePerTokenGroupQuantFP8(void* d_data, void* d_q, void* d_s, int m, int n, bool col_major_scale,
                                                cudaStream_t stream) {
  std::string kernel_name = col_major_scale ? "_per_token_group_quant_fp8_colmajor" : "_per_token_group_quant_fp8";

  uint32_t group_size = 128;
  float eps = 1e-10;
  float fp8_min = -448.f;
  float fp8_max = 448.f;
  void* args[10] = {&d_data, &d_q, &d_s, &group_size, &n, &n, &m, &eps, &fp8_min, &fp8_max};

  std::unordered_map<std::string, std::string> map = {
      {"compute_type", GetComputeType<T>()}, {"group_size", "128"}, {"colmajor", ConvertToString(col_major_scale)}};
  size_t grid_x = CeilDiv(static_cast<size_t>(m) * n, 128);
  InvokeTritonKernel(kernel_name, args, map, grid_x, 1, 1, stream);
}
#define INVOKE_PER_TOKEN_GROUP_QUANT_FP8(T)                                                                     \
  template void TritonWrapper::InvokePerTokenGroupQuantFP8<T>(void* d_data, void* d_q, void* d_s, int m, int n, \
                                                              bool col_major_scale, cudaStream_t stream)
INVOKE_PER_TOKEN_GROUP_QUANT_FP8(float);
INVOKE_PER_TOKEN_GROUP_QUANT_FP8(half);
#ifdef ENABLE_BFLOAT16
INVOKE_PER_TOKEN_GROUP_QUANT_FP8(__nv_bfloat16);
#endif
#undef INVOKE_PER_TOKEN_GROUP_QUANT_FP8

size_t NextPowerOf2(size_t n) {
  if (n == 0) return 1;
  size_t result = 1;
  while (result < n) {
    result <<= 1;
  }
  return result;
}

template <typename T>
void TritonWrapper::InvokeMlaAttenStage1(void* q, void* k_buffer, void* v_buffer, float sm_scale, void* req_to_tokens,
                                         void* b_seqlen, void* att_out, int tokens_num, int num_heads, int kv_lora_rank,
                                         int qk_rope_head_dim, int page_size, int max_tokens, cudaStream_t stream) {
  std::string kernel_name = "decode_grouped_att_m_fwd_kernel";
  size_t num_kv_splits = 4;

  int stride_req_to_tokens_b = max_tokens;
  int stride_qbs = (kv_lora_rank + qk_rope_head_dim) * num_heads;
  int stride_qh = kv_lora_rank + qk_rope_head_dim;
  int stride_buf_kbs = kv_lora_rank + qk_rope_head_dim;
  int stride_buf_kh = kv_lora_rank + qk_rope_head_dim;
  int stride_buf_vbs = kv_lora_rank + qk_rope_head_dim;
  int stride_buf_vh = kv_lora_rank + qk_rope_head_dim;
  int stride_mid_ob = num_heads * num_kv_splits * (kv_lora_rank + 1);
  int stride_mid_oh = num_kv_splits * (kv_lora_rank + 1);
  int stride_mid_os = kv_lora_rank + 1;
  // KLLM_LOG_DEBUG << "q " << q;
  // KLLM_LOG_DEBUG << "k_buffer " << k_buffer;
  // KLLM_LOG_DEBUG << "v_buffer " << v_buffer;
  // KLLM_LOG_DEBUG << "sm_scale " << sm_scale;
  // KLLM_LOG_DEBUG << "req_to_tokens " << req_to_tokens;
  // KLLM_LOG_DEBUG << "b_seqlen " << b_seqlen;
  // KLLM_LOG_DEBUG << "att_out " << att_out;
  // KLLM_LOG_DEBUG << "stride_req_to_tokens_b " << stride_req_to_tokens_b;
  // KLLM_LOG_DEBUG << "stride_qbs " << stride_qbs;
  // KLLM_LOG_DEBUG << "stride_qh " << stride_qh;
  // KLLM_LOG_DEBUG << "stride_buf_kbs " << stride_buf_kbs;
  // KLLM_LOG_DEBUG << "stride_buf_kh " << stride_buf_kh;
  // KLLM_LOG_DEBUG << "stride_buf_vbs " << stride_buf_vbs;
  // KLLM_LOG_DEBUG << "stride_buf_vh " << stride_buf_vh;
  // KLLM_LOG_DEBUG << "stride_mid_ob " << stride_mid_ob;
  // KLLM_LOG_DEBUG << "stride_mid_oh " << stride_mid_oh;
  // KLLM_LOG_DEBUG << "stride_mid_os " << stride_mid_os;
  void* args[] = {&q,
                  &k_buffer,
                  &v_buffer,
                  &sm_scale,
                  &req_to_tokens,
                  &b_seqlen,
                  &att_out,
                  &stride_req_to_tokens_b,
                  &stride_qbs,
                  &stride_qh,
                  &stride_buf_kbs,
                  &stride_buf_kh,
                  &stride_buf_vbs,
                  &stride_buf_vh,
                  &stride_mid_ob,
                  &stride_mid_oh,
                  &stride_mid_os};

  size_t BLOCK_DMODEL;
  size_t BLOCK_DPE;
  size_t BLOCK_DV;
  size_t Lk = stride_buf_kbs;
  size_t Lv = kv_lora_rank;
  if (Lk == 576) {
    BLOCK_DMODEL = 512;
    BLOCK_DPE = 64;
  } else if (Lk == 288) {
    BLOCK_DMODEL = 256;
    BLOCK_DPE = 32;
  } else {
    BLOCK_DMODEL = NextPowerOf2(Lk);
    BLOCK_DPE = 0;
  }
  BLOCK_DV = NextPowerOf2(Lv);
  // KLLM_LOG_DEBUG << "CeilDiv(num_heads, std::min(16, num_heads)) "
  //                << CeilDiv(num_heads, std::min(16, num_heads));
  std::unordered_map<std::string, std::string> map = {{"input_type", GetComputeType<T>()},
                                                      {"kv_group_num", ConvertToString(num_heads)},
                                                      {"q_head_num", ConvertToString(num_heads)},
                                                      {"BLOCK_DMODEL", ConvertToString(BLOCK_DMODEL)},
                                                      {"BLOCK_DPE", ConvertToString(BLOCK_DPE)},
                                                      {"BLOCK_DV", ConvertToString(BLOCK_DV)},
                                                      {"BLOCK_N", "32"},
                                                      {"BLOCK_H", "16"},
                                                      {"NUM_KV_SPLITS", ConvertToString(num_kv_splits)},
                                                      {"PAGE_SIZE", ConvertToString(page_size)},
                                                      {"Lk", ConvertToString(Lk)},
                                                      {"Lv", ConvertToString(Lv)}};
  InvokeTritonKernel(kernel_name, args, map, tokens_num, CeilDiv(num_heads, std::min(16, num_heads)),
                     num_kv_splits, stream);
}

#define INVOKE_MLA_ATTEN_STAGE1(T)                                                                                 \
  template void TritonWrapper::InvokeMlaAttenStage1<T>(                                                               \
      void* q, void* k_buffer, void* v_buffer, float sm_scale, void* req_to_tokens, void* b_seqlen, void* att_out, \
      int tokens_num, int num_heads, int kv_lora_rank, int qk_rope_head_dim, int page_size, int max_tokens,        \
      cudaStream_t stream)
INVOKE_MLA_ATTEN_STAGE1(float);
INVOKE_MLA_ATTEN_STAGE1(half);
#ifdef ENABLE_BFLOAT16
INVOKE_MLA_ATTEN_STAGE1(__nv_bfloat16);
#endif
#undef INVOKE_MLA_ATTEN_STAGE1

template <typename T>
void TritonWrapper::InvokeMlaAttenStage2(void* att_stage1, void* b_seqlen, void* output, int tokens_num, int num_heads,
                                         int kv_lora_rank, cudaStream_t stream) {
  std::string kernel_name = "decode_softmax_reducev_fwd_kernel";
  size_t num_kv_splits = 4;

  int stride_mid_ob = num_heads * num_kv_splits * (kv_lora_rank + 1);
  int stride_mid_oh = num_kv_splits * (kv_lora_rank + 1);
  int stride_mid_os = kv_lora_rank + 1;
  int stride_obs = num_heads * kv_lora_rank;
  int stride_oh = kv_lora_rank;

  void* args[] = {&att_stage1,    &output,        &b_seqlen,   &stride_mid_ob,
                  &stride_mid_oh, &stride_mid_os, &stride_obs, &stride_oh};

  // KLLM_LOG_DEBUG << "att_stage1 " << att_stage1;
  // KLLM_LOG_DEBUG << "output " << output;
  // KLLM_LOG_DEBUG << "b_seqlen " << b_seqlen;
  // KLLM_LOG_DEBUG << "stride_mid_ob " << stride_mid_ob;
  // KLLM_LOG_DEBUG << "stride_mid_oh " << stride_mid_oh;
  // KLLM_LOG_DEBUG << "stride_mid_os " << stride_mid_os;
  // KLLM_LOG_DEBUG << "stride_obs " << stride_obs;
  // KLLM_LOG_DEBUG << "stride_oh " << stride_oh;
  size_t Lv = kv_lora_rank;
  size_t BLOCK_DV = NextPowerOf2(Lv);

  std::unordered_map<std::string, std::string> map = {{"input_type", GetComputeType<T>()},
                                                      {"BLOCK_DV", ConvertToString(BLOCK_DV)},
                                                      {"NUM_KV_SPLITS", ConvertToString(num_kv_splits)},
                                                      {"Lv", ConvertToString(Lv)}};
  InvokeTritonKernel(kernel_name, args, map, tokens_num, num_heads, 1, stream);
}

#define INVOKE_MLA_ATTEN_STAGE2(T)                                                                                     \
  template void TritonWrapper::InvokeMlaAttenStage2<T>(void* att_stage1, void* b_seqlen, void* output, int tokens_num, \
                                                       int num_heads, int kv_lora_rank, cudaStream_t stream)
INVOKE_MLA_ATTEN_STAGE2(float);
INVOKE_MLA_ATTEN_STAGE2(half);
#ifdef ENABLE_BFLOAT16
INVOKE_MLA_ATTEN_STAGE2(__nv_bfloat16);
#endif
#undef INVOKE_MLA_ATTEN_STAGE2

template <typename T>
void TritonWrapper::InvokeFusedMoeKernel(void* a, void* b, void* c, void* a_scale, void* b_scale, void* topk_weights,
                                         void* sorted_token_ids, void* expert_ids, void* num_tokens_post_padded, int n,
                                         int k, int max_num_tokens_padded, int numel, int a_stride0, int a_stride1,
                                         int b_stride0, int b_stride2, int b_stride1, int c_stride1, int c_stride2,
                                         int a_scale_stride0, int a_scale_stride1, int b_scale_stride0,
                                         int b_scale_stride2, int b_scale_stride1, int block_shape0, int block_shape1,
                                         bool mul_routed_weight, int top_k, bool use_fp8_w8a8, bool use_int8_w8a16,
                                         std::unordered_map<std::string, int> config, cudaStream_t stream) {
  std::string kernel_name = "fused_moe_kernel";

  void* args[] = {&a,
                  &b,
                  &c,
                  &a_scale,
                  &b_scale,
                  &topk_weights,
                  &sorted_token_ids,
                  &expert_ids,
                  &num_tokens_post_padded,
                  &n,
                  &k,
                  &max_num_tokens_padded,
                  &numel,
                  // &a_stride0,
                  // &a_stride1,
                  // &b_stride0,
                  // &b_stride2,
                  // &b_stride1,
                  // &c_stride1,
                  // &c_stride2,
                  // &a_scale_stride0,
                  // &a_scale_stride1,
                  // &b_scale_stride0,
                  // &b_scale_stride2,
                  // &b_scale_stride1
                  };
  std::unordered_map<std::string, std::string> map = {{"group_n", ConvertToString(block_shape0)},
                                                      {"group_k", ConvertToString(block_shape1)},
                                                      {"BLOCK_SIZE_M", ConvertToString(config["block_size_m"])},
                                                      {"BLOCK_SIZE_N", ConvertToString(config["block_size_n"])},
                                                      {"BLOCK_SIZE_K", ConvertToString(config["block_size_k"])},
                                                      {"GROUP_SIZE_M", ConvertToString(config["group_size_m"])},
                                                      {"MUL_ROUTED_WEIGHT", ConvertToString(mul_routed_weight)},
                                                      {"top_k", ConvertToString(top_k)},
                                                      {"compute_type", GetComputeType<T>()},
                                                      {"use_fp8_w8a8", ConvertToString(use_fp8_w8a8)},
                                                      {"use_int8_w8a16", ConvertToString(use_int8_w8a16)}};
  size_t grid_x = CeilDiv(max_num_tokens_padded, config.at("block_size_m")) * CeilDiv(n, config.at("block_size_n"));
  InvokeTritonKernel(kernel_name, args, map, grid_x, 1, 1, stream);
}
#define INVOKE_FUSED_MOE_KERNEL(T)                                                                                  \
  template void TritonWrapper::InvokeFusedMoeKernel<T>(                                                             \
      void* a, void* b, void* c, void* a_scale, void* b_scale, void* topk_weights, void* sorted_token_ids,          \
      void* expert_ids, void* num_tokens_post_padded, int n, int k, int max_num_tokens_padded, int numel,           \
      int a_stride0, int a_stride1, int b_stride0, int b_stride2, int b_stride1, int c_stride1, int c_stride2,      \
      int a_scale_stride0, int a_scale_stride1, int b_scale_stride0, int b_scale_stride2, int b_scale_stride1,      \
      int block_shape0, int block_shape1, bool mul_routed_weight, int topk, bool use_fp8_w8a8, bool use_int8_w8a16, \
      std::unordered_map<std::string, int> config, cudaStream_t stream)
INVOKE_FUSED_MOE_KERNEL(float);
INVOKE_FUSED_MOE_KERNEL(half);
#ifdef ENABLE_BFLOAT16
INVOKE_FUSED_MOE_KERNEL(__nv_bfloat16);
#endif
#undef INVOKE_FUSED_MOE_KERNEL

/*
CUresult TritonWrapper::InvokeGenerateScale(void* d_data, void* d_q, void* d_s, int m, int n, bool col_major_scale,
                                            cudaStream_t stream) {
  return CUDA_SUCCESS;
}

//
CUresult TritonWrapper::InvokeMoeAlignBlockSizeStage1(void* curr_topk_ids, int32_t* token_cnts, int num_experts,
                                                      int numel, int tokens_per_thread) {
  TritonKernel kernel;
  kernel.shm_size = 0;
  kernel.kernel_name = "moe_align_block_size_stage1";
  dim3 block(tokens_per_thread, 1, 1);
  dim3 grid(num_experts, 1, 1);
  kernel.num_warps = 4;
  // 默认参数暂时都记录在这里,后续看情况对外开放
  void* args[5] = {&curr_topk_ids, &token_cnts, &num_experts, &numel, &tokens_per_thread};
  CUresult result = LoadTritonKernelFromFile("./triton_moe_align_block_size_stage1_kernel.cubin", kernel);
  if (result != CUDA_SUCCESS) {
    KLLM_LOG_ERROR << "Could not load kernel ./triton_moe_align_block_size_stage1_kernel.cubin";
    return result;
  }
  result = InvokeTritonKernel(kernel, grid, block, args, nullptr, nullptr);
  if (result != CUDA_SUCCESS) {
    KLLM_LOG_ERROR << "Invoke kernel ./triton_moe_align_block_size_stage1_kernel.ptx faild";
  }
  return CUDA_SUCCESS;
}

// function: prefix_sum on aix = 0
// token_cnts[num_expert+1][expert]
// for i in range(1, num_experts+1)
//   token_cnts[i][j] += token_cnts[i+1][j]
CUresult TritonWrapper::InvokeMoeAlignBlockSizeStage2(int32_t* token_cnts, int num_experts) {
  TritonKernel kernel;
  kernel.shm_size = 0;
  kernel.kernel_name = "moe_align_block_size_stage2";
  // block size 与生成的 ptx 有关,请不要随意配置
  uint32_t block_size = num_experts;
  kernel.grid_x = num_experts;

  // num_warps 与生成的 ptx 有关,请不要随意配置
  kernel.num_warps = CeilDiv(block_size, 32);
  dim3 block(block_size, 1, 1);
  dim3 grid(kernel.grid_x, 1, 1);

  // 默认参数暂时都记录在这里,后续看情况对外开放
  void* args[2] = {&token_cnts, &num_experts};
  CUresult result = LoadTritonKernelFromFile("./triton_moe_align_block_size_stage2_kernel.cubin", kernel);
  if (result != CUDA_SUCCESS) {
    KLLM_LOG_ERROR << "Could not load kernel ./triton_moe_align_block_size_stage2_kernel.cubin";
    return result;
  }

  result = InvokeTritonKernel(kernel, grid, block, args, nullptr, nullptr);
  if (result != CUDA_SUCCESS) {
    KLLM_LOG_ERROR << "Invoke kernel ./triton_wrapper_scale_kernel.ptx faild";
  }
  return CUDA_SUCCESS;
}

//
// num_tokens_post_pad[1],
// token_cnts[num_expert+1][num_expert]
// cumsum[num_expert+1]
// prefix_sum: 计算block_size数目
// for i in range(1, num_experts+1)
//  token_cnt = token_cnts[num_exper+1][i-1];
//  last_cumsum += (token_cnt  + block_size -1) / block_size * block_size
//  cumsum[i] = last_cumsum
//
CUresult TritonWrapper::InvokeMoeAlignBlockSizeStage3(int32_t* num_tokens_post_pad, int32_t* token_cnts,
                                                      int32_t* cumsum, int num_experts, int block_size) {
 TritonKernel kernel;
 kernel.shm_size = 0;
 kernel.kernel_name = "moe_align_block_size_stage3";

 // block size 与生成的 ptx 有关,请不要随意配置
 kernel.grid_x = 1;

 // num_warps 与生成的 ptx 有关,请不要随意配置
 kernel.num_warps = 4;
 dim3 block(block_size, 1, 1);
 dim3 grid(kernel.grid_x, 1, 1);

 // 默认参数暂时都记录在这里,后续看情况对外开放
 void* args[5] = {&num_tokens_post_pad, &token_cnts, &cumsum, &num_experts, &block_size};
 CUresult result = LoadTritonKernelFromFile("./triton_moe_align_block_size_stage3_kernel.cubin", kernel);
 if (result != CUDA_SUCCESS) {
   KLLM_LOG_ERROR << "Could not load kernel ./triton_moe_align_block_size_stage3_kernel.cubin";
   return result;
 }

 result = InvokeTritonKernel(kernel, grid, block, args, nullptr, nullptr);
 if (result != CUDA_SUCCESS) {
   KLLM_LOG_ERROR << "Invoke kernel ./triton_wrapper_scale_kernel.ptx faild";
 }
  return CUDA_SUCCESS;
}

CUresult TritonWrapper::InvokeMoeAlignBlockSizeStage4(void* topk_ids, int32_t* sorted_ids, int32_t* expert_ids,
                                                      int32_t* token_cnts, int32_t* cumsum, int num_experts,
                                                      int block_size, int numel, int tokens_per_thread) {
    TritonKernel kernel;
    kernel.shm_size = 0;
    kernel.kernel_name = "moe_align_block_size_stage4";

    // block size 与生成的 ptx 有关,请不要随意配置
    kernel.grid_x = num_experts;

    // num_warps 与生成的 ptx 有关,请不要随意配置
    kernel.num_warps = 4;  // minimum is 4.
    dim3 block(tokens_per_thread, 1, 1);
    dim3 grid(num_experts, 1, 1);

    // 默认参数暂时都记录在这里,后续看情况对外开放
    void* args[9] = {&topk_ids,    &sorted_ids, &expert_ids, &token_cnts,       &cumsum,
                     &num_experts, &block_size, &numel,      &tokens_per_thread};
    CUresult result = LoadTritonKernelFromFile("./triton_moe_align_block_size_stage4_kernel.cubin", kernel);
    if (result != CUDA_SUCCESS) {
      KLLM_LOG_ERROR << "Could not load kernel ./triton_moe_align_block_size_stage4_kernel.cubin";
      return result;
    }

    result = InvokeTritonKernel(kernel, grid, block, args, nullptr, nullptr);
    if (result != CUDA_SUCCESS) {
      KLLM_LOG_ERROR << "Invoke kernel triton_moe_align_block_size_stage4_kernel.cubin faild";
    }
  return CUDA_SUCCESS;
}

template <typename T>
CUresult TritonWrapper::InvokeWeightDequant(void* input, float* scale, T* output, int m, int n, cudaStream_t stream) {
    // input [m, n], dtype = FP8_E4M3
    // scale [m / 128, n / 128], dtype = float
    // output [m, n], dtype = T(half/bfp16)
    TritonKernel kernel;
    kernel.shm_size = 0;
    kernel.kernel_name = "weight_dequant_kernel";
    dim3 block(128, 1);
    dim3 grid(CeilDiv(m, 128), CeilDiv(n, 128), 1);
    kernel.num_warps = 4;

    void* args[] = {&input, &scale, &output, &m, &n};
    // void* args[] = {&input, &output, &m, &n};
    CUresult result = LoadTritonKernelFromFile("./triton_weight_dequant_kernel.ptx", kernel);
    if (result != CUDA_SUCCESS) {
      KLLM_LOG_ERROR << "Could not load kernel ./triton_weight_dequant_kernel.cubin";
      return result;
    }
    // CUDA_CHECK_LAST_ERROR(cudaStreamSynchronize(stream));
    result = InvokeTritonKernel(kernel, grid, block, args, stream, nullptr);
    if (result != CUDA_SUCCESS) {
      KLLM_LOG_ERROR << "Invoke kernel ./triton_weight_dequant_kernel.cubin faild";
    }
  return CUDA_SUCCESS;
}
#define WEIGHT_DEQUANT(T)                                                                                     \
  template CUresult TritonWrapper::InvokeWeightDequant<T>(void* input, float* scale, T* output, int m, int n, \
                                                          cudaStream_t stream)
WEIGHT_DEQUANT(float);
WEIGHT_DEQUANT(half);
#ifdef ENABLE_BFLOAT16
WEIGHT_DEQUANT(__nv_bfloat16);
#endif
#undef WEIGHT_DEQUANT
*/

}  // namespace ksana_llm
