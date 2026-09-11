/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "kernels/nvidia/triton_wrapper.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/kernels/nvidia/moe/humming_triton_moe_fused_mul_sum/humming_moe_fused_mul_sum_config.h"
#include "csrc/utils/nvidia/cuda_utils.h"
#include "device/nvidia/cuda_utils.h"
#include "utils/logger.h"
#include "utils/string_utils.h"

namespace fs = std::filesystem;

namespace ksana_llm {

#define CUDA_CHECK_WITH_LOG(call, info)                                \
  do {                                                                 \
    CUresult err = call;                                               \
    if (err != CUDA_SUCCESS) {                                         \
      const char* errStr;                                              \
      cuGetErrorString(err, &errStr);                                  \
      KLLM_LOG_ERROR << "CUDA Error: " << errStr << ", info:" << info; \
      abort();                                                         \
    }                                                                  \
  } while (0)

template <typename T>
inline T CeilDiv(T a, T b) {
  return (a + b - 1) / b;
}

// Triton >= 3.x appends two implicit CUdeviceptr params (global_scratch,
// profile_scratch) to the compiled kernel's .param list; supplying NULL is
// safe for kernels that don't reference them. The value is zero and never
// modified, so all callers may share a single instance.
static CUdeviceptr kTritonScratchZero = 0;

// Append the two Triton >= 3.x implicit scratch params to an args[] list.
// Usage:
//   void* args[] = { TRITON_ARGS(&a, &b, &n) };
// Expands in place; no runtime overhead vs. hand-writing the two extra slots.
#define TRITON_ARGS(...) __VA_ARGS__, &kTritonScratchZero, &kTritonScratchZero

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
  } else if (std::is_same<T, float>::value) {
    return fmt::format("{:g}", value);
  } else {
    return "Unknown";
  }
}

TritonWrapper::TritonWrapper() {
  InitKernelsDir();

  // 初始化,声明kernel关键key的组合顺序
  kernel_key_map_["fused_moe_kernel"] = {"group_n",      "group_k",      "BLOCK_SIZE_M",      "BLOCK_SIZE_N",
                                         "BLOCK_SIZE_K", "GROUP_SIZE_M", "MUL_ROUTED_WEIGHT", "top_k",
                                         "compute_type", "use_fp8_w8a8", "use_int8_w8a16",    "even_Ks"};
  kernel_key_map_["fused_moe_gptq_awq_kernel"] = {"BLOCK_SIZE_M",      "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M",
                                                  "MUL_ROUTED_WEIGHT", "top_k",        "compute_type", "has_zp",
                                                  "weight_bits",       "group_size"};
  kernel_key_map_["fused_moe_gptq_int4_fp8_kernel"] = {"BLOCK_SIZE_M", "BLOCK_SIZE_N",      "BLOCK_SIZE_K",
                                                       "GROUP_SIZE_M", "MUL_ROUTED_WEIGHT", "top_k",
                                                       "compute_type", "group_size",        "quant_a_per_tensor"};
  kernel_key_map_["fused_moe_wfp4afp8_kernel"] = {"BLOCK_SIZE_M", "BLOCK_SIZE_N",      "BLOCK_SIZE_K",
                                                  "GROUP_SIZE_M", "MUL_ROUTED_WEIGHT", "top_k",
                                                  "compute_type", "group_size",        "quant_a_per_tensor"};
  kernel_key_map_["fused_batched_moe_kernel"] = {"group_n",      "group_k",       "BLOCK_SIZE_M", "BLOCK_SIZE_N",
                                                 "BLOCK_SIZE_K", "GROUP_SIZE_M",  "top_k",        "compute_type",
                                                 "use_fp8_w8a8", "use_int8_w8a16"};
  kernel_key_map_["mhc_pre_big_fuse_kernel"] = {
      "hidden_size",         "rms_eps",         "mhc_pre_eps", "mhc_sinkhorn_eps",
      "mhc_post_mult_value", "sinkhorn_repeat", "n_splits",    "mhc_mult"};
  kernel_key_map_["mhc_pre_big_fuse_with_norm_kernel"] = {
      "hidden_size",         "rms_eps",         "mhc_pre_eps", "mhc_sinkhorn_eps",
      "mhc_post_mult_value", "sinkhorn_repeat", "n_splits",    "mhc_mult"};
  kernel_key_map_["mhc_head_big_fuse_kernel"] = {"hidden_size", "rms_eps", "mhc_pre_eps", "n_splits", "mhc_mult"};
  kernel_key_map_["_quant_tensor_kernel"] = {"N"};
  kernel_key_map_["_silu_and_mul_quant_kernel"] = {"N"};
  kernel_key_map_["_silu_and_mul_quant_ep_kernel"] = {"N"};
  // (hidden_size H, num_blocks NB, has_delta HD, write_block WB, apply_output_norm ON, block_l BL).
  kernel_key_map_["_attn_res_kernel"] = {"H", "NB", "HD", "WB", "ON", "BL"};
  // (pool_size PS, tail_size TS, slots_per_page SPP, page_size PGS, head_dim
  //  HD, preshuffle_tile PT, round_scale RS, has_write_mask HWM).
  kernel_key_map_["_kpool_decode_update_and_maybe_write_cache_kernel"] = {"PS", "TS", "SPP", "PGS", "HD", "PT", "RS"};
  kernel_key_map_["_kpool_assemble_softmax_rotate_write_cache_kernel"] = {"PS", "TS", "SPP", "HD", "PT", "RS", "HWM"};
  kernel_key_map_["_scatter_kpool_tail_updates_kernel"] = {"PS", "TS", "HD"};
  kernel_key_map_["causal_conv1d_fwd_kernel"] = {"D", "W"};
  kernel_key_map_["causal_conv1d_update_kernel"] = {"D", "W", "MODE", "NP2"};
  kernel_key_map_["layer_norm_gated_fwd_kernel"] = {"D", "BT", "ACT"};
  kernel_key_map_["l2norm_fwd_kernel"] = {"D", "BT"};
  // LB selects the forget-gate activation: 1 for the safe gate, 0 for softplus.
  kernel_key_map_["kda_gate_chunk_cumsum_vector_kernel"] = {"H", "BS", "LB"};
  kernel_key_map_["chunk_kda_fwd_kernel_intra_token_parallel"] = {"H", "BH"};
  kernel_key_map_["chunk_kda_fwd_kernel_inter_solve_fused"] = {"H", "FR", "FD", "BK", "BV"};
  kernel_key_map_["recompute_w_u_fwd_kernel"] = {"H", "BK", "BV"};
  // SSM selects the recurrent-state storage dtype (fp32 or bf16); it appears in
  // the compiled signature of every kernel that reads or writes that state.
  kernel_key_map_["chunk_gated_delta_rule_fwd_kernel_h_blockdim64"] = {"H", "NTB", "BV", "SSM"};
  kernel_key_map_["chunk_gla_fwd_kernel_o"] = {"H", "BK", "BV"};
  kernel_key_map_["fused_recurrent_kda_packed_decode_kernel"] = {"H", "BK", "BV", "LB", "SSM"};
  kernel_key_map_["fused_sigmoid_gating_delta_rule_update_kernel"] = {"H", "MODE", "NP2", "BK", "BV", "LB", "SSM"};

  // GDN kernel 集合。chunk_h / recompute_w_u 与 KDA 重名，以 gdn_ 前缀隔离
  // （文件名与 cubin 符号均带前缀）。
  kernel_key_map_["rmsnorm_gated_kernel"] = {"N", "BN", "R", "W", "S", "HB", "HZ", "NBG", "RMS", "ACT", "compute_type"};
  // SL 进键序：NP2 同为 4 时靠 SL 区分 SL3 与 MTP 的 SL4 变体。
  kernel_key_map_["gdn_causal_conv1d_update_kernel"] = {"D",  "KW",  "BN",   "NP2",  "SL", "HB", "SILU",
                                                        "VL", "APC", "SPEC", "NULL", "W",  "S",  "compute_type"};
  kernel_key_map_["fused_post_conv_kernel"] = {"H",  "HV", "K",    "V", "BK", "BV",
                                               "BT", "L2", "GEXP", "W", "S",  "compute_type"};
  // 主 kernel NSEQ=0，prior/pool 由 boundary kernel 串行修正；键序与
  // cubin_gen/fused_conv_post_c1.py 的 kernel_name 模板对齐。
  kernel_key_map_["fused_conv_post_c1_kernel"] = {"H",    "HV",   "K", "V", "BT",          "L2",
                                                  "GEXP", "NSEQ", "W", "S", "compute_type"};
  kernel_key_map_["fused_conv_post_c1_boundary_kernel"] = {"H", "HV", "K", "V", "BT", "L2", "W", "S", "compute_type"};
  kernel_key_map_["chunk_local_cumsum_scalar_kernel"] = {"B", "H", "BT", "REV", "VL", "HF", "W", "S", "compute_type"};
  kernel_key_map_["chunk_scaled_dot_kkt_fwd_kernel"] = {"H",  "Hg", "K", "BT", "BK",
                                                        "VL", "G",  "W", "S",  "compute_type"};
  // H0OFF 键：缺它会拼出旧 ABI cubin 的文件名，参数错位。
  kernel_key_map_["gdn_chunk_gated_delta_rule_fwd_kernel_h_blockdim64"] = {
      "H", "Hg", "K", "V", "BT", "BV", "G", "GK", "INIT", "STORE", "SAVE", "VL", "W", "S", "H0OFF", "compute_type"};
  kernel_key_map_["chunk_fwd_kernel_o"] = {"H", "Hg", "K", "V", "BT", "BK", "BV", "G", "VL", "W", "S", "compute_type"};
  kernel_key_map_["merge_16x16_to_64x64_inverse_kernel"] = {"H", "BT", "TMA", "VL", "DP", "W", "S", "compute_type"};
  kernel_key_map_["gdn_recompute_w_u_fwd_kernel"] = {"H",  "Hg", "K", "V", "BT",          "BK",
                                                     "BV", "VL", "W", "S", "compute_type"};
  kernel_key_map_["fused_recurrent_gated_delta_rule_packed_decode_kernel"] = {
      "SMQ", "SA", "SB", "SISQ", "H", "HV", "K", "V", "BK", "BV", "SPT", "L2N", "W", "S", "compute_type"};
  kernel_key_map_["fused_recurrent_gated_delta_rule_fwd_kernel"] = {
      "H",   "HV",  "K",   "V",  "BK",   "BV",  "SISQ", "SIT", "UIS",         "INP",
      "IBH", "L2N", "VAR", "CB", "SPEC", "KDA", "W",    "S",   "compute_type"};

  kernel_key_map_["moe_fused_mul_sum_kernel"] = {"is_ep", "top_k", "size", "BLOCK_M", "BLOCK_K"};
}

void TritonWrapper::InitKernelsDir() {
  // Pick a single kernel directory by priority. We intentionally select ONE
  // directory (never a union across directories) so that all kernels come from
  // the same build, avoiding an inconsistent mix.
  //
  // Same tree as cmake TRITON_KERNEL_PATH, cwd-independent:
  //   1. ${KSANA_TRITON_KERNEL_PATH}/triton_kernel_files  (runtime env)
  //   2. TRITON_KERNEL_PATH                                (absolute path baked by cmake)
  const char* env_path = std::getenv("KSANA_TRITON_KERNEL_PATH");
  if (env_path != nullptr && env_path[0] != '\0') {
    kernels_dir_ = fmt::format("{}/triton_kernel_files", env_path);
    KLLM_LOG_INFO << "Using triton kernel dir from KSANA_TRITON_KERNEL_PATH: " << kernels_dir_;
    return;
  }

#ifndef TRITON_KERNEL_PATH
#  error "TRITON_KERNEL_PATH must be compiled in from cmake (absolute default kernel dir)"
#endif
  kernels_dir_ = TRITON_KERNEL_PATH;
  KLLM_LOG_INFO << "KSANA_TRITON_KERNEL_PATH is not set; using compiled TRITON_KERNEL_PATH: " << kernels_dir_;
}

void TritonWrapper::SetKernelsDir(const std::string& kernels_dir) { kernels_dir_ = kernels_dir; }

std::string TritonWrapper::ResolveKernelArtifact(const std::string& stem, const std::string& ext) const {
  const std::string filename = stem + ext;
  std::vector<std::string> hits;
  std::error_code ec;
  if (fs::is_directory(kernels_dir_, ec)) {
    for (const auto& entry : fs::directory_iterator(kernels_dir_, ec)) {
      if (ec) {
        break;
      }
      if (!entry.is_directory()) {
        continue;
      }
      const std::string dir_name = entry.path().filename().string();
      if (dir_name == "md5_sum" || (!dir_name.empty() && dir_name.front() == '.')) {
        continue;
      }
      const fs::path candidate = entry.path() / filename;
      if (fs::is_regular_file(candidate)) {
        hits.push_back(candidate.string());
      }
    }
  }

  if (hits.size() == 1) {
    return hits.front();
  }
  if (hits.empty()) {
    KLLM_THROW(
        fmt::format("Failed to find triton kernel artifact {} under job subdirectories of {}. "
                    "The kernel was not pre-generated in the selected kernel directory; "
                    "please re-run the kernel creator / re-configure cmake.",
                    filename, kernels_dir_));
  }
  std::string listed = hits.front();
  for (size_t i = 1; i < hits.size(); ++i) {
    listed.append(", ").append(hits[i]);
  }
  KLLM_THROW(
      fmt::format("Ambiguous triton kernel artifact {}: found in multiple job subdirectories: {}", filename, listed));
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
  kernel->num_stages = json_data.value("num_stages", 2);
  kernel->block_x = kernel->num_warps * 32;
  kernel->block_y = 1;
  kernel->block_z = 1;
  kernel->kernel_name = kernel_name;
  return kernel;
}

CUresult TritonWrapper::LoadTritonKernelFromFile(const std::string& file_path,
                                                 std::shared_ptr<TritonKernel>& triton_kernel) {
  fs::path file_full_path = fs::absolute(fs::path(file_path));
  KLLM_LOG_DEBUG << fmt::format("Try to load kernel {} from {}", triton_kernel->kernel_name, file_full_path.c_str());
  CUDA_CHECK_WITH_LOG(cuModuleLoad(&triton_kernel->module, file_full_path.c_str()),
                      fmt::format("cuModuleLoad failed. filename: {} ", file_full_path.c_str()));
  CUDA_CHECK_WITH_LOG(
      cuModuleGetFunction(&triton_kernel->kernel, triton_kernel->module, triton_kernel->kernel_name.c_str()),
      fmt::format("cuModuleGetFunction failed. kernel name: {} ", triton_kernel->kernel_name.c_str()));
  CUDA_CHECK_WITH_LOG(cuFuncSetAttribute(triton_kernel->kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                         triton_kernel->shm_size),
                      fmt::format("cuFuncSetAttribute failed. shm_size: {} ", triton_kernel->shm_size));
  KLLM_LOG_DEBUG << fmt::format("Load triton kernel from {} successd.", file_full_path.c_str());
  return CUDA_SUCCESS;
}

void TritonWrapper::InvokeTritonKernel(const std::string& kernel_base_name, void* args[],
                                       const std::unordered_map<std::string, std::string>& map, size_t grid_x,
                                       size_t grid_y, size_t grid_z, cudaStream_t stream, bool allow_pdl, int block_x,
                                       int block_y, int block_z) {
  const auto kernel_name = ConstructKernelName(kernel_base_name, map);
  if (!kernel_name) {
    KLLM_THROW(fmt::format("Failed to get kernel file name by kernel name {}.", kernel_base_name));
    return;
  }

  const std::string kernel_stream_name = fmt::format("{}_Stream_{}", *kernel_name, *reinterpret_cast<int64_t*>(stream));
  std::shared_ptr<TritonKernel> kernel;
  if (kernel_map_.find(kernel_stream_name) == kernel_map_.end()) {
    // All kernels are loaded from a single directory (kernels_dir_, chosen once
    // in InitKernelsDir by priority). We deliberately do NOT search across
    // directories per-file: mixing kernels built at different times / versions
    // could yield an inconsistent set and subtle correctness bugs.
    std::string config_path = ResolveKernelArtifact(*kernel_name, ".json");
    auto triton_kernel = LoadTritonKernelJsonFile(config_path, kernel_base_name);
    if (!triton_kernel) {
      // 之前这里只 log error 然后 return，会让上层 wrapper 静默跳过 kernel 发射 ——
      // 输出 buffer 不会被改写，模型推理结果错乱但服务能起来，问题极难定位。
      // 改为直接 throw，让缺失 cubin/json 的配置在第一次触发时就明确暴露。
      KLLM_THROW(
          fmt::format("Failed to load triton kernel json file: {}. The triton kernel for "
                      "this configuration was not pre-generated in the selected kernel "
                      "directory; please re-run the kernel creator.py / re-configure cmake "
                      "to produce the missing artifact.",
                      config_path));
    }

    std::string cubin_path = ResolveKernelArtifact(*kernel_name, ".cubin");
    CUresult result = LoadTritonKernelFromFile(cubin_path, *triton_kernel);
    if (result != CUDA_SUCCESS) {
      KLLM_THROW(
          fmt::format("Could not load triton kernel cubin: {}. Re-run the kernel "
                      "creator.py to regenerate it.",
                      cubin_path));
    }
    kernel_map_[kernel_stream_name] = *triton_kernel;
  }
  kernel = kernel_map_[kernel_stream_name];
  if (block_x <= 0) {
    block_x = kernel->block_x;
  }
  if (block_y <= 0) {
    block_y = kernel->block_y;
  }
  if (block_z <= 0) {
    block_z = kernel->block_z;
  }
  CUlaunchAttribute attrs[1];
  attrs[0].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
  attrs[0].value.programmaticStreamSerializationAllowed = allow_pdl && llm_kernels::utils::GetEnablePDL() ? 1 : 0;

  CUlaunchConfig config = {};
  config.gridDimX = grid_x;
  config.gridDimY = grid_y;
  config.gridDimZ = grid_z;
  config.blockDimX = block_x;
  config.blockDimY = block_y;
  config.blockDimZ = block_z;
  config.sharedMemBytes = kernel->shm_size;
  config.hStream = stream;
  config.numAttrs = 1;
  config.attrs = attrs;

  CUDA_CHECK_WITH_LOG(
      cuLaunchKernelEx(&config, kernel->kernel, args, nullptr),
      fmt::format("cuLaunchKernelEx failed. kernel_stream_name: {}, grid_x={}, grid_y={}, grid_z={}, "
                  "block_x={}, block_y={}, block_z={}, kernel->shm_size={}",
                  kernel_stream_name, grid_x, grid_y, grid_z, block_x, block_y, block_z, kernel->shm_size));
}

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

  void* args[] = {TRITON_ARGS(&a, &b, &c, &a_scale, &b_scale, &topk_weights, &sorted_token_ids, &expert_ids,
                              &num_tokens_post_padded, &n, &k, &max_num_tokens_padded, &numel)};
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
  map["even_Ks"] = (k % config["block_size_k"] == 0) ? "True" : "False";
  size_t grid_x = CeilDiv(max_num_tokens_padded, config.at("block_size_m")) * CeilDiv(n, config.at("block_size_n"));
  // The current fused MoE AOT artifacts do not contain the device-side GDC
  // wait/trigger protocol required by programmatic dependent launch.  Keep
  // ordinary stream serialization until the artifact explicitly supports PDL.
  InvokeTritonKernel(kernel_name, args, map, grid_x, 1, 1, stream, /*allow_pdl=*/false);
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
INVOKE_FUSED_MOE_KERNEL(__nv_bfloat16);
#undef INVOKE_FUSED_MOE_KERNEL

template <typename T>
void TritonWrapper::InvokeFusedMoeGptqAwqKernel(
    void* a, void* b, void* c, void* b_scale, void* b_zp, void* topk_weights, void* sorted_token_ids, void* expert_ids,
    void* num_tokens_post_padded, int n, int k, int max_num_tokens_padded, int numel, int a_stride0, int a_stride1,
    int b_stride0, int b_stride2, int b_stride1, int c_stride1, int c_stride2, int b_scale_stride0, int b_scale_stride2,
    int b_scale_stride1, int b_zp_stride0, int b_zp_stride2, int b_zp_stride1, bool mul_routed_weight, int top_k,
    bool has_zp, int weight_bits, int group_size, std::unordered_map<std::string, int> config, cudaStream_t stream) {
  std::string kernel_name = "fused_moe_gptq_awq_kernel";

  void* args[] = {TRITON_ARGS(&a, &b, &c, &b_scale, &b_zp, &topk_weights, &sorted_token_ids, &expert_ids,
                              &num_tokens_post_padded, &n, &k, &max_num_tokens_padded, &numel)};
  std::unordered_map<std::string, std::string> map = {{"BLOCK_SIZE_M", ConvertToString(config["block_size_m"])},
                                                      {"BLOCK_SIZE_N", ConvertToString(config["block_size_n"])},
                                                      {"BLOCK_SIZE_K", ConvertToString(config["block_size_k"])},
                                                      {"GROUP_SIZE_M", ConvertToString(config["group_size_m"])},
                                                      {"MUL_ROUTED_WEIGHT", ConvertToString(mul_routed_weight)},
                                                      {"top_k", ConvertToString(top_k)},
                                                      {"compute_type", GetComputeType<T>()},
                                                      {"has_zp", ConvertToString(has_zp)},
                                                      {"weight_bits", ConvertToString(weight_bits)},
                                                      {"group_size", ConvertToString(group_size)}};
  size_t grid_x = CeilDiv(max_num_tokens_padded, config.at("block_size_m")) * CeilDiv(n, config.at("block_size_n"));
  InvokeTritonKernel(kernel_name, args, map, grid_x, 1, 1, stream);
}
#define INVOKE_FUSED_MOE_GPTQ_AWQ_KERNEL(T)                                                                    \
  template void TritonWrapper::InvokeFusedMoeGptqAwqKernel<T>(                                                 \
      void* a, void* b, void* c, void* b_scale, void* b_zp, void* topk_weights, void* sorted_token_ids,        \
      void* expert_ids, void* num_tokens_post_padded, int n, int k, int max_num_tokens_padded, int numel,      \
      int a_stride0, int a_stride1, int b_stride0, int b_stride2, int b_stride1, int c_stride1, int c_stride2, \
      int b_scale_stride0, int b_scale_stride2, int b_scale_stride1, int b_zp_stride0, int b_zp_stride2,       \
      int b_zp_stride1, bool mul_routed_weight, int top_k, bool has_zp, int weight_bits, int group_size,       \
      std::unordered_map<std::string, int> config, cudaStream_t stream)
INVOKE_FUSED_MOE_GPTQ_AWQ_KERNEL(float);
INVOKE_FUSED_MOE_GPTQ_AWQ_KERNEL(half);
INVOKE_FUSED_MOE_GPTQ_AWQ_KERNEL(__nv_bfloat16);
#undef INVOKE_FUSED_MOE_GPTQ_AWQ_KERNEL

template <typename T>
void TritonWrapper::InvokeFusedMoeGptqInt4Fp8Kernel(void* a, void* b, void* c, void* a_scale, void* b_scale,
                                                    void* topk_weights, void* sorted_token_ids, void* expert_ids,
                                                    void* num_tokens_post_padded, int n, int k,
                                                    int max_num_tokens_padded, int numel, bool mul_routed_weight,
                                                    int top_k, int group_size, bool quant_a_per_tensor, int num_experts,
                                                    std::unordered_map<std::string, int> config, cudaStream_t stream) {
  std::string kernel_name = "fused_moe_gptq_int4_fp8_kernel";
  (void)num_experts;

  void* args[] = {TRITON_ARGS(&a, &b, &c, &a_scale, &b_scale, &topk_weights, &sorted_token_ids, &expert_ids,
                              &num_tokens_post_padded, &n, &k, &max_num_tokens_padded, &numel)};
  std::unordered_map<std::string, std::string> map = {{"BLOCK_SIZE_M", ConvertToString(config["block_size_m"])},
                                                      {"BLOCK_SIZE_N", ConvertToString(config["block_size_n"])},
                                                      {"BLOCK_SIZE_K", ConvertToString(config["block_size_k"])},
                                                      {"GROUP_SIZE_M", ConvertToString(config["group_size_m"])},
                                                      {"MUL_ROUTED_WEIGHT", ConvertToString(mul_routed_weight)},
                                                      {"top_k", ConvertToString(top_k)},
                                                      {"compute_type", GetComputeType<T>()},
                                                      {"group_size", ConvertToString(group_size)},
                                                      {"quant_a_per_tensor", ConvertToString(quant_a_per_tensor)}};
  size_t grid_x = CeilDiv(max_num_tokens_padded, config.at("block_size_m")) * CeilDiv(n, config.at("block_size_n"));
  InvokeTritonKernel(kernel_name, args, map, grid_x, 1, 1, stream);
}
#define INVOKE_FUSED_MOE_GPTQ_INT4_FP8_KERNEL(T)                                                           \
  template void TritonWrapper::InvokeFusedMoeGptqInt4Fp8Kernel<T>(                                         \
      void* a, void* b, void* c, void* a_scale, void* b_scale, void* topk_weights, void* sorted_token_ids, \
      void* expert_ids, void* num_tokens_post_padded, int n, int k, int max_num_tokens_padded, int numel,  \
      bool mul_routed_weight, int top_k, int group_size, bool quant_a_per_tensor, int num_experts,         \
      std::unordered_map<std::string, int> config, cudaStream_t stream)
INVOKE_FUSED_MOE_GPTQ_INT4_FP8_KERNEL(float);
INVOKE_FUSED_MOE_GPTQ_INT4_FP8_KERNEL(half);
INVOKE_FUSED_MOE_GPTQ_INT4_FP8_KERNEL(__nv_bfloat16);
#undef INVOKE_FUSED_MOE_GPTQ_INT4_FP8_KERNEL

template <typename T>
void TritonWrapper::InvokeFusedMoeWfp4Afp8Kernel(void* a, void* b, void* c, void* a_scale, void* b_scale,
                                                 void* topk_weights, void* sorted_token_ids, void* expert_ids,
                                                 void* num_tokens_post_padded, int n, int k, int max_num_tokens_padded,
                                                 int numel, bool mul_routed_weight, int top_k, int group_size,
                                                 bool quant_a_per_tensor, int num_experts,
                                                 std::unordered_map<std::string, int> config, cudaStream_t stream) {
  std::string kernel_name = "fused_moe_wfp4afp8_kernel";

  void* args[] = {TRITON_ARGS(&a, &b, &c, &a_scale, &b_scale, &topk_weights, &sorted_token_ids, &expert_ids,
                              &num_tokens_post_padded, &n, &k, &max_num_tokens_padded, &numel)};
  std::unordered_map<std::string, std::string> map = {{"BLOCK_SIZE_M", ConvertToString(config["block_size_m"])},
                                                      {"BLOCK_SIZE_N", ConvertToString(config["block_size_n"])},
                                                      {"BLOCK_SIZE_K", ConvertToString(config["block_size_k"])},
                                                      {"GROUP_SIZE_M", ConvertToString(config["group_size_m"])},
                                                      {"MUL_ROUTED_WEIGHT", ConvertToString(mul_routed_weight)},
                                                      {"top_k", ConvertToString(top_k)},
                                                      {"compute_type", GetComputeType<T>()},
                                                      {"group_size", ConvertToString(group_size)},
                                                      {"quant_a_per_tensor", ConvertToString(quant_a_per_tensor)}};
  size_t grid_x = CeilDiv(max_num_tokens_padded, config.at("block_size_m")) * CeilDiv(n, config.at("block_size_n"));
  InvokeTritonKernel(kernel_name, args, map, grid_x, 1, 1, stream);
}
#define INVOKE_FUSED_MOE_WFP4AFP8_KERNEL(T)                                                                \
  template void TritonWrapper::InvokeFusedMoeWfp4Afp8Kernel<T>(                                            \
      void* a, void* b, void* c, void* a_scale, void* b_scale, void* topk_weights, void* sorted_token_ids, \
      void* expert_ids, void* num_tokens_post_padded, int n, int k, int max_num_tokens_padded, int numel,  \
      bool mul_routed_weight, int top_k, int group_size, bool quant_a_per_tensor, int num_experts,         \
      std::unordered_map<std::string, int> config, cudaStream_t stream)
INVOKE_FUSED_MOE_WFP4AFP8_KERNEL(float);
INVOKE_FUSED_MOE_WFP4AFP8_KERNEL(half);
INVOKE_FUSED_MOE_WFP4AFP8_KERNEL(__nv_bfloat16);
#undef INVOKE_FUSED_MOE_WFP4AFP8_KERNEL

template <typename T>
void TritonWrapper::InvokeHummingFp8Quant(const T* input, float* scale, void* output, int hidden_size, int num_tokens,
                                          cudaStream_t stream) {
  std::string kernel_name = "_quant_tensor_kernel";

  int stride_x = hidden_size;
  int num_blocks = num_tokens;

  void* x_ptr = const_cast<T*>(input);
  void* xq_ptr = output;
  void* scale_ptr = scale;

  void* args[] = {TRITON_ARGS(&x_ptr, &xq_ptr, &scale_ptr, &stride_x, &num_blocks)};

  std::unordered_map<std::string, std::string> map = {{"N", ConvertToString(hidden_size)}};

  size_t grid_x = static_cast<size_t>(num_tokens);
  InvokeTritonKernel(kernel_name, args, map, grid_x, 1, 1, stream);
}

#define INVOKE_HUMMING_FP8_QUANT(T)                                                                                  \
  template void TritonWrapper::InvokeHummingFp8Quant<T>(const T* input, float* scale, void* output, int hidden_size, \
                                                        int num_tokens, cudaStream_t stream)
INVOKE_HUMMING_FP8_QUANT(float);
INVOKE_HUMMING_FP8_QUANT(half);
INVOKE_HUMMING_FP8_QUANT(__nv_bfloat16);
#undef INVOKE_HUMMING_FP8_QUANT

template <typename T>
void TritonWrapper::InvokeHummingFusedSiluAndMulFp8Quant(const T* input, float* scale, void* output, int inter_size,
                                                         int num_tokens, float swiglu_limit, cudaStream_t stream) {
  std::string kernel_name = "_silu_and_mul_quant_kernel";

  // Input stride is inter_size * 2 (gate+up concatenated)
  int stride_x = inter_size * 2;
  int num_blocks = num_tokens;

  void* x_ptr = const_cast<T*>(input);
  void* xq_ptr = output;
  void* scale_ptr = scale;

  void* args[] = {TRITON_ARGS(&x_ptr, &xq_ptr, &scale_ptr, &stride_x, &num_blocks)};

  std::unordered_map<std::string, std::string> map = {{"N", ConvertToString(inter_size)}};

  size_t grid_x = static_cast<size_t>(num_tokens);
  InvokeTritonKernel(kernel_name, args, map, grid_x, 1, 1, stream);
}

#define INVOKE_HUMMING_FUSED_SILU_MUL_QUANT(T)                                                                     \
  template void TritonWrapper::InvokeHummingFusedSiluAndMulFp8Quant<T>(const T* input, float* scale, void* output, \
                                                                       int inter_size, int num_tokens,             \
                                                                       float swiglu_limit, cudaStream_t stream)
INVOKE_HUMMING_FUSED_SILU_MUL_QUANT(float);
INVOKE_HUMMING_FUSED_SILU_MUL_QUANT(half);
INVOKE_HUMMING_FUSED_SILU_MUL_QUANT(__nv_bfloat16);
#undef INVOKE_HUMMING_FUSED_SILU_MUL_QUANT

template <typename T>
void TritonWrapper::InvokeHummingFusedSiluAndMulFp8QuantEp(const T* input, float* scale, void* output,
                                                           const int32_t* topk_ids, int inter_size, int num_tokens,
                                                           float swiglu_limit, cudaStream_t stream) {
  std::string kernel_name = "_silu_and_mul_quant_ep_kernel";

  int stride_x = inter_size * 2;
  int num_blocks = num_tokens;

  void* x_ptr = const_cast<T*>(input);
  void* xq_ptr = output;
  void* scale_ptr = scale;
  void* topk_ids_ptr = const_cast<int32_t*>(topk_ids);

  void* args[] = {TRITON_ARGS(&topk_ids_ptr, &x_ptr, &xq_ptr, &scale_ptr, &stride_x, &num_blocks)};

  std::unordered_map<std::string, std::string> map = {{"N", ConvertToString(inter_size)}};

  size_t grid_x = static_cast<size_t>(num_tokens);
  InvokeTritonKernel(kernel_name, args, map, grid_x, 1, 1, stream);
}

#define INVOKE_HUMMING_FUSED_SILU_MUL_QUANT_EP(T)                                                          \
  template void TritonWrapper::InvokeHummingFusedSiluAndMulFp8QuantEp<T>(                                  \
      const T* input, float* scale, void* output, const int32_t* topk_ids, int inter_size, int num_tokens, \
      float swiglu_limit, cudaStream_t stream)
INVOKE_HUMMING_FUSED_SILU_MUL_QUANT_EP(float);
INVOKE_HUMMING_FUSED_SILU_MUL_QUANT_EP(half);
INVOKE_HUMMING_FUSED_SILU_MUL_QUANT_EP(__nv_bfloat16);
#undef INVOKE_HUMMING_FUSED_SILU_MUL_QUANT_EP

template <typename T>
void TritonWrapper::InvokeHummingMoeFusedMulSum(const void* input, const float* topk_weights, const void* topk_ids,
                                                void* output, int num_tokens, int topk, int hidden_size, bool is_ep,
                                                cudaStream_t stream) {
  // The cubin for moe_fused_mul_sum_kernel is compiled with
  // dtype_input=torch.bfloat16 and the kernel-name key map does not encode a
  // compute_type, so there is only one cubin per (is_ep, topk, size, BLOCK_M,
  // BLOCK_K) variant. Dispatching this wrapper on a non-bf16 T would silently
  // load the bf16 cubin and reinterpret the data, corrupting results without
  // any error. Guard with a runtime throw (not static_assert) so the three
  // explicit template instantiations below still link cleanly when callers
  // dispatch via DISPATCH_BY_3_DTYPE; the dead branch is elided by the
  // compiler for T == __nv_bfloat16.
  if constexpr (!std::is_same_v<T, __nv_bfloat16>) {
    KLLM_THROW(
        "InvokeHummingMoeFusedMulSum currently only supports "
        "__nv_bfloat16; the triton cubin is bf16-only and the kernel "
        "name key does not encode a compute_type.");
  }

  if (num_tokens == 0) return;

  int blk_m = llm_kernels::nvidia::SelectBlockMSM90(num_tokens);
  int blk_k = llm_kernels::nvidia::SelectBlockKSM90(hidden_size);

  std::string kernel_name = "moe_fused_mul_sum_kernel";

  // The cubin's .param list (6 runtime params, verified via PTX):
  //   param 0: inputs_ptr       (u64)
  //   param 1: topk_weights_ptr (u64)
  //   param 2: outputs_ptr      (u64)
  //   param 3: top_ids_ptr      (u64)
  //   param 4: num_tokens       (u32)
  //   param 5: stride_m         (u32)
  // Note: expert_map_ptr is eliminated by dead-code elimination because
  // has_expert_map is tl.constexpr(False).
  void* inputs_ptr = const_cast<void*>(input);
  void* topk_weights_ptr = const_cast<float*>(topk_weights);
  void* top_ids_ptr = const_cast<void*>(topk_ids);
  void* outputs_ptr = output;
  int stride_m = topk * hidden_size;

  void* args[] = {
      TRITON_ARGS(&inputs_ptr, &topk_weights_ptr, &outputs_ptr, &top_ids_ptr, &num_tokens, &stride_m),
  };

  std::unordered_map<std::string, std::string> map = {
      {"is_ep", ConvertToString(static_cast<int>(is_ep))},
      {"top_k", ConvertToString(topk)},
      {"size", ConvertToString(hidden_size)},
      {"BLOCK_M", ConvertToString(blk_m)},
      {"BLOCK_K", ConvertToString(blk_k)},
  };

  size_t grid_x = static_cast<size_t>(CeilDiv(hidden_size, blk_k));
  size_t grid_y = static_cast<size_t>(CeilDiv(num_tokens, blk_m));
  InvokeTritonKernel(kernel_name, args, map, grid_x, grid_y, 1, stream);
}

#define INVOKE_HUMMING_MOE_FUSED_MUL_SUM(T)                                                                       \
  template void TritonWrapper::InvokeHummingMoeFusedMulSum<T>(                                                    \
      const void* input, const float* topk_weights, const void* topk_ids, void* output, int num_tokens, int topk, \
      int hidden_size, bool is_ep, cudaStream_t stream)
INVOKE_HUMMING_MOE_FUSED_MUL_SUM(float);
INVOKE_HUMMING_MOE_FUSED_MUL_SUM(half);
INVOKE_HUMMING_MOE_FUSED_MUL_SUM(__nv_bfloat16);
#undef INVOKE_HUMMING_MOE_FUSED_MUL_SUM

template <typename T>
void TritonWrapper::InvokeFusedBatchedMoeKernel(void* a, void* b, void* c, void* expert_num_tokens, void* a_scale,
                                                void* b_scale, void* b_zp, int max_num_tokens, int n, int k,
                                                int num_experts, int a_stride0, int a_stride1, int a_stride2,
                                                int b_stride0, int b_stride1, int b_stride2, int c_stride0,
                                                int c_stride1, int c_stride2, int block_shape0, int block_shape1,
                                                int top_k, bool use_fp8_w8a8, bool use_int8_w8a16,
                                                bool per_act_token_quant, std::unordered_map<std::string, int> config,
                                                cudaStream_t stream) {
  std::string kernel_name = "fused_batched_moe_kernel";

  // Compute strides for scale tensors
  int a_scale_stride0 = 0, a_scale_stride1 = 0, a_scale_stride2 = 0;
  int b_scale_stride0 = 0, b_scale_stride1 = 0, b_scale_stride2 = 0;

  KLLM_LOG_DEBUG << fmt::format("Triton Kernel args ptrs: a={:p}, b={:p}, c={:p}, expert_num_tokens={:p}", a, b, c,
                                expert_num_tokens);
  KLLM_LOG_DEBUG << fmt::format("Triton Kernel args int: max_num_tokens={}, k={}, n={}", max_num_tokens, k, n);
  KLLM_LOG_DEBUG << fmt::format("Triton Kernel scales ptrs: as={:p}, bs={:p}, bzp={:p}", a_scale, b_scale, b_zp);
  KLLM_LOG_DEBUG << fmt::format("Triton Kernel strides: a=({},{},{}), b=({},{},{}), c=({},{},{})", a_stride0, a_stride1,
                                a_stride2, b_stride0, b_stride1, b_stride2, c_stride0, c_stride1, c_stride2);
  KLLM_LOG_DEBUG << fmt::format("Triton Kernel scale strides: as=({},{},{}), bs=({},{},{})", a_scale_stride0,
                                a_scale_stride1, a_scale_stride2, b_scale_stride0, b_scale_stride1, b_scale_stride2);

  // TODO(zezhao): 折叠不必要的多余参数，释放寄存器
  void* args[] = {TRITON_ARGS(&a,                  // param_0: a_ptr
                              &b,                  // param_1: b_ptr
                              &c,                  // param_2: c_ptr
                              &expert_num_tokens,  // param_3: expert_num_tokens
                              &max_num_tokens,     // param_4: max_num_tokens (u32)
                              &k,                  // param_5: K (u32)
                              &n,                  // param_6: N (u32)
                              &a_scale,            // param_7: a_scale_ptr
                              &b_scale,            // param_8: b_scale_ptr
                              &b_zp,               // param_9: b_zp_ptr
                              &a_stride0,          // param_10: stride_ae (u64)
                              &a_stride1,          // param_11: stride_am (u64)
                              &a_stride2,          // param_12: stride_ak (u64)
                              &b_stride0,          // param_13: stride_be (u64)
                              &b_stride2,          // param_14: stride_bk (u64)
                              &b_stride1,          // param_15: stride_bn (u64)
                              &c_stride0,          // param_16: stride_ce (u64)
                              &c_stride1,          // param_17: stride_cm (u64)
                              &c_stride2,          // param_18: stride_cn (u64)
                              &a_scale_stride0,    // param_19: stride_ase (u64)
                              &a_scale_stride1,    // param_20: stride_asm (u64)
                              &a_scale_stride2,    // param_21: stride_ask (u64)
                              &b_scale_stride0,    // param_22: stride_bse (u64)
                              &b_scale_stride1,    // param_23: stride_bsk (u64)
                              &b_scale_stride2)};  // param_24: stride_bsn (u64)

  std::unordered_map<std::string, std::string> map = {{"group_n", ConvertToString(block_shape0)},
                                                      {"group_k", ConvertToString(block_shape1)},
                                                      {"BLOCK_SIZE_M", ConvertToString(config["block_size_m"])},
                                                      {"BLOCK_SIZE_N", ConvertToString(config["block_size_n"])},
                                                      {"BLOCK_SIZE_K", ConvertToString(config["block_size_k"])},
                                                      {"GROUP_SIZE_M", ConvertToString(config["group_size_m"])},
                                                      {"top_k", ConvertToString(top_k)},
                                                      {"compute_type", GetComputeType<T>()},
                                                      {"use_fp8_w8a8", ConvertToString(use_fp8_w8a8)},
                                                      {"use_int8_w8a16", ConvertToString(use_int8_w8a16)}};

  size_t grid_x = num_experts;
  size_t grid_y = CeilDiv(max_num_tokens, config.at("block_size_m")) * CeilDiv(n, config.at("block_size_n"));
  InvokeTritonKernel(kernel_name, args, map, grid_x, grid_y, 1, stream);
}

#define INVOKE_FUSED_BATCHED_MOE_KERNEL(T)                                                                           \
  template void TritonWrapper::InvokeFusedBatchedMoeKernel<T>(                                                       \
      void* a, void* b, void* c, void* expert_num_tokens, void* a_scale, void* b_scale, void* b_zp,                  \
      int max_num_tokens, int n, int k, int num_experts, int a_stride0, int a_stride1, int a_stride2, int b_stride0, \
      int b_stride1, int b_stride2, int c_stride0, int c_stride1, int c_stride2, int block_shape0, int block_shape1, \
      int top_k, bool use_fp8_w8a8, bool use_int8_w8a16, bool per_act_token_quant,                                   \
      std::unordered_map<std::string, int> config, cudaStream_t stream)
INVOKE_FUSED_BATCHED_MOE_KERNEL(float);
INVOKE_FUSED_BATCHED_MOE_KERNEL(half);
INVOKE_FUSED_BATCHED_MOE_KERNEL(__nv_bfloat16);
#undef INVOKE_FUSED_BATCHED_MOE_KERNEL

template <typename T>
void TritonWrapper::InvokeMhcPreBigFuseKernel(void* gemm_out_mul, void* gemm_out_sqrsum, void* mhc_scale,
                                              void* mhc_base, void* residual, void* post_mix, void* comb_mix,
                                              void* layer_input, int num_tokens, int hidden_size, float rms_eps,
                                              float mhc_pre_eps, float mhc_sinkhorn_eps, float mhc_post_mult_value,
                                              int sinkhorn_repeat, int n_splits, int mhc_mult, cudaStream_t stream) {
  std::string kernel_name = "mhc_pre_big_fuse_kernel";

  void* args[] = {TRITON_ARGS(&comb_mix, &gemm_out_mul, &gemm_out_sqrsum, &layer_input, &mhc_base, &mhc_scale,
                              &post_mix, &residual, &num_tokens)};
  std::unordered_map<std::string, std::string> map = {{"hidden_size", ConvertToString(hidden_size)},
                                                      {"rms_eps", ConvertToString(rms_eps)},
                                                      {"mhc_pre_eps", ConvertToString(mhc_pre_eps)},
                                                      {"mhc_sinkhorn_eps", ConvertToString(mhc_sinkhorn_eps)},
                                                      {"mhc_post_mult_value", ConvertToString(mhc_post_mult_value)},
                                                      {"sinkhorn_repeat", ConvertToString(sinkhorn_repeat)},
                                                      {"n_splits", ConvertToString(n_splits)},
                                                      {"mhc_mult", ConvertToString(mhc_mult)}};
  InvokeTritonKernel(kernel_name, args, map, num_tokens, 1, 1, stream, /*allow_pdl=*/true, 96, 1, 1);
}
#define INVOKE_MHC_PRE_BIG_FUSE_KERNEL(T)                                                                           \
  template void TritonWrapper::InvokeMhcPreBigFuseKernel<T>(void*, void*, void*, void*, void*, void*, void*, void*, \
                                                            int, int, float, float, float, float, int, int, int,    \
                                                            cudaStream_t)
INVOKE_MHC_PRE_BIG_FUSE_KERNEL(float);
INVOKE_MHC_PRE_BIG_FUSE_KERNEL(half);
INVOKE_MHC_PRE_BIG_FUSE_KERNEL(__nv_bfloat16);
#undef INVOKE_MHC_PRE_BIG_FUSE_KERNEL

template <typename T>
void TritonWrapper::InvokeMhcPreBigFuseWithNormKernel(void* gemm_out_mul, void* gemm_out_sqrsum, void* mhc_scale,
                                                      void* mhc_base, void* residual, void* norm_weight, void* post_mix,
                                                      void* comb_mix, void* layer_input, int num_tokens,
                                                      int hidden_size, float rms_eps, float mhc_pre_eps,
                                                      float mhc_sinkhorn_eps, float mhc_post_mult_value,
                                                      int sinkhorn_repeat, int n_splits, int mhc_mult,
                                                      cudaStream_t stream) {
  std::string kernel_name = "mhc_pre_big_fuse_with_norm_kernel";

  // TileLang lowers `T.prim_func` params in alphabetical order; mirror that.
  void* args[] = {TRITON_ARGS(&comb_mix, &gemm_out_mul, &gemm_out_sqrsum, &layer_input, &mhc_base, &mhc_scale,
                              &norm_weight, &post_mix, &residual, &num_tokens)};
  std::unordered_map<std::string, std::string> map = {{"hidden_size", ConvertToString(hidden_size)},
                                                      {"rms_eps", ConvertToString(rms_eps)},
                                                      {"mhc_pre_eps", ConvertToString(mhc_pre_eps)},
                                                      {"mhc_sinkhorn_eps", ConvertToString(mhc_sinkhorn_eps)},
                                                      {"mhc_post_mult_value", ConvertToString(mhc_post_mult_value)},
                                                      {"sinkhorn_repeat", ConvertToString(sinkhorn_repeat)},
                                                      {"n_splits", ConvertToString(n_splits)},
                                                      {"mhc_mult", ConvertToString(mhc_mult)}};
  InvokeTritonKernel(kernel_name, args, map, num_tokens, 1, 1, stream, /*allow_pdl=*/true, 96, 1, 1);
}
#define INVOKE_MHC_PRE_BIG_FUSE_WITH_NORM_KERNEL(T)                                                                  \
  template void TritonWrapper::InvokeMhcPreBigFuseWithNormKernel<T>(void*, void*, void*, void*, void*, void*, void*, \
                                                                    void*, void*, int, int, float, float, float,     \
                                                                    float, int, int, int, cudaStream_t)
INVOKE_MHC_PRE_BIG_FUSE_WITH_NORM_KERNEL(float);
INVOKE_MHC_PRE_BIG_FUSE_WITH_NORM_KERNEL(half);
INVOKE_MHC_PRE_BIG_FUSE_WITH_NORM_KERNEL(__nv_bfloat16);
#undef INVOKE_MHC_PRE_BIG_FUSE_WITH_NORM_KERNEL

template <typename T>
void TritonWrapper::InvokeMhcHeadBigFuseKernel(void* gemm_out_mul, void* gemm_out_sqrsum, void* mhc_scale,
                                               void* mhc_base, void* residual, void* layer_input, int num_tokens,
                                               int hidden_size, float rms_eps, float mhc_pre_eps, int n_splits,
                                               int mhc_mult, cudaStream_t stream) {
  std::string kernel_name = "mhc_head_big_fuse_kernel";

  // TileLang lowers `T.prim_func` params in alphabetical order; mirror that.
  void* args[] = {
      TRITON_ARGS(&gemm_out_mul, &gemm_out_sqrsum, &layer_input, &mhc_base, &mhc_scale, &residual, &num_tokens)};
  std::unordered_map<std::string, std::string> map = {{"hidden_size", ConvertToString(hidden_size)},
                                                      {"rms_eps", ConvertToString(rms_eps)},
                                                      {"mhc_pre_eps", ConvertToString(mhc_pre_eps)},
                                                      {"n_splits", ConvertToString(n_splits)},
                                                      {"mhc_mult", ConvertToString(mhc_mult)}};
  InvokeTritonKernel(kernel_name, args, map, num_tokens, 1, 1, stream, /*allow_pdl=*/true, 64, 1, 1);
}
#define INVOKE_MHC_HEAD_BIG_FUSE_KERNEL(T)                                                                       \
  template void TritonWrapper::InvokeMhcHeadBigFuseKernel<T>(void*, void*, void*, void*, void*, void*, int, int, \
                                                             float, float, int, int, cudaStream_t)
INVOKE_MHC_HEAD_BIG_FUSE_KERNEL(float);
INVOKE_MHC_HEAD_BIG_FUSE_KERNEL(half);
INVOKE_MHC_HEAD_BIG_FUSE_KERNEL(__nv_bfloat16);
#undef INVOKE_MHC_HEAD_BIG_FUSE_KERNEL

template <typename T>
void TritonWrapper::InvokeAttnResKernel(void* prefix, void* delta, void* blocks, void* norm_weight, void* qk_weight,
                                        void* output_norm_weight, void* output, int num_tokens, int hidden_size,
                                        int num_blocks, bool write_block, cudaStream_t stream) {
  static_assert(std::is_same_v<T, __nv_bfloat16>, "InvokeAttnResKernel only supports __nv_bfloat16.");
  std::string kernel_name = "_attn_res_kernel";

  bool has_delta = delta != nullptr;
  bool apply_output_norm = output_norm_weight != nullptr;
  // Heuristic config
  int block_l = (num_tokens >= 256 || num_blocks <= 1) ? 1 : 4;

  // Triton drops optional pointer args from the compiled cubin signature when
  // the corresponding specialization flag turns them off: `delta` disappears
  // when HAS_DELTA=0, `output_norm_weight` disappears when APPLY_OUTPUT_NORM=0.
  // Assemble the arg list to match the cubin's actual param order (append the
  // Triton >= 3.x implicit scratch pair via TRITON_ARGS at the end).
  std::vector<void*> args;
  args.push_back(&prefix);
  if (has_delta) {
    args.push_back(&delta);
  }
  args.push_back(&blocks);
  args.push_back(&norm_weight);
  args.push_back(&qk_weight);
  if (apply_output_norm) {
    args.push_back(&output_norm_weight);
  }
  args.push_back(&output);
  args.push_back(&kTritonScratchZero);
  args.push_back(&kTritonScratchZero);

  std::unordered_map<std::string, std::string> map = {{"H", ConvertToString(hidden_size)},
                                                      {"NB", ConvertToString(num_blocks)},
                                                      {"HD", ConvertToString(static_cast<int>(has_delta))},
                                                      {"WB", ConvertToString(static_cast<int>(write_block))},
                                                      {"ON", ConvertToString(static_cast<int>(apply_output_norm))},
                                                      {"BL", ConvertToString(block_l)}};

  InvokeTritonKernel(kernel_name, args.data(), map, num_tokens, 1, 1, stream);
}
#define INVOKE_ATTN_RES_KERNEL(T)                                                                            \
  template void TritonWrapper::InvokeAttnResKernel<T>(                                                       \
      void* prefix, void* delta, void* blocks, void* norm_weight, void* qk_weight, void* output_norm_weight, \
      void* output, int num_tokens, int hidden_size, int num_blocks, bool write_block, cudaStream_t stream)
INVOKE_ATTN_RES_KERNEL(__nv_bfloat16);
#undef INVOKE_ATTN_RES_KERNEL

}  // namespace ksana_llm
