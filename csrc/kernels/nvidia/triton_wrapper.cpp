/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "kernels/nvidia/triton_wrapper.h"
#include "kernels/nvidia/triton_args.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <filesystem>  // NOLINT
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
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

TritonWrapper::TritonWrapper() {
  InitKernelsDir();

  kernel_key_map_["lpar_amax"] = {};
  kernel_key_map_["lpar_amax_finish"] = {};
  kernel_key_map_["lpar_quantize"] = {"MODE"};
  kernel_key_map_["lpar_restore"] = {"MODE"};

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
  kernel_key_map_["mhc_reduce_sinkhorn_kernel"] = {
      "hidden_size",         "rms_eps",         "mhc_pre_eps", "mhc_sinkhorn_eps",
      "mhc_post_mult_value", "sinkhorn_repeat", "n_splits",    "mhc_mult"};
  kernel_key_map_["mhc_apply_pre_kernel"] = {"hidden_size", "mhc_mult"};
  kernel_key_map_["mhc_apply_pre_with_norm_kernel"] = {"hidden_size", "norm_eps", "mhc_mult"};
  kernel_key_map_["_quant_tensor_kernel"] = {"N"};
  kernel_key_map_["_silu_and_mul_quant_kernel"] = {"N"};
  kernel_key_map_["_silu_and_mul_quant_ep_kernel"] = {"N"};
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  kernel_key_map_["_fp4_quant_tensor_kernel"] = {"N"};
  kernel_key_map_["_silu_and_mul_fp4_quant_kernel"] = {"N"};
  kernel_key_map_["_silu_and_mul_fp4_quant_ep_kernel"] = {"N"};
#endif
  // (hidden_size H, num_blocks NB, has_delta HD, write_block WB, apply_output_norm ON, block_l BL).
  kernel_key_map_["_attn_res_kernel"] = {"H", "NB", "HD", "WB", "ON", "BL"};
  // (pool_size PS, tail_size TS, slots_per_page SPP, page_size PGS, head_dim
  //  HD, preshuffle_tile PT, round_scale RS, has_write_mask HWM).
  kernel_key_map_["_kpool_decode_update_and_maybe_write_cache_kernel"] = {"PS", "TS", "SPP", "PGS", "HD", "PT", "RS"};
  kernel_key_map_["_kpool_write_tail_and_maybe_compress_kernel"] = {"N", "PS", "TS", "SPP", "HD", "RS"};
  kernel_key_map_["_kpool_assemble_softmax_rotate_write_cache_kernel"] = {"PS", "TS", "SPP", "HD", "PT", "RS", "HWM"};
  kernel_key_map_["_scatter_kpool_tail_updates_kernel"] = {"PS", "TS", "HD"};
  // (candidate block size G, logits dtype LD, seq_lens dtype LI). Dtypes are
  // baked into the cubin's pointer params, so they are part of the file name.
  kernel_key_map_["_candidate_scores_kernel"] = {"G", "LD", "LI"};
  kernel_key_map_["_candidate_flags_kernel"] = {"G", "K"};
  kernel_key_map_["_mask_candidates_kernel"] = {"G", "LD", "LI"};
  kernel_key_map_["causal_conv1d_fwd_kernel"] = {"D", "W"};
  kernel_key_map_["causal_conv1d_update_kernel"] = {"D", "W", "MODE", "NP2", "COMMIT"};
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
  kernel_key_map_["fused_sigmoid_gating_delta_rule_update_kernel"] = {"H",  "MODE", "NP2", "BK",
                                                                      "BV", "LB",   "SSM", "COMMIT"};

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
  // SSM（rec state 池 dtype）置于末尾：键序决定 cubin 文件名，须与 gen_gdn_cubins.py 一致。
  kernel_key_map_["gdn_chunk_gated_delta_rule_fwd_kernel_h_blockdim64"] = {
      "H",    "Hg", "K", "V", "BT",    "BV",           "G",  "GK", "INIT", "STORE",
      "SAVE", "VL", "W", "S", "H0OFF", "compute_type", "SSM"};
  kernel_key_map_["chunk_fwd_kernel_o"] = {"H", "Hg", "K", "V", "BT", "BK", "BV", "G", "VL", "W", "S", "compute_type"};
  kernel_key_map_["merge_16x16_to_64x64_inverse_kernel"] = {"H", "BT", "TMA", "VL", "DP", "W", "S", "compute_type"};
  kernel_key_map_["gdn_recompute_w_u_fwd_kernel"] = {"H",  "Hg", "K", "V", "BT",          "BK",
                                                     "BV", "VL", "W", "S", "compute_type"};
  kernel_key_map_["fused_recurrent_gated_delta_rule_packed_decode_kernel"] = {
      "SMQ", "SA", "SB", "SISQ", "H", "HV", "K", "V", "BK", "BV", "SPT", "L2N", "W", "S", "compute_type", "SSM"};
  kernel_key_map_["fused_recurrent_gated_delta_rule_fwd_kernel"] = {
      "H",   "HV",  "K",   "V",  "BK",   "BV",  "SISQ", "SIT", "UIS",          "INP",
      "IBH", "L2N", "VAR", "CB", "SPEC", "KDA", "W",    "S",   "compute_type", "SSM"};

  kernel_key_map_["moe_fused_mul_sum_kernel"] = {"is_ep", "top_k", "size", "BLOCK_M", "BLOCK_K"};

  // Qwen4-Exp HyperConnection fused mix (persistent 1 CTA/SM).
  // Constexpr keys: HC (branches), HS (per-branch hidden), LOWRANK.
  // BLOCK_N/K/J/R and ROWS are hardcoded upstream (kernel targets bs<=16 decode),
  // so they aren't part of the AOT variant key.
  kernel_key_map_["_hc_mix_persistent_kernel"] = {"HC", "HS", "LOWRANK"};

  // Qwen4-Exp PLE ngram hash (triton AOT). The constexpr geometry
  // (NGRAM_SIZE=3, HEADS_PER_NGRAM=8, NGRAM_HEADS=16, BLOCK_SIZE=256) is fixed
  // by the model config family, so no keys participate in the AOT variant key.
  kernel_key_map_["_qwen4_ngram_hash_kernel"] = {};
}

TritonWrapper::TritonWrapper(std::unordered_map<std::string, std::vector<std::string>> kernel_key_map)
    : kernel_key_map_(std::move(kernel_key_map)) {
  InitKernelsDir();
}

namespace {

// "sm90", "sm120" — mirrors the /sm<SM> component CMakeLists.txt appends to the
// SHARED triton kernel roots. Empty when the device cannot be queried, in which
// case callers fall back to the flat layout rather than guessing.
std::string CurrentDeviceSmSuffix() {
  const int sm = GetCurrentDeviceSmVersion();
  if (sm <= 0) {
    return "";
  }
  return fmt::format("sm{}", sm);
}

// True when the directory holds at least one job subdirectory with a kernel
// artifact, i.e. it is a real generated tree and not a directory CMake created
// as a side effect of resolving a path.
bool HasKernelTree(const std::string& dir) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) {
    return false;
  }
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    std::error_code entry_ec;
    if (!it->is_directory(entry_ec)) {
      continue;
    }
    const std::string name = it->path().filename().string();
    if (name == "md5_sum" || name == ".generating" || (!name.empty() && name.front() == '.')) {
      continue;
    }
    for (fs::directory_iterator sub(it->path(), entry_ec), sub_end; !entry_ec && sub != sub_end;
         sub.increment(entry_ec)) {
      if (sub->is_regular_file(entry_ec)) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

void TritonWrapper::InitKernelsDir() {
  // Pick a single kernel directory by priority. We intentionally select ONE
  // directory (never a union across directories) so that all kernels come from
  // the same build, avoiding an inconsistent mix.
  //
  // Same tree as cmake TRITON_KERNEL_PATH, cwd-independent:
  //   1. ${KSANA_TRITON_KERNEL_PATH}/sm<SM>/triton_kernel_files  (shared roots)
  //      plus the flat ${KSANA_TRITON_KERNEL_PATH}/triton_kernel_files, which is
  //      what KSANA_TRITON_NO_SM_SUFFIX=1 and a caller-provided layout use.
  //   2. TRITON_KERNEL_PATH                                      (baked by cmake)
  //
  // The architecture component exists because the "kernels already generated"
  // stamp hashes the kernel source only and carries no architecture, and the
  // generator compiles for whichever card it lands on. Keep this in step with
  // the TRITON_KERNEL_PATH block in CMakeLists.txt.
  //
  // The /sm<SM> candidate is only taken when it actually contains kernels. A
  // directory that merely exists is not enough: CI downloads a flat tarball into
  // build/triton_kernel_files while CMake may also have created
  // build/sm90/triton_kernel_files, and preferring the empty one broke every
  // Triton test.
  const char* env_path = std::getenv("KSANA_TRITON_KERNEL_PATH");
  if (env_path != nullptr && env_path[0] != '\0') {
    const std::string sm = CurrentDeviceSmSuffix();
    if (!sm.empty()) {
      const std::string with_sm = fmt::format("{}/{}/triton_kernel_files", env_path, sm);
      if (HasKernelTree(with_sm)) {
        kernels_dir_ = with_sm;
        KLLM_LOG_INFO << "Using triton kernel dir from KSANA_TRITON_KERNEL_PATH: " << kernels_dir_;
        return;
      }
    }
    kernels_dir_ = fmt::format("{}/triton_kernel_files", env_path);
    KLLM_LOG_INFO << "Using triton kernel dir from KSANA_TRITON_KERNEL_PATH (flat layout): " << kernels_dir_;
    return;
  }

#ifndef TRITON_KERNEL_PATH
#  error "TRITON_KERNEL_PATH must be compiled in from cmake (absolute default kernel dir)"
#endif
  // Assign the baked default FIRST. It is the answer whenever nothing better is
  // available: no CUDA device (unit tests, packaging hosts) means no architecture
  // to append, and an unassigned kernels_dir_ would be the empty string here.
  kernels_dir_ = TRITON_KERNEL_PATH;
  // Then prefer a populated per-architecture sibling, which is the layout cmake
  // writes for the shared roots. The baked path may already carry /sm<N> itself,
  // in which case the probe below simply finds nothing and the default stands.
  const std::string sm = CurrentDeviceSmSuffix();
  if (!sm.empty()) {
    const std::string with_sm = fmt::format("{}/{}/triton_kernel_files", TRITON_KERNEL_PATH, sm);
    if (HasKernelTree(with_sm)) {
      kernels_dir_ = with_sm;
    }
  }
  KLLM_LOG_INFO << "KSANA_TRITON_KERNEL_PATH is not set; using compiled TRITON_KERNEL_PATH: " << kernels_dir_;
}

void TritonWrapper::SetKernelsDir(const std::string& kernels_dir) { kernels_dir_ = kernels_dir; }

namespace {
std::vector<std::string> FindKernelArtifactPaths(const std::string& directory, const std::string& filename) {
  std::vector<std::string> hits;
  std::error_code ec;
  for (fs::directory_iterator entry(directory, ec), end; !ec && entry != end; entry.increment(ec)) {
    std::error_code entry_error;
    if (!entry->is_directory(entry_error)) {
      continue;
    }
    const std::string dir_name = entry->path().filename().string();
    if (dir_name == "md5_sum" || (!dir_name.empty() && dir_name.front() == '.')) {
      continue;
    }
    const fs::path candidate = entry->path() / filename;
    if (fs::is_regular_file(candidate, entry_error)) {
      hits.push_back(candidate.string());
    }
  }
  return hits;
}
}  // namespace

std::string TritonWrapper::ResolveKernelArtifact(const std::string& stem, const std::string& ext) const {
  const std::string filename = stem + ext;
  const auto hits = FindKernelArtifactPaths(kernels_dir_, filename);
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

std::optional<std::string> TritonWrapper::FindTritonKernel(
    const std::string& kernel_base_name, const std::unordered_map<std::string, std::string>& map) const {
  const auto kernel_name = ConstructKernelName(kernel_base_name, map);
  if (!kernel_name) {
    return std::nullopt;
  }
  // 与 ResolveKernelArtifact 同判据（跳过 md5_sum / 隐藏目录，要求恰好一个 job
  // 子目录命中），但绝不抛错；cubin 与 json 必须成对存在才视为可用。
  for (const std::string ext : {".cubin", ".json"}) {
    if (FindKernelArtifactPaths(kernels_dir_, *kernel_name + ext).size() != 1) {
      return std::nullopt;
    }
  }
  return kernel_name;
}

std::optional<std::string> TritonWrapper::ConstructKernelName(
    const std::string& kernel_base_name, const std::unordered_map<std::string, std::string>& map) const {
  // 根据关键 key 的组合顺序,获取本地文件的文件名
  const auto key_it = kernel_key_map_.find(kernel_base_name);
  if (key_it == kernel_key_map_.end()) {
    KLLM_LOG_ERROR << fmt::format("Could not get triton kernel [{}]'s config from local file!", kernel_base_name);
    return std::nullopt;
  }
  std::string kernel_name = kernel_base_name;
  for (auto& key : key_it->second) {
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

  // CUDA stream handles are opaque; default streams also need a device-specific module cache entry.
  int device_id = 0;
  CUDA_CHECK(cudaGetDevice(&device_id));
  const uintptr_t stream_key = reinterpret_cast<uintptr_t>(stream);
  const std::string kernel_stream_name = fmt::format("{}_Device_{}_Stream_{}", *kernel_name, device_id, stream_key);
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

namespace {
// Match the AOT metadata in dsv41_indexer/generate_indexer_candidate_scoring.py.
constexpr int kIndexerCandidateAbiVersion = 2;
constexpr int kIndexerCandidateClearTile = 1024;
constexpr int kIndexerCandidateScoreTile = 128;
constexpr std::array<int, 3> kIndexerCandidatePageSizes{64, 128, 256};
constexpr char kIndexerCandidateSortName[] = "_indexer_candidate_sort";
constexpr char kIndexerCandidateClearName[] = "_indexer_candidate_clear";
constexpr char kIndexerCandidateScoreName[] = "_indexer_candidate_mqa";

std::string IndexerCandidatePageSuffix(int page_size) { return fmt::format("_H_32_D_128_PAGE_{}", page_size); }

struct IndexerCandidateArtifact {
  std::string metadata;
  std::string cubin;
};

struct IndexerCandidateArtifacts {
  IndexerCandidateArtifact sort;
  IndexerCandidateArtifact clear;
  IndexerCandidateArtifact score;
  std::unordered_map<int, std::shared_ptr<const IndexerCandidateKernels>> per_device;
};

IndexerCandidateArtifact FindIndexerCandidateArtifact(const std::string& kernels_dir, const std::string& stem,
                                                      fs::path& job_dir) {
  const auto configs = FindKernelArtifactPaths(kernels_dir, stem + ".json");
  const auto cubins = FindKernelArtifactPaths(kernels_dir, stem + ".cubin");
  if (configs.size() != 1 || cubins.size() != 1) {
    throw std::runtime_error(fmt::format("{} needs one JSON and one cubin, found {} and {}", stem, configs.size(),
                                         cubins.size()));
  }
  const auto directory = fs::path(configs.front()).parent_path();
  if (directory != fs::path(cubins.front()).parent_path() || (!job_dir.empty() && directory != job_dir)) {
    throw std::runtime_error(fmt::format("{} is split across AOT job directories", stem));
  }
  job_dir = directory;
  return {configs.front(), cubins.front()};
}
}  // namespace

bool TritonWrapper::HasAnyIndexerCandidateArtifacts() const {
  auto has_files = [&](const std::string& stem) {
    return !FindKernelArtifactPaths(kernels_dir_, stem + ".json").empty() ||
           !FindKernelArtifactPaths(kernels_dir_, stem + ".cubin").empty();
  };
  return has_files(kIndexerCandidateSortName) || has_files(kIndexerCandidateClearName) ||
         std::any_of(kIndexerCandidatePageSizes.begin(), kIndexerCandidatePageSizes.end(), [&](int page) {
           return has_files(kIndexerCandidateScoreName + IndexerCandidatePageSuffix(page));
         });
}

std::shared_ptr<const IndexerCandidateKernels> TritonWrapper::PrepareIndexerCandidateKernels(int page_size) {
  KLLM_CHECK(std::find(kIndexerCandidatePageSizes.begin(), kIndexerCandidatePageSizes.end(), page_size) !=
             kIndexerCandidatePageSizes.end());
  const std::string key = fmt::format("{}:{}", kernels_dir_, page_size);
  // Resolve the entire bundle before touching CUDA. Cache discovery failures independently of the device.
  static thread_local std::unordered_map<std::string, std::optional<IndexerCandidateArtifacts>> bundles;
  auto [bundle, first_probe] = bundles.try_emplace(key);
  if (first_probe) {
    try {
      fs::path job_dir;
      bundle->second = IndexerCandidateArtifacts{
          FindIndexerCandidateArtifact(kernels_dir_, kIndexerCandidateSortName, job_dir),
          FindIndexerCandidateArtifact(kernels_dir_, kIndexerCandidateClearName, job_dir),
          FindIndexerCandidateArtifact(kernels_dir_, kIndexerCandidateScoreName + IndexerCandidatePageSuffix(page_size),
                                       job_dir),
          {}};
    } catch (const std::runtime_error& error) {
      KLLM_LOG_WARNING << "Indexer candidate scoring unavailable, using legacy scoring: " << error.what();
    }
  }
  if (!bundle->second) return nullptr;

  auto& artifacts = *bundle->second;
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  auto [cached, inserted] = artifacts.per_device.try_emplace(device);
  if (!inserted) return cached->second;

  constexpr int kWarpSize = 32;
  int max_threads_per_block = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&max_threads_per_block, cudaDevAttrMaxThreadsPerBlock, device));
  auto load = [&](const IndexerCandidateArtifact& artifact, const std::string& base, int expected_tile,
                  int artifact_page) {
    const std::string stem = fs::path(artifact.metadata).stem().string();
    std::ifstream input(artifact.metadata);
    const auto metadata = nlohmann::json::parse(input, nullptr, false);
    const nlohmann::json expected = {{"abi_version", kIndexerCandidateAbiVersion},
                                     {"capacity", IndexerCandidateKernels::kCapacity},
                                     {"group", IndexerCandidateKernels::kGroup},
                                     {"tile", expected_tile},
                                     {"page_size", artifact_page}};
    if (!metadata.contains("indexer_candidate") || metadata["indexer_candidate"] != expected) {
      throw std::runtime_error(fmt::format("{} has incompatible AOT metadata, expected {}", stem, expected.dump()));
    }
    auto kernel = std::shared_ptr<TritonKernel>(new TritonKernel{}, [](TritonKernel* kernel) {
      if (kernel->module != nullptr) (void)cuModuleUnload(kernel->module);
      delete kernel;
    });
    kernel->shm_size = metadata.at("shm_size").get<int>();
    const auto num_warps = metadata.at("num_warps").get<int64_t>();
    kernel->num_stages = metadata.at("num_stages").get<int>();
    if (kernel->shm_size < 0 || num_warps <= 0 || num_warps > max_threads_per_block / kWarpSize) {
      throw std::runtime_error(fmt::format("{} has invalid launch metadata", stem));
    }
    kernel->num_warps = static_cast<int>(num_warps);
    kernel->block_x = kernel->num_warps * kWarpSize;
    kernel->block_y = kernel->block_z = 1;
    kernel->kernel_name = base;
    // Driver errors in an optional artifact must not use the mandatory-kernel abort path.
    auto check = [&](CUresult result, const char* operation) {
      if (result != CUDA_SUCCESS) {
        throw std::runtime_error(
            fmt::format("{}: {} returned CUDA error {}", stem, operation, static_cast<int>(result)));
      }
    };
    check(cuModuleLoad(&kernel->module, artifact.cubin.c_str()), "cuModuleLoad");
    check(cuModuleGetFunction(&kernel->kernel, kernel->module, base.c_str()), "cuModuleGetFunction");
    check(cuFuncSetAttribute(kernel->kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kernel->shm_size),
          "cuFuncSetAttribute");
    return kernel;
  };
  try {
    auto prepared = std::make_shared<IndexerCandidateKernels>();
    prepared->sort = load(artifacts.sort, kIndexerCandidateSortName, IndexerCandidateKernels::kCapacity, 0);
    prepared->clear = load(artifacts.clear, kIndexerCandidateClearName, kIndexerCandidateClearTile, 0);
    prepared->score = load(artifacts.score, kIndexerCandidateScoreName, kIndexerCandidateScoreTile, page_size);
    cached->second = std::move(prepared);
  } catch (const nlohmann::json::exception& error) {
    KLLM_LOG_WARNING << "Indexer candidate scoring unavailable, using legacy scoring: " << error.what();
  } catch (const std::runtime_error& error) {
    KLLM_LOG_WARNING << "Indexer candidate scoring unavailable, using legacy scoring: " << error.what();
  }
  return cached->second;
}

namespace {
void LaunchIndexerCandidate(const TritonKernel& kernel, void** args, unsigned x, unsigned y, cudaStream_t stream) {
  // These artifacts use ordinary stream dependencies, without the PDL protocol.
  CUDA_CHECK_WITH_LOG(cuLaunchKernel(kernel.kernel, x, y, 1, kernel.block_x, kernel.block_y, kernel.block_z,
                                    kernel.shm_size, stream, args, nullptr),
                      "Indexer candidate launch");
}
}  // namespace

void TritonWrapper::SortIndexerCandidates(const IndexerCandidateKernels& kernels, int32_t* candidates,
                                          const int32_t* row_lens, int rows, cudaStream_t stream) {
  if (rows == 0) return;
  auto args = TritonArgs(&candidates, &row_lens);
  LaunchIndexerCandidate(*kernels.sort, args.data(), rows, 1, stream);
}

void TritonWrapper::ScoreIndexerCandidates(const IndexerCandidateKernels& kernels, const uint8_t* query,
                                           const void* cache, const float* weights, const int32_t* block_table,
                                           const int32_t* lengths, const int32_t* candidates,
                                           const int32_t* batch_ids, float* logits, int rows, int width,
                                           int table_stride, int cache_stride, int queries_per_request,
                                           cudaStream_t stream) {
  if (rows == 0) return;
  const int64_t elements = static_cast<int64_t>(rows) * width;
  KLLM_CHECK(elements > 0 && elements <= std::numeric_limits<int>::max());
  int count = static_cast<int>(elements);
  auto clear_args = TritonArgs(&logits, &count);
  LaunchIndexerCandidate(*kernels.clear, clear_args.data(), CeilDiv(count, kIndexerCandidateClearTile), 1, stream);
  auto args = TritonArgs(&query, &cache, &cache, &weights, &block_table, &lengths, &candidates, &batch_ids,
                         &logits, &table_stride, &cache_stride, &width, &queries_per_request);
  constexpr int kCandidatePositions = IndexerCandidateKernels::kCapacity * IndexerCandidateKernels::kGroup;
  static_assert(kCandidatePositions % kIndexerCandidateScoreTile == 0);
  LaunchIndexerCandidate(*kernels.score, args.data(), kCandidatePositions / kIndexerCandidateScoreTile, rows, stream);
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

  auto args = TritonArgs(&a, &b, &c, &a_scale, &b_scale, &topk_weights, &sorted_token_ids, &expert_ids,
                         &num_tokens_post_padded, &n, &k, &max_num_tokens_padded, &numel);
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
  InvokeTritonKernel(kernel_name, args.data(), map, grid_x, 1, 1, stream, /*allow_pdl=*/false);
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

  auto args = TritonArgs(&a, &b, &c, &b_scale, &b_zp, &topk_weights, &sorted_token_ids, &expert_ids,
                         &num_tokens_post_padded, &n, &k, &max_num_tokens_padded, &numel);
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
  InvokeTritonKernel(kernel_name, args.data(), map, grid_x, 1, 1, stream);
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

  auto args = TritonArgs(&a, &b, &c, &a_scale, &b_scale, &topk_weights, &sorted_token_ids, &expert_ids,
                         &num_tokens_post_padded, &n, &k, &max_num_tokens_padded, &numel);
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
  InvokeTritonKernel(kernel_name, args.data(), map, grid_x, 1, 1, stream);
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

  auto args = TritonArgs(&a, &b, &c, &a_scale, &b_scale, &topk_weights, &sorted_token_ids, &expert_ids,
                         &num_tokens_post_padded, &n, &k, &max_num_tokens_padded, &numel);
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
  InvokeTritonKernel(kernel_name, args.data(), map, grid_x, 1, 1, stream);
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
  // humming >= 0.1.13 _quant_tensor_kernel has a 6th runtime param M_ROWS
  // (scale-buffer row count; only read by the M_MAJOR/MX_PACK store paths,
  // which are constexpr-compiled out, but the launch slot still exists).
  int m_rows = num_tokens;

  void* x_ptr = const_cast<T*>(input);
  void* xq_ptr = output;
  void* scale_ptr = scale;

  auto args = TritonArgs(&x_ptr, &xq_ptr, &scale_ptr, &stride_x, &num_blocks, &m_rows);

  std::unordered_map<std::string, std::string> map = {{"N", ConvertToString(hidden_size)}};

  size_t grid_x = static_cast<size_t>(num_tokens);
  InvokeTritonKernel(kernel_name, args.data(), map, grid_x, 1, 1, stream);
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

  auto args = TritonArgs(&x_ptr, &xq_ptr, &scale_ptr, &stride_x, &num_blocks);

  std::unordered_map<std::string, std::string> map = {{"N", ConvertToString(inter_size)}};

  size_t grid_x = static_cast<size_t>(num_tokens);
  InvokeTritonKernel(kernel_name, args.data(), map, grid_x, 1, 1, stream);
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

  auto args = TritonArgs(&topk_ids_ptr, &x_ptr, &xq_ptr, &scale_ptr, &stride_x, &num_blocks);

  std::unordered_map<std::string, std::string> map = {{"N", ConvertToString(inter_size)}};

  size_t grid_x = static_cast<size_t>(num_tokens);
  InvokeTritonKernel(kernel_name, args.data(), map, grid_x, 1, 1, stream);
}

#define INVOKE_HUMMING_FUSED_SILU_MUL_QUANT_EP(T)                                                          \
  template void TritonWrapper::InvokeHummingFusedSiluAndMulFp8QuantEp<T>(                                  \
      const T* input, float* scale, void* output, const int32_t* topk_ids, int inter_size, int num_tokens, \
      float swiglu_limit, cudaStream_t stream)
INVOKE_HUMMING_FUSED_SILU_MUL_QUANT_EP(float);
INVOKE_HUMMING_FUSED_SILU_MUL_QUANT_EP(half);
INVOKE_HUMMING_FUSED_SILU_MUL_QUANT_EP(__nv_bfloat16);
#undef INVOKE_HUMMING_FUSED_SILU_MUL_QUANT_EP
#if (defined(HAS_SM120) || defined(HAS_SM120A))

// FP4 kernels are compiled from BF16 inputs; the e2m1/e8m0 cubins do not
// encode a compute_type in their name key, so dispatching a non-BF16 T would
// silently load the BF16 cubin and reinterpret the data.  Guard with a
// runtime throw (not static_assert) so the three explicit instantiations
// still link cleanly when callers dispatch via DISPATCH_BY_3_DTYPE; the dead
// branch is elided by the compiler for T == __nv_bfloat16.
template <typename T>
void TritonWrapper::InvokeHummingFp4Quant(const T* input, void* sf, void* output, int hidden_size, int num_tokens,
                                          cudaStream_t stream) {
  if constexpr (!std::is_same_v<T, __nv_bfloat16>) {
    KLLM_THROW(
        "InvokeHummingFp4Quant currently only supports __nv_bfloat16; the triton cubin is bf16-only and "
        "the kernel name key does not encode a compute_type.");
  }

  if (num_tokens <= 0) return;

  constexpr int kGroupSize = 32;  // MXFP4 group size (E8M0 scale per 32 elements)
  if (hidden_size % kGroupSize != 0) {
    KLLM_THROW(fmt::format("InvokeHummingFp4Quant: hidden_size {} must be a multiple of {}.", hidden_size, kGroupSize));
  }

  std::string kernel_name = "_fp4_quant_tensor_kernel";

  int stride_x = hidden_size;
  // Flat 32-element group count across all rows; the kernel derives the
  // m_major scale row stride (M rounded up to 4) from it in-kernel.
  int num_blocks = num_tokens * (hidden_size / kGroupSize);

  void* x_ptr = const_cast<T*>(input);
  void* xq_ptr = output;
  void* scale_ptr = sf;

  // .param list (5 runtime params + 2 implicit triton scratch pointers):
  //   x_ptr, xq_ptr, scale_ptr, stride_x, num_blocks
  auto args = TritonArgs(&x_ptr, &xq_ptr, &scale_ptr, &stride_x, &num_blocks);

  std::unordered_map<std::string, std::string> map = {{"N", ConvertToString(hidden_size)}};

  // GROUPS_PER_BLOCK baked at generation time with max_tokens=4096, following
  // humming's merge rule (applied when num_blocks >= 131072, i.e.
  // 4096 * N / 32 >= 131072 <=> N >= 1024; the in_range mask keeps the
  // unrolled tail correct for any runtime M).
  const int groups_per_block = hidden_size >= 1024 ? 32 : 1;
  size_t grid_x = static_cast<size_t>((num_blocks + groups_per_block - 1) / groups_per_block);
  // The generated FP4 artifacts include the GDC protocol.
  InvokeTritonKernel(kernel_name, args.data(), map, grid_x, 1, 1, stream);
}

#  define INVOKE_HUMMING_FP4_QUANT(T)                                                                              \
    template void TritonWrapper::InvokeHummingFp4Quant<T>(const T* input, void* sf, void* output, int hidden_size, \
                                                          int num_tokens, cudaStream_t stream)
INVOKE_HUMMING_FP4_QUANT(float);
INVOKE_HUMMING_FP4_QUANT(half);
INVOKE_HUMMING_FP4_QUANT(__nv_bfloat16);
#  undef INVOKE_HUMMING_FP4_QUANT

template <typename T>
void TritonWrapper::InvokeHummingFusedSiluAndMulFp4QuantEp(const T* input, void* sf, void* output, int inter_size,
                                                           int num_tokens, int moe_block_size, bool use_ep,
                                                           cudaStream_t stream) {
  if constexpr (!std::is_same_v<T, __nv_bfloat16>) {
    KLLM_THROW(
        "InvokeHummingFusedSiluAndMulFp4QuantEp currently only supports __nv_bfloat16; the triton cubin is "
        "bf16-only and the kernel name key does not encode a compute_type.");
  }

  if (num_tokens <= 0) return;

  constexpr int kGroupSize = 32;  // MXFP4 group size (E8M0 scale per 32 elements)
  if (inter_size % kGroupSize != 0) {
    KLLM_THROW(fmt::format("InvokeHummingFusedSiluAndMulFp4QuantEp: inter_size {} must be a multiple of {}.",
                           inter_size, kGroupSize));
  }
  if (moe_block_size <= 0) {
    KLLM_THROW(
        fmt::format("InvokeHummingFusedSiluAndMulFp4QuantEp: moe_block_size {} must be positive.", moe_block_size));
  }
  // moe_block_size (GEMM2 alignment) is validated but not yet consumed by the
  // kernel: the sf row stride follows the 0.1.13 m_major semantics
  // ((M + 3) / 4 * 4), which is what the MXMMA sf loader indexes with.

  // use_ep only selects the kernel variant.  The EP cubin carries a dormant
  // topk_ids row skip; this signature has no topk_ids operand, so it is
  // launched with has_topk_ids=0 / nullptr (skip disabled).  Both variants
  // are numerically identical.
  const std::string kernel_name = use_ep ? "_silu_and_mul_fp4_quant_ep_kernel" : "_silu_and_mul_fp4_quant_kernel";

  // Input stride is inter_size * 2 (gate+up concatenated).
  int stride_x = inter_size * 2;
  int num_blocks = num_tokens * (inter_size / kGroupSize);
  int has_topk_ids = 0;
  int32_t* topk_ids_ptr = nullptr;

  void* x_ptr = const_cast<T*>(input);
  void* xq_ptr = output;
  void* scale_ptr = sf;

  // Base .param list (5 runtime params): x_ptr, xq_ptr, scale_ptr, stride_x,
  // num_blocks.  EP .param list (7 runtime params): topk_ids_ptr, x_ptr,
  // xq_ptr, scale_ptr, stride_x, num_blocks, has_topk_ids.
  auto args_base = TritonArgs(&x_ptr, &xq_ptr, &scale_ptr, &stride_x, &num_blocks);
  auto args_ep = TritonArgs(&topk_ids_ptr, &x_ptr, &xq_ptr, &scale_ptr, &stride_x, &num_blocks, &has_topk_ids);

  std::unordered_map<std::string, std::string> map = {{"N", ConvertToString(inter_size)}};

  const int groups_per_block = inter_size >= 1024 ? 32 : 1;
  size_t grid_x = static_cast<size_t>((num_blocks + groups_per_block - 1) / groups_per_block);
  InvokeTritonKernel(kernel_name, use_ep ? args_ep.data() : args_base.data(), map, grid_x, 1, 1, stream);
}

#  define INVOKE_HUMMING_FUSED_SILU_MUL_FP4_QUANT_EP(T)                                                          \
    template void TritonWrapper::InvokeHummingFusedSiluAndMulFp4QuantEp<T>(                                      \
        const T* input, void* sf, void* output, int inter_size, int num_tokens, int moe_block_size, bool use_ep, \
        cudaStream_t stream)
INVOKE_HUMMING_FUSED_SILU_MUL_FP4_QUANT_EP(float);
INVOKE_HUMMING_FUSED_SILU_MUL_FP4_QUANT_EP(half);
INVOKE_HUMMING_FUSED_SILU_MUL_FP4_QUANT_EP(__nv_bfloat16);
#  undef INVOKE_HUMMING_FUSED_SILU_MUL_FP4_QUANT_EP
#endif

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

  auto args = TritonArgs(&inputs_ptr, &topk_weights_ptr, &outputs_ptr, &top_ids_ptr, &num_tokens, &stride_m);

  std::unordered_map<std::string, std::string> map = {
      {"is_ep", ConvertToString(static_cast<int>(is_ep))},
      {"top_k", ConvertToString(topk)},
      {"size", ConvertToString(hidden_size)},
      {"BLOCK_M", ConvertToString(blk_m)},
      {"BLOCK_K", ConvertToString(blk_k)},
  };

  size_t grid_x = static_cast<size_t>(CeilDiv(hidden_size, blk_k));
  size_t grid_y = static_cast<size_t>(CeilDiv(num_tokens, blk_m));
  // Generated artifacts include the GDC protocol; follow the master PDL policy.
  InvokeTritonKernel(kernel_name, args.data(), map, grid_x, grid_y, 1, stream);
}

#define INVOKE_HUMMING_MOE_FUSED_MUL_SUM(T)                                                                       \
  template void TritonWrapper::InvokeHummingMoeFusedMulSum<T>(                                                    \
      const void* input, const float* topk_weights, const void* topk_ids, void* output, int num_tokens, int topk, \
      int hidden_size, bool is_ep, cudaStream_t stream)
INVOKE_HUMMING_MOE_FUSED_MUL_SUM(float);
INVOKE_HUMMING_MOE_FUSED_MUL_SUM(half);
INVOKE_HUMMING_MOE_FUSED_MUL_SUM(__nv_bfloat16);
#undef INVOKE_HUMMING_MOE_FUSED_MUL_SUM

namespace {

// SM count of one device, read once. Used by the persistent kernels whose grid
// must equal the SM count.
int GetDeviceMultiProcessorCount(int device_id) {
  constexpr int kMaxDevices = 16;
  static std::array<std::atomic<int>, kMaxDevices> cached{};
  if (device_id < 0 || device_id >= kMaxDevices) {
    int count = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device_id));
    return count;
  }
  int count = cached[device_id].load(std::memory_order_relaxed);
  if (count == 0) {
    CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device_id));
    cached[device_id].store(count, std::memory_order_relaxed);
  }
  return count;
}

}  // namespace

template <typename T>
void TritonWrapper::InvokeHcMix(const T* hyper_input_normed, const T* w_down, const T* w_up, float* t_raw,
                                int32_t* counters, T* output, int rows, int hc, int hs, int lowrank,
                                cudaStream_t stream) {
  // The persistent kernel is launched with grid = num_ctas = (SM count on the
  // running device). This must match the num_ctas value baked into the kernel
  // args because the kernel uses it for grid barriers.
  std::string kernel_name = "_hc_mix_persistent_kernel";

  int device_id = 0;
  CUDA_CHECK(cudaGetDevice(&device_id));
  // cudaGetDeviceProperties costs ~2.6 ms per call on this driver and this
  // runs twice per decoder layer, so read just the SM count and cache it per
  // device. cudaDeviceGetAttribute is ~0.03 us.
  int num_ctas = GetDeviceMultiProcessorCount(device_id);

  // Kernel non-constexpr runtime args (order matches python signature):
  //   x_ptr, w_down_ptr, w_up_ptr, t_raw_ptr, out_ptr, counters_ptr,
  //   K, LOWRANK, HS, num_rows, num_ctas, inv_hc
  int K = hc * hs;
  int LOWRANK = lowrank;
  int HS = hs;
  int num_rows = rows;
  float inv_hc = 1.0f / static_cast<float>(hc);

  void* x_ptr = const_cast<T*>(hyper_input_normed);
  void* w_down_ptr = const_cast<T*>(w_down);
  void* w_up_ptr = const_cast<T*>(w_up);
  void* t_raw_ptr = t_raw;
  void* out_ptr = output;
  void* counters_ptr = counters;

  auto args = TritonArgs(&x_ptr, &w_down_ptr, &w_up_ptr, &t_raw_ptr, &out_ptr, &counters_ptr, &K, &LOWRANK, &HS,
                        &num_rows, &num_ctas, &inv_hc);

  std::unordered_map<std::string, std::string> map = {{"HC", ConvertToString(hc)},
                                                      {"HS", ConvertToString(hs)},
                                                      {"LOWRANK", ConvertToString(lowrank)}};

  // Persistent kernel: 1 CTA per SM, grid barriers coordinate the phases.
  size_t grid_x = static_cast<size_t>(num_ctas);
  // Programmatic dependent launch is not supported by this kernel (uses
  // device-scope atomics for its own grid barrier).
  InvokeTritonKernel(kernel_name, args.data(), map, grid_x, 1, 1, stream, /*allow_pdl=*/false);
}

#define INVOKE_HC_MIX(T)                                                                                          \
  template void TritonWrapper::InvokeHcMix<T>(const T* hyper_input_normed, const T* w_down, const T* w_up,        \
                                              float* t_raw, int32_t* counters, T* output, int rows, int hc,      \
                                              int hs, int lowrank, cudaStream_t stream)
INVOKE_HC_MIX(half);
INVOKE_HC_MIX(__nv_bfloat16);
#undef INVOKE_HC_MIX

void TritonWrapper::InvokePleNgramHash(const int64_t* contexts, const int64_t* multipliers,
                                       const int64_t* vocab_sizes, const int64_t* offsets, int64_t* output,
                                       int num_outputs, int32_t eos_token_id, cudaStream_t stream) {
  // Runtime (non-constexpr) arg order matches the python signature:
  //   contexts_ptr, multipliers_ptr, vocab_sizes_ptr, offsets_ptr, output_ptr,
  //   num_outputs, eos_token_id
  std::string kernel_name = "_qwen4_ngram_hash_kernel";

  void* ctx_ptr = const_cast<int64_t*>(contexts);
  void* mul_ptr = const_cast<int64_t*>(multipliers);
  void* voc_ptr = const_cast<int64_t*>(vocab_sizes);
  void* off_ptr = const_cast<int64_t*>(offsets);
  void* out_ptr = output;
  int32_t num_out = num_outputs;
  int32_t eos = eos_token_id;

  auto args = TritonArgs(&ctx_ptr, &mul_ptr, &voc_ptr, &off_ptr, &out_ptr, &num_out, &eos);

  // Fixed geometry, single AOT variant: no constexpr keys.
  std::unordered_map<std::string, std::string> map = {};

  // The kernel processes BLOCK_SIZE=256 outputs per program; block dim comes
  // from the recorded num_warps=4 (128 threads).
  size_t grid_x = static_cast<size_t>(CeilDiv(num_outputs, 256));
  InvokeTritonKernel(kernel_name, args.data(), map, grid_x, 1, 1, stream, /*allow_pdl=*/false);
}
#undef INVOKE_HC_MIX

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
  auto args = TritonArgs(&a,                  // param_0: a_ptr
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
                         &b_scale_stride2);   // param_24: stride_bsn (u64)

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
  InvokeTritonKernel(kernel_name, args.data(), map, grid_x, grid_y, 1, stream);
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
  // Triton >= 3.x implicit scratch pair at the end).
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

void TritonWrapper::InvokeCandidateBlockScoresKernel(void* logits, const int32_t* seq_lens, int rows, int width,
                                                     int logits_stride, int group, cudaStream_t stream) {
  if (rows <= 0 || width <= 0) {
    return;
  }
  const std::string kernel_name = "_candidate_scores_kernel";

  int blocks = static_cast<int>(CeilDiv(static_cast<size_t>(width), static_cast<size_t>(group)));
  const int32_t* seq_lens_ptr = seq_lens;

  // Param order matches _candidate_scores_kernel's runtime signature (OUT
  // aliases X: block b's score lands at column b, both strided by
  // logits_stride); the baked constexprs (GROUP/GROUP_PAD/TILE) and Triton's
  // implicit scratch pair are appended by TRITON_ARGS. The kernel is one
  // program per row walking its column tiles sequentially — the in-row
  // read-then-reuse makes it safe to alias the dead logits row.
  auto args = TritonArgs(&logits, &seq_lens_ptr, &logits, &width, &logits_stride, &blocks);

  std::unordered_map<std::string, std::string> map = {{"G", ConvertToString(group)}, {"LD", "f32"}, {"LI", "i32"}};

  // The artifact bakes the griddepcontrol wait/trigger protocol (USE_PDL in
  // candidate_blocks_kernel.py), so PDL follows the global switch.
  InvokeTritonKernel(kernel_name, args.data(), map, rows, 1, 1, stream);
}

void TritonWrapper::InvokeCandidateFlagsKernel(const int32_t* candidates, uint8_t* flags, int rows, int topk_blocks,
                                               int num_blocks, int candidates_stride, int width, int group,
                                               cudaStream_t stream) {
  if (rows <= 0 || num_blocks <= 0) {
    return;
  }
  const std::string kernel_name = "_candidate_flags_kernel";

  const int32_t* candidates_ptr = candidates;
  const int32_t* starts_ptr = nullptr;  // dead arg (HAS_STARTS baked false)
  int stride_col = 1;
  int stride_start = 0;

  // Param order matches _candidate_flags_kernel's runtime signature; BLOCK_SIZE,
  // K, HAS_STARTS and ROW_REPEAT are baked constexprs (one cubin per topk_blocks).
  auto args = TritonArgs(&candidates_ptr, &starts_ptr, &flags, &candidates_stride, &stride_col, &stride_start, &width,
                         &num_blocks);

  std::unordered_map<std::string, std::string> map = {{"G", ConvertToString(group)},
                                                      {"K", ConvertToString(topk_blocks)}};

  // The artifact bakes the griddepcontrol wait/trigger protocol (USE_PDL in
  // candidate_blocks_kernel.py), so PDL follows the global switch.
  InvokeTritonKernel(kernel_name, args.data(), map, rows, 1, 1, stream);
}

void TritonWrapper::InvokeCandidateMaskKernel(void* logits, const int32_t* ends, const uint8_t* flags, int rows,
                                              int width, int logits_stride, int num_blocks, int group,
                                              cudaStream_t stream) {
  if (rows <= 0 || width <= 0) {
    return;
  }
  const std::string kernel_name = "_mask_candidates_kernel";

  const int32_t* starts_ptr = nullptr;  // dead arg (HAS_STARTS baked false)
  const int32_t* ends_ptr = ends;
  const uint8_t* flags_ptr = flags;
  int stride_col = 1;
  int stride_start = 0;
  int stride_end = 1;

  // Param order matches _mask_candidates_kernel's runtime signature; BLOCK_SIZE,
  // HAS_STARTS, ROW_REPEAT and TILE are baked constexprs.
  constexpr int kMaskTile = 1024;
  auto args = TritonArgs(&logits, &starts_ptr, &ends_ptr, &flags_ptr, &logits_stride, &stride_col, &stride_start,
                         &stride_end, &width, &num_blocks);

  std::unordered_map<std::string, std::string> map = {{"G", ConvertToString(group)}, {"LD", "f32"}, {"LI", "i32"}};

  // The artifact bakes the griddepcontrol wait/trigger protocol (USE_PDL in
  // candidate_blocks_kernel.py), so PDL follows the global switch.
  InvokeTritonKernel(kernel_name, args.data(), map, rows,
                     CeilDiv(static_cast<size_t>(width), static_cast<size_t>(kMaskTile)), 1, stream);
}

}  // namespace ksana_llm
