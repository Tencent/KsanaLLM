/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <string>
#include <unordered_map>

#include "kernels/nvidia/gdn_kernel_wrapper.h"
#include "kernels/nvidia/triton_args.h"

namespace ksana_llm {

// ── 结构 tile 常量（KDA wrapper 同款模式：集中声明 + 注明与生成器同步）──────
// 这些值选定 AOT 产物（经 cubin 文件名），必须与
// 3rdparty/LLM_kernels/csrc/kernels/nvidia/others/vllm/main/gdn/tools/gen_gdn_cubins.py
// 的生成参数保持同步（KDA 的 kKdaConvBlockN 等注释同款）。
inline constexpr int kGdnChunkBT = 64;       // chunk 族 BT（gen: --BT 64；== dims.chunk_size）
inline constexpr int kGdnChunkBK = 64;       // kkt/wy/chunk_o 的 BK（gen: --BK 64）
inline constexpr int kGdnChunkBV = 64;       // chunk_h/wy/chunk_o 的 BV（gen: --BV 64）
inline constexpr int kGdnConvC1BT = 16;      // fused conv+post 主 kernel BT（gen: --BLOCK_T 16）
inline constexpr int kGdnConvC1BndBT = 8;    // fused conv+post boundary BT（gen: --BLOCK_T 8）
inline constexpr int kGdnFusedPostBT = 16;   // fused_post_conv BT（gen: --BLOCK_T 16）
inline constexpr int kGdnFusedPostBK = 128;  // fused_post_conv BK（gen: --BK 128）
inline constexpr int kGdnFusedPostBV = 128;  // fused_post_conv BV（gen: --BV 128）
inline constexpr int kGdnNormW = 4;          // 各 kernel num_warps（gen: --num_warps 4）
inline constexpr int kGdnNormS3 = 3;         // chunk 族 num_stages（gen: --num_stages 3）
inline constexpr int kGdnNormS2 = 2;         // conv/post num_stages（gen: --num_stages 2）
inline constexpr int kGdnNormS1 = 1;         // boundary/cumsum num_stages（gen: --num_stages 1）
inline constexpr int kGdnConvBN = 256;       // conv1d_update BLOCK_N（gen: --BLOCK_N 256）
inline constexpr int kGdnConvKW = 4;         // conv kernel width（gen: --KERNEL_WIDTH 4）
inline constexpr int kGdnRecurrentBV = 32;   // fused_recurrent_fwd / packed_decode BV（gen: --BV 32）
inline constexpr int kGdnRecurrentW = 1;     // fused_recurrent_fwd / packed_decode num_warps（gen: --num_warps 1）
inline constexpr int kGdnNormBN = 128;       // rmsnorm_gated BLOCK_N（gen: --BLOCK_N 128）
inline constexpr int kGdnNormR = 4;          // rmsnorm_gated ROWS_PER_BLOCK（gen: --ROWS_PER_BLOCK 4）

// ── AOT kernel key map 单源（Invoke* 与 CheckGdnKernelsAvailable 共用）──────
// key 集与取值共同选定 cubin 文件名，必须与 gen_gdn_cubins.py 的生成参数及
// TritonWrapper::kernel_key_map_ 的键序三方同步；改动任一项都需重新生成 cubin。
using GdnKeyMap = std::unordered_map<std::string, std::string>;

inline GdnKeyMap GdnConvC1Keys(const GdnKernelDims& dims) {
  return {{"H", std::to_string(dims.num_key_heads)}, {"HV", std::to_string(dims.num_value_heads)},
          {"K", std::to_string(dims.head_k)},        {"V", std::to_string(dims.head_v)},
          {"BT", std::to_string(kGdnConvC1BT)},      {"L2", "1"},
          {"GEXP", "0"},                             {"NSEQ", "0"},
          {"W", std::to_string(kGdnNormW)},          {"S", std::to_string(kGdnNormS2)},
          {"compute_type", "BF16"}};
}

inline GdnKeyMap GdnConvC1BoundaryKeys(const GdnKernelDims& dims) {
  return {{"H", std::to_string(dims.num_key_heads)}, {"HV", std::to_string(dims.num_value_heads)},
          {"K", std::to_string(dims.head_k)},        {"V", std::to_string(dims.head_v)},
          {"BT", std::to_string(kGdnConvC1BndBT)},   {"L2", "1"},
          {"W", std::to_string(kGdnNormW)},          {"S", std::to_string(kGdnNormS1)},
          {"compute_type", "BF16"}};
}

inline GdnKeyMap GdnChunkCumsumKeys(const GdnKernelDims& dims) {
  return {{"B", "1"},                          {"H", std::to_string(dims.num_value_heads)},
          {"BT", std::to_string(kGdnChunkBT)}, {"REV", "0"},
          {"VL", "1"},                         {"HF", "0"},
          {"W", std::to_string(kGdnNormW)},    {"S", std::to_string(kGdnNormS1)},
          {"compute_type", "BF16"}};
}

inline GdnKeyMap GdnChunkKktKeys(const GdnKernelDims& dims) {
  return {{"H", std::to_string(dims.num_value_heads)}, {"Hg", std::to_string(dims.num_key_heads)},
          {"K", std::to_string(dims.head_k)},          {"BT", std::to_string(dims.chunk_size)},
          {"BK", std::to_string(kGdnChunkBK)},         {"VL", "1"},
          {"G", "1"},                                   {"W", std::to_string(kGdnNormW)},
          {"S", std::to_string(kGdnNormS3)},           {"compute_type", "BF16"}};
}

inline GdnKeyMap GdnChunkInverseKeys(const GdnKernelDims& dims) {
  return {{"H", std::to_string(dims.num_value_heads)}, {"BT", std::to_string(kGdnChunkBT)},
          {"TMA", "0"},                                {"VL", "1"},
          {"DP", "ieee"},                              {"W", std::to_string(kGdnNormW)},
          {"S", std::to_string(kGdnNormS3)},           {"compute_type", "BF16"}};
}

inline GdnKeyMap GdnChunkWyFastKeys(const GdnKernelDims& dims) {
  return {{"H", std::to_string(dims.num_value_heads)}, {"Hg", std::to_string(dims.num_key_heads)},
          {"K", std::to_string(dims.head_k)},          {"V", std::to_string(dims.head_v)},
          {"BT", std::to_string(dims.chunk_size)},     {"BK", std::to_string(kGdnChunkBK)},
          {"BV", std::to_string(kGdnChunkBV)},         {"VL", "1"},
          {"W", std::to_string(kGdnNormW)},            {"S", std::to_string(kGdnNormS3)},
          {"compute_type", "BF16"}};
}

inline GdnKeyMap GdnChunkHKeys(const GdnKernelDims& dims) {
  return {{"H", std::to_string(dims.num_value_heads)}, {"Hg", std::to_string(dims.num_key_heads)},
          {"K", std::to_string(dims.head_k)},          {"V", std::to_string(dims.head_v)},
          {"BT", std::to_string(dims.chunk_size)},     {"BV", std::to_string(kGdnChunkBV)},
          {"G", "1"},                                  {"GK", "0"},
          {"INIT", "1"},                               {"STORE", "1"},
          {"SAVE", "1"},                               {"VL", "1"},
          {"W", std::to_string(kGdnNormW)},            {"S", std::to_string(kGdnNormS3)},
          {"H0OFF", "1"},                              {"compute_type", "BF16"},
          {"SSM", "bf16"}};
}

inline GdnKeyMap GdnChunkOKeys(const GdnKernelDims& dims) {
  return {{"H", std::to_string(dims.num_value_heads)}, {"Hg", std::to_string(dims.num_key_heads)},
          {"K", std::to_string(dims.head_k)},          {"V", std::to_string(dims.head_v)},
          {"BT", std::to_string(dims.chunk_size)},     {"BK", std::to_string(kGdnChunkBK)},
          {"BV", std::to_string(kGdnChunkBV)},         {"G", "1"},
          {"VL", "1"},                                 {"W", std::to_string(kGdnNormW)},
          {"S", std::to_string(kGdnNormS3)},           {"compute_type", "BF16"}};
}

inline GdnKeyMap GdnRmsNormGatedKeys(int head_v, const std::string& activation = "swish") {
  return {{"N", std::to_string(head_v)},
          {"BN", std::to_string(kGdnNormBN)},
          {"R", std::to_string(kGdnNormR)},
          {"W", std::to_string(kGdnNormW)},
          {"S", std::to_string(kGdnNormS3)},
          {"HB", "0"},
          {"HZ", "1"},
          {"NBG", "1"},
          {"RMS", "1"},
          {"ACT", activation},
          {"compute_type", "BF16"}};
}

inline GdnKeyMap GdnFusedPostConvKeys(const GdnKernelDims& dims) {
  return {{"H", std::to_string(dims.num_key_heads)},   {"HV", std::to_string(dims.num_value_heads)},
          {"K", std::to_string(dims.head_k)},          {"V", std::to_string(dims.head_v)},
          {"BK", std::to_string(kGdnFusedPostBK)},     {"BV", std::to_string(kGdnFusedPostBV)},
          {"BT", std::to_string(kGdnFusedPostBT)},     {"L2", "1"},
          {"GEXP", "0"},                               {"W", std::to_string(kGdnNormW)},
          {"S", std::to_string(kGdnNormS2)},           {"compute_type", "BF16"}};
}

inline GdnKeyMap GdnConvUpdateKeys(const GdnKernelDims& dims, bool spec) {
  const int conv_dim = dims.num_key_heads * dims.head_k * 2 + dims.num_value_heads * dims.head_v;
  return {{"D", std::to_string(conv_dim)},
          {"KW", std::to_string(kGdnConvKW)},
          {"BN", std::to_string(kGdnConvBN)},
          {"NP2", std::to_string(NextPowerOfTwo(static_cast<size_t>(dims.conv_state_len)))},
          {"SL", std::to_string(dims.conv_state_len)},
          {"HB", "0"},
          {"SILU", "1"},
          {"VL", spec ? "1" : "0"},
          {"APC", "0"},
          {"SPEC", spec ? "1" : "0"},
          {"NULL", "1"},
          {"W", std::to_string(kGdnNormW)},
          {"S", std::to_string(kGdnNormS2)},
          {"compute_type", "BF16"}};
}

inline GdnKeyMap GdnFusedRecurrentFwdKeys(const GdnKernelDims& dims) {
  return {{"H", std::to_string(dims.num_key_heads)},     {"HV", std::to_string(dims.num_value_heads)},
          {"K", std::to_string(dims.head_k)},            {"V", std::to_string(dims.head_v)},
          {"BK", std::to_string(kGdnFusedPostBK)},       {"BV", std::to_string(kGdnRecurrentBV)},
          // SISQ = indices 列数 = 1+mtp（stride_indices_seq 烘焙；cubin 按此生成）。
          {"SISQ", std::to_string(dims.state_versions)}, {"SIT", "1"},
          {"UIS", "1"},                                  {"INP", "1"},
          {"IBH", "0"},                                  {"L2N", "0"},
          {"VAR", "1"},                                  {"CB", "1"},
          {"SPEC", "1"},                                 {"KDA", "0"},
          {"W", std::to_string(kGdnRecurrentW)},         {"S", std::to_string(kGdnNormS3)},
          {"compute_type", "BF16"},                      {"SSM", "bf16"}};
}

inline GdnKeyMap GdnPackedDecodeKeys(const GdnKernelDims& dims) {
  const int conv_dim = dims.num_key_heads * dims.head_k * 2 + dims.num_value_heads * dims.head_v;
  const int hv2 = 2 * dims.num_value_heads;
  return {{"SMQ", std::to_string(conv_dim)},  // stride_mixed_qkv_tok
          {"SA", std::to_string(hv2)},        // stride_a_tok (interleaved ba)
          {"SB", std::to_string(hv2)},        // stride_b_tok
          {"SISQ", "1"},                      // stride_indices_seq
          {"H", std::to_string(dims.num_key_heads)},
          {"HV", std::to_string(dims.num_value_heads)},
          {"K", std::to_string(dims.head_k)},
          {"V", std::to_string(dims.head_v)},
          {"BK", std::to_string(kGdnFusedPostBK)},
          {"BV", std::to_string(kGdnRecurrentBV)},
          {"SPT", "20"},
          {"L2N", "1"},  // SOFTPLUS_THRESHOLD, USE_QK_L2NORM
          {"W", std::to_string(kGdnRecurrentW)},
          {"S", std::to_string(kGdnNormS3)},
          {"compute_type", "BF16"},
          {"SSM", "bf16"}};
}

}  // namespace ksana_llm
