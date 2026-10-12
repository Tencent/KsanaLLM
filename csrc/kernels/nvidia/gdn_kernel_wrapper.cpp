/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/nvidia/gdn_kernel_wrapper.h"

#include <fmt/core.h>
#include <unistd.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#include "kernels/nvidia/triton_args.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

namespace ksana_llm {

namespace {

// ── 结构 tile 常量（KDA wrapper 同款模式：集中声明 + 注明与生成器同步）──────
// 这些值选定 AOT 产物（经 cubin 文件名），必须与
// 3rdparty/LLM_kernels/csrc/kernels/nvidia/others/vllm/main/gdn/tools/gen_gdn_cubins.py
// 的生成参数保持同步（KDA 的 kKdaConvBlockN 等注释同款）。
constexpr int kGdnChunkBT = 64;       // chunk 族 BT（gen: --BT 64；== dims.chunk_size）
constexpr int kGdnChunkBK = 64;       // kkt/wy/chunk_o 的 BK（gen: --BK 64）
constexpr int kGdnChunkBV = 64;       // chunk_h/wy/chunk_o 的 BV（gen: --BV 64）
constexpr int kGdnConvC1BT = 16;      // fused conv+post 主 kernel BT（gen: --BLOCK_T 16）
constexpr int kGdnConvC1BndBT = 8;    // fused conv+post boundary BT（gen: --BLOCK_T 8）
constexpr int kGdnFusedPostBT = 16;   // fused_post_conv BT（gen: --BLOCK_T 16）
constexpr int kGdnFusedPostBK = 128;  // fused_post_conv BK（gen: --BK 128）
constexpr int kGdnFusedPostBV = 128;  // fused_post_conv BV（gen: --BV 128）
constexpr int kGdnNormW = 4;          // 各 kernel num_warps（gen: --num_warps 4）
constexpr int kGdnNormS3 = 3;         // chunk 族 num_stages（gen: --num_stages 3）
constexpr int kGdnNormS2 = 2;         // conv/post num_stages（gen: --num_stages 2）
constexpr int kGdnNormS1 = 1;         // boundary/cumsum num_stages（gen: --num_stages 1）
constexpr int kGdnConvBN = 256;       // conv1d_update BLOCK_N（gen: --BLOCK_N 256）
constexpr int kGdnConvKW = 4;         // conv kernel width（gen: --KERNEL_WIDTH 4）
constexpr int kGdnRecurrentBV = 32;   // fused_recurrent_fwd / packed_decode BV（gen: --BV 32）
constexpr int kGdnRecurrentW = 1;     // fused_recurrent_fwd / packed_decode num_warps（gen: --num_warps 1）
constexpr int kGdnNormBN = 128;       // rmsnorm_gated BLOCK_N（gen: --BLOCK_N 128）
constexpr int kGdnNormR = 4;          // rmsnorm_gated ROWS_PER_BLOCK（gen: --ROWS_PER_BLOCK 4）

constexpr size_t kGdnAlign = 256;

inline size_t AlignUp(size_t off, size_t a) { return (off + a - 1) & ~(a - 1); }

// AOT cubin 未实现 grid-dependency 协议，GDN 全部 kernel 关闭 PDL。
constexpr bool kGdnAllowPdl = false;

// cubin 生成器定位：KSANA_GDN_CUBIN_GENERATOR 显式指定，缺省按仓库布局相对
// cwd 解析（源码根 / build 目录两种运行位置）。
std::string FindGdnGenScript() {
  if (const char* env = std::getenv("KSANA_GDN_CUBIN_GENERATOR")) {
    if (*env && access(env, F_OK) == 0) return env;
  }
  const std::string rel = "3rdparty/LLM_kernels/csrc/kernels/nvidia/others/vllm/main/gdn/tools/gen_gdn_cubins.py";
  for (const std::string& prefix : {"", "../"}) {
    const std::string gen = prefix + rel;
    if (access(gen.c_str(), F_OK) == 0) return gen;
  }
  return "";
}

// 惰性 cubin ensure（历史 triton 3.2/3.3.1/3.6 dead-param 缺陷会在 launch 时才
// 暴露，且不同尺寸模型 kernel 形状不同）：首次触达某几何时生成整套 cubin。
// 几何指纹防重复 system()；python ensure 幂等，产物齐全时静默。
void EnsureGdnCubins(const GdnKernelDims& dims) {
  const int conv_dim = dims.num_key_heads * dims.head_k * 2 + dims.num_value_heads * dims.head_v;
  const int mtp_step_num = dims.state_versions - 1;
  static std::unordered_map<int, bool> ensured;
  const int key = conv_dim * 16 + mtp_step_num;
  if (ensured.count(key)) return;
  ensured[key] = true;

  const std::string gen = FindGdnGenScript();
  // 缺生成器 = 缺 cubin 时无法自补，直接失败而不是拖到运行时才崩。
  KLLM_CHECK_WITH_INFO(!gen.empty(), "GDN cubin generator not found (set KSANA_GDN_CUBIN_GENERATOR)");
  const std::string cmd = fmt::format("python3 {} ensure --H_key {} --HV {} --D {} --mtp {}", gen, dims.num_key_heads,
                                      dims.num_value_heads, conv_dim, mtp_step_num);
  int rc = std::system(cmd.c_str());
  KLLM_CHECK_WITH_INFO(rc == 0, fmt::format("GDN cubin ensure failed (rc={}): {}", rc, cmd));
}

// workspace 子块字节偏移（大小与布局的单源计算）。
struct GdnWorkspaceOffsets {
  size_t q_tmp_off = 0;
  size_t k_tmp_off = 0;
  size_t v_off = 0;
  size_t g_off = 0;
  size_t beta_off = 0;
  size_t A_off = 0;
  size_t A_inv_off = 0;
  size_t w_off = 0;
  size_t u_off = 0;
  size_t h_off = 0;
  size_t cumsum_off = 0;
  size_t o_delta_off = 0;
  size_t gated_o_off = 0;
  size_t rstd_off = 0;
  size_t total_bytes = 0;
};

GdnWorkspaceOffsets ComputeGdnOffsets(const GdnKernelDims& dims, size_t num_tokens, size_t elem_size,
                                      size_t batch_margin) {
  // FP32 sub-buffers（g/beta/A/cumsum/rstd）用 sizeof(float)，其余用 elem_size。
  // 布局语义与 layer 原 PlanWorkspace 一致（见 gated_deltanet_layer.cpp 历史）。
  const size_t elem_bytes = elem_size;
  const size_t float_bytes = sizeof(float);
  const size_t chunk_size = static_cast<size_t>(dims.chunk_size > 0 ? dims.chunk_size : 64);
  // Multi-seq varlen total chunks = sum of per-seq CeilDiv(L_s, BT)，可超出
  // CeilDiv(total, BT) 至多 num_seqs（每 seq 一个部分块）。
  const size_t num_chunks_total = DivRoundUp(num_tokens, chunk_size) + batch_margin;

  GdnWorkspaceOffsets p;
  size_t off = 0;
  auto bump = [&](size_t bytes) -> size_t {
    off = AlignUp(off, kGdnAlign);
    size_t cur = off;
    off += bytes;
    return cur;
  };

  // fused_post_conv（BLOCK_T=16）的 pass-2 幻影写：nt_pad = 16 对齐覆盖一整块。
  const size_t nt_pad = DivRoundUp(num_tokens, static_cast<size_t>(16)) * 16;
  const size_t key_dim = static_cast<size_t>(dims.num_key_heads) * dims.head_k;
  const size_t value_dim = static_cast<size_t>(dims.num_value_heads) * dims.head_v;
  p.q_tmp_off = bump(nt_pad * key_dim * elem_bytes);
  p.k_tmp_off = bump(nt_pad * key_dim * elem_bytes);
  p.v_off = bump(nt_pad * value_dim * elem_bytes);
  p.g_off = bump(nt_pad * static_cast<size_t>(dims.num_value_heads) * float_bytes);
  p.beta_off = bump(nt_pad * static_cast<size_t>(dims.num_value_heads) * float_bytes);
  p.A_off = bump(num_chunks_total * static_cast<size_t>(dims.num_value_heads) * 64ULL * 64 * float_bytes);
  p.A_inv_off = bump(num_chunks_total * static_cast<size_t>(dims.num_value_heads) * 64ULL * 64 * elem_bytes);
  p.w_off = bump(num_chunks_total * static_cast<size_t>(dims.num_value_heads) * 64ULL * 128 * elem_bytes);
  p.u_off = bump(num_chunks_total * static_cast<size_t>(dims.num_value_heads) * 64ULL *
                 static_cast<size_t>(dims.head_v) * elem_bytes);
  // h 为 per-chunk recurrent-state 快照 [num_chunks_total, HV, head_v, head_k]。
  p.h_off = bump(num_chunks_total * static_cast<size_t>(dims.num_value_heads) * static_cast<size_t>(dims.head_v) *
                 static_cast<size_t>(dims.head_k) * elem_bytes);
  p.cumsum_off = bump(AlignUp(num_tokens, chunk_size) * static_cast<size_t>(dims.num_value_heads) * float_bytes);
  p.o_delta_off = bump(num_tokens * value_dim * elem_bytes);
  p.gated_o_off = bump(num_tokens * value_dim * elem_bytes);
  p.rstd_off = bump(num_tokens * static_cast<size_t>(dims.num_value_heads) * float_bytes);

  p.total_bytes = AlignUp(off, kGdnAlign);
  return p;
}

}  // namespace

size_t GetGdnWorkspaceSize(const GdnKernelDims& dims, size_t num_tokens, size_t elem_size, size_t batch_margin) {
  return ComputeGdnOffsets(dims, num_tokens, elem_size, batch_margin).total_bytes;
}

GdnWorkspaceLayout BuildGdnWorkspaceLayout(void* base, const GdnKernelDims& dims, size_t num_tokens, size_t elem_size,
                                           size_t batch_margin) {
  const GdnWorkspaceOffsets offsets = ComputeGdnOffsets(dims, num_tokens, elem_size, batch_margin);
  char* base_bytes = static_cast<char*>(base);
  GdnWorkspaceLayout layout;
  layout.q_tmp = reinterpret_cast<bfloat16*>(base_bytes + offsets.q_tmp_off);
  layout.k_tmp = reinterpret_cast<bfloat16*>(base_bytes + offsets.k_tmp_off);
  layout.v = reinterpret_cast<bfloat16*>(base_bytes + offsets.v_off);
  layout.g = reinterpret_cast<float*>(base_bytes + offsets.g_off);
  layout.beta = reinterpret_cast<float*>(base_bytes + offsets.beta_off);
  layout.A = reinterpret_cast<float*>(base_bytes + offsets.A_off);
  layout.A_inv = reinterpret_cast<bfloat16*>(base_bytes + offsets.A_inv_off);
  layout.w = reinterpret_cast<bfloat16*>(base_bytes + offsets.w_off);
  layout.u = reinterpret_cast<bfloat16*>(base_bytes + offsets.u_off);
  layout.h = reinterpret_cast<bfloat16*>(base_bytes + offsets.h_off);
  layout.cumsum = reinterpret_cast<float*>(base_bytes + offsets.cumsum_off);
  layout.o_delta = reinterpret_cast<bfloat16*>(base_bytes + offsets.o_delta_off);
  layout.gated_o = reinterpret_cast<bfloat16*>(base_bytes + offsets.gated_o_off);
  layout.rstd = reinterpret_cast<float*>(base_bytes + offsets.rstd_off);
  return layout;
}

// ── prefill 六链 ──────────────────────────────────────────────────────────

void InvokeGdnFusedConvC1(GdnFusedConvC1Params& params, const GdnKernelDims& dims, cudaStream_t stream) {
  EnsureGdnCubins(dims);
  int32_t stride_x_token = params.stride_x_token;
  int32_t stride_w_dim = params.stride_w_dim;
  int32_t stride_istate_seq = params.stride_istate_seq;
  int32_t stride_istate_dim = params.stride_istate_dim;
  int32_t stride_cache_indices = params.stride_cache_indices;
  int32_t stride_a_tok = params.stride_a_tok;
  int32_t stride_b_tok = params.stride_b_tok;
  int32_t dim = params.dim;
  int32_t seqlen = params.seqlen;
  int num_cache_lines = params.num_cache_lines;
  void* x_ptr = const_cast<void*>(params.x);
  void* w_ptr = const_cast<void*>(params.w);
  void* conv_pool_ptr = const_cast<void*>(params.conv_pool);
  const int32_t* conv_cache_indices = params.conv_cache_indices;
  const uint8_t* conv_has_initial = params.conv_has_initial;
  const int32_t* cu_seqlens = params.cu_seqlens;
  void* a_ptr = const_cast<void*>(params.a);
  void* b_ptr = const_cast<void*>(params.b);
  void* Alog_ptr = const_cast<void*>(params.a_log);
  void* dt_ptr = const_cast<void*>(params.dt_bias);
  void* q_ptr = params.q;
  void* k_ptr = params.k;
  void* v_ptr = params.v;
  void* g_ptr = params.g;
  void* beta_ptr = params.beta;

  auto c1_args = TritonArgs(&x_ptr, &w_ptr, &conv_pool_ptr, &conv_cache_indices, &conv_has_initial, &cu_seqlens, &a_ptr,
                            &b_ptr, &Alog_ptr, &dt_ptr, &q_ptr, &k_ptr, &v_ptr, &g_ptr, &beta_ptr, &stride_x_token,
                            &stride_w_dim, &stride_istate_seq, &stride_istate_dim, &stride_cache_indices, &stride_a_tok,
                            &stride_b_tok, &dim, &seqlen, &num_cache_lines);
  std::unordered_map<std::string, std::string> c1_map = {{"H", std::to_string(dims.num_key_heads)},
                                                         {"HV", std::to_string(dims.num_value_heads)},
                                                         {"K", std::to_string(dims.head_k)},
                                                         {"V", std::to_string(dims.head_v)},
                                                         {"BT", std::to_string(kGdnConvC1BT)},
                                                         {"L2", "1"},
                                                         {"GEXP", "0"},
                                                         {"NSEQ", "0"},
                                                         {"W", std::to_string(kGdnNormW)},
                                                         {"S", std::to_string(kGdnNormS2)},
                                                         {"compute_type", "BF16"}};
  const size_t c1_grid_x = DivRoundUp(static_cast<size_t>(params.seqlen), static_cast<size_t>(16));
  const size_t c1_grid_y = 2 * static_cast<size_t>(dims.num_key_heads) + dims.num_value_heads;
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("fused_conv_post_c1_kernel", c1_args.data(), c1_map,
                                                              c1_grid_x, c1_grid_y, 1, stream, kGdnAllowPdl);
}

void InvokeGdnFusedConvC1Boundary(GdnFusedConvC1Params& params, const GdnKernelDims& dims, cudaStream_t stream) {
  int32_t stride_x_token = params.stride_x_token;
  int32_t stride_w_dim = params.stride_w_dim;
  int32_t stride_istate_seq = params.stride_istate_seq;
  int32_t stride_istate_dim = params.stride_istate_dim;
  int32_t stride_cache_indices = params.stride_cache_indices;
  int32_t seqlen = params.seqlen;
  void* x_ptr = const_cast<void*>(params.x);
  void* w_ptr = const_cast<void*>(params.w);
  void* conv_pool_ptr = const_cast<void*>(params.conv_pool);
  const int32_t* conv_cache_indices = params.conv_cache_indices;
  const uint8_t* conv_has_initial = params.conv_has_initial;
  const int32_t* cu_seqlens = params.cu_seqlens;
  void* q_ptr = params.q;
  void* k_ptr = params.k;
  void* v_ptr = params.v;

  // 生成器签名 15 运行时参数（9 ptr + 6 i32）：stride_x_dim / stride_w_width /
  // stride_istate_token 值=1 被 triton 特化烘焙，不占运行时槽。
  auto cb_args = TritonArgs(&x_ptr, &w_ptr, &conv_pool_ptr, &conv_cache_indices, &conv_has_initial, &cu_seqlens, &q_ptr,
                            &k_ptr, &v_ptr, &stride_x_token, &stride_w_dim, &stride_istate_seq, &stride_istate_dim,
                            &stride_cache_indices, &seqlen);
  std::unordered_map<std::string, std::string> cb_map = {{"H", std::to_string(dims.num_key_heads)},
                                                         {"HV", std::to_string(dims.num_value_heads)},
                                                         {"K", std::to_string(dims.head_k)},
                                                         {"V", std::to_string(dims.head_v)},
                                                         {"BT", std::to_string(kGdnConvC1BndBT)},
                                                         {"L2", "1"},
                                                         {"W", std::to_string(kGdnNormW)},
                                                         {"S", std::to_string(kGdnNormS1)},
                                                         {"compute_type", "BF16"}};
  const size_t cb_grid_y = 2 * static_cast<size_t>(dims.num_key_heads) + dims.num_value_heads;
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("fused_conv_post_c1_boundary_kernel", cb_args.data(),
                                                              cb_map, static_cast<size_t>(params.num_seqs), cb_grid_y,
                                                              1, stream, kGdnAllowPdl);
}

void InvokeGdnChunkCumsum(GdnChunkKernelParams& params, const GdnKernelDims& dims, cudaStream_t stream) {
  void* s_ptr = const_cast<void*>(params.g);
  void* o_ptr = params.cumsum;
  const int32_t* cu_seqlens = params.cu_seqlens;
  const int32_t* chunk_indices = params.chunk_indices;
  int num_tokens = params.num_tokens;
  auto cs_args = TritonArgs(&s_ptr, &o_ptr, &cu_seqlens, &chunk_indices, &num_tokens);
  std::unordered_map<std::string, std::string> cs_map = {{"B", "1"},
                                                         {"H", std::to_string(dims.num_value_heads)},
                                                         {"BT", std::to_string(kGdnChunkBT)},
                                                         {"REV", "0"},
                                                         {"VL", "1"},
                                                         {"HF", "0"},
                                                         {"W", std::to_string(kGdnNormW)},
                                                         {"S", std::to_string(kGdnNormS1)},
                                                         {"compute_type", "BF16"}};
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel(
      "chunk_local_cumsum_scalar_kernel", cs_args.data(), cs_map, static_cast<size_t>(params.num_chunks),
      static_cast<size_t>(dims.num_value_heads), 1, stream, kGdnAllowPdl);
}

void InvokeGdnChunkKkt(GdnChunkKernelParams& params, const GdnKernelDims& dims, cudaStream_t stream) {
  void* k_ptr = const_cast<void*>(params.k);
  void* beta_ptr = const_cast<void*>(params.beta);
  void* g_ptr = const_cast<void*>(params.cumsum);
  void* A_ptr = params.A;
  const int32_t* cu_seqlens = params.cu_seqlens;
  const int32_t* chunk_indices = params.chunk_indices;
  int num_tokens = params.num_tokens;
  auto csd_args = TritonArgs(&k_ptr, &beta_ptr, &g_ptr, &A_ptr, &cu_seqlens, &chunk_indices, &num_tokens);
  std::unordered_map<std::string, std::string> csd_map = {{"H", std::to_string(dims.num_value_heads)},
                                                          {"Hg", std::to_string(dims.num_key_heads)},
                                                          {"K", std::to_string(dims.head_k)},
                                                          {"BT", std::to_string(dims.chunk_size)},
                                                          {"BK", std::to_string(kGdnChunkBK)},
                                                          {"VL", "1"},
                                                          {"G", "1"},
                                                          {"W", std::to_string(kGdnNormW)},
                                                          {"S", std::to_string(kGdnNormS3)},
                                                          {"compute_type", "BF16"}};
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel(
      "chunk_scaled_dot_kkt_fwd_kernel", csd_args.data(), csd_map, static_cast<size_t>(params.num_chunks),
      static_cast<size_t>(dims.num_value_heads), 1, stream, kGdnAllowPdl);
}

void InvokeGdnChunkInverse(GdnChunkKernelParams& params, const GdnKernelDims& dims, cudaStream_t stream) {
  void* A_ptr = params.A;
  void* Ai_ptr = params.A_inv;
  const int32_t* cu_seqlens = params.cu_seqlens;
  const int32_t* chunk_indices = params.chunk_indices;
  int num_tokens = params.num_tokens;
  auto str_args = TritonArgs(&A_ptr, &Ai_ptr, &cu_seqlens, &chunk_indices, &num_tokens);
  std::unordered_map<std::string, std::string> str_map = {{"H", std::to_string(dims.num_value_heads)},
                                                          {"BT", std::to_string(kGdnChunkBT)},
                                                          {"TMA", "0"},
                                                          {"VL", "1"},
                                                          {"DP", "ieee"},
                                                          {"W", std::to_string(kGdnNormW)},
                                                          {"S", std::to_string(kGdnNormS3)},
                                                          {"compute_type", "BF16"}};
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel(
      "merge_16x16_to_64x64_inverse_kernel", str_args.data(), str_map, static_cast<size_t>(params.num_chunks),
      static_cast<size_t>(dims.num_value_heads), 1, stream, kGdnAllowPdl);
}

void InvokeGdnChunkWyFast(GdnChunkKernelParams& params, const GdnKernelDims& dims, cudaStream_t stream) {
  void* k_ptr = const_cast<void*>(params.k);
  void* v_ptr = const_cast<void*>(params.v);
  void* beta_ptr = const_cast<void*>(params.beta);
  void* w_ptr = params.w;
  void* u_ptr = params.u;
  void* A_ptr = params.A_inv;
  void* g_ptr = const_cast<void*>(params.cumsum);
  const int32_t* cu_seqlens = params.cu_seqlens;
  const int32_t* chunk_indices = params.chunk_indices;
  int num_tokens = params.num_tokens;
  auto rw_args =
      TritonArgs(&k_ptr, &v_ptr, &beta_ptr, &w_ptr, &u_ptr, &A_ptr, &g_ptr, &cu_seqlens, &chunk_indices, &num_tokens);
  std::unordered_map<std::string, std::string> rw_map = {{"H", std::to_string(dims.num_value_heads)},
                                                         {"Hg", std::to_string(dims.num_key_heads)},
                                                         {"K", std::to_string(dims.head_k)},
                                                         {"V", std::to_string(dims.head_v)},
                                                         {"BT", std::to_string(dims.chunk_size)},
                                                         {"BK", std::to_string(kGdnChunkBK)},
                                                         {"BV", std::to_string(kGdnChunkBV)},
                                                         {"VL", "1"},
                                                         {"W", std::to_string(kGdnNormW)},
                                                         {"S", std::to_string(kGdnNormS3)},
                                                         {"compute_type", "BF16"}};
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel(
      "gdn_recompute_w_u_fwd_kernel", rw_args.data(), rw_map, static_cast<size_t>(params.num_chunks),
      static_cast<size_t>(dims.num_value_heads), 1, stream, kGdnAllowPdl);
}

void InvokeGdnChunkH(GdnChunkKernelParams& params, const GdnKernelDims& dims, cudaStream_t stream) {
  void* k_ptr = const_cast<void*>(params.k);
  void* v_ptr = const_cast<void*>(params.v);  // chunk_h 的 v 参数 = u
  void* w_ptr = params.w;
  void* vn_ptr = params.v_new;  // SAVE=1: v_new 写回 v 供 chunk_o 消费
  void* g_ptr = const_cast<void*>(params.cumsum);
  void* h_ptr = params.h;
  void* h0_ptr = const_cast<void*>(params.h0);
  void* ht_ptr = const_cast<void*>(params.ht);
  void* h0o_ptr = const_cast<int64_t*>(params.h0_offsets);
  const int32_t* cu_seqlens = params.cu_seqlens;
  const int32_t* chunk_offsets = params.chunk_offsets;
  int num_tokens = params.num_tokens;
  // 显式参数按 PTX 签名（USE_GK=0 时 Triton 把 gk 从 cubin drop，占位
  // 会让 h←nullptr 错位成 602MB 虚空写）；scratch 由 TritonWrapper pad 补。
  auto ch_args = TritonArgs(&k_ptr, &v_ptr, &w_ptr, &vn_ptr, &g_ptr, &h_ptr, &h0_ptr, &ht_ptr, &h0o_ptr, &cu_seqlens,
                            &chunk_offsets, &num_tokens);
  std::unordered_map<std::string, std::string> ch_map = {{"H", std::to_string(dims.num_value_heads)},
                                                         {"Hg", std::to_string(dims.num_key_heads)},
                                                         {"K", std::to_string(dims.head_k)},
                                                         {"V", std::to_string(dims.head_v)},
                                                         {"BT", std::to_string(dims.chunk_size)},
                                                         {"BV", std::to_string(kGdnChunkBV)},
                                                         {"G", "1"},
                                                         {"GK", "0"},
                                                         {"INIT", "1"},
                                                         {"STORE", "1"},
                                                         {"SAVE", "1"},
                                                         {"VL", "1"},
                                                         {"W", std::to_string(kGdnNormW)},
                                                         {"S", std::to_string(kGdnNormS3)},
                                                         {"H0OFF", "1"},
                                                         {"compute_type", "BF16"},
                                                         {"SSM", "bf16"}};
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel(
      "gdn_chunk_gated_delta_rule_fwd_kernel_h_blockdim64", ch_args.data(), ch_map, /*grid_x=*/2,
      static_cast<size_t>(params.num_seqs) * dims.num_value_heads, 1, stream, kGdnAllowPdl);
}

void InvokeGdnChunkO(GdnChunkKernelParams& params, const GdnKernelDims& dims, cudaStream_t stream) {
  void* q_ptr = const_cast<void*>(params.q);
  void* k_ptr = const_cast<void*>(params.k);
  void* v_ptr = const_cast<void*>(params.v);
  void* h_ptr = params.h;
  void* g_ptr = const_cast<void*>(params.cumsum);
  void* o_ptr = params.o;
  const int32_t* cu_seqlens = params.cu_seqlens;
  const int32_t* chunk_indices = params.chunk_indices;
  float scale = params.scale;
  int num_tokens = params.num_tokens;
  auto co_args =
      TritonArgs(&q_ptr, &k_ptr, &v_ptr, &h_ptr, &g_ptr, &o_ptr, &cu_seqlens, &chunk_indices, &scale, &num_tokens);
  std::unordered_map<std::string, std::string> co_map = {{"H", std::to_string(dims.num_value_heads)},
                                                         {"Hg", std::to_string(dims.num_key_heads)},
                                                         {"K", std::to_string(dims.head_k)},
                                                         {"V", std::to_string(dims.head_v)},
                                                         {"BT", std::to_string(dims.chunk_size)},
                                                         {"BK", std::to_string(kGdnChunkBK)},
                                                         {"BV", std::to_string(kGdnChunkBV)},
                                                         {"G", "1"},
                                                         {"VL", "1"},
                                                         {"W", std::to_string(kGdnNormW)},
                                                         {"S", std::to_string(kGdnNormS3)},
                                                         {"compute_type", "BF16"}};
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel(
      "chunk_fwd_kernel_o", co_args.data(), co_map, /*grid_x=*/2, static_cast<size_t>(params.num_chunks),
      static_cast<size_t>(dims.num_value_heads), stream, kGdnAllowPdl);
}

void InvokeGdnRmsNormGated(GdnRmsNormGatedParams& params, cudaStream_t stream) {
  // 参数顺序对齐 layer_norm_fwd_kernel 编译签名（12 运行期参数，源码序）。
  // 生成侧对 HAS_BIAS=0 / IS_RMS_NORM=1 的 dead 参数（B、Mean）用 dummy
  // 占位 → Triton 不做 dead-参数重排，编译签名恒等于源码签名。
  // B/Mean 槽传有效地址（值不会被读取），**绝不能传 nullptr**。
  void* x = const_cast<void*>(params.x);
  void* y = params.y;
  void* w_ptr = const_cast<void*>(params.weight);
  void* z = const_cast<void*>(params.z);
  void* rstd = params.rstd;
  int stride_v = params.stride_v;
  int M = params.num_rows;
  float eps = params.eps;
  // 槽 3(B)/5(Mean) 是 u64 指针槽且不被读，占位必须给 void*（int 会被读 8 字节）。
  void* dead_ptr = x;
  auto rng_args =
      TritonArgs(&x, &y, &w_ptr, &dead_ptr, &z, &dead_ptr, &rstd, &stride_v, &stride_v, &stride_v, &M, &eps);
  std::unordered_map<std::string, std::string> rng_map = {{"N", std::to_string(params.head_v)},
                                                          {"BN", std::to_string(kGdnNormBN)},
                                                          {"R", std::to_string(kGdnNormR)},
                                                          {"W", std::to_string(kGdnNormW)},
                                                          {"S", std::to_string(kGdnNormS3)},
                                                          {"HB", "0"},
                                                          {"HZ", "1"},
                                                          {"NBG", "1"},
                                                          {"RMS", "1"},
                                                          {"ACT", "swish"},
                                                          {"compute_type", "BF16"}};
  const size_t rng_grid_x = DivRoundUp(static_cast<size_t>(M), static_cast<size_t>(4));
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("rmsnorm_gated_kernel", rng_args.data(), rng_map,
                                                              rng_grid_x, 1, 1, stream, kGdnAllowPdl);
}

void InvokeGdnFusedPostConv(GdnFusedPostConvParams& params, const GdnKernelDims& dims, cudaStream_t stream) {
  int stride_x_tok = params.stride_x_tok;
  int stride_a_tok = params.stride_a_tok;
  int stride_b_tok = params.stride_b_tok;
  int stride_q_tok = dims.num_key_heads * dims.head_k;
  int stride_k_tok = dims.num_key_heads * dims.head_k;
  int stride_v_tok = dims.num_value_heads * dims.head_v;
  int num_tokens = params.num_tokens;

  void* mx_ptr = const_cast<void*>(params.mixed_qkv);
  void* a_ptr = const_cast<void*>(params.a);
  void* b_ptr = const_cast<void*>(params.b);
  void* Alog_ptr = const_cast<void*>(params.a_log);
  void* dt_ptr = const_cast<void*>(params.dt_bias);
  void* q_ptr = params.q;
  void* k_ptr = params.k;
  void* v_ptr = params.v;
  void* g_ptr = params.g;
  void* beta_ptr = params.beta;

  auto fps_args =
      TritonArgs(&mx_ptr, &a_ptr, &b_ptr, &Alog_ptr, &dt_ptr, &q_ptr, &k_ptr, &v_ptr, &g_ptr, &beta_ptr, &stride_x_tok,
                 &stride_a_tok, &stride_b_tok, &stride_q_tok, &stride_k_tok, &stride_v_tok, &num_tokens);
  std::unordered_map<std::string, std::string> fps_map = {{"H", std::to_string(dims.num_key_heads)},
                                                          {"HV", std::to_string(dims.num_value_heads)},
                                                          {"K", std::to_string(dims.head_k)},
                                                          {"V", std::to_string(dims.head_v)},
                                                          {"BK", std::to_string(kGdnFusedPostBK)},
                                                          {"BV", std::to_string(kGdnFusedPostBV)},
                                                          {"BT", std::to_string(kGdnFusedPostBT)},
                                                          {"L2", "1"},
                                                          {"GEXP", "0"},
                                                          {"W", std::to_string(kGdnNormW)},
                                                          {"S", std::to_string(kGdnNormS2)},
                                                          {"compute_type", "BF16"}};
  const size_t fps_grid_x = DivRoundUp(static_cast<size_t>(num_tokens), static_cast<size_t>(16));
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel(
      "fused_post_conv_kernel", fps_args.data(), fps_map, fps_grid_x,
      static_cast<size_t>(dims.num_key_heads) + dims.num_value_heads, 1, stream, kGdnAllowPdl);
}

// ── decode ────────────────────────────────────────────────────────────────

void InvokeGdnConvUpdate(GdnConvUpdateParams& params, const GdnKernelDims& dims, cudaStream_t stream) {
  EnsureGdnCubins(dims);
  // conv_dim = num_key_heads*head_k*2 + num_value_heads*head_v。
  const int conv_dim = dims.num_key_heads * dims.head_k * 2 + dims.num_value_heads * dims.head_v;
  // 17 槽恒定（两变体通用），槽表事实源 = cubin json["arg_names"]；triton 3.2 实证
  // 无 scratch 槽，尾部仍 +2 容错（新 triton 可能给签名追加 scratch param，多给
  // driver 安全忽略，与其余 GDN launch 同款）。dead 槽（bias/num_accepted/qsl/
  // block_idx/init_state）不被 kernel 读，占位给有效指针。
  void* x_ptr = const_cast<void*>(params.x);
  void* w_ptr = const_cast<void*>(params.w);
  void* bias_ptr = w_ptr;
  void* state_ptr = const_cast<void*>(params.state);
  void* indices_ptr = const_cast<int32_t*>(params.indices);
  void* num_acc_ptr = const_cast<int32_t*>(params.num_accepted);
  void* qsl_ptr = const_cast<int32_t*>(params.query_start_loc);
  void* block_idx_ptr = indices_ptr;
  void* init_state_ptr = indices_ptr;
  void* o_ptr = params.o;
  int32_t batch = params.batch;
  // conv pool = [num_slots, conv_dim, state_len] bf16。
  int64_t stride_x_token = conv_dim;
  int32_t stride_cs_seq = params.slot_stride_elems;  // = conv_dim*state_len
  int32_t stride_cs_dim = dims.conv_state_len;
  int32_t stride_cs_tok = 1;
  int64_t stride_o_token = conv_dim;
  auto c1d_args = TritonArgs(&x_ptr, &w_ptr, &bias_ptr, &state_ptr, &indices_ptr, &num_acc_ptr, &qsl_ptr,
                             &block_idx_ptr, &init_state_ptr, &o_ptr, &batch, const_cast<int*>(&params.num_cache_lines),
                             &stride_x_token, &stride_cs_seq, &stride_cs_dim, &stride_cs_tok, &stride_o_token);
  static_assert(sizeof(c1d_args) / sizeof(void*) == 19, "conv1d_update ABI = 17 槽 + 2 scratch 容错");
  std::unordered_map<std::string, std::string> c1d_map = {
      {"D", std::to_string(conv_dim)},
      {"KW", std::to_string(kGdnConvKW)},
      {"BN", std::to_string(kGdnConvBN)},
      {"NP2", std::to_string(NextPowerOfTwo(static_cast<size_t>(dims.conv_state_len)))},
      {"SL", std::to_string(dims.conv_state_len)},
      {"HB", "0"},
      {"SILU", "1"},
      {"VL", params.spec ? "1" : "0"},
      {"APC", "0"},
      {"SPEC", params.spec ? "1" : "0"},
      {"NULL", "1"},
      {"W", std::to_string(kGdnNormW)},
      {"S", std::to_string(kGdnNormS2)},
      {"compute_type", "BF16"}};
  const size_t c1d_grid_y = DivRoundUp(static_cast<size_t>(conv_dim), static_cast<size_t>(256));
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel("gdn_causal_conv1d_update_kernel", c1d_args.data(),
                                                              c1d_map, static_cast<size_t>(params.batch), c1d_grid_y, 1,
                                                              stream, kGdnAllowPdl, /*block_x=*/128);
}

void InvokeGdnFusedRecurrentFwd(GdnFusedRecurrentFwdParams& params, const GdnKernelDims& dims, cudaStream_t stream) {
  void* q_ptr = const_cast<void*>(params.q);
  void* k_ptr = const_cast<void*>(params.k);
  void* v_ptr = const_cast<void*>(params.v);
  void* g_ptr = const_cast<float*>(params.g);
  void* beta_ptr = const_cast<float*>(params.beta);
  void* o_ptr = params.o;
  void* h0_ptr = const_cast<void*>(params.h0);
  void* ht_ptr = const_cast<void*>(params.ht);
  void* cu_ptr = const_cast<int32_t*>(params.cu_seqlens);
  void* ssm_ptr = const_cast<int32_t*>(params.state_indices);
  void* num_accepted_ptr = const_cast<int32_t*>(params.num_accepted);
  float scale_val = params.scale;
  int64_t recurrent_num_seqs = params.num_seqs;
  int64_t recurrent_num_tokens = params.num_tokens;
  int32_t rec_row_stride = params.rec_row_stride;
  auto fwd_args = TritonArgs(&q_ptr, &k_ptr, &v_ptr, &g_ptr, &beta_ptr, &o_ptr, &h0_ptr, &ht_ptr, &cu_ptr, &ssm_ptr,
                             &num_accepted_ptr, &scale_val, &recurrent_num_seqs, &recurrent_num_tokens, &rec_row_stride,
                             &rec_row_stride);
  std::unordered_map<std::string, std::string> fwd_map = {
      {"H", std::to_string(dims.num_key_heads)},
      {"HV", std::to_string(dims.num_value_heads)},
      {"K", std::to_string(dims.head_k)},
      {"V", std::to_string(dims.head_v)},
      {"BK", std::to_string(kGdnFusedPostBK)},
      {"BV", std::to_string(kGdnRecurrentBV)},
      // SISQ = indices 列数 = 1+mtp（stride_indices_seq 烘焙；cubin 按此生成）。
      {"SISQ", std::to_string(dims.state_versions)},
      {"SIT", "1"},
      {"UIS", "1"},
      {"INP", "1"},
      {"IBH", "0"},
      {"L2N", "0"},
      {"VAR", "1"},
      {"CB", "1"},
      {"SPEC", "1"},
      {"KDA", "0"},
      {"W", std::to_string(kGdnRecurrentW)},
      {"S", std::to_string(kGdnNormS3)},
      {"compute_type", "BF16"},
      {"SSM", "bf16"}};
  const size_t fwd_nv = DivRoundUp(static_cast<size_t>(dims.head_v), static_cast<size_t>(32));
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel(
      "fused_recurrent_gated_delta_rule_fwd_kernel", fwd_args.data(), fwd_map, 1, fwd_nv,
      static_cast<size_t>(params.num_seqs) * dims.num_value_heads, stream, kGdnAllowPdl, /*block_x=*/32);
}

void InvokeGdnPackedDecode(GdnPackedDecodeParams& params, const GdnKernelDims& dims, cudaStream_t stream) {
  void* mixed = const_cast<void*>(params.mixed);
  void* a_p = const_cast<void*>(params.a);
  void* b_p = const_cast<void*>(params.b);
  void* alog = const_cast<void*>(params.a_log);
  void* dtbias = const_cast<void*>(params.dt_bias);
  void* o = params.o;
  void* h0 = const_cast<void*>(params.h0);
  void* ht = const_cast<void*>(params.ht);
  void* ssm = const_cast<int32_t*>(params.state_indices);
  float scale_packed = params.scale;
  int32_t pd_slot_stride = params.slot_stride;
  auto pd_args = TritonArgs(&mixed, &a_p, &b_p, &alog, &dtbias, &o, &h0, &ht, &ssm, &scale_packed, &pd_slot_stride,
                            &pd_slot_stride);
  const int conv_dim = dims.num_key_heads * dims.head_k * 2 + dims.num_value_heads * dims.head_v;
  const int hv2 = 2 * dims.num_value_heads;
  std::unordered_map<std::string, std::string> pd_map = {{"SMQ", std::to_string(conv_dim)},  // stride_mixed_qkv_tok
                                                         {"SA", std::to_string(hv2)},  // stride_a_tok (interleaved ba)
                                                         {"SB", std::to_string(hv2)},  // stride_b_tok
                                                         {"SISQ", "1"},                // stride_indices_seq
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
  // grid = (NV, B*HV, 1); NV = cdiv(V, BV=32). block = num_warps*32 = 32.
  const size_t pd_nv = DivRoundUp(static_cast<size_t>(dims.head_v), static_cast<size_t>(32));
  Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel(
      "fused_recurrent_gated_delta_rule_packed_decode_kernel", pd_args.data(), pd_map, pd_nv,
      static_cast<size_t>(params.num_tokens) * dims.num_value_heads, 1, stream, kGdnAllowPdl, /*block_x=*/32);
}

}  // namespace ksana_llm
