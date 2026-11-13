/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "device/device_types.h"
#include "utils/status.h"

namespace ksana_llm {

// GDN chunk-wise tile size（Triton kernel constexpr BT）。Fixed at 64 to match vLLM/SGLang.
// ref: vllm/model_executor/layers/fla/ops/utils.py:14 (FLA_CHUNK_SIZE); sglang chunk.py chunk_size default 64.
inline constexpr int kGdnChunkSize = 64;

// GDN 几何单源（kernel 名 key 与 workspace 布局共用）。由 layer 从 Init 参数
// + GdnBlockLayout 装配；stride 均为元素单位（bf16/fp32 各自换算）。
struct GdnKernelDims {
  int num_key_heads = 0;
  int num_value_heads = 0;
  int head_k = 0;
  int head_v = 0;
  int conv_kernel_size = 0;        // KW = 4
  int chunk_size = 0;              // BT = 64
  int conv_state_len = 0;          // SL = KW-1+mtp（pool 实际 state 列数）
  int state_versions = 0;          // 1+mtp（rec_state_indices 列数 / SISQ）
  int num_cache_lines = 0;         // conv pool 总 slot 数（含 slot 0）
  int conv_slot_stride_elems = 0;  // ConvSlotStride / sizeof(uint16_t)
  int rec_row_stride_elems = 0;    // RecRowStride / sizeof(uint16_t)（池恒 bf16）
};

// GDN 前向 scratch 切片（由 BuildGdnWorkspaceLayout 从调用方缓冲区切出）。
// 字段为 base + 偏移的类型化指针；q/k/v 及 g/beta 按 nt_pad（BLOCK_T=16 对齐）布局，
// 覆盖 fused_post_conv 的幻影写（详见 layer 原 PlanWorkspace 注释）。
struct GdnWorkspaceLayout {
  bfloat16* q_tmp = nullptr;
  bfloat16* k_tmp = nullptr;
  bfloat16* v = nullptr;
  float* g = nullptr;         // fp32
  float* beta = nullptr;      // fp32
  float* A = nullptr;         // fp32 [NT, HV, 64, 64]
  bfloat16* A_inv = nullptr;  // [NT, HV, 64, 64]
  bfloat16* w = nullptr;      // [NT, HV, 64, 128]
  bfloat16* u = nullptr;      // [NT, HV, 64, V]
  bfloat16* h = nullptr;      // [NT, HV, V, K]
  float* cumsum = nullptr;    // fp32 [nt_pad, HV]
  bfloat16* o_delta = nullptr;
  bfloat16* gated_o = nullptr;
  float* rstd = nullptr;  // fp32
};

// 前向 scratch 大小。
size_t GetGdnWorkspaceSize(const GdnKernelDims& dims, size_t num_tokens, size_t elem_size, size_t batch_margin);

// 解析前向 scratch 布局。batch_margin 为 varlen 部分块数上界。
GdnWorkspaceLayout BuildGdnWorkspaceLayout(void* base, const GdnKernelDims& dims, size_t num_tokens, size_t elem_size,
                                           size_t batch_margin);

// Init 期 AOT cubin 存在性检查：按当前 dims（state_versions>1 走 spec decode
// 分支，否则 packed_decode）枚举该 layer 将用到的全部 triton kernel，任一
// cubin/json 缺失即返回错误，避免拖到首次 forward 才在 InvokeTritonKernel 抛错。
Status CheckGdnKernelsAvailable(const GdnKernelDims& dims, const std::string& activation = "swish");

// ── prefill 六链 ──────────────────────────────────────────────────────────

// fused conv1d + post_conv 主 kernel（NSEQ=0）与 boundary kernel。输出直写
// q/k/v/g/beta。stride 均为 i32（vendored conv1d 的 i64 特化烘焙进 cubin）。
struct GdnFusedConvC1Params {
  const void* x = nullptr;
  const void* w = nullptr;
  const void* conv_pool = nullptr;
  const int32_t* conv_cache_indices = nullptr;
  const uint8_t* conv_has_initial = nullptr;
  const int32_t* cu_seqlens = nullptr;
  const void* a = nullptr;
  const void* b = nullptr;
  const void* a_log = nullptr;
  const void* dt_bias = nullptr;
  void* q = nullptr;
  void* k = nullptr;
  void* v = nullptr;
  float* g = nullptr;
  float* beta = nullptr;
  int32_t stride_x_token = 0;
  int32_t stride_w_dim = 0;
  int32_t stride_istate_seq = 0;
  int32_t stride_istate_dim = 0;
  int32_t stride_cache_indices = 0;
  int32_t stride_a_tok = 0;
  int32_t stride_b_tok = 0;
  int32_t dim = 0;
  int32_t seqlen = 0;
  int num_cache_lines = 0;
  int num_seqs = 0;  // boundary 用（grid_x）
};
void InvokeGdnFusedConvC1(GdnFusedConvC1Params& params, const GdnKernelDims& dims, cudaStream_t stream);
void InvokeGdnFusedConvC1Boundary(GdnFusedConvC1Params& params, const GdnKernelDims& dims, cudaStream_t stream);

// chunk 六链：cumsum → kkt(G=1) → inverse → wy_fast → chunk_h → chunk_o。
struct GdnChunkKernelParams {
  // 公共 varlen 元数据（builder 缓存，全层一致）。
  const int32_t* cu_seqlens = nullptr;
  const int32_t* chunk_offsets = nullptr;
  const int32_t* chunk_indices = nullptr;
  int num_chunks = 0;  // NT
  int num_seqs = 0;
  int num_tokens = 0;
  // 各 kernel 的指针（未用的留空）。
  const void* g = nullptr;
  void* cumsum = nullptr;
  const void* q = nullptr;  // chunk_o 输入（q_tmp）
  const void* k = nullptr;
  const void* beta = nullptr;
  void* A = nullptr;      // kkt 输出 / inverse 输入
  void* A_inv = nullptr;  // inverse 输出 / wy_fast 输入
  const void* v = nullptr;
  void* w = nullptr;
  void* u = nullptr;
  void* v_new = nullptr;  // chunk_h 的 vn（SAVE=1 写回 v 供 chunk_o）
  void* h = nullptr;      // chunk_h 快照
  const void* h0 = nullptr;
  const void* ht = nullptr;
  const int64_t* h0_offsets = nullptr;
  void* o = nullptr;   // chunk_o 输出
  float scale = 0.0f;  // chunk_o 的 1/sqrt(K)
};
void InvokeGdnChunkCumsum(GdnChunkKernelParams& params, const GdnKernelDims& dims, cudaStream_t stream);
void InvokeGdnChunkKkt(GdnChunkKernelParams& params, const GdnKernelDims& dims, cudaStream_t stream);
void InvokeGdnChunkInverse(GdnChunkKernelParams& params, const GdnKernelDims& dims, cudaStream_t stream);
void InvokeGdnChunkWyFast(GdnChunkKernelParams& params, const GdnKernelDims& dims, cudaStream_t stream);
void InvokeGdnChunkH(GdnChunkKernelParams& params, const GdnKernelDims& dims, cudaStream_t stream);
void InvokeGdnChunkO(GdnChunkKernelParams& params, const GdnKernelDims& dims, cudaStream_t stream);

// RMSNorm(o_delta) * act(z)（act 由 activation 指定），行数 M = num_tokens *
// num_value_heads。
struct GdnRmsNormGatedParams {
  const void* x = nullptr;
  void* y = nullptr;
  const void* weight = nullptr;
  const void* z = nullptr;
  float* rstd = nullptr;
  int num_rows = 0;
  int stride_v = 0;
  float eps = 1e-6f;
  int head_v = 0;  // kernel 名 key（N）
  // kernel 名 key（ACT）：swish/silu/sigmoid/none（须有对应编译产物）。
  const char* activation = "swish";
};
void InvokeGdnRmsNormGated(GdnRmsNormGatedParams& params, cudaStream_t stream);

// fused_post_conv（spec decode 的 q/k/v 切分 + g/beta 折叠）。
struct GdnFusedPostConvParams {
  const void* mixed_qkv = nullptr;
  const void* a = nullptr;
  const void* b = nullptr;
  const void* a_log = nullptr;
  const void* dt_bias = nullptr;
  void* q = nullptr;
  void* k = nullptr;
  void* v = nullptr;
  float* g = nullptr;
  float* beta = nullptr;
  int num_tokens = 0;
  int stride_x_tok = 0;  // = conv_dim
  int stride_a_tok = 0;
  int stride_b_tok = 0;
};
void InvokeGdnFusedPostConv(GdnFusedPostConvParams& params, const GdnKernelDims& dims, cudaStream_t stream);

// ── decode ────────────────────────────────────────────────────────────────

// conv1d_update（spec=VL1/SPEC1 与 legacy=VL0/SPEC0 共用，constexpr 选 cubin 名）。
struct GdnConvUpdateParams {
  const void* x = nullptr;  // in == out (in-place)
  const void* w = nullptr;
  const void* state = nullptr;
  const int32_t* indices = nullptr;
  const int32_t* num_accepted = nullptr;  // SPEC=1 时被读
  const int32_t* query_start_loc = nullptr;
  void* o = nullptr;
  int batch = 0;
  int slot_stride_elems = 0;  // 被读（stride_conv_state_seq）
  int num_cache_lines = 0;
  bool spec = false;  // true=VL1/SPEC1（SL=1+mtp 变体），false=VL0/SPEC0
};
void InvokeGdnConvUpdate(GdnConvUpdateParams& params, const GdnKernelDims& dims, cudaStream_t stream);

// spec decode 的 recurrent 主 kernel（varlen + num_accepted + 2D state indices）。
struct GdnFusedRecurrentFwdParams {
  const void* q = nullptr;
  const void* k = nullptr;
  const void* v = nullptr;
  const float* g = nullptr;
  const float* beta = nullptr;
  void* o = nullptr;
  const void* h0 = nullptr;
  const void* ht = nullptr;
  const int32_t* cu_seqlens = nullptr;
  const int32_t* state_indices = nullptr;
  const int32_t* num_accepted = nullptr;
  float scale = 0.0f;
  int num_seqs = 0;
  int num_tokens = 0;
  int rec_row_stride = 0;  // bf16 元素（init/final 相同）
};
void InvokeGdnFusedRecurrentFwd(GdnFusedRecurrentFwdParams& params, const GdnKernelDims& dims, cudaStream_t stream);

// legacy decode 的 packed_decode（fold q/k/v split + L2norm + recurrent）。
struct GdnPackedDecodeParams {
  const void* mixed = nullptr;
  const void* a = nullptr;
  const void* b = nullptr;
  const void* a_log = nullptr;
  const void* dt_bias = nullptr;
  void* o = nullptr;
  const void* h0 = nullptr;
  const void* ht = nullptr;
  const int32_t* state_indices = nullptr;
  float scale = 0.0f;
  int num_tokens = 0;
  int slot_stride = 0;  // bf16 元素
};
void InvokeGdnPackedDecode(GdnPackedDecodeParams& params, const GdnKernelDims& dims, cudaStream_t stream);

}  // namespace ksana_llm
