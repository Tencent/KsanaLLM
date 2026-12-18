/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "layers/base_layer.h"

namespace ksana_llm {

class GdnBlockLayout;
struct GdnKernelDims;  // nvidia kernel 几何（定义在 gdn_kernel_wrapper.h，仅 nvidia 侧实例化）

// GDN kernel 几何：Init 一次收齐全部参数。stride 均为元素单位（bf16/fp32
// 各自换算）。由 GdnBlockLayout 派生，module 构造时从 layout + 几何装配，
// 作为 layer 的 Init 期常量缓存，layer 不持有 layout 指针。
struct GdnAttentionLayerParameters : public BaseLayerParameters {
  int layer_idx = 0;
  int hidden_size = 0;
  int num_key_heads = 0;
  int num_value_heads = 0;
  int head_k = 0;
  int head_v = 0;
  int conv_kernel_size = 0;
  int chunk_size = 0;
  int gdn_layer_idx = 0;           // 本 layer 在池内的序号（FA 层不进 GDN，恒 ≥0）
  int conv_state_len = 0;          // SL = KW-1 + mtp
  int state_versions = 0;          // 1 + mtp
  int num_cache_lines = 0;         // conv pool slot 数（含 slot 0）
  int num_slots = 0;               // N+1（MTP conv_region 用）
  int layer_stride = 0;            // 层基址步长（字节）
  int conv_slot_bytes = 0;         // 单 slot conv 字节
  int conv_slot_stride_elems = 0;  // ConvSlotStride / sizeof(uint16_t)
  int rec_row_stride_elems = 0;    // RecRowStride / GetTypeSize(RecPoolDtype())
  std::string output_gate_type = "swish";  // linear_attn norm gating 激活（GdnConfig）
  Tensor conv1d_weight;
  Tensor A_log;
  Tensor dt_bias;
  Tensor norm_weight;
  float norm_eps = 1e-6f;
};

// 投影输出与 state 池寻址：每 forward 由 module 组装、经 ForwardPrefill /
// ForwardDecode 传入，layer 不持有跨调用状态。
struct GdnAttentionInputs {
  const Tensor* packed_qkvz = nullptr;  // Fused projection, [num_tokens, conv_dim + value_dim].
  const Tensor* mixed_qkv = nullptr;    // [num_tokens, conv_dim] bf16
  const Tensor* z = nullptr;            // [num_tokens, value_dim] bf16
  const Tensor* ba = nullptr;           // [num_tokens, 2*HV] bf16（a/b interleaved）
  // state 池寻址：state_base = state_buffer 基址，conv_state/recurrent_state
  // 的层内 offset 由 Init 缓存的几何（layer 内现算）给出。
  void* state_base = nullptr;
};

// One layer's state after token_count tokens of a packed prefill sequence.
// Targets belong to the existing prefix snapshot pool, not a separate state allocation.
struct GdnPrefillSnapshot {
  int32_t sequence_index = 0;
  int32_t token_count = 0;
  int32_t conv_state_width = 0;  // Physical channel stride, including speculative history columns.
  void* conv_state = nullptr;
  void* recurrent_state = nullptr;
};

// Prefill 段输入：common + varlen 元数据。
struct GdnPrefillInputs {
  GdnAttentionInputs common;
  const GdnPrefillSnapshot* snapshots = nullptr;  // Host descriptors; optional device capability.
  size_t snapshot_count = 0;
  int num_tokens = 0;
  int num_seqs = 0;
  int num_chunks = 0;                          // NT
  const Tensor* slot_indices = nullptr;        // Contiguous working slots [num_seqs].
  const int64_t* chunk_indices_i64 = nullptr;  // AITER varlen chunk metadata.
  const int64_t* chunk_offsets_i64 = nullptr;
  const int32_t* cu_seqlens = nullptr;          // DEV
  const int32_t* cu_seqlens_host = nullptr;     // Host sequence offsets, also used for inline checkpoints.
  const int32_t* chunk_offsets = nullptr;       // DEV
  const int32_t* chunk_indices = nullptr;       // DEV
  const int64_t* h0_offsets = nullptr;          // DEV
  const uint8_t* conv_has_initial = nullptr;    // DEV
  const int32_t* conv_cache_indices = nullptr;  // DEV
  // 昆仑 conv（xpudnn::causal_conv1d_fn）的 has_initial_state 是 int32，与 CUDA 的
  // uint8 conv_has_initial 不同；由 builder 每步上传一次、全层复用（不再逐层 H2D）。
  const int32_t* conv_has_initial_i32 = nullptr;  // DEV [num_seqs]
  // 昆仑的 rec gather/scatter 是 **host** 函数（在 CPU 上按 seq 取 slot 下标），故仍需
  // host 侧的 slot 列表；不产生 H2D。cu_seqlens 的 host 侧复用 cu_seqlens_host。
  // 不再需要 host 侧 has_initial：new slot 在 builder 里已整块（conv + rec）清零，
  // 池里 fresh 的 rec 行就是合法的 0 初始 h0 —— 见 XpuGdnRecGather。
  const int32_t* conv_cache_indices_host = nullptr;  // host [num_seqs]
  // 本步之后请求就结束的 seq 标记（host [num_seqs]，1 = terminal；nullptr = 全部需要回写）。
  // terminal 的判据与 request_finish_checker 的 IsRequestFinished 对齐：prefill 会采出 1 个
  // token、而 output_tokens 初值就是 input_tokens，故 max_new_tokens == 1 时本步即末步。
  // 这类请求的 rec 状态不会再被读（下一步不排 decode；昆仑也没实现 GDN 快照），scatter 跳过。
  const uint8_t* prefill_terminal_host = nullptr;
  // **全 fresh 批**的 h0 零缓冲（DEV，[num_seqs, HV, K, V]，元素 = aux；nullptr = 照常 gather）。
  // 非空 ⇒ 每个 seq 的初始状态恒 0，不必读池、不必 transpose，delta rule 直接吃这块。
  // 由 builder 在 PrepareGdnPrefillMeta 里置位（见 Qwen35FlashAttentionMeta::prefill_all_fresh）。
  void* zero_h0 = nullptr;
};

// Decode 段输入：common + decode/spec 元数据。
struct GdnDecodeInputs {
  GdnAttentionInputs common;
  int num_tokens = 0;                    // decode 段 token 数（legacy = nd；spec 可 > nd）
  int num_decode_reqs = 0;               // 请求数
  const Tensor* slot_indices = nullptr;  // [np+nd] allocator slot indices
  // spec decode（layout->StateVersionNum() > 1 时读）：
  const Tensor* num_accepted = nullptr;            // [nd] int32
  const Tensor* rec_state_indices = nullptr;       // [nd, 1+mtp] int32
  const Tensor* decode_query_start_loc = nullptr;  // [nd+1] int32
};

// GatedDeltaNet kernel layer — Qwen3.5 / Qwen3.6 linear-attention token mixer。
// 投影（in_proj × 4 / out_proj）由 GatedDeltaNetAttention module 持有；
// 本 layer 只做 kernel 调度：fused conv+post_conv、chunk-wise delta rule
// 六 kernel 链、spec-decode conv + fused recurrent、RMSNormGated。
// SSM state（conv_state + recurrent_state）在 shared meta 的 state 池
// （layout 纯几何 + state_buffer 显存）里，每 forward 经 inputs 注入。
class GatedDeltaNetLayer : public BaseLayer {
 public:
  Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
              std::shared_ptr<Context> context, int rank) override;

  size_t GetWorkspaceSize() override;

  // Prefill（varlen 六 kernel 链）。output 由调用方预建（[num_tokens, value_dim]
  // 输出 buffer），layer 只写。
  Status ForwardPrefill(const GdnPrefillInputs& inputs, Tensor* output, const LayerExecContext& exec_ctx = {});

  // Decode（legacy packed_decode / spec fused_recurrent）。output 同上。
  Status ForwardDecode(const GdnDecodeInputs& inputs, Tensor* output, const LayerExecContext& exec_ctx = {});

 private:
  Status ForwardT(const GdnPrefillInputs& inputs, bfloat16* gated_o);
  Status ForwardTDecode(const GdnDecodeInputs& inputs, bfloat16* gated_o);

  // Verify workspace_buffer_ exists and is large enough for `num_tokens`
  // （layout 与 kernel launch 在 gdn_kernel_wrapper，本层只消费）。
  Status CheckWorkspaceForTokens(int num_tokens) const;

  // 昆仑专用（只在 kunlun/gated_deltanet_layer.cpp 定义；CUDA 侧不引用）：在上面那条之外
  // 追加 **num_seqs** 维度。rec_in/rec_out 每 seq 占一个 [HV,K,V] aux 宽的行；
  // GetWorkspaceSize 已按 max_batch_size 个 seq 申报，这里按运行时真实 seq 数复核
  // （防回归，正常情况下不会触发）。
  Status CheckWorkspaceForSeqs(int num_tokens, int num_seqs) const;

  // 用 Init 缓存的几何装配 kernel 几何（.cpp 实现，昆仑 stub 不实例化）。
  GdnKernelDims Dims() const;

  // --- Dimensions (set from `parameters` during Init) ---
  int num_key_heads_ = 16;      // H  — linear_num_key_heads
  int num_value_heads_ = 16;    // HV — linear_num_value_heads
  int head_k_ = 128;            // K  — linear_key_head_dim
  int head_v_ = 128;            // V  — linear_value_head_dim
  int conv_kernel_size_ = 4;    // KW — linear_conv_kernel_dim
  int chunk_size_ = 64;         // BT — chunk size for chunk-wise delta rule
  std::string output_gate_type_ = "swish";  // norm gating 激活（kernel 名 key ACT）
  int hidden_size_ = 1024;      // Overridden by Init()
  int max_step_token_num_ = 0;  // From RuntimeConfig::max_step_token_num at Init.
  int max_batch_size_ = 0;      // workspace margin (batch-scheduler metadata), not state layout.
  float norm_eps_ = 1e-6f;

  // Derived dimensions (computed in Init)。
  int key_dim_ = 2048;    // num_key_heads_ * head_k_
  int value_dim_ = 2048;  // num_value_heads_ * head_v_
  int conv_dim_ = 6144;   // key_dim_ * 2 + value_dim_

  // --- Non-projection weights (projections live in GatedDeltaNetAttention) ---
  // Depthwise causal conv1d: [conv_dim_, 1, conv_kernel_size_]；HF Conv1d
  // (bias=False, groups=conv_dim, padding=KW-1)；cubin 编译 HAS_BIAS=False。
  Tensor conv1d_weight_;

  // Per-value-head SSM decay parameters [num_value_heads_]：g = -A_log.exp() * softplus(a + dt_bias)。
  Tensor A_log_;
  Tensor dt_bias_;

  // RMSNormGated weight [head_v_]；broadcast per value head。
  Tensor norm_weight_;

  // --- Internal state ---
  int layer_idx_ = 0;
  int gdn_layer_idx_ = 0;
  int num_slots_ = 0;
  int layer_stride_ = 0;            // 层基址步长（字节）
  int conv_slot_bytes_ = 0;         // 单 slot conv 字节
  int conv_state_len_ = 0;          // SL = KW-1 + mtp
  int state_versions_ = 1;          // 1 + mtp（spec-decode 路由 = >1）
  int num_cache_lines_ = 0;         // conv pool slot 数（含 slot 0）
  int conv_slot_stride_elems_ = 0;  // ConvSlotStride / sizeof(uint16_t)（conv 池 bf16/fp16 同为 2 字节）
  int rec_row_stride_elems_ = 0;    // RecRowStride / GetTypeSize(RecPoolDtype())（昆仑池恒 FP32 ⇒ /4）

  // 昆仑 prefill 后处理是否走 infer_ops::fused_post_conv_prep。Init 里按几何能力
  // （GdnPostConvPrepSupported）定一次，ForwardT 只读；不满足时降级到 split-only。
  bool fused_post_conv_prep_ = false;
};

}  // namespace ksana_llm
