/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/gated_deltanet_layer.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "csrc/kernels/nvidia/expand/expand.h"
#include "device/nvidia/cuda_utils.h"
#include "kernels/nvidia/gdn_kernel_wrapper.h"
#include "utils/logger.h"
#include "utils/ret_code.h"

namespace ksana_llm {

namespace {

constexpr size_t kGdnElemSize = sizeof(bfloat16);

// 从 Init 缓存的几何装配 kernel 几何（gdn_kernel_wrapper 消费）。布局相关量
// 在 Init 时从 GdnBlockLayout 派生缓存（见 GdnAttentionLayerParameters），
// layer 不持有 layout 指针。
GdnKernelDims BuildKernelDims(int num_key_heads, int num_value_heads, int head_k, int head_v, int conv_kernel_size,
                              int chunk_size, int state_versions, int num_cache_lines, int conv_slot_stride_elems,
                              int rec_row_stride_elems, int conv_state_len) {
  GdnKernelDims dims;
  dims.num_key_heads = num_key_heads;
  dims.num_value_heads = num_value_heads;
  dims.head_k = head_k;
  dims.head_v = head_v;
  dims.conv_kernel_size = conv_kernel_size;
  dims.chunk_size = chunk_size;
  dims.conv_state_len = conv_state_len;
  dims.state_versions = state_versions;
  dims.num_cache_lines = num_cache_lines;
  dims.conv_slot_stride_elems = conv_slot_stride_elems;
  dims.rec_row_stride_elems = rec_row_stride_elems;
  return dims;
}

// 池内层偏移（替代原 layout->ConvLayerOffset / RecLayerOffset）。
// 布局同 GdnBlockLayout：layer_stride 字节/层；conv 区在层开头；rec 区在
// conv 区之后（非 MTP conv=1 slot 行，MTP conv=全部 S 行）。
size_t ConvRegionOffset(int state_versions, int num_slots, int conv_slot_bytes) {
  return (state_versions == 1) ? static_cast<size_t>(conv_slot_bytes)
                               : static_cast<size_t>(num_slots) * static_cast<size_t>(conv_slot_bytes);
}

}  // namespace

Status GatedDeltaNetLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);

  // 参数一次收进 GdnAttentionLayerParameters struct。
  const auto params = std::any_cast<const GdnAttentionLayerParameters>(parameters.front());
  layer_idx_ = params.layer_idx;
  hidden_size_ = params.hidden_size;
  num_key_heads_ = params.num_key_heads;
  num_value_heads_ = params.num_value_heads;
  head_k_ = params.head_k;
  head_v_ = params.head_v;
  conv_kernel_size_ = params.conv_kernel_size;
  chunk_size_ = params.chunk_size;
  output_gate_type_ = params.output_gate_type;

  conv1d_weight_ = params.conv1d_weight;
  A_log_ = params.A_log;
  dt_bias_ = params.dt_bias;
  norm_weight_ = params.norm_weight;

  key_dim_ = num_key_heads_ * head_k_;
  value_dim_ = num_value_heads_ * head_v_;
  conv_dim_ = key_dim_ * 2 + value_dim_;
  max_step_token_num_ = static_cast<int>(runtime_config.max_step_token_num);
  max_batch_size_ = runtime_config.max_batch_size;  // workspace margin (see header)

  // Init 期缓存 layout 派生的几何（layer 不再持 layout）。
  gdn_layer_idx_ = params.gdn_layer_idx;
  num_slots_ = params.num_slots;
  layer_stride_ = params.layer_stride;
  conv_slot_bytes_ = params.conv_slot_bytes;
  conv_state_len_ = params.conv_state_len;
  state_versions_ = params.state_versions;
  num_cache_lines_ = params.num_cache_lines;
  conv_slot_stride_elems_ = params.conv_slot_stride_elems;
  rec_row_stride_elems_ = params.rec_row_stride_elems;

  // AOT cubin 存在性检查：当前 dims 没有对应 triton kernel 时立刻报错退出，
  // 避免拖到首次 forward 才在 InvokeTritonKernel 内抛错（分支选择与
  // ForwardTDecode 的 state_versions 判定一致）。
  STATUS_CHECK_RETURN(CheckGdnKernelsAvailable(Dims(), output_gate_type_));

  // vLLM causal_conv1d_fwd_kernel uses weight[..., KW-1] for current token,
  // matching PyTorch Conv1d convention directly.  Do NOT flip.

  KLLM_LOG_DEBUG << fmt::format(
      "GatedDeltaNetLayer layer_idx={}: H={} HV={} K={} V={} KW={} BT={} hs={} "
      "key_dim={} value_dim={} conv_dim={} max_step_tokens={}",
      layer_idx_, num_key_heads_, num_value_heads_, head_k_, head_v_, conv_kernel_size_, chunk_size_, hidden_size_,
      key_dim_, value_dim_, conv_dim_, max_step_token_num_);
  return Status();
}

GdnKernelDims GatedDeltaNetLayer::Dims() const {
  return BuildKernelDims(num_key_heads_, num_value_heads_, head_k_, head_v_, conv_kernel_size_, chunk_size_,
                         state_versions_, num_cache_lines_, conv_slot_stride_elems_, rec_row_stride_elems_,
                         conv_state_len_);
}

size_t GatedDeltaNetLayer::GetWorkspaceSize() {
  // Reserve enough scratch to handle the largest possible prefill window.
  // 布局与 kernel 几何在 gdn_kernel_wrapper（GetGdnWorkspaceSize）。
  return GetGdnWorkspaceSize(Dims(), static_cast<size_t>(max_step_token_num_), kGdnElemSize,
                             static_cast<size_t>(std::max(max_batch_size_, 1)));
}

Status GatedDeltaNetLayer::CheckWorkspaceForTokens(int num_tokens) const {
  const size_t need = GetGdnWorkspaceSize(Dims(), static_cast<size_t>(num_tokens), kGdnElemSize,
                                          static_cast<size_t>(std::max(max_batch_size_, 1)));
  if (workspace_buffer_ == nullptr || workspace_buffer_->GetTotalBytes() < need) {
    return Status(RET_RUNTIME_FAILED,
                  fmt::format("GatedDeltaNetLayer layer_idx={}: workspace_buffer_ is too small ({} < {})", layer_idx_,
                              workspace_buffer_ ? workspace_buffer_->GetTotalBytes() : 0, need));
  }
  return Status();
}

Status GatedDeltaNetLayer::ForwardPrefill(const GdnPrefillInputs& inputs, Tensor* output,
                                          const LayerExecContext& exec_ctx) {
  // 单段 prefill。output 由调用方预建，layer 只写。空输入早退也先设 shape。
  output->shape = {static_cast<size_t>(inputs.num_tokens), static_cast<size_t>(value_dim_)};
  output->dtype = DataType::TYPE_BF16;
  if (inputs.num_tokens == 0) {
    return Status();
  }
  return ForwardT(inputs, output->GetPtr<bfloat16>());
}

Status GatedDeltaNetLayer::ForwardDecode(const GdnDecodeInputs& inputs, Tensor* output,
                                         const LayerExecContext& exec_ctx) {
  // 单段 decode。output 同上。
  output->shape = {static_cast<size_t>(inputs.num_tokens), static_cast<size_t>(value_dim_)};
  output->dtype = DataType::TYPE_BF16;
  if (inputs.num_tokens == 0) {
    return Status();
  }
  return ForwardTDecode(inputs, output->GetPtr<bfloat16>());
}

Status GatedDeltaNetLayer::ForwardT(const GdnPrefillInputs& inputs, bfloat16* gated_o) {
  cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
  KLLM_LOG_DEBUG << "GDN ForwardT layer_idx=" << layer_idx_ << " num_tokens=" << inputs.num_tokens;

  const GdnAttentionInputs& common = inputs.common;
  const int num_seqs = inputs.num_seqs;
  const int NT = inputs.num_chunks;
  const int32_t* cu_seqlens_host = inputs.cu_seqlens_host;
  const int num_tokens = inputs.num_tokens;

  // Strong validation（builder 已校验，此处保底）。
  KLLM_CHECK_WITH_INFO(cu_seqlens_host != nullptr && num_seqs >= 1, "GDN prefill meta missing");
  KLLM_CHECK_WITH_INFO(cu_seqlens_host[0] == 0 && cu_seqlens_host[num_seqs] == num_tokens,
                       "cu_seqlens.back() != num_tokens");

  if (num_tokens == 0) {
    return Status();
  }
  STATUS_CHECK_RETURN(CheckWorkspaceForTokens(num_tokens));

  // Lay out scratch buffers inside the externally-provided workspace
  // （布局由 gdn_kernel_wrapper 解析，与 GetWorkspaceSize 同源）。
  uint8_t* ws = workspace_buffer_->GetPtr<uint8_t>();
  const GdnWorkspaceLayout plan = BuildGdnWorkspaceLayout(ws, Dims(), static_cast<size_t>(num_tokens), kGdnElemSize,
                                                          static_cast<size_t>(std::max(max_batch_size_, 1)));

  // 投影输出（module 的 GEMM 结果）作为 kernel 输入。
  bfloat16* mixed_qkv = reinterpret_cast<bfloat16*>(common.mixed_qkv->GetPtr<void>());
  bfloat16* z = reinterpret_cast<bfloat16*>(common.z->GetPtr<void>());
  bfloat16* ba = reinterpret_cast<bfloat16*>(common.ba->GetPtr<void>());
  bfloat16* b = ba;                     // vstack(b,a): b at offset 0
  bfloat16* a = ba + num_value_heads_;  // a at offset HV
  bfloat16* q_tmp = plan.q_tmp;
  bfloat16* k_tmp = plan.k_tmp;
  bfloat16* v = plan.v;
  // g/beta/A: fp32 (contract).
  float* g = plan.g;
  float* beta = plan.beta;
  float* A = plan.A;
  bfloat16* A_inv = plan.A_inv;
  [[maybe_unused]] bfloat16* w = plan.w;
  [[maybe_unused]] bfloat16* u = plan.u;
  [[maybe_unused]] bfloat16* h = plan.h;
  [[maybe_unused]] float* cumsum = plan.cumsum;
  bfloat16* o_delta = plan.o_delta;
  bfloat16* gated_o_out = gated_o != nullptr ? gated_o : plan.gated_o;
  float* rstd = plan.rstd;
  // Multi-sequence varlen 元数据（chunk_offsets/chunk_indices/conv1d helper/
  // h0_offsets）由 builder 构建于 Qwen35SharedAttentionMeta 的缓存，本层直接
  // 消费 device 指针（同一次 forward 全层一致）。
  KLLM_CHECK_WITH_INFO(common.state_base != nullptr,
                       "GatedDeltaNetLayer::ForwardT requires state pool base (inputs.common.state_base).");
  int32_t* cu_seqlens = const_cast<int32_t*>(inputs.cu_seqlens);
  int32_t* chunk_offsets = const_cast<int32_t*>(inputs.chunk_offsets);  // chunk_h final_state 链消费
  int32_t* chunk_indices = const_cast<int32_t*>(inputs.chunk_indices);
  int64_t* h0_offsets = const_cast<int64_t*>(inputs.h0_offsets);  // chunk_h 直写池行的行偏移
  uint8_t* conv_has_initial = const_cast<uint8_t*>(inputs.conv_has_initial);
  int32_t* conv_cache_indices = const_cast<int32_t*>(inputs.conv_cache_indices);

  // State pool base. chunk_h reads h0 / writes ht straight into the pool row
  // via h0_offsets, so the per-layer bulk-zero + restore/archive D2D copies
  // are gone (A4 pool layout unchanged). 层内偏移用 Init 缓存的几何现算。
  uint8_t* pool_base = static_cast<uint8_t*>(common.state_base);
  const size_t layer_base = static_cast<size_t>(gdn_layer_idx_) * static_cast<size_t>(layer_stride_);
  void* conv_pool_ptr = pool_base + layer_base;
  // 池基址（元素类型 bf16，仅 kernel 侧关心）。
  void* rec_state = pool_base + layer_base + ConvRegionOffset(state_versions_, num_slots_, conv_slot_bytes_);

  // 输入投影（mixed_qkv/z/ba）由 module 完成，此处直接消费。

  // fused conv1d + post_conv — main kernel (grid by post tiles,
  // NSEQ=0, no s-loop) + boundary kernel (per (seq, dim-segment): fixes the
  // first tile's cross-seq conv taps from pool prior and writes the seq's last
  // 3 pre-conv tokens back to pool[slot_s]). x (mixed_qkv) is read-only;
  // outputs go straight to q/k/v/g/beta. Replaces the old in-place
  // conv1d_fwd + LaunchFusedPostConv pair. a/b live interleaved in ba (A6)。
  {
    const GdnKernelDims dims = Dims();
    GdnFusedConvC1Params cp;
    cp.x = mixed_qkv;
    cp.w = conv1d_weight_.GetPtr<void>();
    cp.conv_pool = conv_pool_ptr;
    cp.conv_cache_indices = conv_cache_indices;
    cp.conv_has_initial = conv_has_initial;
    cp.cu_seqlens = cu_seqlens;
    cp.a = a;
    cp.b = b;
    cp.a_log = A_log_.GetPtr<void>();
    cp.dt_bias = dt_bias_.GetPtr<void>();
    cp.q = q_tmp;
    cp.k = k_tmp;
    cp.v = v;
    cp.g = g;
    cp.beta = beta;
    cp.stride_x_token = conv_dim_;
    cp.stride_w_dim = conv_kernel_size_;
    cp.stride_istate_seq = dims.conv_slot_stride_elems;
    cp.stride_istate_dim = dims.conv_state_len;
    cp.stride_cache_indices = 8;
    cp.stride_a_tok = 2 * num_value_heads_;
    cp.stride_b_tok = 2 * num_value_heads_;
    cp.dim = conv_dim_;
    cp.seqlen = num_tokens;
    cp.num_cache_lines = dims.num_cache_lines;
    cp.num_seqs = num_seqs;
    InvokeGdnFusedConvC1(cp, dims, stream);
    InvokeGdnFusedConvC1Boundary(cp, dims, stream);
  }

  // No GQA expansion: fused_post_conv wrote q/k at num_heads stride into
  // q_tmp/k_tmp. The chunk kernels read them directly with Hg=num_heads
  // (native group indexing i_h//(HV/Hg)), bit-identical to repeat_interleave.

  // Chunk-wise gated delta rule（六 kernel 链）：
  //   cumsum_scalar → kkt(G=1) → solve_tril → wy_fast → chunk_h → chunk_o。
  // chunk_h 经 h0_offsets 直写池行 final_state（重定标型，与 FLA decode 配套）。
  {
    // 池行 final_state 由 chunk_h 直写（重定标型，与 FLA decode 配套）：
    // h0_offsets 正=读+写、负=只写、0=跳过。
    const GdnKernelDims dims = Dims();
    GdnChunkKernelParams chk;
    chk.cu_seqlens = cu_seqlens;
    chk.chunk_offsets = chunk_offsets;
    chk.chunk_indices = chunk_indices;
    chk.num_chunks = NT;
    chk.num_seqs = num_seqs;
    chk.num_tokens = num_tokens;
    chk.g = g;
    chk.cumsum = cumsum;
    chk.k = k_tmp;
    chk.beta = beta;
    chk.A = A;
    chk.A_inv = A_inv;
    chk.v = v;
    chk.w = w;
    chk.u = u;
    chk.v_new = v;  // SAVE=1: v_new 写回 v 供 chunk_o 消费
    chk.h = h;      // h_old 快照（o 不用，仅满足 kernel 契约）
    chk.h0 = rec_state;
    chk.ht = rec_state;
    chk.h0_offsets = h0_offsets;
    chk.q = q_tmp;
    chk.o = o_delta;
    chk.scale = 1.0f / std::sqrt(static_cast<float>(head_k_));

    // [B,T,H] chunk-local cumsum（kkt G=1 / wy_fast / chunk_h 的 g 契约）。
    // 免预零：varlen 边界由 cu_seqlens 约束，tail 行不被下游消费。

    InvokeGdnChunkCumsum(chk, dims, stream);


    // kkt G=1: A = K^T@K * exp(g_i - g_j)（g 为 chunk-local cumsum）。
    // kkt 内核 b_A 寄存器零初始化 + 全块覆盖 store（上三角显式置 0）→ A 免预零。
    InvokeGdnChunkKkt(chk, dims, stream);

    // solve_tril: A_inv = inv(A)（G=1 版 A 的前向逆）。Kernel 写满 64x64
    // （10 下三角块计算 + 6 上三角块零 store）→ A_inv 免预零。
    InvokeGdnChunkInverse(chk, dims, stream);

    // wy_fast: w/u（chunk_h 的 delta = v - w@h）。
    InvokeGdnChunkWyFast(chk, dims, stream);

    // FLA 官方接线：delta_h 消费 u（v_new = u - w@h_prev），非原始 v ——
    // HF modeling 同语义（v_new = Ainv@v_beta - w@S_prev，dump 对拍实证）。
    // 原地写回 u；chunk_o 时序在后，读 chk.v（=u）即 v_new。
    chk.v = u;
    chk.v_new = u;

    // chunk_h: state-evolution，final_state 直写池行（重定标型）。
    // 显式参数按 PTX 签名（USE_GK=0 时 Triton 把 gk 从 cubin drop，占位
    // 会让 h←nullptr 错位成 602MB 虚空写）；scratch 由 TritonWrapper pad 补。
    InvokeGdnChunkH(chk, dims, stream);

    // chunk_o: combine q/k/v/h/g into the per-token output o_delta.
    InvokeGdnChunkO(chk, dims, stream);
  }

  // RMSNormGated — RMSNorm(o_delta) * act(z)（act=output_gate_type）。输出写到调用方传入的 gated_o。
  {
    GdnRmsNormGatedParams rng;
    rng.x = o_delta;
    rng.y = gated_o_out;
    rng.weight = norm_weight_.GetPtr<void>();
    rng.z = z;
    rng.rstd = rstd;
    rng.num_rows = num_tokens * num_value_heads_;
    rng.stride_v = head_v_;
    rng.eps = 1e-6f;
    rng.head_v = head_v_;
    rng.activation = output_gate_type_.c_str();
    InvokeGdnRmsNormGated(rng, stream);
  }

  return Status();
}

Status GatedDeltaNetLayer::ForwardTDecode(const GdnDecodeInputs& inputs, bfloat16* gated_o) {
  cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
  const GdnAttentionInputs& common = inputs.common;
  const int num_tokens = inputs.num_tokens;
  const int nd = inputs.num_decode_reqs;

  // Spec path allows num_tokens > nd (draft tokens); legacy requires 1:1 token<->slot.
  if (state_versions_ > 1) {
    KLLM_CHECK_WITH_INFO(inputs.num_accepted != nullptr && inputs.rec_state_indices != nullptr &&
                             inputs.decode_query_start_loc != nullptr,
                         "GDN spec decode expects num_accepted / rec_state_indices / decode_query_start_loc.");
  } else {
    KLLM_CHECK_WITH_INFO(num_tokens == nd,
                         fmt::format("GDN ForwardTDecode: num_tokens ({}) != num_decode_reqs ({}).", num_tokens, nd));
  }

  STATUS_CHECK_RETURN(CheckWorkspaceForTokens(max_step_token_num_));

  // Reuse prefill workspace layout — decode only touches the first few sub-buffers.
  uint8_t* ws = workspace_buffer_->GetPtr<uint8_t>();
  const GdnWorkspaceLayout plan =
      BuildGdnWorkspaceLayout(ws, Dims(), static_cast<size_t>(max_step_token_num_), kGdnElemSize,
                              static_cast<size_t>(std::max(max_batch_size_, 1)));

  // 投影输出（module 的 GEMM 结果）作为 kernel 输入。
  bfloat16* mixed_qkv = reinterpret_cast<bfloat16*>(common.mixed_qkv->GetPtr<void>());
  bfloat16* z = reinterpret_cast<bfloat16*>(common.z->GetPtr<void>());
  bfloat16* ba = reinterpret_cast<bfloat16*>(common.ba->GetPtr<void>());
  bfloat16* b = ba;                     // vstack(b,a): b at offset 0
  bfloat16* a = ba + num_value_heads_;  // a at offset HV
  // Spec path reuses the prefill fused_post_conv buffers (q/k at num_heads
  // stride, v/g/beta at num_val_heads stride) before the recurrent fwd kernel.
  bfloat16* q_tmp = plan.q_tmp;
  bfloat16* k_tmp = plan.k_tmp;
  bfloat16* v = plan.v;
  float* g = plan.g;
  float* beta = plan.beta;
  bfloat16* gated_o_out = gated_o != nullptr ? gated_o : plan.gated_o;
  float* rstd = plan.rstd;

  KLLM_CHECK_WITH_INFO(common.state_base != nullptr,
                       "GatedDeltaNetLayer decode requires state pool base (inputs.common.state_base).");
  uint8_t* pool_base = static_cast<uint8_t*>(common.state_base);
  const size_t layer_base = static_cast<size_t>(gdn_layer_idx_) * static_cast<size_t>(layer_stride_);
  void* conv_state_ptr = pool_base + layer_base;
  void* rec_state = pool_base + layer_base + ConvRegionOffset(state_versions_, num_slots_, conv_slot_bytes_);

  // Single-step causal conv1d update (FLA Triton). conv_state bf16 pool
  // [num_slots, conv_dim, state_len] bf16; slot 0 is NULL and slot_indices
  // select the live request rows.
  if (conv_state_ptr != nullptr) {
    const GdnKernelDims dims = Dims();
    GdnConvUpdateParams cup;
    cup.x = mixed_qkv;  // in == out (in-place)
    cup.w = conv1d_weight_.GetPtr<void>();
    cup.state = conv_state_ptr;                            // bf16 pool base
    cup.indices = inputs.slot_indices->GetPtr<int32_t>();  // allocator slot indices
    cup.o = mixed_qkv;
    cup.slot_stride_elems = dims.conv_slot_stride_elems;
    cup.num_cache_lines = dims.num_cache_lines;
    if (state_versions_ > 1) {
      // Spec conv (SPEC1/VL1): varlen (1+mtp)-token decode, num_accepted selects
      // the conv-state step (state_len = SL = KW-1 + mtp)。
      cup.num_accepted = inputs.num_accepted->GetPtr<int32_t>();               // num_accepted per req
      cup.query_start_loc = inputs.decode_query_start_loc->GetPtr<int32_t>();  // [nd+1]
      cup.batch = nd;
      cup.spec = true;
      // 调试日志：num_tokens = nd + draft 数（draft token 计入 decode）；
      // SL/SISQ 与 cubin 名一致证明几何匹配（MTP-N 参数化生效）。
      KLLM_LOG_DEBUG << fmt::format(
          "GDN spec decode: layer={} num_tokens={} nd={} SL={} SISQ={} conv_row_stride_elems={}", gdn_layer_idx_,
          num_tokens, nd, dims.conv_state_len, dims.state_versions, dims.conv_slot_stride_elems);
    } else {
      // --- Non-spec path: SPEC0/VL0 single-token conv (legacy) ---
      cup.batch = num_tokens;  // == 1
      cup.spec = false;
    }
    InvokeGdnConvUpdate(cup, dims, stream);
  }

  // Recurrent delta rule (FLA packed_decode AOT; folds q/k/v split +
  // L2norm + g/beta prep + recurrent update into one kernel).
  // recurrent_state is a [num_slots, HV, V, K] pool. slot_indices select the
  // live request rows; slot 0 is NULL_BLOCK_ID and skipped by the kernel.

  const float scale = 1.0f / std::sqrt(static_cast<float>(head_k_));

  // === FLA packed_decode (primary recurrent path) ===
  // One cubin: takes packed mixed_qkv (kernel splits q/k/v by offset + L2norm),
  // raw a/b/A_log/dt_bias (kernel computes g=-exp(A_log)*softplus(a+dt_bias),
  // beta=sigmoid(b)), and the [num_slots,HV,V,K] state pool. h0 == ht ==
  // recurrent_state (INPLACE read-then-write via ssm_state_indices;
  // load-into-register before store, single token - no race). o=gated_o feeds
  // RMSNormGated directly. PTX 10 params (9 ptr + f32 scale); keys below are
  // constexpr baked into the cubin. grid=(NV, B*HV, 1), block=(32,1,1), shm=64.
  if (rec_state != nullptr) {
    const GdnKernelDims dims = Dims();
    if (state_versions_ > 1) {
      // Spec recurrent (fused_recurrent_fwd): varlen + num_accepted + 2D state
      // indices. Step 1: fused_post_conv — split mixed_qkv into q/k/v, L2norm
      // q/k, fold a/b through A_log/dt_bias into g/beta (same as ForwardT).
      GdnFusedPostConvParams fp;
      fp.mixed_qkv = mixed_qkv;
      fp.a = a;
      fp.b = b;
      fp.a_log = A_log_.GetPtr<void>();
      fp.dt_bias = dt_bias_.GetPtr<void>();
      fp.q = q_tmp;
      fp.k = k_tmp;
      fp.v = v;
      fp.g = g;
      fp.beta = beta;
      fp.num_tokens = num_tokens;
      fp.stride_x_tok = conv_dim_;
      fp.stride_a_tok = 2 * num_value_heads_;  // a/b live interleaved in the ba GEMM output
      fp.stride_b_tok = 2 * num_value_heads_;
      InvokeGdnFusedPostConv(fp, dims, stream);

      // Step 2: fused_recurrent_fwd — varlen + num_accepted + 2D state indices.
      // q/k = q_tmp/k_tmp [T, H, K]; v/g/beta = v/g/beta [T, HV]; o = gated_o;
      // h0/ht = rec pool (INPLACE, stride = RecRowStride bf16 elems).
      // cu_seqlens = decode_query_start_loc; state_indices = rec_state_indices;
      // num_accepted = num_accepted。
      GdnFusedRecurrentFwdParams fr;
      fr.q = q_tmp;
      fr.k = k_tmp;
      fr.v = v;
      fr.g = g;
      fr.beta = beta;
      fr.o = gated_o_out;
      fr.h0 = rec_state;
      fr.ht = rec_state;
      fr.cu_seqlens = inputs.decode_query_start_loc->GetPtr<int32_t>();
      fr.state_indices = inputs.rec_state_indices->GetPtr<int32_t>();
      fr.num_accepted = inputs.num_accepted->GetPtr<int32_t>();
      fr.scale = scale;
      fr.num_seqs = nd;
      fr.num_tokens = num_tokens;
      // rec 行距（bf16 元素数）为运行时 ABI（init/final 相同；MTP 下 =
      // rec_slot_bytes，行 flat 索引 = step*num_slots + slot）。
      fr.rec_row_stride = dims.rec_row_stride_elems;
      InvokeGdnFusedRecurrentFwd(fr, dims, stream);
    } else {
      // --- Non-spec path: packed_decode (legacy, stable) ---
      // h0 == ht == state pool base (INPLACE on slot 1)。
      GdnPackedDecodeParams pd;
      pd.mixed = mixed_qkv;
      pd.a = a;
      pd.b = b;
      pd.a_log = A_log_.GetPtr<void>();
      pd.dt_bias = dt_bias_.GetPtr<void>();
      pd.o = gated_o_out;
      pd.h0 = rec_state;
      pd.ht = rec_state;
      pd.state_indices = inputs.slot_indices->GetPtr<int32_t>();  // allocator slot indices (same as conv1d_update)
      pd.scale = scale;
      pd.num_tokens = num_tokens;
      pd.slot_stride = dims.rec_row_stride_elems;  // bf16 元素（init/final 相同）
      InvokeGdnPackedDecode(pd, dims, stream);
    }
  }

  // RMSNormGated (in-place, x=y=gated_o, act=output_gate_type)。输出 gated_o 视图交 module 做 out_proj。
  {
    GdnRmsNormGatedParams rng;
    rng.x = gated_o_out;
    rng.y = gated_o_out;
    rng.weight = norm_weight_.GetPtr<void>();
    rng.z = z;
    rng.rstd = rstd;
    rng.num_rows = num_tokens * num_value_heads_;
    rng.stride_v = head_v_;
    rng.eps = 1e-6f;
    rng.head_v = head_v_;
    rng.activation = output_gate_type_.c_str();
    InvokeGdnRmsNormGated(rng, stream);
  }

  return Status();
}

}  // namespace ksana_llm
