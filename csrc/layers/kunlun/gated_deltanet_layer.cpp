/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
//
// Kunlun(XPU P800) GatedDeltaNet layer —— qwen3.5/3.6 linear-attention 的
// kernel 调度实现（NVIDIA 侧 csrc/layers/nvidia/gated_deltanet_layer.cpp 的
// 昆仑对应物）。支持 BF16 / FP16 激活（由 BaseLayer::inter_data_type_ 决定）。
//
// 与 NVIDIA 的差异：昆仑不落地自研 Triton 六链，而是复用 xfa/infer_ops/xpudnn 的
// 成套 GDN 算子（与 xSGL klx 路径同源）：
//   prefill : causal_conv1d_fn → 反交错 a/b → fused_gdn_gating(+sigmoid) →
//             split q/k/v → xfa::gated_delta_net(chunk-wise) → rms_norm_gated
//   decode  : causal_conv1d_update → fused_recurrent_gated_delta_rule_packed_decode
//             → rms_norm_gated
//
// dtype 契约（与 qwen3_5 weight loader 对齐）：
//   激活 / conv1d / norm 权重 = inter_data_type_（BF16 或 FP16）
//   A_log / dt_bias           = FP32（loader 强制）
//   g/beta、rec state（op 侧）= BF16 路径 FP32；FP16 路径 FP16（xSGL FA_CONTEXT_FP16）
//   池内 rec state            = FP32（GdnBlockLayout）
// xfa::gated_delta_net 要连续 [num_seqs, HV, K, V] 的 h0/ht，而池内是 [HV, V, K] 且
// slot 间有 gap，故 prefill 前后各做一次逐 seq 的 transpose(+cast) gather/scatter；
// decode 的 packed_decode 支持池索引 + 转置布局 + stride，直接寻址。

#include "layers/gated_deltanet_layer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "device/device_utils.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/gdn_kernel_wrapper.h"
#include "utils/logger.h"
#include "utils/ret_code.h"

namespace ksana_llm {

namespace {

constexpr size_t kGdnActElemSize = 2;  // 激活元素字节（bf16 / fp16 均 2）

// 池内层偏移：conv 区在层开头，rec 区紧跟其后。
size_t ConvRegionOffset(int state_versions, int num_slots, int conv_slot_bytes) {
  return (state_versions == 1) ? static_cast<size_t>(conv_slot_bytes)
                               : static_cast<size_t>(num_slots) * static_cast<size_t>(conv_slot_bytes);
}

size_t AlignUp(size_t n, size_t a) { return (n + a - 1) / a * a; }

// scratch 布局（单块 base 上顺序切分）。dtype 相关缓冲用 void*。
// 注意：conv 的 device 元数据（cu_seqlens / cache_indices / has_initial_state）不在这里 ——
// 它们由 builder 每步上传一次、全层复用（shared.cu_seqlens_buf / slot_indices_buf /
// prefill_has_initial_buf），见 GdnPrefillInputs 的 DEV 字段。
struct GdnKunlunWorkspace {
  void* ab = nullptr;                  // 反交错 a/b [2*T*HV]（元素 = 激活 dtype）
  void* g = nullptr;                   // [T*HV]（元素 = aux）
  void* beta = nullptr;                // [T*HV]（元素 = aux）
  void* ab_f32 = nullptr;              // decode：fp32 a/b [2*T*HV]
  void* rec_in = nullptr;              // [S*HV*K*V]（元素 = aux，算子侧 h0）
  void* rec_out = nullptr;             // [S*HV*K*V]（元素 = aux，算子侧 ht）
  void* rec_tmp = nullptr;             // fp32 [HV*K*V]（仅 FP16 的 gather/scatter cast 中转，一个 seq 的量）
  // prefill：mixed_qkv [T, conv_dim] 拆出的连续 q/k/v（元素 = 激活 dtype）。
  // delta rule 无 stride 形参，必须 dense，见 XpuGdnSplitQKV 的说明。
  void* q_cont = nullptr;  // [T*H*K]
  void* k_cont = nullptr;  // [T*H*K]
  void* v_cont = nullptr;  // [T*HV*V]
};

// rec 暂存区（rec_in/rec_out）的元素大小 = **aux**，不是激活 dtype、也不是恒 fp32。
// 三种东西的 dtype 必须分清：
//   * **state 池**：恒 FP32（GdnBlockLayout::RecPoolDtype()）—— 它是 prefill/decode 共用的
//     唯一 state 载体，而 decode 的 packed_decode 要求 h0_source 为 float*（T4=float）。
//   * **算子侧 h0/ht（= 这里的 rec_in/rec_out）**：= aux = GdnAuxDtype(激活)，
//     即 bf16 激活 → FP32、fp16 激活 → FP16。依据：xfa::gated_delta_net 的 H/G/BETA/GEMM/EW
//     共用一个 T_AUX，SDK 参考封装只注册 (bf16,fp32) / (fp32,fp32) / (fp16,fp16) 三种组合
//     （见 gdn_kernel_wrapper.h 的 GdnAuxDtype）。
//   * **g/beta**：也是 aux，同一个函数算。
// 所以 aux 同时是 g/beta 和 rec 暂存的元素大小；池与暂存之间的 cast 落在
// XpuGdnRecGather/Scatter 里（见那两个函数的说明）。

size_t GdnWsBytes(const GdnKernelDims& d, size_t num_tokens, size_t num_seqs, size_t aux) {
  const size_t T = num_tokens;
  const size_t S = std::max<size_t>(num_seqs, 1);
  const size_t HV = static_cast<size_t>(d.num_value_heads);
  const size_t K = static_cast<size_t>(d.head_k);
  const size_t V = static_cast<size_t>(d.head_v);
  const size_t H = static_cast<size_t>(d.num_key_heads);
  size_t bytes = 0;
  bytes += AlignUp(2 * T * HV * kGdnActElemSize, 256);    // ab
  bytes += AlignUp(T * HV * aux, 256);                    // g
  bytes += AlignUp(T * HV * aux, 256);                    // beta
  bytes += AlignUp(2 * T * HV * sizeof(float), 256);      // ab_f32
  // rec 暂存 = aux 宽（见上）。它随 num_seqs 增长，而本层申报的 workspace 按 num_seqs=1 算
  // —— 越界风险与校验见 CheckWorkspaceForSeqs。
  bytes += AlignUp(S * HV * K * V * aux, 256);  // rec_in
  bytes += AlignUp(S * HV * K * V * aux, 256);  // rec_out
  // rec_tmp 只是 FP16 路径的 cast 中转，一次一个 seq 的 [HV,K,V] fp32。
  bytes += AlignUp(HV * K * V * sizeof(float), 256);  // rec_tmp
  bytes += AlignUp(T * H * K * kGdnActElemSize, 256);  // q_cont
  bytes += AlignUp(T * H * K * kGdnActElemSize, 256);  // k_cont
  bytes += AlignUp(T * HV * V * kGdnActElemSize, 256);  // v_cont
  return bytes;
}

GdnKunlunWorkspace GdnWsBuild(void* base, const GdnKernelDims& d, size_t num_tokens, size_t num_seqs, size_t aux) {
  const size_t T = num_tokens;
  const size_t S = std::max<size_t>(num_seqs, 1);
  const size_t HV = static_cast<size_t>(d.num_value_heads);
  const size_t K = static_cast<size_t>(d.head_k);
  const size_t V = static_cast<size_t>(d.head_v);
  const size_t H = static_cast<size_t>(d.num_key_heads);
  uint8_t* p = static_cast<uint8_t*>(base);
  GdnKunlunWorkspace w;
  w.ab = p;
  p += AlignUp(2 * T * HV * kGdnActElemSize, 256);
  w.g = p;
  p += AlignUp(T * HV * aux, 256);
  w.beta = p;
  p += AlignUp(T * HV * aux, 256);
  w.ab_f32 = p;
  p += AlignUp(2 * T * HV * sizeof(float), 256);
  // 同 GdnWsBytes：rec 暂存 = aux 宽。
  w.rec_in = p;
  p += AlignUp(S * HV * K * V * aux, 256);
  w.rec_out = p;
  p += AlignUp(S * HV * K * V * aux, 256);
  w.rec_tmp = p;
  p += AlignUp(HV * K * V * sizeof(float), 256);
  w.q_cont = p;
  p += AlignUp(T * H * K * kGdnActElemSize, 256);
  w.k_cont = p;
  p += AlignUp(T * H * K * kGdnActElemSize, 256);
  w.v_cont = p;
  return w;
}

}  // namespace

Status GatedDeltaNetLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);

  const auto params = std::any_cast<const GdnAttentionLayerParameters>(parameters.front());
  layer_idx_ = params.layer_idx;
  hidden_size_ = params.hidden_size;
  num_key_heads_ = params.num_key_heads;
  num_value_heads_ = params.num_value_heads;
  head_k_ = params.head_k;
  head_v_ = params.head_v;
  conv_kernel_size_ = params.conv_kernel_size;
  chunk_size_ = params.chunk_size;

  conv1d_weight_ = params.conv1d_weight;
  A_log_ = params.A_log;
  dt_bias_ = params.dt_bias;
  norm_weight_ = params.norm_weight;

  key_dim_ = num_key_heads_ * head_k_;
  value_dim_ = num_value_heads_ * head_v_;
  conv_dim_ = key_dim_ * 2 + value_dim_;
  max_step_token_num_ = static_cast<int>(runtime_config.max_step_token_num);
  // 共享头成员（NVIDIA 侧用它给 workspace 留 batch margin）。昆仑侧的 per-seq scratch
  // 只需 num_seqs（运行时实参），故这里只填值不再参与 sizing。
  max_batch_size_ = runtime_config.max_batch_size;

  gdn_layer_idx_ = params.gdn_layer_idx;
  num_slots_ = params.num_slots;
  layer_stride_ = params.layer_stride;
  conv_slot_bytes_ = params.conv_slot_bytes;
  conv_state_len_ = params.conv_state_len;
  state_versions_ = params.state_versions;
  num_cache_lines_ = params.num_cache_lines;
  conv_slot_stride_elems_ = params.conv_slot_stride_elems;
  rec_row_stride_elems_ = params.rec_row_stride_elems;

  KLLM_CHECK_WITH_INFO(inter_data_type_ == DataType::TYPE_BF16 || inter_data_type_ == DataType::TYPE_FP16,
                       fmt::format("Kunlun GatedDeltaNetLayer supports BF16/FP16 only, got {}.",
                                   static_cast<int>(inter_data_type_)));
  KLLM_CHECK_WITH_INFO(state_versions_ == 1, "Kunlun GatedDeltaNetLayer supports the non-MTP path only (mtp=0).");

  // prefill 后处理融合：优先 fused_post_conv_prep（split + g/beta 一次完成），几何不满足
  // SDK 硬约束时降级到 split-only 的 XpuGdnSplitQKVFused。
  // 用 max_step_token_num_ 判定 BT 上界：每次调用的 num_tokens ≤ 它。
  fused_post_conv_prep_ =
      GdnPostConvPrepSupported(max_step_token_num_, num_key_heads_, num_value_heads_, head_k_, head_v_);
  KLLM_LOG_INFO << fmt::format(
      "Kunlun GatedDeltaNetLayer layer_idx={}: fused prep = {} (H={} HV={} K={} V={} max_tokens={})", layer_idx_,
      fused_post_conv_prep_ ? "fused_post_conv_prep" : "fused_qkv_split_and_qk_norm (geometry fallback)",
      num_key_heads_, num_value_heads_, head_k_, head_v_, max_step_token_num_);
  // workspace 的规模（LayerWorkspaceManager 只打印全 rank 共享块的总量，这里给出本层的口径，
  // 便于按显存预算调 max_batch_size —— rec 暂存正比于 prefill 并发 seq 数）。各 GDN 层申报值
  // 相同，只在第一个 GDN 层打一次。
  if (gdn_layer_idx_ == 0) {
    KLLM_LOG_INFO << fmt::format(
        "Kunlun GatedDeltaNetLayer: workspace declared for {} tokens x {} prefill seqs = {:.1f} MiB "
        "(rec staging grows with the prefill seq count; lower max_batch_size to shrink it)",
        max_step_token_num_, max_batch_size_, static_cast<double>(GetWorkspaceSize()) / 1048576.0);
  }

  KLLM_LOG_DEBUG << fmt::format(
      "Kunlun GatedDeltaNetLayer layer_idx={}: dtype={} H={} HV={} K={} V={} KW={} BT={} hidden={} "
      "key_dim={} value_dim={} conv_dim={} max_step_tokens={}",
      layer_idx_, inter_data_type_ == DataType::TYPE_FP16 ? "fp16" : "bf16", num_key_heads_, num_value_heads_, head_k_,
      head_v_, conv_kernel_size_, chunk_size_, hidden_size_, key_dim_, value_dim_, conv_dim_, max_step_token_num_);
  return Status();
}

GdnKernelDims GatedDeltaNetLayer::Dims() const {
  GdnKernelDims d;
  d.num_key_heads = num_key_heads_;
  d.num_value_heads = num_value_heads_;
  d.head_k = head_k_;
  d.head_v = head_v_;
  d.conv_kernel_size = conv_kernel_size_;
  d.chunk_size = chunk_size_;
  d.conv_state_len = conv_state_len_;
  d.state_versions = state_versions_;
  d.num_cache_lines = num_cache_lines_;
  d.conv_slot_stride_elems = conv_slot_stride_elems_;
  d.rec_row_stride_elems = rec_row_stride_elems_;
  return d;
}

size_t GatedDeltaNetLayer::GetWorkspaceSize() {
  // rec_in/rec_out 每个 prefill seq 占一行 [HV,K,V]（元素 = aux），所以按 **prefill 并发
  // seq 数的上界** 申报，而不是按 1 申报：后者会让"一次多序列长 prefill"在运行期才失败
  // （见 CheckWorkspaceForSeqs），把配置问题从启动期推到服务中。
  // 上界 = max_batch_size：builder 的 slot_capacity 同源，超过它会先在 meta 侧报错。
  const size_t num_seqs = static_cast<size_t>(std::max(max_batch_size_, 1));
  return GdnWsBytes(Dims(), static_cast<size_t>(max_step_token_num_), num_seqs, GdnAuxElemSize(inter_data_type_));
}

// Verify workspace_buffer_ exists and is large enough for `num_tokens`（按 num_seqs=1 算）。
Status GatedDeltaNetLayer::CheckWorkspaceForTokens(int num_tokens) const {
  const size_t need = GdnWsBytes(Dims(), static_cast<size_t>(num_tokens), /*num_seqs=*/1,
                                 GdnAuxElemSize(inter_data_type_));
  if (workspace_buffer_ == nullptr || workspace_buffer_->GetTotalBytes() < need) {
    return Status(RET_RUNTIME_FAILED,
                  fmt::format("Kunlun GatedDeltaNetLayer layer_idx={}: workspace too small ({} < {})", layer_idx_,
                              workspace_buffer_ ? workspace_buffer_->GetTotalBytes() : 0, need));
  }
  return Status();
}

// 运行期复核：GetWorkspaceSize 已按 max_batch_size 个 seq 申报，所以这里正常不会触发；
// 它防的是"申报值与实际用法脱节"那类回归（例如将来有人把申报改回 num_seqs=1，或
// forward 传入超过 max_batch_size 的 seq 数）—— 一旦触发就是硬报错，而不是静默越界。
Status GatedDeltaNetLayer::CheckWorkspaceForSeqs(int num_tokens, int num_seqs) const {
  const size_t need =
      GdnWsBytes(Dims(), static_cast<size_t>(num_tokens), static_cast<size_t>(std::max(num_seqs, 1)),
                 GdnAuxElemSize(inter_data_type_));
  if (workspace_buffer_ == nullptr || workspace_buffer_->GetTotalBytes() < need) {
    return Status(RET_RUNTIME_FAILED,
                  fmt::format("Kunlun GatedDeltaNetLayer layer_idx={}: workspace too small for {} tokens x {} seqs "
                              "({} < {}); the per-seq rec staging grows with num_seqs.",
                              layer_idx_, num_tokens, num_seqs,
                              workspace_buffer_ ? workspace_buffer_->GetTotalBytes() : 0, need));
  }
  return Status();
}

Status GatedDeltaNetLayer::ForwardPrefill(const GdnPrefillInputs& inputs, Tensor* output,
                                          const LayerExecContext& exec_ctx) {
  output->shape = {static_cast<size_t>(inputs.num_tokens), static_cast<size_t>(value_dim_)};
  output->dtype = inter_data_type_;
  if (inputs.num_tokens == 0) {
    return Status();
  }
  return ForwardT(inputs, output->GetPtr<bfloat16>());
}

Status GatedDeltaNetLayer::ForwardDecode(const GdnDecodeInputs& inputs, Tensor* output,
                                         const LayerExecContext& exec_ctx) {
  output->shape = {static_cast<size_t>(inputs.num_tokens), static_cast<size_t>(value_dim_)};
  output->dtype = inter_data_type_;
  if (inputs.num_tokens == 0) {
    return Status();
  }
  return ForwardTDecode(inputs, output->GetPtr<bfloat16>());
}

Status GatedDeltaNetLayer::ForwardT(const GdnPrefillInputs& inputs, bfloat16* gated_o) {
  const GdnAttentionInputs& common = inputs.common;
  const int num_tokens = inputs.num_tokens;
  const int num_seqs = inputs.num_seqs;
  const int32_t* cu_seqlens_host = inputs.cu_seqlens_host;
  const int32_t* slots_host = inputs.conv_cache_indices_host;
  const DataType dt = inter_data_type_;
  const size_t aux = GdnAuxElemSize(dt);

  KLLM_CHECK_WITH_INFO(cu_seqlens_host != nullptr && slots_host != nullptr && num_seqs >= 1,
                       "GDN prefill meta missing");
  KLLM_CHECK_WITH_INFO(cu_seqlens_host[0] == 0 && cu_seqlens_host[num_seqs] == num_tokens,
                       "cu_seqlens.back() != num_tokens");
  KLLM_CHECK_WITH_INFO(common.state_base != nullptr, "GDN prefill requires state pool base.");
  STATUS_CHECK_RETURN(CheckWorkspaceForTokens(num_tokens));
  // rec 暂存区随 num_seqs 增长：申报值已按 max_batch_size 撑，这里按真实 seq 数复核一次。
  STATUS_CHECK_RETURN(CheckWorkspaceForSeqs(num_tokens, num_seqs));

  Stream& compute_stream = context_->device->GetPrimaryComputeStream();
  void* stream = compute_stream.Get();
  auto* ctx = static_cast<GdnContext*>(context_->device->ext->GetXdnnContext(stream));

  uint8_t* ws = workspace_buffer_->GetPtr<uint8_t>();
  const GdnKunlunWorkspace w =
      GdnWsBuild(ws, Dims(), static_cast<size_t>(num_tokens), static_cast<size_t>(num_seqs), aux);

  // conv 的 device 元数据（cu_seqlens / cache_indices / has_initial_state）由 builder 每步
  // 上传一次、全 GDN 层复用（shared.cu_seqlens_buf / slot_indices_buf /
  // prefill_has_initial_buf），本层不再逐层 H2D。
  KLLM_CHECK_WITH_INFO(inputs.cu_seqlens != nullptr && inputs.conv_cache_indices != nullptr &&
                           inputs.conv_has_initial_i32 != nullptr,
                       "GDN prefill: device conv meta (cu_seqlens/cache_indices/has_initial) missing.");
  const int32_t* cache_indices = inputs.conv_cache_indices;

  auto* mixed_qkv = reinterpret_cast<bfloat16*>(common.mixed_qkv->GetPtr<void>());
  auto* z = reinterpret_cast<bfloat16*>(common.z->GetPtr<void>());
  auto* ba = reinterpret_cast<bfloat16*>(common.ba->GetPtr<void>());

  auto* pool_base = static_cast<uint8_t*>(common.state_base);
  const size_t layer_base = static_cast<size_t>(gdn_layer_idx_) * static_cast<size_t>(layer_stride_);
  void* conv_pool = pool_base + layer_base;
  float* rec_pool = reinterpret_cast<float*>(pool_base + layer_base +
                                             ConvRegionOffset(state_versions_, num_slots_, conv_slot_bytes_));

  // 1) conv1d（in-place on mixed_qkv），带池 prior tap 与末段回写。
  //    query_start_loc 同时给 host（cu_seqlens_host）与 dev 两份（xpudnn 契约）。
  XpuGdnConv1dFwd(ctx, mixed_qkv, conv1d_weight_.GetPtr<void>(), conv_pool, cache_indices,
                  inputs.conv_has_initial_i32, inputs.cu_seqlens, cu_seqlens_host, conv_dim_, conv_kernel_size_,
                  num_tokens, num_seqs, conv_state_len_, num_cache_lines_, conv_slot_stride_elems_,
                  /*silu_activation=*/true, dt);

  // 2) 反交错 a/b（[T,2*HV] → [2,T,HV]：行 0=b、行 1=a）。
  //    fused_post_conv_prep 吃的是**连续** [BT, HV] 的 a / b，而 in_proj_ba 的输出是
  //    行内交织的 [T, 2*HV]，所以这一步在融合路径下**也不能省**。
  const size_t T = static_cast<size_t>(num_tokens);
  const size_t HV = static_cast<size_t>(num_value_heads_);
  XpuGdnDeinterleaveBa(ctx, ba, w.ab, num_tokens, num_value_heads_, dt);
  auto* b_ptr = w.ab;
  auto* a_ptr = static_cast<uint8_t*>(w.ab) + T * HV * kGdnActElemSize;

  // 3) 后置 conv 的 mixed_qkv 是连续 [T, conv_dim = 2*H*K + HV*V]，每行按 q|k|v 打包。
  //    gated_delta_net 的 q/k/v 形参没有 stride（SDK 契约 = dense [B,T,H,D]），而这里
  //    三个区段的行距是 conv_dim 而非 H*K / HV*V —— 只有 num_tokens == 1 时两者相等。
  //    所以必须先用 split 落到连续 scratch（q_cont/k_cont/v_cont）再进 kernel；直接把
  //    mixed_qkv 的区段当指针传，T > 1 时 q/k/v 互相错位（数值量级正常但整段乱码）。
  //
  //    两条路径，按几何能力选择：
  //      a. fused_post_conv_prep（首选）：split + g/beta 一次完成（gating 三连 + split 合一）。
  //      b. fused_qkv_split_and_qk_norm（几何回退）：只替 split，gating 仍是三连。
  bool qk_l2norm_in_delta_rule = true;
  if (fused_post_conv_prep_) {
    // ⚠ apply_l2norm 必须传 **false**：传 true 时算子会把归一化后的 q/k 写回 16-bit 全局
    //    内存、delta rule 再读回来，多一次 round-trip（实测会引入可见精度误差）。
    //    关掉没有代价：delta rule 的 use_qk_l2norm_in_kernel 本来就会做归一化。
    XpuGdnFusedPostConvPrep(ctx, mixed_qkv, a_ptr, b_ptr, A_log_.GetPtr<void>(), dt_bias_.GetPtr<void>(), w.q_cont,
                            w.k_cont, w.v_cont, w.g, w.beta, num_tokens, num_key_heads_, num_value_heads_, head_k_,
                            head_v_, /*apply_l2norm=*/false, dt);
    qk_l2norm_in_delta_rule = true;
  } else {
    // 几何不满足 fused_post_conv_prep：gating 仍走三连，split 用裸指针版本。
    XpuGdnGating(ctx, a_ptr, b_ptr, A_log_.GetPtr<void>(), dt_bias_.GetPtr<void>(), w.g, w.beta, num_tokens,
                 num_value_heads_, dt);
    XpuGdnSplitQKVFused(ctx, mixed_qkv, w.q_cont, w.k_cont, w.v_cont, num_tokens, num_key_heads_, head_k_,
                        num_value_heads_, head_v_, dt);
  }
  auto* q_ptr = w.q_cont;
  auto* k_ptr = w.k_cont;
  auto* v_ptr = w.v_cont;

  // 4) rec-state gather：池内 [HV,V,K] **fp32** → 连续 [S,HV,K,V] **aux**（bf16 激活下 aux 也是
  //    FP32，fp16 激活下是 FP16；cast 在 XpuGdnRecGather 里做，见该函数与 GdnAuxDtype 的说明）。
  //    注意传 **host** slots：gather 在 host 侧按 seq 取 slot 下标（cache_indices 是 device）。
  //
  //    两条路径：
  //      a. **全 fresh 批**（inputs.zero_h0 非空）：每个 seq 的 h0 恒 0（新 slot 已整槽清零），
  //         builder 备好一块常驻零缓冲，h0 直接指向它 ⇒ 不做 transpose。
  //      b. 其余（混合批 / 续算）：逐 seq 从池里 transpose(+cast) 出来。
  void* h0 = inputs.zero_h0;
  if (h0 == nullptr) {
    XpuGdnRecGather(ctx, rec_pool, slots_host, num_seqs, num_value_heads_, head_k_, head_v_,
                    rec_row_stride_elems_, w.rec_in, w.rec_tmp, dt);
    h0 = w.rec_in;
  }

  // 5) gated delta rule（varlen）。**两种激活 dtype 都走 chunked**（xfa::gated_delta_net）：
  //    g/beta 与 h0/ht 都是 aux（bf16 → FP32、fp16 → FP16），h0 来自上面的 gather
  //    （全 fresh 批则是零缓冲）、ht 由下面的 scatter cast 回 FP32 池。
  //    ⚠ 维度实参顺序是 (H, K, HV, V)，与 XpuGdnPackedDecode 的 (H, HV, K, V) **不同**。
  // cu_seqlens 的 device 版用 builder 上传好的 inputs.cu_seqlens（否则 op 内部会自己拷一份）。
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_k_));
  XpuGdnChunkDeltaRule(ctx, q_ptr, k_ptr, v_ptr, h0, w.g, w.beta, w.rec_out, gated_o, num_seqs, num_tokens,
                       /*H=*/num_key_heads_, /*K=*/head_k_, /*HV=*/num_value_heads_, /*V=*/head_v_,
                       cu_seqlens_host, inputs.cu_seqlens, scale, dt, qk_l2norm_in_delta_rule);

  // 6) rec-state scatter：[S,HV,K,V] → 池内 [HV,V,K]。同样传 **host** slots。
  //    对"本步之后请求就结束"的 seq（max_new_tokens == 1，见 builder 的 prefill_terminal）
  //    跳过回写：池里那一行不会再被读（下一步不排 decode；昆仑也没实现 GDN 快照），
  //    全 terminal 时整个 scatter 退化成 no-op —— 省 18×S 条 transpose 与同量读写流量。
  XpuGdnRecScatter(ctx, rec_pool, slots_host, num_seqs, num_value_heads_, head_k_, head_v_,
                   rec_row_stride_elems_, w.rec_out, w.rec_tmp, dt, inputs.prefill_terminal_host);

  // 7) RMSNormGated(o, z) → gated_o（in-place on gated_o）。
  XpuGdnRmsNormGated(ctx, gated_o, gated_o, z, norm_weight_.GetPtr<void>(),
                     static_cast<int64_t>(num_tokens) * num_value_heads_, head_v_, 1e-6f, dt);
  return Status();
}

Status GatedDeltaNetLayer::ForwardTDecode(const GdnDecodeInputs& inputs, bfloat16* gated_o) {
  const GdnAttentionInputs& common = inputs.common;
  const int num_tokens = inputs.num_tokens;
  const int nd = inputs.num_decode_reqs;
  const DataType dt = inter_data_type_;
  const size_t aux = GdnAuxElemSize(dt);

  KLLM_CHECK_WITH_INFO(num_tokens == nd, "GDN decode: num_tokens must equal num_decode_reqs.");
  KLLM_CHECK_WITH_INFO(common.state_base != nullptr, "GDN decode requires state pool base.");
  STATUS_CHECK_RETURN(CheckWorkspaceForTokens(max_step_token_num_));

  void* stream = context_->device->GetPrimaryComputeStream().Get();
  auto* ctx = static_cast<GdnContext*>(context_->device->ext->GetXdnnContext(stream));

  auto* mixed_qkv = reinterpret_cast<bfloat16*>(common.mixed_qkv->GetPtr<void>());
  auto* z = reinterpret_cast<bfloat16*>(common.z->GetPtr<void>());
  auto* ba = reinterpret_cast<bfloat16*>(common.ba->GetPtr<void>());
  const int32_t* slot_indices = inputs.slot_indices->GetPtr<int32_t>();

  auto* pool_base = static_cast<uint8_t*>(common.state_base);
  const size_t layer_base = static_cast<size_t>(gdn_layer_idx_) * static_cast<size_t>(layer_stride_);
  void* conv_pool = pool_base + layer_base;
  float* rec_pool = reinterpret_cast<float*>(pool_base + layer_base +
                                             ConvRegionOffset(state_versions_, num_slots_, conv_slot_bytes_));

  // 1) 单步 conv1d update（in-place）。
  //    ⚠ xpudnn 契约（is_ncw=false）：x 是 [batch, seqlen, dim]，batch_size = x.size(0)、
  //    seqlen = x.size(1)。decode 每序列恰好 1 个 token，所以 seqlen 必须传 **1**、
  //    batch 传 nd。
  XpuGdnConv1dUpdate(ctx, mixed_qkv, conv1d_weight_.GetPtr<void>(), conv_pool, slot_indices, conv_dim_,
                     conv_kernel_size_, /*seqlen=*/1, num_cache_lines_, conv_state_len_, /*batch_size=*/num_tokens,
                     conv_slot_stride_elems_, /*silu_activation=*/true, dt);

  // 2) 反交错 a/b，再 cast 成 FP32（packed_decode 要求 a/b/dt_bias 同 dtype，dt_bias 恒 FP32）。
  uint8_t* ws = workspace_buffer_->GetPtr<uint8_t>();
  const GdnKunlunWorkspace w =
      GdnWsBuild(ws, Dims(), static_cast<size_t>(num_tokens), /*num_seqs=*/1, aux);
  const size_t t = static_cast<size_t>(num_tokens);
  const size_t hv = static_cast<size_t>(num_value_heads_);
  XpuGdnDeinterleaveBa(ctx, ba, w.ab, num_tokens, num_value_heads_, dt);
  XpuGdnCast(ctx, w.ab, w.ab_f32, static_cast<int64_t>(2 * t * hv), dt, DataType::TYPE_FP32);
  auto* b_ptr = w.ab_f32;                                                  // 行 0 = b
  auto* a_ptr = static_cast<uint8_t*>(w.ab_f32) + t * hv * sizeof(float);  // 行 1 = a
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_k_));
  // 形参顺序是 (N, T, B, H, HV, K, V) —— 与 infer_ops 原算子一致，
  // **不要**按 prefill 的 XpuGdnChunkDeltaRule 顺序 (H, K, HV, V) 传，否则 HV/K 互换。
  XpuGdnPackedDecode(ctx, A_log_.GetPtr<void>(), a_ptr, dt_bias_.GetPtr<void>(), mixed_qkv, b_ptr, gated_o,
                     rec_pool, slot_indices, /*cu_seqlens=*/nullptr, /*softplus_beta=*/1.0f,
                     /*softplus_threshold=*/20.0f, scale, /*N=*/nd, /*T=*/1, /*B=*/nd,
                     /*H=*/num_key_heads_, /*HV=*/num_value_heads_, /*K=*/head_k_, /*V=*/head_v_,
                     /*num_states=*/num_slots_, /*use_initial_state=*/true, /*use_qk_l2norm=*/true,
                     /*is_varlen=*/false, /*is_h0_transposed=*/true, /*stride_h0_token=*/rec_row_stride_elems_, dt);

  // 3) RMSNormGated(o, z)（in-place）。
  XpuGdnRmsNormGated(ctx, gated_o, gated_o, z, norm_weight_.GetPtr<void>(),
                     static_cast<int64_t>(num_tokens) * num_value_heads_, head_v_, 1e-6f, dt);
  return Status();
}

}  // namespace ksana_llm
