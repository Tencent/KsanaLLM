/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "configure/model_structures.h"  // GdnConfig（hidden_buffer_1 几何的单一来源）
#include "layers/gated_deltanet_layer.h"
#include "layers/gather_first_dim_layer.h"
#include "models/base/layer_creation_context.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta.h"
#include "modules/basic/linear.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

class ForwardingContext;

// ── hidden_buffer_1 的 GDN 几何（单一来源）─────────────────────────────────────
// GDN module 的投影 workspace 与 gated_o 都切在 hidden_buffer_1 上，这份 per-token 占用
// 有**两个**使用者：
//   * ForwardingContext（申报 hidden_buffer_1 的大小）；
//   * GatedDeltaNetAttention::Forward（A/B/C/D + fused scratch 的实际分区）。
// 两边各写一份公式时，module 侧多切一块 scratch 而申报忘记加，就是 hidden_buffer_1 越界，
// 而且只在特定 token 数下才暴露 —— 所以几何只保留这一个来源。
struct GdnHiddenBufferDims {
  size_t conv_dim = 0;         // 2*Hk*Dk + Hv*Dv（per-rank，attn_tp 已切分）
  size_t value_dim = 0;        // Hv*Dv（per-rank）
  size_t num_value_heads = 0;  // Hv（per-rank）
};

// per-rank 几何：与 GdnBlockLayout::Initialize 的 conv_dim 公式同源。
inline GdnHiddenBufferDims GdnHiddenBufferDimsFor(const GdnConfig& gdn, size_t attn_tp) {
  const size_t tp = attn_tp > 0 ? attn_tp : 1;
  const size_t hk = static_cast<size_t>(gdn.num_key_heads) / tp;
  const size_t hv = static_cast<size_t>(gdn.num_value_heads) / tp;
  const size_t dk = static_cast<size_t>(gdn.head_k_dim);
  const size_t dv = static_cast<size_t>(gdn.head_v_dim);
  return GdnHiddenBufferDims{hk * dk * 2 + hv * dv, hv * dv, hv};
}

// 投影输出的一行：mixed_qkv | z | ba。
inline size_t GdnProjUnitElems(const GdnHiddenBufferDims& d) {
  return d.conv_dim + d.value_dim + 2 * d.num_value_heads;
}

// 昆仑 fused 投影（qkv + z 二合一）的 split 源：[T, conv_dim + value_dim]。其他后端为 0。
inline size_t GdnFusedProjScratchElems(const GdnHiddenBufferDims& d) {
#ifdef ENABLE_KUNLUN
  return d.conv_dim + d.value_dim;
#else
  (void)d;
  return 0;
#endif
}

// hidden_buffer_1 的 per-token 元素数 ⇒ 申报值 = 本函数 × num_tokens。
// batch shared 激活时 A/B/C/D 四块同时驻留 ⇒ 以 2 倍为上界（dedup_tokens <= num_tokens）。
inline size_t GdnHiddenBufferElemsPerToken(const GdnHiddenBufferDims& d, bool batch_shared) {
  const size_t per_token = GdnProjUnitElems(d) + d.value_dim + GdnFusedProjScratchElems(d);
  return batch_shared ? 2 * per_token : per_token;
}

void ExecuteGdnSnapshotTasks(Qwen35SharedAttentionMeta& shared, bool restore, Stream& stream);

/*
 * GatedDeltaNet attention module：模型侧投影壳。
 * 四个投影（in_proj_qkv / in_proj_z / in_proj_ba / out_proj）走 Linear；
 * core 交给 GatedDeltaNetLayer（kernel 调度）。
 * 每 forward 的 slot/cu_seqlens/spec 元数据由 Qwen35FlashAttentionMetaBuilder
 * 构建，经 Qwen35Shared/FlashAttentionMeta 传递；本 module 只消费。
 * GEMM 输出切在自身 workspace（conv_dim > hidden_size，不能复用 hidden buffer）。
 */
class GatedDeltaNetAttention {
 public:
  GatedDeltaNetAttention(int layer_idx, LayerCreationContext& creation_context,
                         ModelCreationConfig& model_creation_config);
  ~GatedDeltaNetAttention() = default;

  Status Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                 ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                 Qwen35FlashAttentionMeta& flash);

  GatedDeltaNetLayer* GetLayer() { return layer_.get(); }

 private:
  // 全局层号（GdnLayerIndexOf 查 state 池序号用）。
  int layer_idx_ = 0;

  // ── 输入投影 ──────────────────────────────────────────────────────────────
  // 三次独立 GEMM（未融合路径）。**不能简单地把它们全部融合成一个**：层内 proj_ws_ 只是
  // hidden_buffer_1 上的一块边界区域，三个投影各自写**稠密、顺序拼接**的块
  // （[全部行的 mixed_qkv][全部行的 z][全部行的 ba]），因为 Tensor::GetView 只做
  // 「基址+偏移」、不继承 stride（utils/tensor.cpp）。而一次 GEMM 的输出是行主序
  // [T, conv+value]（按行交错），只在 T==1 时与上面的布局重合，T>1 会整段错位（乱码）。
  // 三个消费方（causal_conv1d_fn / xpukernel::split / rms_norm_gated）也都假设稠密。
  //
  // 昆仑默认路径：**只把 qkv + z 合成一次宽 N GEMM**（权重 in_proj_qkvz.weight 由 loader
  // 合并，顺序 qkv|z），输出落到一块独立的 [T, conv+value] scratch，再 split 回那两块稠密
  // 布局 —— 2 GEMM → 1 GEMM + 1 split，下游一行都不用改。
  // ⚠ **ba 不参与融合**：use_fast_bfp16_fc 的权重按整张量求一个 absmax scale，ba 只有
  //   2*HV 列且幅值小，共用 qkv 的大 scale 会放大衰减门的量化误差。ba 保持独立 GEMM。
  std::unique_ptr<Linear> in_proj_qkv_;
  std::unique_ptr<Linear> in_proj_z_;
  // ba 独立：它只有 2*HV 列、且喂的是 sigmoid/softplus+exp 的衰减门，独立才能单独做 INT8 开关。
  std::unique_ptr<Linear> in_proj_ba_;
  // 融合投影（仅 fuse_qkvz_ 为真时创建；此时 in_proj_qkv_ / in_proj_z_ 为 nullptr，
  // in_proj_ba_ 仍然存在）。
  std::unique_ptr<Linear> in_proj_qkvz_;
  bool fuse_qkvz_ = false;
  // 激活 dtype —— 融合投影的 split 要按存储类型派发 XpuSplit 的模板实参。
  DataType act_dtype_ = DataType::TYPE_BF16;

  // ── GDN core（kernel 调度）────────────────────────────────────────────────
  std::unique_ptr<GatedDeltaNetLayer> layer_;
  Tensor conv1d_weight_;
  Tensor A_log_;
  Tensor dt_bias_;
  Tensor norm_weight_;

  // ── 输出投影 ──────────────────────────────────────────────────────────────
  std::unique_ptr<Linear> out_proj_;

  // BatchShared（intra-batch prefix dedup）的 hidden 态 gather：full↔dedup 展开/收回。
  // 只在 enable_batch_shared 且本批真有共享前缀时被调用（IsBatchSharedActive()）。
  // 投影与 out_proj 留在 dedup 布局，只有 core 按 full 跑 —— 原因见 .cpp 的说明。
  std::unique_ptr<GatherFirstDimLayer> gather_first_dim_layer_;

  // dedup → full（core 输入展开）。src 必须是 [dedup_tokens, width] 二维视图，
  // dst 必须是 [full_tokens, width]；idx = ModelInput::full_idx_from_shared_tensor。
  Status GatherBatchSharedFull(const Tensor& src_dedup, Tensor& dst_full, const Tensor& idx_full);

  // full → dedup（core 输出收回）。src [full_tokens, width] → dst [dedup_tokens, width]；
  // idx = ModelInput::shared_idx_from_full_tensor。
  Status GatherBatchSharedDedup(const Tensor& src_full, Tensor& dst_dedup, const Tensor& idx_dedup);

  // 融合投影的布局还原（仅 fuse_qkvz_，昆仑）：把 [tokens, conv_dim + value_dim] 的行主序
  // 输出沿 axis=1 拆成 mixed_qkv [tokens, conv_dim] / z [tokens, value_dim] 两块稠密布局。
  // 两个 dst 都是 proj_ws_ 上的视图（已由调用方切好），本函数只做 split。
  Status SplitFusedQkvz(ForwardingContext& forwarding_context, const Tensor& fused, Tensor& mixed_qkv, Tensor& z,
                        int tokens, int width);

  // GEMM 输出 workspace：[num_tokens, conv_dim + value_dim + 2*HV]，切在
  // hidden_buffer_1 上（KimiK3 同款，Forward 内 GetView，无独立显存分配）。
  Tensor proj_ws_;

  // ── 几何 ──────────────────────────────────────────────────────────────────
  int max_step_token_num_ = 0;
  int conv_dim_ = 0;
  int value_dim_ = 0;
  int num_value_heads_ = 0;
  size_t elem_size_ = 2;

  // 上面三个成员的聚合视图，供 GdnProjUnitElems / GdnHiddenBufferElemsPerToken 使用
  // （保证与 ForwardingContext 的申报走同一份公式）。
  GdnHiddenBufferDims HiddenBufferDims() const {
    return GdnHiddenBufferDims{static_cast<size_t>(conv_dim_), static_cast<size_t>(value_dim_),
                               static_cast<size_t>(num_value_heads_)};
  }
};

}  // namespace ksana_llm
