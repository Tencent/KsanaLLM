/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "configure/dflash_config.h"
#include "configure/schedule_config_parser.h"  // RuntimeConfig
#include "device/device_types.h"               // GetTypeSize
#include "models/base/base_model_config.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

// GDN state 池布局：Initialize 直接从 BaseModelConfig /
// PipelineConfig / RuntimeConfig 现算全部几何（attn_tp 切分、conv_dim、CSL、LA
// 层数、usable slots）。注册为 "mamba-state" block cache layout（mamba_cache_layout.h
// 的 GDN 分支），meta 经 block_cache_layout 消费 —— KDAStateLayout 同链路。
// 纯静态几何（offset / stride / bytes），不持有 buffer 基址 —— base 由
// state 池所有方（shared meta）持有，寻址 = base + Conv/RecLayerOffset。
// versions==1（非 MTP）：slot-major（block b = slot b 全层快照，整块 1D 拷贝/清零）；
// versions>1（MTP）：per-layer 连续区（rec flat 索引 = step*S + slot）。
// state_version_num = 1 + mtp_step_num 为 kernel 运行时 ABI，与 cache layout 静态几何无关。
// 另以 is_snapshot=true 注册为快照池（"SWA-cache"）：几何同 versions==1。
class GdnBlockLayout : public BaseBlockCacheLayout {
 public:
  GdnBlockLayout() = default;
  // is_snapshot：注册为快照池（"SWA-cache"），每层只存一份 state。
  // quiet：只跳过 geometry 日志（调用方临时构造实例取几何时置 true，避免每层重复打印）。
  GdnBlockLayout(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                 const RuntimeConfig& runtime_config, bool is_snapshot = false, bool quiet = false)
      : is_snapshot_(is_snapshot), quiet_(quiet) {
    Initialize(model_config, pipeline_config, runtime_config);
  }
  virtual ~GdnBlockLayout() = default;

  // KDAStateLayout::Initialize 同款：单次调用算清全部几何。
  void Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                  const RuntimeConfig& runtime_config) override;

  // 注册为 cache layout 后的 block_size（快照池 = 本块字节；MTP working 下 = 整池）。
  size_t GetBlockCacheSize() override { return slot_stride_; }

  // Returns per-layer conv/recurrent byte offsets（K/V 共用同一 offset）。
  // layer_index 为 local（0..n-1，model_input 调用语义）。
  // 非 LA（full-attn hybrid）层返回 offset 0（GdnLayerIndexOf == -1，访问侧守卫）。
  KvCacheLayerOffsets GetKvCacheLayerOffsets(int32_t layer_index, const std::string& kv_cache_type) override {
    KLLM_CHECK_WITH_INFO(
        layer_index >= 0 && static_cast<size_t>(layer_index) < gdn_index_.size() && gdn_index_[layer_index] >= 0,
        fmt::format("GdnBlockLayout: layer {} is outside the LA window or is a full-attn layer.", layer_index));
    if (kv_cache_type == "conv") {
      return {ConvLayerOffset(gdn_index_[layer_index]), ConvLayerOffset(gdn_index_[layer_index])};
    }
    if (kv_cache_type == "recurrent") {
      return {RecLayerOffset(gdn_index_[layer_index]), RecLayerOffset(gdn_index_[layer_index])};
    }
    KLLM_THROW(
        fmt::format("GdnBlockLayout: kv_cache_type '{}' not supported (expected conv / recurrent).", kv_cache_type));
  }

  std::vector<std::string> GetActiveKvCacheTypes() override { return {"conv", "recurrent"}; }

  // 池总字节（= kernel 最大访问范围），只对 working 池成立：
  // 非 MTP：slot_stride_ = 单 slot 全层字节，池 = S 个 slot；MTP：slot_stride_ 即全池。
  size_t TotalBytes() const { return StateVersionNum() == 1 ? num_slots_ * slot_stride_ : slot_stride_; }

  size_t GetNumSlots() const { return num_slots_; }  // N + 1（含 slot 0 = NULL）
  int NumLayers() const { return num_gdn_layers_; }
  int StateVersionNum() const { return state_version_num_; }  // 1 + mtp_step_num
  // pool 实际 state 列数（MTP 加宽 = KW-1+mtp；kernel 的 state_dim_stride 用它）。
  int ConvStateLen() const { return conv_state_len_ + (StateVersionNum() - 1); }
  size_t ConvSlotBytes() const { return conv_slot_bytes_; }
  size_t RecSlotBytes() const { return rec_slot_bytes_; }
  size_t PerLayerStride() const { return layer_stride_; }
  // slot 间步长：slot-major = 本块字节数（整块 1D 操作）；MTP working = 全池字节（仅预算校验）。
  size_t SlotStride() const { return slot_stride_; }
  // slot-major（非 MTP / 快照池）：单 slot 是**连续**的全层快照 ⇒ 整块可 1D 拷贝/清零。
  // MTP working 池是 per-layer 连续区、slot 不连续 ⇒ 只能逐层按行操作。
  bool IsSlotMajor() const { return SlotMajor(); }
  // kernel 的 conv/rec 行距：slot-major 均为 slot_stride；MTP 为各自行宽。
  size_t ConvSlotStride() const { return conv_slot_stride_; }
  size_t RecRowStride() const { return rec_row_stride_; }
  // 同上，换算成池元素个数（kernel 参数按元素数传）。
  // conv 区：**bf16 / fp16 同为 2 字节，所以两种激活 dtype 下 conv 池的字节布局与尺寸完全相同**，
  //   这里按 TYPE_BF16 换算与按 fp16 换算结果一样。差别只在 kernel 怎么解释这 2 字节
  //   （XpuGdnConv1dFwd/Update 的 fp16 分支按 F16* 读写，bf16 分支按 B16*）⇒ conv 池
  //   不需要为 fp16 做任何布局改动。
  // rec 区：按 RecPoolDtype()（见下），昆仑是 FP32 —— 与 conv 不同，它是真的会变的。
  size_t ConvSlotStrideElems() const { return conv_slot_stride_ / GetTypeSize(TYPE_BF16); }
  size_t RecRowStrideElems() const { return rec_row_stride_ / GetTypeSize(RecPoolDtype()); }

  // 池内 rec state 的存储 dtype（与 conv 区独立）。
  //   CUDA：bf16 —— Triton chunk/recurrent kernel 内部 fp32 累加、按池 dtype 回写。
  //   昆仑：FP32 —— xfa::gated_delta_net 与 infer_ops::fused_recurrent_gated_delta_rule_packed_decode
  //     的模板参数里 H/G/BETA 共用一个 T_AUX，实例化只有 (bf16 qkv, float aux)、(fp16,fp16)、
  //     (fp32,fp32)，**没有 bf16 h0**；而 h0/ht 就是池行本身（就地更新），所以昆仑上池必须按
  //     算子能接受的 dtype 存，否则每步都要在池与 fp32 中转缓冲之间来回 cast。
  static constexpr DataType RecPoolDtype() {
#if defined(ENABLE_KUNLUN) || defined(ENABLE_DCU)
    return TYPE_FP32;
#else
    return TYPE_BF16;
#endif
  }

  // KDA 的 GetKvCacheLayerOffsets 等价物：per-layer 纯字节 offset（无 base）。
  size_t ConvLayerOffset(int gdn_layer_idx) const;
  size_t RecLayerOffset(int gdn_layer_idx) const;

  // 全局层号 → 本池 per-layer 区序号；FA 层返回 -1。Initialize 一次物化，
  // module/layer 按 layer_idx O(1) 查表（KimiK3 per-layer 指针表同位）。
  int GdnLayerIndexOf(int global_layer_idx) const;

 private:
  // slot-major（每层一份 state，块 = slot 的全层快照）：MTP 关或快照池。
  bool SlotMajor() const { return is_snapshot_ || state_version_num_ == 1; }

  int conv_state_len_ = 0;      // conv_kernel_size - 1
  int state_version_num_ = 1;   // 1 + mtp_step_num
  int num_gdn_layers_ = 0;      // 本 rank 窗口内的 LA 层数（nextn 层是 FA，不占 state 池）
  int lower_layer_idx_ = 0;     // 序号表起点（pipeline 窗口下界）
  std::vector<int> gdn_index_;  // [lower..upper] 每层的 LA 序号（FA = -1）
  bool initialized_ = false;    // Initialize() 幂等守卫（重复调用报错）
  bool is_snapshot_ = false;    // 注册为快照池（"SWA-cache"）
  bool quiet_ = false;          // 跳过 geometry 日志（仅供取几何的临时实例）
  size_t num_slots_ = 0;        // N + 1

  size_t conv_slot_bytes_ = 0;   // 每层 conv 区字节（conv_dim × conv_state_len × 2B；bf16/fp16 同宽）
  size_t rec_slot_bytes_ = 0;    // 每层单版本 rec 区字节（HV × V × K × GetTypeSize(RecPoolDtype())）
  size_t layer_stride_ = 0;      // 层基址步长
  size_t slot_stride_ = 0;       // 槽（块）步长 = num_gdn_layers_ × layer_stride_
  size_t conv_slot_stride_ = 0;  // kernel conv 行距（字节）
  size_t rec_row_stride_ = 0;    // kernel rec 行距（字节）
};

inline void GdnBlockLayout::Initialize(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config,
                                       const RuntimeConfig& runtime_config) {
  KLLM_CHECK_WITH_INFO(!initialized_, "GdnBlockLayout::Initialize called twice.");
  // per-rank 几何现算（KDAStateLayout 同款）：attn_tp 切分 + 整除校验单源。
  KLLM_CHECK_WITH_INFO(model_config.gdn != nullptr,
                       "GdnBlockLayout: BaseModelConfig::gdn is not bound (qwen3_5 parser must run first).");
  const GdnConfig& gdn = *model_config.gdn;
  const int attn_tp = static_cast<int>(runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  KLLM_CHECK_WITH_INFO(gdn.num_key_heads % attn_tp == 0 && gdn.num_value_heads % attn_tp == 0,
                       fmt::format("GDN heads ({}/{}) must be divisible by attn_tp ({})", gdn.num_key_heads,
                                   gdn.num_value_heads, attn_tp));
  const int conv_dim =
      (gdn.num_key_heads / attn_tp) * gdn.head_k_dim * 2 + (gdn.num_value_heads / attn_tp) * gdn.head_v_dim;
  const int num_value_heads = gdn.num_value_heads / attn_tp;
  // TODO(zezhao): 混淆了 dflash_config 与 mtp_step_num 的语义，后续考虑拆开。
  const int mtp_step_num =
      static_cast<int>(runtime_config.dflash_config != nullptr ? runtime_config.dflash_config->DraftTokenNum()
                                                               : runtime_config.mtp_step_num);

  // 本 rank 主窗口内的 LA 层数（nextn 层是 FA，不占 state 池）+ 序号表。
  const int layer_start_on_node = pipeline_config.lower_layer_idx;
  const int layer_num_on_node = pipeline_config.upper_layer_idx - pipeline_config.lower_layer_idx + 1;
  int num_gdn_layers = 0;
  gdn_index_.clear();
  for (int layer_idx = layer_start_on_node; layer_idx < layer_start_on_node + layer_num_on_node; ++layer_idx) {
    const bool is_la = !gdn.IsFullAttentionLayer(static_cast<uint32_t>(layer_idx));
    gdn_index_.push_back(is_la ? num_gdn_layers : -1);
    if (is_la) ++num_gdn_layers;
  }

  const int state_version_num = mtp_step_num + 1;
  // state 池容量与 slot_resource 同口径（RuntimeConfig::SlotPoolCapacity()），
  // +1 个 slot 0 = NULL 哨兵。
  const size_t num_usable_blocks = runtime_config.SlotPoolCapacity();

  if (num_gdn_layers <= 0 || conv_dim <= 0 || gdn.conv_kernel_dim - 1 <= 0 || num_value_heads <= 0 ||
      gdn.head_v_dim <= 0 || gdn.head_k_dim <= 0 || state_version_num < 1 || num_usable_blocks < 1) {
    KLLM_THROW(
        fmt::format("GdnBlockLayout::Initialize invalid geometry: num_gdn_layers={} "
                    "conv_dim={} conv_state_len={} HV={} V={} K={} state_version_num={} "
                    "num_usable_blocks={}",
                    num_gdn_layers, conv_dim, gdn.conv_kernel_dim - 1, num_value_heads, gdn.head_v_dim, gdn.head_k_dim,
                    state_version_num, num_usable_blocks));
  }

  lower_layer_idx_ = layer_start_on_node;
  conv_state_len_ = gdn.conv_kernel_dim - 1;
  state_version_num_ = state_version_num;
  num_gdn_layers_ = num_gdn_layers;
  conv_slot_bytes_ = static_cast<size_t>(conv_dim) * static_cast<size_t>(ConvStateLen()) * GetTypeSize(TYPE_BF16);
  // rec state 按 RecPoolDtype() 存：CUDA 与 conv 同按 bf16（kernel 内部 fp32 累加、按池 dtype
  // 回写）；昆仑按 FP32（GDN 算子没有 bf16 h0 实例，见 RecPoolDtype() 注释）。
  rec_slot_bytes_ = static_cast<size_t>(num_value_heads) * static_cast<size_t>(gdn.head_v_dim) *
                    static_cast<size_t>(gdn.head_k_dim) * GetTypeSize(RecPoolDtype());
  num_slots_ = num_usable_blocks + 1;  // +1 for slot 0 = NULL
  if (SlotMajor()) {
    // 非 MTP 与快照池：block b = slot b 的全层快照（1D 操作可整块拷贝）。
    layer_stride_ = conv_slot_bytes_ + rec_slot_bytes_;
    slot_stride_ = static_cast<size_t>(num_gdn_layers_) * layer_stride_;
    conv_slot_stride_ = slot_stride_;
    rec_row_stride_ = slot_stride_;
  } else {
    // MTP：per-layer 连续区；rec 行 flat 索引 = step*num_slots + slot。
    layer_stride_ = num_slots_ * (conv_slot_bytes_ + static_cast<size_t>(state_version_num) * rec_slot_bytes_);
    slot_stride_ = static_cast<size_t>(num_gdn_layers_) * layer_stride_;
    conv_slot_stride_ = conv_slot_bytes_;
    rec_row_stride_ = rec_slot_bytes_;
  }
  initialized_ = true;

  if (!quiet_) {
    KLLM_LOG_INFO << fmt::format(
        "GdnBlockLayout geometry: L={} conv=[{},{}] rec=[{},{},{}] state_version_num={} "
        "blocks={} slots={} slot_stride={} total_bytes={}",
        num_gdn_layers_, conv_dim, ConvStateLen(), num_value_heads, gdn.head_v_dim, gdn.head_k_dim, state_version_num,
        num_usable_blocks, num_slots_, slot_stride_, TotalBytes());
  }
}

inline size_t GdnBlockLayout::ConvLayerOffset(int gdn_layer_idx) const {
  KLLM_CHECK_WITH_INFO(gdn_layer_idx >= 0 && gdn_layer_idx < num_gdn_layers_,
                       fmt::format("GdnBlockLayout::ConvLayerOffset invalid layer index {} for {} layers.",
                                   gdn_layer_idx, num_gdn_layers_));
  // 两种模式下 conv 区都在 layer 区开头。
  return static_cast<size_t>(gdn_layer_idx) * layer_stride_;
}

inline size_t GdnBlockLayout::RecLayerOffset(int gdn_layer_idx) const {
  KLLM_CHECK_WITH_INFO(gdn_layer_idx >= 0 && gdn_layer_idx < num_gdn_layers_,
                       fmt::format("GdnBlockLayout::RecLayerOffset invalid layer index {} for {} layers.",
                                   gdn_layer_idx, num_gdn_layers_));
  // slot-major：rec 区紧跟 conv 区（各 1 个 slot 行）；MTP：conv 区占全部 S 行。
  const size_t conv_region = SlotMajor() ? conv_slot_bytes_ : num_slots_ * conv_slot_bytes_;
  return static_cast<size_t>(gdn_layer_idx) * layer_stride_ + conv_region;
}

inline int GdnBlockLayout::GdnLayerIndexOf(int global_layer_idx) const {
  const int local = global_layer_idx - lower_layer_idx_;
  KLLM_CHECK_WITH_INFO(local >= 0 && static_cast<size_t>(local) < gdn_index_.size(),
                       fmt::format("GdnBlockLayout::GdnLayerIndexOf layer {} outside window [{}, +{}).",
                                   global_layer_idx, lower_layer_idx_, gdn_index_.size()));
  return gdn_index_[local];
}

}  // namespace ksana_llm
