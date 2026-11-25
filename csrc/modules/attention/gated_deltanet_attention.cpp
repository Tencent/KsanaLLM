/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/attention/gated_deltanet_attention.h"

#include <fmt/core.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "device/device_utils.h"
#include "models/base/forwarding_context.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"
#ifdef ENABLE_CUDA
#include "kernels/nvidia/gdn_kernel_wrapper.h"
#include "layers/nvidia/gdn_snapshot.h"
#endif
#ifdef ENABLE_DCU
#  include "kernels/hygon/gdn_snapshot.h"
#endif
#ifdef ENABLE_KUNLUN
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"  // XpuSplit（融合投影的拆分布局）
#include "kernels/kunlun/gdn_kernel_wrapper.h"    // kGdnChunkSize
#endif

namespace ksana_llm {

// ── BatchShared（intra-batch prefix dedup）在 GDN 上的 hidden 态对称点 ─────────
// 与 CommonAttention 的 gather/restore 对称点同构，但作用范围不同：
//   * 四个投影（in_proj_qkv / in_proj_z / in_proj_ba / out_proj）留在 **dedup** 布局，
//     共享前缀的这部分 GEMM 只算一次；
//   * core（conv1d + gating + delta rule + rmsnorm_gated）必须按 **full** 跑。
//
// 为什么 core 不能去重：KV cache 是"每 token 一份"，共享前缀在消费端各写各的 block
// 只是冗余；而 GDN 的 conv/rec state 是"每请求一行"的**累积量**。intra-batch 去重不做
// 块级共享（消费端拿到的是自己新分配的 block/state slot，初态为 fresh），所以消费端的
// 前缀末态只能靠把共享前缀在消费端**完整重放**一遍才正确 —— 同一 forward 内无法从源
// 请求搬（源请求的前缀末态要等它整层跑完才有，而 GDN 快照是块末发布、跨 batch 才可用）。
//
// 因此这里的展开/收回是正确性要求，不是保守选择。enable_batch_shared 关闭时
// IsBatchSharedActive() 恒为 false，两个函数不会被调用，行为与改动前一致。
Status GatedDeltaNetAttention::GatherBatchSharedFull(const Tensor& src_dedup, Tensor& dst_full,
                                                     const Tensor& idx_full) {
  KLLM_CHECK_WITH_INFO(idx_full.shape[0] == dst_full.shape[0] && src_dedup.shape[1] == dst_full.shape[1],
                       fmt::format("GatherBatchSharedFull shape mismatch: src=[{},{}] dst=[{},{}] idx=[{}]",
                                   src_dedup.shape[0], src_dedup.shape[1], dst_full.shape[0], dst_full.shape[1],
                                   idx_full.shape[0]));
  return gather_first_dim_layer_->Forward(&src_dedup, &idx_full, &dst_full);
}

Status GatedDeltaNetAttention::GatherBatchSharedDedup(const Tensor& src_full, Tensor& dst_dedup,
                                                      const Tensor& idx_dedup) {
  KLLM_CHECK_WITH_INFO(idx_dedup.shape[0] == dst_dedup.shape[0] && src_full.shape[1] == dst_dedup.shape[1],
                       fmt::format("GatherBatchSharedDedup shape mismatch: src=[{},{}] dst=[{},{}] idx=[{}]",
                                   src_full.shape[0], src_full.shape[1], dst_dedup.shape[0], dst_dedup.shape[1],
                                   idx_dedup.shape[0]));
  return gather_first_dim_layer_->Forward(&src_full, &idx_dedup, &dst_dedup);
}

#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
namespace {
// GDN 快照搬运：几何取自 working/快照 layout，任务表 H2D 到常驻 buffer 后下发 kernel。
void InvokeGdnSnapshotCopyFor(Qwen35SharedAttentionMeta& shared, bool restore, Stream& stream) {
  auto& tasks = restore ? shared.snapshot_restore_tasks : shared.snapshot_publish_tasks;
  if (tasks.empty() || shared.block_layout == nullptr || shared.snapshot_layout == nullptr ||
      shared.swa_snapshot_base == nullptr) {
    return;  // 空表 / 特性未启用
  }
  GdnBlockLayout* work = shared.block_layout;
  GdnBlockLayout* snap = shared.snapshot_layout;  // 非 const：GetBlockCacheSize() 非 const

  const size_t num_tasks = tasks.size();
  KLLM_CHECK_WITH_INFO(
      num_tasks <= shared.snapshot_tasks_buf.shape[0],
      fmt::format("Gdn snapshot tasks {} exceed capacity {}.", num_tasks, shared.snapshot_tasks_buf.shape[0]));
  static_assert(sizeof(Qwen35SharedAttentionMeta::GdnSnapshotTask) == 3 * sizeof(int32_t),
                "GDN snapshot task must match the three-int32 kernel ABI");
  // Borrow the persistent task list; a temporary packing vector would be freed before DMA completes.
  MemcpyAsync(shared.snapshot_tasks_buf.GetPtr<void>(), tasks.data(), num_tasks * sizeof(tasks[0]),
              MEMCPY_HOST_TO_DEVICE, stream);

  const size_t conv_pitch_elems = static_cast<size_t>(work->ConvStateLen());
  const size_t versions = static_cast<size_t>(work->StateVersionNum());
  GdnSnapshotCopyParams params;
  params.work_base = shared.state_buffer.GetPtr<uint8_t>();
  params.snap_base = static_cast<uint8_t*>(shared.swa_snapshot_base);
  params.tasks = shared.snapshot_tasks_buf.GetPtr<int32_t>();
  params.num_tasks = static_cast<int>(num_tasks);
  params.num_layers = snap->NumLayers();
  params.state_versions = static_cast<int>(versions);
  params.num_slots = static_cast<int>(work->GetNumSlots());
  params.conv_dim = static_cast<int>(work->ConvSlotBytes() / (conv_pitch_elems * sizeof(uint16_t)));
  params.taps = static_cast<int>(conv_pitch_elems - (versions - 1));  // 非 MTP 与 MTP 同为 KW-1
  params.work_slot_stride = work->SlotStride();
  params.work_layer_stride = work->PerLayerStride();
  params.work_conv_slot_stride = work->ConvSlotBytes();
  params.work_conv_region = work->RecLayerOffset(0);  // MTP：层内 conv 区（num_slots 行）
  params.work_rec_row = work->RecRowStride();
  params.work_conv_pitch = conv_pitch_elems * sizeof(uint16_t);
  params.snap_block = snap->GetBlockCacheSize();
  params.snap_layer_stride = snap->PerLayerStride();
  params.snap_conv_pitch = static_cast<size_t>(snap->ConvStateLen()) * sizeof(uint16_t);
  params.snap_rec_offset_in_layer = snap->RecLayerOffset(0);
  InvokeGdnSnapshotCopy(params, restore, stream.Get());
}
}  // namespace
void ExecuteGdnSnapshotTasks(Qwen35SharedAttentionMeta& shared, bool restore, Stream& stream) {
  InvokeGdnSnapshotCopyFor(shared, restore, stream);
}
#endif

#ifdef ENABLE_CUDA
GatedDeltaNetAttention::GatedDeltaNetAttention(int layer_idx, LayerCreationContext& creation_context,
                                               ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx) {
  const BaseModelConfig& model_config = *creation_context.base_cfg;
  const int hidden_size = static_cast<int>(model_config.hidden_units);
  const auto linear_backend = model_creation_config.attn_config.layer_info.quant_backend;

  // per-rank 几何从 BaseModelConfig::gdn + attn_tp 现算（公式与 GdnBlockLayout 一致）。
  KLLM_CHECK_WITH_INFO(model_config.gdn != nullptr,
                       "GatedDeltaNetAttention: BaseModelConfig::gdn is not bound (qwen3_5 parser must run first).");
  const GdnConfig& gdn = *model_config.gdn;
  const int attn_tp = static_cast<int>(creation_context.runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  KLLM_CHECK_WITH_INFO(gdn.num_key_heads % attn_tp == 0 && gdn.num_value_heads % attn_tp == 0,
                       fmt::format("GDN heads ({}/{}) must be divisible by attn_tp ({})", gdn.num_key_heads,
                                   gdn.num_value_heads, attn_tp));
  // per-rank 几何走共享公式（ForwardingContext 申报 hidden_buffer_1 用的是同一个函数）。
  const GdnHiddenBufferDims gdn_dims = GdnHiddenBufferDimsFor(gdn, static_cast<size_t>(attn_tp));
  const int local_num_key_heads = gdn.num_key_heads / attn_tp;
  conv_dim_ = static_cast<int>(gdn_dims.conv_dim);
  value_dim_ = static_cast<int>(gdn_dims.value_dim);
  num_value_heads_ = static_cast<int>(gdn_dims.num_value_heads);
  max_step_token_num_ = static_cast<int>(creation_context.runtime_config.max_step_token_num);
  elem_size_ = GetTypeSize(model_config.weight_data_type);

  // Weight keys match the loader's remap (model.layers.{idx}.linear_attn.*)。
  const std::string prefix = fmt::format("model.layers.{}.linear_attn.", layer_idx);
  in_proj_qkv_ = std::make_unique<Linear>(prefix + "in_proj_qkv.weight", creation_context, linear_backend);
  in_proj_z_ = std::make_unique<Linear>(prefix + "in_proj_z.weight", creation_context, linear_backend);
  in_proj_ba_ = std::make_unique<Linear>(prefix + "in_proj_ba.weight", creation_context, linear_backend);
  out_proj_ = std::make_unique<Linear>(prefix + "out_proj.weight", creation_context, linear_backend);
  conv1d_weight_ = creation_context.base_weight->GetModelWeights(prefix + "conv1d.weight");
  A_log_ = creation_context.base_weight->GetModelWeights(prefix + "A_log");
  dt_bias_ = creation_context.base_weight->GetModelWeights(prefix + "dt_bias");
  norm_weight_ = creation_context.base_weight->GetModelWeights(prefix + "norm.weight");

  // Kernel layer：几何 + 布局派生量收进 GdnAttentionLayerParameters。
  layer_ = std::make_unique<GatedDeltaNetLayer>();
  GdnAttentionLayerParameters params;
  params.layer_idx = layer_idx;
  params.hidden_size = hidden_size;
  params.num_key_heads = local_num_key_heads;
  params.num_value_heads = num_value_heads_;
  params.head_k = gdn.head_k_dim;
  params.head_v = gdn.head_v_dim;
  params.conv_kernel_size = gdn.conv_kernel_dim;
  params.chunk_size = kGdnChunkSize;
  params.output_gate_type = gdn.output_gate_type;
  params.conv1d_weight = conv1d_weight_;
  params.A_log = A_log_;
  params.dt_bias = dt_bias_;
  params.norm_weight = norm_weight_;
  // 几何取自 GdnBlockLayout（与 state 池分配、meta builder 同源），不在此重算。
  const GdnBlockLayout layout(*creation_context.base_cfg, creation_context.pipeline_config,
                              creation_context.runtime_config, /*is_snapshot=*/false, /*quiet=*/true);
  params.gdn_layer_idx = layout.GdnLayerIndexOf(layer_idx);
  params.conv_state_len = layout.ConvStateLen();
  params.state_versions = layout.StateVersionNum();
  params.num_cache_lines = static_cast<int>(layout.GetNumSlots());
  params.num_slots = static_cast<int>(layout.GetNumSlots());
  params.layer_stride = static_cast<int>(layout.PerLayerStride());
  params.conv_slot_bytes = static_cast<int>(layout.ConvSlotBytes());
  params.conv_slot_stride_elems = static_cast<int>(layout.ConvSlotStrideElems());
  params.rec_row_stride_elems = static_cast<int>(layout.RecRowStrideElems());
  // 构造函数不能 return；Init 失败直接诊断终止。
  std::vector<std::any> init_any;
  init_any.push_back(params);
  const Status init_status =
      layer_->Init(init_any, creation_context.runtime_config, creation_context.context, creation_context.rank);
  KLLM_CHECK_WITH_INFO(init_status.OK(), fmt::format("GatedDeltaNetLayer Init failed: {}", init_status.GetMessage()));
  layer_->SetWorkspaceBuffer(creation_context.workspace_mgr->GetWorkspace(layer_->GetWorkspaceSize()));

  // BatchShared 的 full↔dedup gather（仅 enable_batch_shared 时被调用）。
  gather_first_dim_layer_ = std::make_unique<GatherFirstDimLayer>();
  gather_first_dim_layer_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);
}

Status GatedDeltaNetAttention::Forward(std::vector<Tensor>& hidden_buffer_tensors_0,
                                       std::vector<Tensor>& reduce_buffer_tensors,
                                       ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                                       Qwen35FlashAttentionMeta& flash) {
  const Tensor& hidden = hidden_buffer_tensors_0[0];
  // BatchShared 激活时 hidden 是 **dedup** 布局（共享前缀只留一份），而 core 必须按
  // **full** 跑（见文件顶部 GatherBatchSharedFull 的说明）⇒ dedup_tokens < num_tokens。
  const auto& model_input = forwarding_context.GetModelInput();
  const bool batch_shared = model_input->IsBatchSharedActive();
  const int dedup_tokens = static_cast<int>(hidden.shape[0]);
  const int num_tokens =
      batch_shared ? static_cast<int>(model_input->full_idx_from_shared_tensor.shape[0]) : dedup_tokens;
  KLLM_CHECK_WITH_INFO(
      num_tokens <= max_step_token_num_,
      fmt::format("GDN num_tokens {} exceeds max_step_token_num {}.", num_tokens, max_step_token_num_));

  // 首个 GDN 层 restore、末个 GDN 层 publish（其余层不触发）：restore 须早于任何层读 state，publish 须晚于写完。
  Stream& snapshot_stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
  const int gdn_layer_idx = shared.block_layout != nullptr ? shared.block_layout->GdnLayerIndexOf(layer_idx_) : -1;
  if (gdn_layer_idx == 0) {
    InvokeGdnSnapshotCopyFor(shared, /*restore=*/true, snapshot_stream);
  }

  // hidden_buffer_1 分区（元素，unit = conv_dim + value_dim + 2*HV）：
  //   A = [0, dedup*unit)                         投影输出（dedup：mixed_qkv|z|ba）
  //   B = [A, A + num_tokens*unit)                core 输入（full，三块同布局）
  //   C = [B, B + num_tokens*value_dim)           core 输出 gated_o（full）
  //   D = [C, C + dedup*value_dim)                out_proj 输入 gated_o（dedup）
  // B/C/D 只在 batch shared 激活时使用；未激活时 num_tokens == dedup_tokens，退化成
  // 改动前的 [0, T*unit) + [T*unit, T*unit + T*value_dim)。
  // 容量由 ForwardingContext 的 gdn 项保证；两边共用 GdnHiddenBufferElemsPerToken 这一份
  // 公式，并在切视图之后复核一次（见下面 hidden1 的检查）。
  const size_t unit = GdnProjUnitElems(HiddenBufferDims());

  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
  Tensor& hidden1 = hidden_buffer_tensors_1[0];
  // 申报方（ForwardingContext）与本 module 共用同一份 per-token 几何；这里复核一次。
  // ⚠ 只告警、不硬失败：hidden_buffer_1 的最终尺寸是多项取 max 的结果（logits / MLA / shared
  // buffer 都可能更大），两侧口径不一致时不该把整个 forward 打断；日志带 shape/need/got，
  // 用于判定是"尺寸口径不同"还是真的越界。只打一次，避免逐层刷屏。
  {
    const size_t need =
        GdnHiddenBufferElemsPerToken(HiddenBufferDims(), batch_shared) * static_cast<size_t>(num_tokens);
    const size_t got = hidden1.GetElementNumber();
    static std::atomic<bool> warned{false};
    bool expected = false;
    if (got < need && warned.compare_exchange_strong(expected, true)) {
      KLLM_LOG_WARNING << fmt::format(
          "GDN hidden_buffer_1 is smaller than this module's per-token footprint: need {} elements "
          "(unit={}, value_dim={}, num_tokens={}, dedup_tokens={}, batch_shared={}), got {} [{}]; check the gdn "
          "term in ForwardingBuffers::CalculateBuffersShape.",
          need, unit, value_dim_, num_tokens, dedup_tokens, batch_shared, got, hidden1.ToString());
    }
  }
  proj_ws_ = hidden1.GetView({static_cast<size_t>(dedup_tokens), unit}, 0);

  // 投影输出视图（按 dedup_tokens 切）。
  Tensor mixed_qkv = proj_ws_.GetView({static_cast<size_t>(dedup_tokens), static_cast<size_t>(conv_dim_)}, 0);
  Tensor z = proj_ws_.GetView({static_cast<size_t>(dedup_tokens), static_cast<size_t>(value_dim_)},
                              static_cast<size_t>(dedup_tokens) * static_cast<size_t>(conv_dim_));
  Tensor ba = proj_ws_.GetView(
      {static_cast<size_t>(dedup_tokens), static_cast<size_t>(2) * num_value_heads_},
      static_cast<size_t>(dedup_tokens) * (static_cast<size_t>(conv_dim_) + static_cast<size_t>(value_dim_)));

  // 输入投影（留在 dedup 布局：共享前缀的这部分 GEMM 只算一次）。
  // 三次独立 GEMM，各自写稠密子块（**不能融合**，原因见头文件里 in_proj_qkv_ 的说明）。
  STATUS_CHECK_RETURN(in_proj_qkv_->Forward(hidden, mixed_qkv));
  STATUS_CHECK_RETURN(in_proj_z_->Forward(hidden, z));
  STATUS_CHECK_RETURN(in_proj_ba_->Forward(hidden, ba));

  // BatchShared：把三个投影输出展开成 full，core 在 full 上跑。
  Tensor gated_o_full;
  if (batch_shared) {
    const size_t off_b = static_cast<size_t>(dedup_tokens) * unit;
    Tensor core_ws = hidden1.GetView({static_cast<size_t>(num_tokens), unit}, off_b);
    Tensor mixed_qkv_full = core_ws.GetView({static_cast<size_t>(num_tokens), static_cast<size_t>(conv_dim_)}, 0);
    Tensor z_full = core_ws.GetView({static_cast<size_t>(num_tokens), static_cast<size_t>(value_dim_)},
                                    static_cast<size_t>(num_tokens) * static_cast<size_t>(conv_dim_));
    Tensor ba_full = core_ws.GetView(
        {static_cast<size_t>(num_tokens), static_cast<size_t>(2) * num_value_heads_},
        static_cast<size_t>(num_tokens) * (static_cast<size_t>(conv_dim_) + static_cast<size_t>(value_dim_)));
    STATUS_CHECK_RETURN(GatherBatchSharedFull(mixed_qkv, mixed_qkv_full, model_input->full_idx_from_shared_tensor));
    STATUS_CHECK_RETURN(GatherBatchSharedFull(z, z_full, model_input->full_idx_from_shared_tensor));
    STATUS_CHECK_RETURN(GatherBatchSharedFull(ba, ba_full, model_input->full_idx_from_shared_tensor));
    mixed_qkv = mixed_qkv_full;
    z = z_full;
    ba = ba_full;
    gated_o_full = hidden1.GetView({static_cast<size_t>(num_tokens), static_cast<size_t>(value_dim_)},
                                   off_b + static_cast<size_t>(num_tokens) * unit);
  } else {
    gated_o_full = hidden1.GetView({static_cast<size_t>(num_tokens), static_cast<size_t>(value_dim_)},
                                   static_cast<size_t>(num_tokens) * unit);
  }

  // ── 投影整批一次，prefill/decode 分段调 layer ──
  const int np = flash.prefill_request_count;                             // prefill 请求数
  const int nd = shared.decode_request_count;                             // decode 请求数
  const size_t pre_tok = static_cast<size_t>(flash.prefill_token_count);  // prefill 段边界
  const size_t total_tok = static_cast<size_t>(num_tokens);
  const size_t dec_tok = total_tok - pre_tok;  // decode 段 token 数

  // gated_o_full 已在上面的分区里切好：core 只写它，batch shared 时它是 full 布局。
  // 它切在 hidden1 的 proj_ws_ 之后（方案 B）：out_proj 读 hidden1 gated_o、写
  // hidden0/reduce——跨 buffer，无 in-place（若切在 out_target 上会与
  // out_proj 输出重叠）。

  GdnAttentionInputs common;
  common.state_base = shared.state_buffer.GetPtr<void>();

  if (pre_tok > 0) {
    // prefill 段：投影输出切 [0, pre_tok)，元数据来自 flash meta。
    Tensor pre_qkv = mixed_qkv.GetView({pre_tok, static_cast<size_t>(conv_dim_)}, 0);
    Tensor pre_z = z.GetView({pre_tok, static_cast<size_t>(value_dim_)}, 0);
    Tensor pre_ba = ba.GetView({pre_tok, static_cast<size_t>(2 * num_value_heads_)}, 0);
    GdnPrefillInputs pre;
    pre.common = common;
    pre.common.mixed_qkv = &pre_qkv;
    pre.common.z = &pre_z;
    pre.common.ba = &pre_ba;
    pre.num_tokens = static_cast<int>(pre_tok);
    pre.num_seqs = flash.num_seqs;
    pre.num_chunks = flash.num_chunks;
    pre.cu_seqlens = flash.cu_seqlens_dev;
    pre.cu_seqlens_host = flash.cu_seqlens_host;
    pre.chunk_offsets = flash.chunk_offsets_dev;
    pre.chunk_indices = flash.chunk_indices_dev;
    pre.h0_offsets = flash.h0_offsets_dev;
    pre.conv_has_initial = flash.conv_has_initial_dev;
    pre.conv_cache_indices = flash.conv_cache_indices_dev;
    Tensor pre_out = gated_o_full.GetView({pre_tok, static_cast<size_t>(value_dim_)}, 0);
    STATUS_CHECK_RETURN(layer_->ForwardPrefill(pre, &pre_out));
  }

  if (nd > 0) {
    // decode 段：投影输出切 [pre_tok, total)，slot/spec 元数据来自 shared。
    Tensor dec_qkv = mixed_qkv.GetView({dec_tok, static_cast<size_t>(conv_dim_)}, pre_tok * conv_dim_);
    Tensor dec_z = z.GetView({dec_tok, static_cast<size_t>(value_dim_)}, pre_tok * value_dim_);
    Tensor dec_ba = ba.GetView({dec_tok, static_cast<size_t>(2 * num_value_heads_)}, pre_tok * (2 * num_value_heads_));
    GdnDecodeInputs dec;
    dec.common = common;
    dec.common.mixed_qkv = &dec_qkv;
    dec.common.z = &dec_z;
    dec.common.ba = &dec_ba;
    dec.num_tokens = static_cast<int>(dec_tok);
    dec.num_decode_reqs = nd;
    // slot_indices 布局 [prefill np | decode nd]（builder 把 decode 段写在 +np 处），
    // 而 layer 按 [0, nd) 读 → 必须在此切掉 prefill 前缀，否则 decode 拿到 prefill
    // 的 slot，读错 conv/rec state（混批才触发：np=0 时偏移恰好为 0，故单发正常）。
    Tensor dec_slots = shared.slot_indices_buf.GetView({static_cast<size_t>(nd)}, static_cast<size_t>(np));
    dec.slot_indices = &dec_slots;
    if (shared.spec_capacity > 0) {
      dec.num_accepted = &shared.num_accepted_buf;
      dec.rec_state_indices = &shared.rec_state_indices_buf;
      dec.decode_query_start_loc = &shared.decode_query_start_loc_buf;
    }
    Tensor dec_out = gated_o_full.GetView({dec_tok, static_cast<size_t>(value_dim_)}, pre_tok * value_dim_);
    STATUS_CHECK_RETURN(layer_->ForwardDecode(dec, &dec_out));
  }

  // BatchShared：core 的 full 输出收回 dedup（区域 D），out_proj 在 dedup 上跑。
  Tensor gated_o = gated_o_full;
  if (batch_shared) {
    const size_t off_d = static_cast<size_t>(dedup_tokens) * unit +
                         static_cast<size_t>(num_tokens) * (unit + static_cast<size_t>(value_dim_));
    gated_o = hidden1.GetView({static_cast<size_t>(dedup_tokens), static_cast<size_t>(value_dim_)}, off_d);
    STATUS_CHECK_RETURN(GatherBatchSharedDedup(gated_o_full, gated_o, model_input->shared_idx_from_full_tensor));
  }

  // 输出投影：读 hidden1 的 gated_o，写 hidden0（TP1）或 reduce buffer（TP>1）。
  Tensor& out_target =
      forwarding_context.GetModelCommunicator() ? reduce_buffer_tensors[0] : hidden_buffer_tensors_0[0];
  STATUS_CHECK_RETURN(out_proj_->Forward(gated_o, out_target));

  if (shared.block_layout != nullptr && gdn_layer_idx == shared.block_layout->NumLayers() - 1) {
    InvokeGdnSnapshotCopyFor(shared, /*restore=*/false, snapshot_stream);
  }
  return Status();
}

#elif defined(ENABLE_DCU)

GatedDeltaNetAttention::GatedDeltaNetAttention(int layer_idx, LayerCreationContext& creation_context,
                                               ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx) {
  const BaseModelConfig& model_config = *creation_context.base_cfg;
  const int hidden_size = static_cast<int>(model_config.hidden_units);
  const auto linear_backend = model_creation_config.attn_config.layer_info.quant_backend;

  // per-rank 几何从 BaseModelConfig::gdn + attn_tp 现算（公式与 GdnBlockLayout 一致）。
  KLLM_CHECK_WITH_INFO(model_config.gdn != nullptr,
                       "GatedDeltaNetAttention: BaseModelConfig::gdn is not bound (qwen3_5 parser must run first).");
  const GdnConfig& gdn = *model_config.gdn;
  const int attn_tp = static_cast<int>(creation_context.runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  KLLM_CHECK_WITH_INFO(attn_tp > 0 && gdn.num_key_heads % attn_tp == 0 && gdn.num_value_heads % attn_tp == 0,
                       fmt::format("GDN heads ({}/{}) must be divisible by attn_tp ({})", gdn.num_key_heads,
                                   gdn.num_value_heads, attn_tp));
  // per-rank 几何走共享公式（ForwardingContext 申报 hidden_buffer_1 用的是同一个函数）。
  const GdnHiddenBufferDims gdn_dims = GdnHiddenBufferDimsFor(gdn, static_cast<size_t>(attn_tp));
  const int local_num_key_heads = gdn.num_key_heads / attn_tp;
  conv_dim_ = static_cast<int>(gdn_dims.conv_dim);
  value_dim_ = static_cast<int>(gdn_dims.value_dim);
  num_value_heads_ = static_cast<int>(gdn_dims.num_value_heads);
  max_step_token_num_ = static_cast<int>(creation_context.runtime_config.max_step_token_num);
  elem_size_ = GetTypeSize(model_config.weight_data_type);

  // Weight keys match the loader's remap (model.layers.{idx}.linear_attn.*)。
  const std::string prefix = fmt::format("model.layers.{}.linear_attn.", layer_idx);
  in_proj_qkv_ = std::make_unique<Linear>(prefix + "in_proj_qkvz.weight", creation_context, linear_backend);
  in_proj_ba_ = std::make_unique<Linear>(prefix + "in_proj_ba.weight", creation_context, linear_backend);
  out_proj_ = std::make_unique<Linear>(prefix + "out_proj.weight", creation_context, linear_backend);
  conv1d_weight_ = creation_context.base_weight->GetModelWeights(prefix + "conv1d.weight");
  A_log_ = creation_context.base_weight->GetModelWeights(prefix + "A_log");
  dt_bias_ = creation_context.base_weight->GetModelWeights(prefix + "dt_bias");
  norm_weight_ = creation_context.base_weight->GetModelWeights(prefix + "norm.weight");

  // Kernel layer：几何 + 布局派生量收进 GdnAttentionLayerParameters。
  layer_ = std::make_unique<GatedDeltaNetLayer>();
  GdnAttentionLayerParameters params;
  params.layer_idx = layer_idx;
  params.hidden_size = hidden_size;
  params.num_key_heads = local_num_key_heads;
  params.num_value_heads = num_value_heads_;
  params.head_k = gdn.head_k_dim;
  params.head_v = gdn.head_v_dim;
  params.conv_kernel_size = gdn.conv_kernel_dim;
  params.chunk_size = 64;
  params.norm_eps = model_config.layernorm_eps;
  params.conv1d_weight = conv1d_weight_;
  params.A_log = A_log_;
  params.dt_bias = dt_bias_;
  params.norm_weight = norm_weight_;
  // 几何取自 GdnBlockLayout（与 state 池分配、meta builder 同源），不在此重算。
  const GdnBlockLayout layout(*creation_context.base_cfg, creation_context.pipeline_config,
                              creation_context.runtime_config, /*is_snapshot=*/false, /*quiet=*/true);
  params.gdn_layer_idx = layout.GdnLayerIndexOf(layer_idx);
  params.conv_state_len = layout.ConvStateLen();
  params.state_versions = layout.StateVersionNum();
  params.num_cache_lines = static_cast<int>(layout.GetNumSlots());
  params.num_slots = static_cast<int>(layout.GetNumSlots());
  params.layer_stride = static_cast<int>(layout.PerLayerStride());
  params.conv_slot_bytes = static_cast<int>(layout.ConvSlotBytes());
  params.conv_slot_stride_elems = static_cast<int>(layout.ConvSlotStrideElems());
  params.rec_row_stride_elems = static_cast<int>(layout.RecRowStrideElems());
  // 构造函数不能 return；Init 失败直接诊断终止。
  std::vector<std::any> init_any;
  init_any.push_back(params);
  const Status init_status =
      layer_->Init(init_any, creation_context.runtime_config, creation_context.context, creation_context.rank);
  KLLM_CHECK_WITH_INFO(init_status.OK(), fmt::format("GatedDeltaNetLayer Init failed: {}", init_status.GetMessage()));
  layer_->SetWorkspaceBuffer(creation_context.workspace_mgr->GetWorkspace(layer_->GetWorkspaceSize()));
}

Status GatedDeltaNetAttention::Forward(std::vector<Tensor>& hidden_buffer_tensors_0,
                                       std::vector<Tensor>& reduce_buffer_tensors,
                                       ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                                       Qwen35FlashAttentionMeta& flash) {
  const Tensor& hidden = hidden_buffer_tensors_0[0];
  const size_t tokens = hidden.shape[0];
  if (tokens > static_cast<size_t>(max_step_token_num_) || shared.block_layout == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Invalid DCU GDN token count or state layout");
  }
  if (forwarding_context.GetModelInput()->IsBatchSharedActive()) {
    return Status(RET_INVALID_ARGUMENT, "DCU GDN does not support intra-batch prefix deduplication");
  }
  auto& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
  const int gdn_index = shared.block_layout->GdnLayerIndexOf(layer_idx_);
  if (gdn_index == 0 && !shared.snapshot_tasks_outside_graph) InvokeGdnSnapshotCopyFor(shared, true, stream);
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
  Tensor& workspace = hidden_buffer_tensors_1[0];
  const size_t packed_width = static_cast<size_t>(conv_dim_ + value_dim_);
  const size_t ba_width = static_cast<size_t>(2 * num_value_heads_);
  Tensor qkvz = workspace.GetView({tokens, packed_width});
  Tensor ba = workspace.GetView({tokens, ba_width}, tokens * packed_width);
  Tensor core = workspace.GetView({tokens, static_cast<size_t>(value_dim_)}, tokens * (packed_width + ba_width));
  STATUS_CHECK_RETURN(in_proj_qkv_->Forward(hidden, qkvz));
  STATUS_CHECK_RETURN(in_proj_ba_->Forward(hidden, ba));

  const size_t pre_tokens = static_cast<size_t>(flash.prefill_token_count);
  if (pre_tokens > tokens) return Status(RET_INVALID_ARGUMENT, "GDN prefill token count exceeds input");
  if (pre_tokens > 0) {
    Tensor pre_qkvz = qkvz.GetView({pre_tokens, packed_width});
    Tensor pre_ba = ba.GetView({pre_tokens, ba_width});
    Tensor pre_out = core.GetView({pre_tokens, static_cast<size_t>(value_dim_)});
    Tensor slots = shared.slot_indices_buf.GetView({static_cast<size_t>(flash.prefill_request_count)});
    GdnPrefillInputs inputs;
    inputs.common.packed_qkvz = &pre_qkvz;
    inputs.common.ba = &pre_ba;
    inputs.common.state_base = shared.state_buffer.GetPtr<void>();
    inputs.slot_indices = &slots;
    inputs.num_tokens = static_cast<int>(pre_tokens);
    inputs.num_seqs = flash.prefill_request_count;
    inputs.num_chunks = flash.num_chunks;
    inputs.cu_seqlens = shared.cu_seqlens_buf.GetPtr<int32_t>();
    inputs.cu_seqlens_host = flash.host_cu_seqlens.data();
    inputs.chunk_indices_i64 = shared.prefill_meta_cache.chunk_indices_i64_buf.GetPtr<int64_t>();
    inputs.chunk_offsets_i64 = shared.prefill_meta_cache.chunk_offsets_i64_buf.GetPtr<int64_t>();
    inputs.conv_has_initial = shared.prefill_meta_cache.conv_initial_u8_buf.GetPtr<uint8_t>();
    std::vector<GdnPrefillSnapshot> snapshots;
    if (!flash.prefill_snapshots.empty()) {
      KLLM_CHECK_WITH_INFO(shared.snapshot_layout != nullptr && shared.swa_snapshot_base != nullptr,
                           "Intermediate GDN snapshots require the existing SWA snapshot pool");
      auto* layout = shared.snapshot_layout;
      for (const auto& task : flash.prefill_snapshots) {
        auto* base = static_cast<uint8_t*>(shared.swa_snapshot_base) +
                     static_cast<size_t>(task.swa_mem_id) * layout->GetBlockCacheSize();
        snapshots.push_back({task.sequence_index, task.token_count, layout->ConvStateLen(),
                             base + layout->ConvLayerOffset(gdn_index), base + layout->RecLayerOffset(gdn_index)});
      }
      inputs.snapshots = snapshots.data();
      inputs.snapshot_count = snapshots.size();
    }
    STATUS_CHECK_RETURN(layer_->ForwardPrefill(inputs, &pre_out));
  }
  const size_t decode_tokens = tokens - pre_tokens;
  if (decode_tokens > 0) {
    Tensor dec_qkvz = qkvz.GetView({decode_tokens, packed_width}, pre_tokens * packed_width);
    Tensor dec_ba = ba.GetView({decode_tokens, ba_width}, pre_tokens * ba_width);
    Tensor dec_out = core.GetView({decode_tokens, static_cast<size_t>(value_dim_)}, pre_tokens * value_dim_);
    Tensor slots = shared.slot_indices_buf.GetView({static_cast<size_t>(shared.decode_request_count)},
                                                   static_cast<size_t>(flash.prefill_request_count));
    GdnDecodeInputs inputs;
    inputs.common.packed_qkvz = &dec_qkvz;
    inputs.common.ba = &dec_ba;
    inputs.common.state_base = shared.state_buffer.GetPtr<void>();
    inputs.num_tokens = static_cast<int>(decode_tokens);
    inputs.num_decode_reqs = shared.decode_request_count;
    inputs.slot_indices = &slots;
    inputs.num_accepted = &shared.num_accepted_buf;
    inputs.rec_state_indices = &shared.rec_state_indices_buf;
    inputs.decode_query_start_loc = &shared.decode_query_start_loc_buf;
    STATUS_CHECK_RETURN(layer_->ForwardDecode(inputs, &dec_out));
  }
  if (gdn_index == shared.block_layout->NumLayers() - 1 && !shared.snapshot_tasks_outside_graph)
    InvokeGdnSnapshotCopyFor(shared, false, stream);
  Tensor& output = forwarding_context.GetModelCommunicator() ? reduce_buffer_tensors[0] : hidden_buffer_tensors_0[0];
  return out_proj_->Forward(core, output);
}

#elif defined(ENABLE_KUNLUN)

// ── 昆仑后端 ────────────────────────────────────────────────────────────────
// 投影 + 分段调度与 CUDA 侧一致；core 交给 GatedDeltaNetLayer（xfa/infer_ops
// GDN 算子）。无 D2D 快照（linear_attn_snapshot 特性未在昆仑启用）。

// 融合投影的布局还原：xpukernel::split 沿 axis=1 把
// [tokens, conv_dim + value_dim] 拆成 mixed_qkv / z 两块稠密输出。
// 模板实参必须用 **KsanaLLM 存储类型**（ksana_llm::bfloat16 = uint16_t、
// ksana_llm::float16 = int16_t）—— XpuSplit 是 basic_kernel_wrapper 里的 KsanaLLM 侧
// wrapper，显式实例化只对存储类型存在；传 SDK 的 ::bfloat16 能编过但链接期找不到符号。
Status GatedDeltaNetAttention::SplitFusedQkvz(ForwardingContext& forwarding_context, const Tensor& fused,
                                              Tensor& mixed_qkv, Tensor& z, int tokens, int width) {
  void* stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream().Get();
  auto* xpuctx = static_cast<xpytorch::xpu::api::Context*>(
      forwarding_context.GetContext()->device->ext->GetXpuKernelContext(stream));
  KLLM_CHECK_WITH_INFO(xpuctx != nullptr, "GDN fused projection split: xpukernel context is null.");

  const std::vector<int64_t> xshape = {static_cast<int64_t>(tokens), static_cast<int64_t>(width)};
  // split_list 必须与 loader 合并权重的行顺序一致：qkv | z（见 PostProcessInProjQkvz）。
  const std::vector<int64_t> split_list = {static_cast<int64_t>(conv_dim_), static_cast<int64_t>(value_dim_)};
  const size_t total = static_cast<size_t>(conv_dim_) + static_cast<size_t>(value_dim_);
  KLLM_CHECK_WITH_INFO(static_cast<size_t>(width) == total,
                       fmt::format("GDN fused projection: width {} != conv+value {}.", width, total));

  const void* src = fused.GetPtr<void>();
  void* d0 = mixed_qkv.GetPtr<void>();
  void* d1 = z.GetPtr<void>();
  int ret = 0;
  if (act_dtype_ == DataType::TYPE_FP16) {
    using T = ksana_llm::float16;
    ret = XpuSplit<T>(xpuctx, static_cast<const T*>(src), {static_cast<T*>(d0), static_cast<T*>(d1)}, xshape,
                      split_list, /*axis=*/1);
  } else {
    using T = ksana_llm::bfloat16;
    ret = XpuSplit<T>(xpuctx, static_cast<const T*>(src), {static_cast<T*>(d0), static_cast<T*>(d1)}, xshape,
                      split_list, /*axis=*/1);
  }
  KLLM_CHECK_WITH_INFO(ret == 0, fmt::format("GDN fused projection split failed, ret={}", ret));
  return Status();
}

GatedDeltaNetAttention::GatedDeltaNetAttention(int layer_idx, LayerCreationContext& creation_context,
                                               ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx) {
  const BaseModelConfig& model_config = *creation_context.base_cfg;
  const int hidden_size = static_cast<int>(model_config.hidden_units);
  const auto linear_backend = model_creation_config.attn_config.layer_info.quant_backend;

  KLLM_CHECK_WITH_INFO(model_config.gdn != nullptr,
                       "GatedDeltaNetAttention: BaseModelConfig::gdn is not bound (qwen3_5 parser must run first).");
  const GdnConfig& gdn = *model_config.gdn;
  const int attn_tp = static_cast<int>(creation_context.runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  KLLM_CHECK_WITH_INFO(gdn.num_key_heads % attn_tp == 0 && gdn.num_value_heads % attn_tp == 0,
                       fmt::format("GDN heads ({}/{}) must be divisible by attn_tp ({})", gdn.num_key_heads,
                                   gdn.num_value_heads, attn_tp));
  // per-rank 几何走共享公式（ForwardingContext 申报 hidden_buffer_1 用的是同一个函数）。
  const GdnHiddenBufferDims gdn_dims = GdnHiddenBufferDimsFor(gdn, static_cast<size_t>(attn_tp));
  const int local_num_key_heads = gdn.num_key_heads / attn_tp;
  conv_dim_ = static_cast<int>(gdn_dims.conv_dim);
  value_dim_ = static_cast<int>(gdn_dims.value_dim);
  num_value_heads_ = static_cast<int>(gdn_dims.num_value_heads);
  max_step_token_num_ = static_cast<int>(creation_context.runtime_config.max_step_token_num);
  elem_size_ = GetTypeSize(model_config.weight_data_type);

  // 激活 dtype：融合投影的 split 要按存储类型派发 XpuSplit 模板实参。
  act_dtype_ = model_config.weight_data_type;

  const std::string prefix = fmt::format("model.layers.{}.linear_attn.", layer_idx);
  // GDN 输入投影二合一（qkv + z，默认路径）：两个投影合成一次宽 N GEMM。loader 会把它们
  // 合并为 in_proj_qkvz.weight（顺序 qkv|z），此时不能再建 in_proj_qkv_ / in_proj_z_ ——
  // 它们的权重 key 已被 AutoMergeWeight erase，建出来会拿到空权重。
  // 判定用「in_proj_qkvz.weight 是否存在」而不是 env：权重缺失（异常 checkpoint）时
  // 自动回退到三次独立 GEMM，与 loader 的跳过行为一致。
  // **ba 不在融合范围内**（共用 qkv 的 per-tensor scale 会放大衰减门误差），仍然独立建。
  fuse_qkvz_ =
      creation_context.base_weight->GetModelWeights(prefix + "in_proj_qkvz.weight").GetElementNumber() > 0;
  in_proj_ba_ = std::make_unique<Linear>(prefix + "in_proj_ba.weight", creation_context, linear_backend);
  if (fuse_qkvz_) {
    in_proj_qkvz_ = std::make_unique<Linear>(prefix + "in_proj_qkvz.weight", creation_context, linear_backend);
  } else {
    in_proj_qkv_ = std::make_unique<Linear>(prefix + "in_proj_qkv.weight", creation_context, linear_backend);
    in_proj_z_ = std::make_unique<Linear>(prefix + "in_proj_z.weight", creation_context, linear_backend);
  }
  out_proj_ = std::make_unique<Linear>(prefix + "out_proj.weight", creation_context, linear_backend);
  conv1d_weight_ = creation_context.base_weight->GetModelWeights(prefix + "conv1d.weight");
  A_log_ = creation_context.base_weight->GetModelWeights(prefix + "A_log");
  dt_bias_ = creation_context.base_weight->GetModelWeights(prefix + "dt_bias");
  norm_weight_ = creation_context.base_weight->GetModelWeights(prefix + "norm.weight");

  layer_ = std::make_unique<GatedDeltaNetLayer>();
  GdnAttentionLayerParameters params;
  params.layer_idx = layer_idx;
  params.hidden_size = hidden_size;
  params.num_key_heads = local_num_key_heads;
  params.num_value_heads = num_value_heads_;
  params.head_k = gdn.head_k_dim;
  params.head_v = gdn.head_v_dim;
  params.conv_kernel_size = gdn.conv_kernel_dim;
  params.chunk_size = kGdnChunkSize;
  params.conv1d_weight = conv1d_weight_;
  params.A_log = A_log_;
  params.dt_bias = dt_bias_;
  params.norm_weight = norm_weight_;
  // 几何取自 GdnBlockLayout（与 state 池分配、meta builder 同源），不在此重算。
  const GdnBlockLayout layout(*creation_context.base_cfg, creation_context.pipeline_config,
                              creation_context.runtime_config, /*is_snapshot=*/false, /*quiet=*/true);
  params.gdn_layer_idx = layout.GdnLayerIndexOf(layer_idx);
  params.conv_state_len = layout.ConvStateLen();
  params.state_versions = layout.StateVersionNum();
  params.num_cache_lines = static_cast<int>(layout.GetNumSlots());
  params.num_slots = static_cast<int>(layout.GetNumSlots());
  params.layer_stride = static_cast<int>(layout.PerLayerStride());
  params.conv_slot_bytes = static_cast<int>(layout.ConvSlotBytes());
  params.conv_slot_stride_elems = static_cast<int>(layout.ConvSlotStrideElems());
  params.rec_row_stride_elems = static_cast<int>(layout.RecRowStrideElems());
  std::vector<std::any> init_any;
  init_any.push_back(params);
  const Status init_status =
      layer_->Init(init_any, creation_context.runtime_config, creation_context.context, creation_context.rank);
  KLLM_CHECK_WITH_INFO(init_status.OK(), fmt::format("GatedDeltaNetLayer Init failed: {}", init_status.GetMessage()));
  layer_->SetWorkspaceBuffer(creation_context.workspace_mgr->GetWorkspace(layer_->GetWorkspaceSize()));

  // BatchShared 的 full↔dedup gather（仅 enable_batch_shared 时被调用）。
  gather_first_dim_layer_ = std::make_unique<GatherFirstDimLayer>();
  gather_first_dim_layer_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);
}

Status GatedDeltaNetAttention::Forward(std::vector<Tensor>& hidden_buffer_tensors_0,
                                       std::vector<Tensor>& reduce_buffer_tensors,
                                       ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                                       Qwen35FlashAttentionMeta& flash) {
  const Tensor& hidden = hidden_buffer_tensors_0[0];
  // BatchShared 激活时 hidden 是 **dedup** 布局（共享前缀只留一份），而 core 必须按
  // **full** 跑（见文件顶部 GatherBatchSharedFull 的说明）⇒ dedup_tokens < num_tokens。
  const auto& model_input = forwarding_context.GetModelInput();
  const bool batch_shared = model_input->IsBatchSharedActive();
  const int dedup_tokens = static_cast<int>(hidden.shape[0]);
  const int num_tokens =
      batch_shared ? static_cast<int>(model_input->full_idx_from_shared_tensor.shape[0]) : dedup_tokens;
  KLLM_CHECK_WITH_INFO(
      num_tokens <= max_step_token_num_,
      fmt::format("GDN num_tokens {} exceeds max_step_token_num {}.", num_tokens, max_step_token_num_));

  // hidden_buffer_1 分区（元素，unit = conv_dim + value_dim + 2*HV）：
  //   A = [0, dedup*unit)                         投影输出（dedup：mixed_qkv|z|ba）
  //   B = [A, A + num_tokens*unit)                core 输入（full，三块同布局）
  //   C = [B, B + num_tokens*value_dim)           core 输出 gated_o（full）
  //   D = [C, C + dedup*value_dim)                out_proj 输入 gated_o（dedup）
  // B/C/D 只在 batch shared 激活时使用；未激活时 num_tokens == dedup_tokens，退化成
  // 改动前的 [0, T*unit) + [T*unit, T*unit + T*value_dim)。
  // 容量由 ForwardingContext 的 gdn 项保证；两边共用 GdnHiddenBufferElemsPerToken 这一份
  // 公式，并在切视图之后复核一次（见下面 hidden1 的检查）。
  const size_t unit = GdnProjUnitElems(HiddenBufferDims());

  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
  Tensor& hidden1 = hidden_buffer_tensors_1[0];
  // 申报方（ForwardingContext）与本 module 共用同一份 per-token 几何；这里复核一次。
  // ⚠ 只告警、不硬失败：hidden_buffer_1 的最终尺寸是多项取 max 的结果（logits / MLA / shared
  // buffer 都可能更大），两侧口径不一致时不该把整个 forward 打断；日志带 shape/need/got，
  // 用于判定是"尺寸口径不同"还是真的越界。只打一次，避免逐层刷屏。
  {
    const size_t need =
        GdnHiddenBufferElemsPerToken(HiddenBufferDims(), batch_shared) * static_cast<size_t>(num_tokens);
    const size_t got = hidden1.GetElementNumber();
    static std::atomic<bool> warned{false};
    bool expected = false;
    if (got < need && warned.compare_exchange_strong(expected, true)) {
      KLLM_LOG_WARNING << fmt::format(
          "GDN hidden_buffer_1 is smaller than this module's per-token footprint: need {} elements "
          "(unit={}, value_dim={}, num_tokens={}, dedup_tokens={}, batch_shared={}), got {} [{}]; check the gdn "
          "term in ForwardingBuffers::CalculateBuffersShape.",
          need, unit, value_dim_, num_tokens, dedup_tokens, batch_shared, got, hidden1.ToString());
    }
  }
  proj_ws_ = hidden1.GetView({static_cast<size_t>(dedup_tokens), unit}, 0);
  Tensor mixed_qkv = proj_ws_.GetView({static_cast<size_t>(dedup_tokens), static_cast<size_t>(conv_dim_)}, 0);
  Tensor z = proj_ws_.GetView({static_cast<size_t>(dedup_tokens), static_cast<size_t>(value_dim_)},
                              static_cast<size_t>(dedup_tokens) * conv_dim_);
  Tensor ba = proj_ws_.GetView({static_cast<size_t>(dedup_tokens), static_cast<size_t>(2) * num_value_heads_},
                               static_cast<size_t>(dedup_tokens) * (conv_dim_ + value_dim_));

  // 投影留在 dedup 布局：共享前缀的这部分 GEMM 只算一次。
  if (fuse_qkvz_) {
    // 融合投影（默认路径）：一次宽 N GEMM 出 [T, conv_dim + value_dim]（行主序），
    // 再 split 回 mixed_qkv / z 两块稠密布局。ba 仍走独立 GEMM。
    // scratch 追加在现有分区之后（A/B/C/D 之外），容量由 CalculateBuffersShape 的 gdn 项
    // 多算的 (conv+value)/token 保证。用 dedup_tokens（投影跑在 dedup 布局上）。
    const size_t qkvz_width = GdnFusedProjScratchElems(HiddenBufferDims());
    const size_t fused_off =
        batch_shared ? static_cast<size_t>(dedup_tokens) * unit +
                           static_cast<size_t>(num_tokens) * (unit + value_dim_) +
                           static_cast<size_t>(dedup_tokens) * value_dim_
                     : static_cast<size_t>(num_tokens) * (unit + value_dim_);
    Tensor fused_proj = hidden1.GetView({static_cast<size_t>(dedup_tokens), qkvz_width}, fused_off);
    STATUS_CHECK_RETURN(in_proj_qkvz_->Forward(hidden, fused_proj));
    STATUS_CHECK_RETURN(SplitFusedQkvz(forwarding_context, fused_proj, mixed_qkv, z, dedup_tokens,
                                       static_cast<int>(qkvz_width)));
    STATUS_CHECK_RETURN(in_proj_ba_->Forward(hidden, ba));
  } else {
    // 三次独立 GEMM，各自写稠密子块（原因见头文件里 in_proj_qkv_ 的说明）。
    STATUS_CHECK_RETURN(in_proj_qkv_->Forward(hidden, mixed_qkv));
    STATUS_CHECK_RETURN(in_proj_z_->Forward(hidden, z));
    STATUS_CHECK_RETURN(in_proj_ba_->Forward(hidden, ba));
  }

  // BatchShared：把三个投影输出展开成 full，core 在 full 上跑。
  Tensor gated_o_full;
  if (batch_shared) {
    const size_t off_b = static_cast<size_t>(dedup_tokens) * unit;
    Tensor core_ws = hidden1.GetView({static_cast<size_t>(num_tokens), unit}, off_b);
    Tensor mixed_qkv_full = core_ws.GetView({static_cast<size_t>(num_tokens), static_cast<size_t>(conv_dim_)}, 0);
    Tensor z_full = core_ws.GetView({static_cast<size_t>(num_tokens), static_cast<size_t>(value_dim_)},
                                    static_cast<size_t>(num_tokens) * conv_dim_);
    Tensor ba_full = core_ws.GetView({static_cast<size_t>(num_tokens), static_cast<size_t>(2) * num_value_heads_},
                                     static_cast<size_t>(num_tokens) * (conv_dim_ + value_dim_));
    STATUS_CHECK_RETURN(GatherBatchSharedFull(mixed_qkv, mixed_qkv_full, model_input->full_idx_from_shared_tensor));
    STATUS_CHECK_RETURN(GatherBatchSharedFull(z, z_full, model_input->full_idx_from_shared_tensor));
    STATUS_CHECK_RETURN(GatherBatchSharedFull(ba, ba_full, model_input->full_idx_from_shared_tensor));
    mixed_qkv = mixed_qkv_full;
    z = z_full;
    ba = ba_full;
    gated_o_full = hidden1.GetView({static_cast<size_t>(num_tokens), static_cast<size_t>(value_dim_)},
                                   off_b + static_cast<size_t>(num_tokens) * unit);
  } else {
    gated_o_full = hidden1.GetView({static_cast<size_t>(num_tokens), static_cast<size_t>(value_dim_)},
                                   static_cast<size_t>(num_tokens) * unit);
  }

  const int np = flash.prefill_request_count;
  const int nd = shared.decode_request_count;
  const size_t pre_tok = static_cast<size_t>(flash.prefill_token_count);
  const size_t total_tok = static_cast<size_t>(num_tokens);
  const size_t dec_tok = total_tok - pre_tok;

  // gated_o_full 已在上面的分区里切好：core 只写它，batch shared 时它是 full 布局。
  GdnAttentionInputs common;
  common.state_base = shared.state_buffer.GetPtr<void>();

  if (pre_tok > 0) {
    Tensor pre_qkv = mixed_qkv.GetView({pre_tok, static_cast<size_t>(conv_dim_)}, 0);
    Tensor pre_z = z.GetView({pre_tok, static_cast<size_t>(value_dim_)}, 0);
    Tensor pre_ba = ba.GetView({pre_tok, static_cast<size_t>(2 * num_value_heads_)}, 0);
    GdnPrefillInputs pre;
    pre.common = common;
    pre.common.mixed_qkv = &pre_qkv;
    pre.common.z = &pre_z;
    pre.common.ba = &pre_ba;
    pre.num_tokens = static_cast<int>(pre_tok);
    // num_seqs/cu_seqlens_host 在 CUDA 侧由 PreparePrefillKernelMeta（#ifdef ENABLE_CUDA）
    // 填进 flash.num_seqs / flash.cu_seqlens_host；昆仑不跑该函数，故用 backend-agnostic
    // 的 prefill_request_count / host_cu_seqlens（PrepareGdnPrefillMeta 填，二者同源）。
    pre.num_seqs = np;
    pre.num_chunks = 0;
    pre.cu_seqlens_host = flash.host_cu_seqlens.data();
    pre.conv_cache_indices_host = flash.prefill_host_slots.empty() ? nullptr : flash.prefill_host_slots.data();
    // conv 的 device 元数据直接复用 builder 每步上传的共享缓冲（昆仑分支原先让 layer
    // 逐层各传一遍，18 层 = 54 次 H2D/步）。三者都在 primary compute stream 上于本
    // forward 之前入队，与层内 kernel 同流 FIFO：
    //   cu_seqlens_buf      = host_cu_seqlens（np+1）
    //   slot_indices_buf    = [prefill slots (np) | decode slots (nd)]，prefill 段在前
    //   prefill_has_initial_buf = prefill_is_continuation 展开成 int32（空 = 全 0 = 全 fresh）
    pre.cu_seqlens = shared.cu_seqlens_buf.GetPtr<int32_t>();
    pre.conv_cache_indices = shared.slot_indices_buf.GetPtr<int32_t>();
    pre.conv_has_initial_i32 = shared.prefill_has_initial_buf.GetPtr<int32_t>();
    // 本步之后即结束的请求不必回写 rec 状态（见 XpuGdnRecScatter / builder 里的 prefill_terminal）。
    pre.prefill_terminal_host = flash.prefill_terminal.empty() ? nullptr : flash.prefill_terminal.data();
    // 全 fresh 批：h0 恒 0，用 builder 备好的常驻零缓冲，跳过 rec gather
    // （见 Qwen35FlashAttentionMeta::prefill_all_fresh / XpuGdnRecGather）。
    pre.zero_h0 = flash.prefill_all_fresh ? shared.gdn_zero_h0_buf.GetPtr<void>() : nullptr;
    Tensor pre_out = gated_o_full.GetView({pre_tok, static_cast<size_t>(value_dim_)}, 0);
    STATUS_CHECK_RETURN(layer_->ForwardPrefill(pre, &pre_out));
  }

  if (nd > 0) {
    Tensor dec_qkv = mixed_qkv.GetView({dec_tok, static_cast<size_t>(conv_dim_)}, pre_tok * conv_dim_);
    Tensor dec_z = z.GetView({dec_tok, static_cast<size_t>(value_dim_)}, pre_tok * value_dim_);
    Tensor dec_ba =
        ba.GetView({dec_tok, static_cast<size_t>(2 * num_value_heads_)}, pre_tok * (2 * num_value_heads_));
    GdnDecodeInputs dec;
    dec.common = common;
    dec.common.mixed_qkv = &dec_qkv;
    dec.common.z = &dec_z;
    dec.common.ba = &dec_ba;
    dec.num_tokens = static_cast<int>(dec_tok);
    dec.num_decode_reqs = nd;
    // slot_indices 布局 [prefill np | decode nd]，layer 按 [0, nd) 读 → 切掉前缀。
    Tensor dec_slots = shared.slot_indices_buf.GetView({static_cast<size_t>(nd)}, static_cast<size_t>(np));
    dec.slot_indices = &dec_slots;
    Tensor dec_out = gated_o_full.GetView({dec_tok, static_cast<size_t>(value_dim_)}, pre_tok * value_dim_);
    STATUS_CHECK_RETURN(layer_->ForwardDecode(dec, &dec_out));
  }

  // BatchShared：core 的 full 输出收回 dedup（区域 D），out_proj 在 dedup 上跑。
  Tensor gated_o = gated_o_full;
  if (batch_shared) {
    const size_t off_d = static_cast<size_t>(dedup_tokens) * unit +
                         static_cast<size_t>(num_tokens) * (unit + static_cast<size_t>(value_dim_));
    gated_o = hidden1.GetView({static_cast<size_t>(dedup_tokens), static_cast<size_t>(value_dim_)}, off_d);
    STATUS_CHECK_RETURN(GatherBatchSharedDedup(gated_o_full, gated_o, model_input->shared_idx_from_full_tensor));
  }

  Tensor& out_target =
      forwarding_context.GetModelCommunicator() ? reduce_buffer_tensors[0] : hidden_buffer_tensors_0[0];
  STATUS_CHECK_RETURN(out_proj_->Forward(gated_o, out_target));
  return Status();
}

#else

// The projection/workspace layouts above are backend implementations. Keep the
// interface linkable on other devices without claiming a GDN execution path.
GatedDeltaNetAttention::GatedDeltaNetAttention(int layer_idx, LayerCreationContext&, ModelCreationConfig&)
    : layer_idx_(layer_idx) {
  KLLM_THROW("GatedDeltaNet attention is not implemented by this backend.");
}

Status GatedDeltaNetAttention::Forward(std::vector<Tensor>&, std::vector<Tensor>&, ForwardingContext&,
                                       Qwen35SharedAttentionMeta&, Qwen35FlashAttentionMeta&) {
  return Status(RET_NOT_IMPLEMENTED, "GatedDeltaNet attention is not implemented by this backend.");
}

#endif  // ENABLE_CUDA / ENABLE_KUNLUN

}  // namespace ksana_llm
