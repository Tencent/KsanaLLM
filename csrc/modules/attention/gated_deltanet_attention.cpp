/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/attention/gated_deltanet_attention.h"

#include <fmt/core.h>

#include "device/device_utils.h"
#include "kernels/nvidia/gdn_kernel_wrapper.h"
#include "layers/nvidia/gdn_snapshot.h"
#include "models/base/forwarding_context.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

#ifdef ENABLE_CUDA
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
  std::vector<int32_t> host_tasks(num_tasks * 3);
  for (size_t i = 0; i < num_tasks; ++i) {
    host_tasks[i * 3 + 0] = tasks[i].working_slot;
    host_tasks[i * 3 + 1] = tasks[i].swa_mem_id;
    host_tasks[i * 3 + 2] = tasks[i].src_row;
  }
  MemcpyAsync(shared.snapshot_tasks_buf.GetPtr<void>(), host_tasks.data(), host_tasks.size() * sizeof(int32_t),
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
  const int attn_tp =
      static_cast<int>(creation_context.runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  KLLM_CHECK_WITH_INFO(gdn.num_key_heads % attn_tp == 0 && gdn.num_value_heads % attn_tp == 0,
                       fmt::format("GDN heads ({}/{}) must be divisible by attn_tp ({})", gdn.num_key_heads,
                                   gdn.num_value_heads, attn_tp));
  const int local_num_key_heads = gdn.num_key_heads / attn_tp;
  const int local_num_value_heads = gdn.num_value_heads / attn_tp;

  conv_dim_ = local_num_key_heads * gdn.head_k_dim * 2 + local_num_value_heads * gdn.head_v_dim;
  value_dim_ = local_num_value_heads * gdn.head_v_dim;
  num_value_heads_ = local_num_value_heads;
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
  // layout 纯几何（GdnBlockLayout 公式）在此自算：conv_state_len/state_versions/
  // num_cache_lines 只依赖 mtp + max_batch（runtime_config），layer_stride 由
  // conv_dim/head 现算；gdn_layer_idx 按 gdn.IsFullAttentionLayer 逐层数。
  layer_ = std::make_unique<GatedDeltaNetLayer>();
  GdnAttentionLayerParameters params;
  params.layer_idx = layer_idx;
  params.hidden_size = hidden_size;
  params.num_key_heads = local_num_key_heads;
  params.num_value_heads = local_num_value_heads;
  params.head_k = gdn.head_k_dim;
  params.head_v = gdn.head_v_dim;
  params.conv_kernel_size = gdn.conv_kernel_dim;
  params.chunk_size = kGdnChunkSize;
  params.conv1d_weight = conv1d_weight_;
  params.A_log = A_log_;
  params.dt_bias = dt_bias_;
  params.norm_weight = norm_weight_;
  {
    const int mtp = static_cast<int>(creation_context.runtime_config.mtp_step_num);
    const int state_versions = mtp + 1;
    const int conv_state_len = gdn.conv_kernel_dim - 1 + mtp;
    const int num_gdn_layers = [&] {
      int n = 0;
      for (int l = creation_context.pipeline_config.lower_layer_idx;
           l <= creation_context.pipeline_config.upper_layer_idx; ++l) {
        if (!gdn.IsFullAttentionLayer(static_cast<uint32_t>(l))) ++n;
      }
      return n;
    }();
    const int num_slots = static_cast<int>(creation_context.runtime_config.max_batch_size) *
                              std::max(static_cast<int>(creation_context.runtime_config.max_pp_batch_num), 1) +
                          1;  // +1 NULL slot
    const size_t conv_slot_bytes = static_cast<size_t>(conv_dim_) * static_cast<size_t>(conv_state_len) * 2;
    const size_t rec_slot_bytes = static_cast<size_t>(local_num_value_heads) *
                                  static_cast<size_t>(gdn.head_v_dim) * static_cast<size_t>(gdn.head_k_dim) * 4;
    const size_t layer_stride = (state_versions == 1)
                                    ? conv_slot_bytes + rec_slot_bytes
                                    : static_cast<size_t>(num_slots) *
                                          (conv_slot_bytes + static_cast<size_t>(state_versions) * rec_slot_bytes);
    const size_t slot_stride = static_cast<size_t>(num_gdn_layers) * layer_stride;
    params.num_gdn_layers = num_gdn_layers;
    params.gdn_layer_idx = [&] {
      int idx = 0;
      for (int l = creation_context.pipeline_config.lower_layer_idx; l <= layer_idx; ++l) {
        if (!gdn.IsFullAttentionLayer(static_cast<uint32_t>(l))) ++idx;
      }
      return idx - 1;  // layer_idx 本身是 GDN 层时含自己
    }();
    params.conv_state_len = conv_state_len;
    params.state_versions = state_versions;
    params.num_cache_lines = num_slots;
    params.num_slots = num_slots;
    params.layer_stride = static_cast<int>(layer_stride);
    params.conv_slot_bytes = static_cast<int>(conv_slot_bytes);
    params.conv_slot_stride_elems =
        (state_versions == 1) ? static_cast<int>(slot_stride / 2) : static_cast<int>(conv_slot_bytes / 2);
    params.rec_row_stride_elems =
        (state_versions == 1) ? static_cast<int>(slot_stride / 4) : static_cast<int>(rec_slot_bytes / 4);
  }
  // 构造函数不能 return；Init 失败直接诊断终止。
  std::vector<std::any> init_any;
  init_any.push_back(params);
  const Status init_status =
      layer_->Init(init_any, creation_context.runtime_config, creation_context.context, creation_context.rank);
  KLLM_CHECK_WITH_INFO(init_status.OK(),
                       fmt::format("GatedDeltaNetLayer Init failed: {}", init_status.GetMessage()));
  layer_->SetWorkspaceBuffer(creation_context.workspace_mgr->GetWorkspace(layer_->GetWorkspaceSize()));
}

Status GatedDeltaNetAttention::Forward(std::vector<Tensor>& hidden_buffer_tensors_0,
                                       std::vector<Tensor>& reduce_buffer_tensors,
                                       ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                                       Qwen35FlashAttentionMeta& flash) {
  const Tensor& hidden = hidden_buffer_tensors_0[0];
  const int num_tokens = static_cast<int>(hidden.shape[0]);
  KLLM_CHECK_WITH_INFO(num_tokens <= max_step_token_num_,
                       fmt::format("GDN num_tokens {} exceeds max_step_token_num {}.", num_tokens,
                                   max_step_token_num_));

  // 首个 GDN 层 restore、末个 GDN 层 publish（其余层不触发）：restore 须早于任何层读 state，publish 须晚于写完。
  Stream& snapshot_stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
  const int gdn_layer_idx = shared.block_layout != nullptr ? shared.block_layout->GdnLayerIndexOf(layer_idx_) : -1;
  if (gdn_layer_idx == 0) {
    InvokeGdnSnapshotCopyFor(shared, /*restore=*/true, snapshot_stream);
  }

  // 投影输出切在 hidden_buffer_1 上（单块连续布局，从 0 起）。每 token 宽度
  // conv_dim+value_dim+2HV 由 inter_size_per_tp*2 撑大的 hidden_buffer 容量覆盖。
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
  Tensor& hidden1 = hidden_buffer_tensors_1[0];
  proj_ws_ = hidden1.GetView({static_cast<size_t>(num_tokens),
                              static_cast<size_t>(conv_dim_) + static_cast<size_t>(value_dim_) +
                                  static_cast<size_t>(2) * static_cast<size_t>(num_value_heads_)},
                             0);

  // 投影输出视图（按 num_tokens 切）。
  Tensor mixed_qkv = proj_ws_.GetView({static_cast<size_t>(num_tokens), static_cast<size_t>(conv_dim_)}, 0);
  Tensor z = proj_ws_.GetView({static_cast<size_t>(num_tokens), static_cast<size_t>(value_dim_)},
                              static_cast<size_t>(num_tokens) * static_cast<size_t>(conv_dim_));
  Tensor ba = proj_ws_.GetView({static_cast<size_t>(num_tokens), static_cast<size_t>(2) * num_value_heads_},
                               static_cast<size_t>(num_tokens) *
                                   (static_cast<size_t>(conv_dim_) + static_cast<size_t>(value_dim_)));

  // 输入投影。
  STATUS_CHECK_RETURN(in_proj_qkv_->Forward(hidden, mixed_qkv));
  STATUS_CHECK_RETURN(in_proj_z_->Forward(hidden, z));
  STATUS_CHECK_RETURN(in_proj_ba_->Forward(hidden, ba));

  // ── 投影整批一次，prefill/decode 分段调 layer ──
  const int np = flash.prefill_request_count;           // prefill 请求数
  const int nd = shared.decode_request_count;           // decode 请求数
  const size_t pre_tok = static_cast<size_t>(flash.prefill_token_count);  // prefill 段边界
  const size_t total_tok = static_cast<size_t>(num_tokens);
  const size_t dec_tok = total_tok - pre_tok;           // decode 段 token 数

  // gated_o 输出 buffer：整批 [total_tok, value_dim]（module 预建，layer 只写）。
  // 切在 hidden1 的 proj_ws_ 之后（方案 B）：out_proj 读 hidden1 gated_o、写
  // hidden0/reduce——跨 buffer，无 in-place（若切在 out_target 上会与
  // out_proj 输出重叠）。
  const size_t gated_o_off = total_tok * (static_cast<size_t>(conv_dim_) + static_cast<size_t>(value_dim_) +
                                          static_cast<size_t>(2) * static_cast<size_t>(num_value_heads_));
  Tensor gated_o = hidden1.GetView({total_tok, static_cast<size_t>(value_dim_)}, gated_o_off);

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
    Tensor pre_out = gated_o.GetView({pre_tok, static_cast<size_t>(value_dim_)}, 0);
    STATUS_CHECK_RETURN(layer_->ForwardPrefill(pre, &pre_out));
  }

  if (nd > 0) {
    // decode 段：投影输出切 [pre_tok, total)，slot/spec 元数据来自 shared。
    Tensor dec_qkv = mixed_qkv.GetView({dec_tok, static_cast<size_t>(conv_dim_)}, pre_tok * conv_dim_);
    Tensor dec_z = z.GetView({dec_tok, static_cast<size_t>(value_dim_)}, pre_tok * value_dim_);
    Tensor dec_ba = ba.GetView({dec_tok, static_cast<size_t>(2 * num_value_heads_)},
                               pre_tok * (2 * num_value_heads_));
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
    Tensor dec_out = gated_o.GetView({dec_tok, static_cast<size_t>(value_dim_)}, pre_tok * value_dim_);
    STATUS_CHECK_RETURN(layer_->ForwardDecode(dec, &dec_out));
  }

  // 输出投影：读 hidden1 的 gated_o，写 hidden0（TP1）或 reduce buffer（TP>1）。
  Tensor& out_target = forwarding_context.GetModelCommunicator() ? reduce_buffer_tensors[0]
                                                                 : hidden_buffer_tensors_0[0];
  STATUS_CHECK_RETURN(out_proj_->Forward(gated_o, out_target));

  if (shared.block_layout != nullptr && gdn_layer_idx == shared.block_layout->NumLayers() - 1) {
    InvokeGdnSnapshotCopyFor(shared, /*restore=*/false, snapshot_stream);
  }
  return Status();
}

#endif  // ENABLE_CUDA

}  // namespace ksana_llm
