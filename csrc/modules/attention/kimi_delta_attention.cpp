/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/attention/kimi_delta_attention.h"

#include <fmt/core.h>

#include <cstdint>
#include <string>
#include <vector>

#include "cache_manager/cache_layout/kda_cache_layout.h"
#include "device/device_utils.h"
#include "modules/attention/kda_snapshot_copy.h"
#ifdef ENABLE_CUDA
#  include "layers/nvidia/gdn_snapshot.h"
#endif
#include "models/base/buffer_manager.h"
#include "models/base/forwarding_context.h"
#include "models/kimi_k3/attention_meta/kimi_k3_attention_meta.h"
#include "profiler/profile_event.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/utils.h"

#ifdef ENABLE_KUNLUN
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/kda_kernel_wrapper.h"
namespace xpukernel = xpytorch::xpu::api;
#endif

namespace ksana_llm {

namespace {
// One base-aligned device buffer shared by every KDA layer. The N=6416 GEMM is correct
// at the base of an allocation; a mid-buffer offset leaves f_a NaNs, and writing the
// IPC reduce buffer makes the following allreduce come out as NaN.
Tensor& FusedAWorkspace() {
  static Tensor workspace;
  return workspace;
}

// Restore copies a snapshot block into the working row. Publish copies the working
// row back. The task row already includes the MTP version offset, so one copy moves
// the whole [conv|recurrent] block. CUDA uses the existing snapshot kernel. Kunlun
// copies the same bytes with one device-to-device transfer per task.
void InvokeKdaSnapshotCopyFor(KimiK3SharedAttentionMeta& shared, bool restore, Stream& stream) {
  auto& tasks = restore ? shared.snapshot_restore_tasks : shared.snapshot_publish_tasks;
  if (tasks.empty()) {
    return;
  }
  KLLM_CHECK_WITH_INFO(shared.snapshot_layout != nullptr && shared.swa_snapshot_base != nullptr,
                       "KDA snapshot tasks exist but the snapshot pool is not bound.");
  KDAStateLayout* snap = shared.snapshot_layout;
  const size_t block_bytes = snap->GetBlockCacheSize();
  KLLM_CHECK_WITH_INFO(static_cast<size_t>(shared.mamba_state_buffer.shape[2]) == block_bytes,
                       fmt::format("KDA snapshot geometry mismatch: working block {} vs snapshot block {}.",
                                   shared.mamba_state_buffer.shape[2], block_bytes));
#ifdef ENABLE_CUDA
  const size_t num_tasks = tasks.size();
  KLLM_CHECK_WITH_INFO(
      num_tasks <= shared.snapshot_tasks_buf.shape[0],
      fmt::format("KDA snapshot tasks {} exceed capacity {}.", num_tasks, shared.snapshot_tasks_buf.shape[0]));
  MemcpyAsync(shared.snapshot_tasks_buf.GetPtr<void>(), tasks.data(), num_tasks * sizeof(tasks[0]),
              MEMCPY_HOST_TO_DEVICE, stream);
  GdnSnapshotCopyParams params;
  params.work_base = shared.mamba_state_buffer.GetPtr<uint8_t>();
  params.snap_base = static_cast<uint8_t*>(shared.swa_snapshot_base);
  params.tasks = shared.snapshot_tasks_buf.GetPtr<int32_t>();
  params.num_tasks = static_cast<int>(num_tasks);
  params.num_layers = static_cast<int>(snap->NumKdaLayers());
  params.state_versions = 1;
  params.work_slot_stride = shared.mamba_state_buffer.shape[2];
  params.work_layer_stride = snap->LayerStride();
  params.snap_block = block_bytes;
  params.snap_layer_stride = snap->LayerStride();
  InvokeGdnSnapshotCopy(params, restore, stream.Get());
#elif defined(ENABLE_KUNLUN)
  uint8_t* work_base = shared.mamba_state_buffer.GetPtr<uint8_t>();
  uint8_t* snap_base = static_cast<uint8_t*>(shared.swa_snapshot_base);
  const int64_t work_slots = static_cast<int64_t>(shared.mamba_state_buffer.shape[0]) *
                             static_cast<int64_t>(shared.mamba_state_buffer.shape[1]);
  const size_t dropped = CopyKdaSnapshotBlocks(
      work_base, snap_base, block_bytes, work_slots, shared.swa_pool_block_num,
      reinterpret_cast<const int32_t*>(tasks.data()), tasks.size(), restore,
      [&](void* dst, const void* src, size_t bytes) { MemcpyAsync(dst, src, bytes, MEMCPY_DEVICE_TO_DEVICE, stream); });
  // 越界行既不能拷、也不能"跳过继续"：跳过等于把必需的 state 丢掉，后面会静默算错。
  KLLM_CHECK_WITH_INFO(dropped == 0,
                       fmt::format("KDA snapshot {} has {} of {} row(s) outside the pool: work_slots={}, "
                                   "swa_blocks={}, first=({}, {})",
                                   restore ? "restore" : "publish", dropped, tasks.size(), work_slots,
                                   shared.swa_pool_block_num, tasks.front().working_slot, tasks.front().swa_mem_id));
#else
  // Neither CUDA nor Kunlun: there is no snapshot copy implementation, so publish/restore are no-ops and a hit
  // would restore a state that was never written. Say so once instead of failing silently.
  static bool warned = false;
  if (!warned) {
    warned = true;
    KLLM_LOG_WARNING << "KDA state snapshot is not implemented on this backend; linear-attn prefix cache will "
                        "restore uninitialised state. Disable setting.batch_scheduler.split_fuse_token_num with "
                        "linear-attn + prefix cache on this platform.";
  }
  (void)block_bytes;
#endif
  KLLM_LOG_DEBUG << fmt::format("[KDA snapshot] {} tasks={}", restore ? "restore" : "publish", tasks.size());
}
}  // namespace

KimiDeltaAttention::KimiDeltaAttention(int layer_idx, LayerCreationContext& creation_context,
                                       ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx) {
  const auto* base_cfg = model_creation_config.attn_config.layer_info.base_cfg;
  KLLM_CHECK_WITH_INFO(base_cfg->kimi_linear != nullptr, "KimiDeltaAttention requires a non-null kimi_linear config");
  const auto& kimi_linear_config = *base_cfg->kimi_linear;
  const auto linear_backend = model_creation_config.attn_config.layer_info.quant_backend;
  const size_t attn_tp_size = creation_context.context->global->GetAttentionTensorParallelSize();

  use_full_rank_gate_ = kimi_linear_config.use_full_rank_gate;
  head_dim_ = kimi_linear_config.head_dim;
  n_local_heads_ = base_cfg->head_num / attn_tp_size;
  local_proj_size_ = n_local_heads_ * head_dim_;

  const std::string attn_prefix = fmt::format("model.layers.{}.self_attn", layer_idx);
  const std::string fused_a_name = attn_prefix + ".fused_qkvbfg_a_proj.weight";
  const std::string f_b_name = attn_prefix + ".f_b_proj.weight";
  const std::string g_b_name = attn_prefix + ".g_b_proj.weight";
  // Capability gate first, like xsglang's glm5_next.py:468-490 in structure: the
  // layout must be legal before the switch is consulted. The inputs differ from
  // xsglang: there is no per-weight quantisation query here, the gate layout must
  // not be full-rank, and fused_qkvbfg_a_proj is created by the loader while
  // packing (glm5_next_weight_loader.cpp), so its ContainsWeight result follows
  // the pack env rather than the checkpoint. f_b/g/b are real checkpoint entries.
  // KSANA_KDA_FUSED_A is then ANDed on top, so it can only turn the layout off.
  const bool fused_a_capable = !use_full_rank_gate_ &&
                               creation_context.base_weight->ContainsWeight(fused_a_name) &&
                               creation_context.base_weight->ContainsWeight(f_b_name) &&
                               creation_context.base_weight->ContainsWeight(g_b_name);
  const bool fused_a_opted_in = IsEnvEnabled("KSANA_KDA_FUSED_A");
  use_fused_qkvbfg_ = KdaFusedLayoutEnabled(fused_a_capable, fused_a_opted_in);
  // Log the chosen layout unconditionally on rank 0, like xsglang's
  // log_info_on_rank0, so the arm actually in use is visible in the server log.
  if (creation_context.rank == 0) {
    static bool layout_logged = false;
    if (!layout_logged) {
      layout_logged = true;
      KLLM_LOG_INFO << "KDA projection layout: "
                    << (use_fused_qkvbfg_ ? "full" : (fused_a_capable ? "split (opt-in off)" : "split (no capability)"))
                    << " (KSANA_KDA_FUSED_A=" << (fused_a_opted_in ? 1 : 0)
                    << ", capable=" << (fused_a_capable ? 1 : 0) << ")";
    }
  }
  if (use_fused_qkvbfg_) {
    fused_qkvbfg_a_proj_ = std::make_unique<Linear>(fused_a_name, creation_context, linear_backend);
    f_b_proj_ = std::make_unique<Linear>(f_b_name, creation_context, linear_backend);
    g_b_proj_ = std::make_unique<Linear>(g_b_name, creation_context, linear_backend);
    static bool logged = false;
    if (!logged) {
      KLLM_LOG_INFO << "KDA projections use the xsglang full-fusion GEMM";
      logged = true;
    }
    if (FusedAWorkspace().GetElementNumber() == 0) {
      const size_t n_fused = 3 * local_proj_size_ + n_local_heads_ + 2 * head_dim_;
      const size_t max_m = std::max<size_t>(creation_context.runtime_config.max_step_token_num, 1);
      Stream& alloc_stream = creation_context.context->device->GetMemoryManageStream();
      FusedAWorkspace() =
          Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_BF16, {max_m, n_fused}, nullptr, &alloc_stream);
    }
  } else if (use_full_rank_gate_) {
    fused_qkvg_proj_ =
        std::make_unique<Linear>(attn_prefix + ".fused_qkvg_proj.weight", creation_context, linear_backend);
    f_a_proj_ = std::make_unique<Linear>(attn_prefix + ".f_a_proj.weight", creation_context, linear_backend);
    f_b_proj_ = std::make_unique<Linear>(attn_prefix + ".f_b_proj.weight", creation_context, linear_backend);
    b_proj_ = std::make_unique<Linear>(attn_prefix + ".b_proj.weight", creation_context, linear_backend);
  } else {
    fused_qkv_proj_ =
        std::make_unique<Linear>(attn_prefix + ".fused_qkv_proj.weight", creation_context, linear_backend);
    g_a_proj_ = std::make_unique<Linear>(attn_prefix + ".g_a_proj.weight", creation_context, linear_backend);
    g_b_proj_ = std::make_unique<Linear>(attn_prefix + ".g_b_proj.weight", creation_context, linear_backend);
    f_a_proj_ = std::make_unique<Linear>(attn_prefix + ".f_a_proj.weight", creation_context, linear_backend);
    f_b_proj_ = std::make_unique<Linear>(attn_prefix + ".f_b_proj.weight", creation_context, linear_backend);
    b_proj_ = std::make_unique<Linear>(attn_prefix + ".b_proj.weight", creation_context, linear_backend);
  }
  o_proj_ = std::make_unique<Linear>(attn_prefix + ".o_proj.weight", creation_context, linear_backend);
#ifdef ENABLE_KUNLUN
  if (f_b_proj_) f_b_proj_->DisableFastBfp16Fc();
  if (g_b_proj_) g_b_proj_->DisableFastBfp16Fc();
  if (f_a_proj_) f_a_proj_->DisableFastBfp16Fc();
  if (g_a_proj_) g_a_proj_->DisableFastBfp16Fc();
#endif

  conv_weight_ = creation_context.base_weight->GetModelWeights(attn_prefix + ".qkv_conv1d.weight");
  a_log_ = creation_context.base_weight->GetModelWeights(attn_prefix + ".A_log");
  dt_bias_ = creation_context.base_weight->GetModelWeights(attn_prefix + ".dt_bias");
  output_norm_weight_ = creation_context.base_weight->GetModelWeights(attn_prefix + ".o_norm.weight");
  common_inputs_.conv_weight = &conv_weight_;
  common_inputs_.a_log = &a_log_;
  common_inputs_.dt_bias = &dt_bias_;
  common_inputs_.norm_weight = &output_norm_weight_;

  // KDA 序号 = 本层之前（节点窗口内）的 KDA 层数。本模块只为 KDA 层构造，故 layer_idx 本身是 KDA 层。
  for (int l = creation_context.pipeline_config.lower_layer_idx; l < layer_idx; ++l) {
    if (kimi_linear_config.IsKdaLayer(l)) {
      ++kda_layer_idx_;
    }
  }

  kda_attention_layer_ = std::make_unique<KdaAttentionLayer>();
  std::vector<std::any> kda_params;
  kda_params.emplace_back(KdaAttentionLayerParameters{.num_heads = static_cast<uint32_t>(n_local_heads_),
                                                      .head_dim = static_cast<uint32_t>(head_dim_),
                                                      .gate_lower_bound = kimi_linear_config.gate_lower_bound,
                                                      .norm_eps = base_cfg->layernorm_eps});
  STATUS_CHECK_FAILURE(kda_attention_layer_->Init(kda_params, creation_context.runtime_config, creation_context.context,
                                                  creation_context.rank));
  STATUS_CHECK_FAILURE(kda_attention_layer_->SetWorkspaceBuffer(
      creation_context.workspace_mgr->GetWorkspace(kda_attention_layer_->GetWorkspaceSize())));
}

Status KimiDeltaAttention::ProjectFused(const Tensor& hidden, Tensor& hidden0, Tensor& hidden1, size_t num_tokens,
                                        Tensor& qkv, Tensor& beta, Tensor& forget_gate,
                                        Tensor& output_gate, Tensor& core_output,
                                        ForwardingContext& forwarding_context) {
  const size_t qkv_cols = 3 * local_proj_size_;
  const size_t beta_cols = n_local_heads_;
  const size_t n_fused = qkv_cols + beta_cols + 2 * head_dim_;
  const size_t gate_cols = local_proj_size_;
#ifndef ENABLE_KUNLUN
  const size_t elem = GetTypeSize(hidden.dtype);
#endif
  const size_t qkv_offset = num_tokens * n_local_heads_;
  const size_t gate_offset = qkv_offset + num_tokens * qkv_cols;
  const size_t scratch_offset = qkv_offset + num_tokens * 4 * local_proj_size_;

  const size_t n_out = FusedAWorkspace().shape.size() == 2 ? FusedAWorkspace().shape[1] : n_fused;
  Tensor fused = FusedAWorkspace().GetView({num_tokens, n_out}, 0);
  Stream& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
  // beta is 0, so the GEMM overwrites [tokens, 6416]. xsglang does not clear
  // this buffer; the old memset was ~9 GB/s and dominated the KDA projection.
  STATUS_CHECK_RETURN(fused_qkvbfg_a_proj_->Forward(hidden, fused));
  const size_t src_cols = fused.shape.size() == 2 ? fused.shape[1] : n_fused;

  output_gate = hidden1.GetView({num_tokens, n_local_heads_, head_dim_}, gate_offset);
  Tensor f_a;
  Tensor g_a;
#ifdef ENABLE_KUNLUN
  // One token keeps each band contiguous inside the fused row, so qkv, beta and
  // the two gate vectors are read in place. A longer row is strided; conv and
  // the gate GEMMs still need a packed copy.
  if (num_tokens == 1) {
    qkv = fused.GetView({1, qkv_cols}, 0);
    beta = fused.GetView({1, beta_cols}, qkv_cols);
    f_a = fused.GetView({1, head_dim_}, qkv_cols + beta_cols);
    g_a = fused.GetView({1, head_dim_}, qkv_cols + beta_cols + head_dim_);
  } else if (num_tokens <= 16) {
    qkv = hidden1.GetView({num_tokens, qkv_cols}, qkv_offset);
    beta = hidden1.GetView({num_tokens, beta_cols}, 0);
    f_a = hidden1.GetView({num_tokens, head_dim_}, scratch_offset);
    g_a = hidden1.GetView({num_tokens, head_dim_}, scratch_offset + num_tokens * head_dim_);
    const int ret = XpuKdaSplitFusedA(
        fused.GetPtr<bfloat16>(), qkv.GetPtr<bfloat16>(), beta.GetPtr<bfloat16>(), f_a.GetPtr<bfloat16>(),
        g_a.GetPtr<bfloat16>(), static_cast<int64_t>(num_tokens), static_cast<int64_t>(src_cols),
        static_cast<int64_t>(qkv_cols), static_cast<int64_t>(beta_cols), static_cast<int64_t>(head_dim_),
        stream.Get());
    if (ret != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun fused-A column split failed");
    }
  } else {
    qkv = hidden1.GetView({num_tokens, qkv_cols}, qkv_offset);
    beta = hidden1.GetView({num_tokens, beta_cols}, 0);
    f_a = hidden1.GetView({num_tokens, head_dim_}, scratch_offset);
    g_a = hidden1.GetView({num_tokens, head_dim_}, scratch_offset + num_tokens * head_dim_);
    auto* xpu_ctx = static_cast<xpukernel::Context*>(
        forwarding_context.GetContext()->device->ext->GetXpuKernelContext(stream.Get()));
    auto copy_cols = [&](size_t col, size_t cols, void* dst) -> Status {
      const int ret = XpuCopy2d<bfloat16>(xpu_ctx, fused.GetPtr<bfloat16>() + col, static_cast<bfloat16*>(dst),
                                          static_cast<int64_t>(num_tokens), static_cast<int64_t>(src_cols),
                                          static_cast<int64_t>(cols), static_cast<int64_t>(cols));
      if (ret != 0) {
        return Status(RET_RUNTIME_FAILED, "Kunlun fused-A column split failed");
      }
      return Status();
    };
    STATUS_CHECK_RETURN(copy_cols(0, qkv_cols, qkv.GetPtr<void>()));
    STATUS_CHECK_RETURN(copy_cols(qkv_cols, beta_cols, beta.GetPtr<void>()));
    STATUS_CHECK_RETURN(copy_cols(qkv_cols + beta_cols, head_dim_, f_a.GetPtr<void>()));
    STATUS_CHECK_RETURN(copy_cols(qkv_cols + beta_cols + head_dim_, head_dim_, g_a.GetPtr<void>()));
  }
#else
  qkv = hidden1.GetView({num_tokens, qkv_cols}, qkv_offset);
  beta = hidden1.GetView({num_tokens, beta_cols}, 0);
  f_a = hidden1.GetView({num_tokens, head_dim_}, scratch_offset);
  g_a = hidden1.GetView({num_tokens, head_dim_}, scratch_offset + num_tokens * head_dim_);
  auto copy_cols = [&](size_t col, size_t cols, void* dst) {
    Memcpy2DAsync(dst, cols * elem, static_cast<char*>(fused.GetPtr<void>()) + col * elem, src_cols * elem,
                  cols * elem, num_tokens, MEMCPY_DEVICE_TO_DEVICE, stream);
  };
  copy_cols(0, qkv_cols, qkv.GetPtr<void>());
  copy_cols(qkv_cols, beta_cols, beta.GetPtr<void>());
  copy_cols(qkv_cols + beta_cols, head_dim_, f_a.GetPtr<void>());
  copy_cols(qkv_cols + beta_cols + head_dim_, head_dim_, g_a.GetPtr<void>());
#endif

  forget_gate = hidden0.GetView({num_tokens, n_local_heads_, head_dim_}, 0);
  core_output = hidden0.GetView({num_tokens, n_local_heads_, head_dim_}, num_tokens * gate_cols);
  STATUS_CHECK_RETURN(f_b_proj_->Forward(f_a, forget_gate));
  STATUS_CHECK_RETURN(g_b_proj_->Forward(g_a, output_gate));
  return Status();
}

Status KimiDeltaAttention::Forward(std::vector<Tensor>& hidden_buffer_tensors_0,
                                   std::vector<Tensor>& reduce_buffer_tensors, ForwardingContext& forwarding_context) {
  const auto model_input = forwarding_context.GetModelInput();
  const Tensor& hidden = hidden_buffer_tensors_0[0];  // [T, hidden_size]
  const size_t num_tokens = hidden.shape[0];

  PROFILE_EVENT_SCOPE(kda_forward, fmt::format("kda_layer_{}_tokens_{}", layer_idx_, num_tokens),
                      forwarding_context.GetCurrentRank());

  auto& shared_meta = static_cast<KimiK3SharedAttentionMeta&>(*model_input->shared_attention_meta);
  const int64_t* mamba_meta = shared_meta.layer_mamba_kv_cache_ptr_tensor.GetPtr<int64_t>();
  void* const* layer_ptrs = shared_meta.layer_mamba_kv_cache_ptr_tensor.GetPtr<void*>() + 1;
  const size_t state_group_size = shared_meta.mamba_state_buffer.shape[1];
  const size_t state_block_size = shared_meta.mamba_state_buffer.shape[2];

  // Restore before any KDA layer reads the working state. Publish stays at the
  // last layer, after Kunlun's deferred verify commit.
  Stream& snapshot_stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
  if (kda_layer_idx_ == 0) {
    InvokeKdaSnapshotCopyFor(shared_meta, /*restore=*/true, snapshot_stream);
  }
#ifdef ENABLE_KUNLUN
  {
    const KimiK3PagedAttentionMeta* verify_meta = nullptr;
    size_t verify_buckets = 0;
    for (const auto& page_meta_base : model_input->page_metas) {
      const auto* pm = dynamic_cast<const KimiK3PagedAttentionMeta*>(page_meta_base.get());
      if (pm != nullptr && pm->q_seq_len > 1) {
        verify_meta = pm;
        ++verify_buckets;
      }
    }
    if (verify_buckets == 1 && verify_meta != nullptr) {
      const int conv_stride = static_cast<int>(state_block_size / sizeof(bfloat16));
      kda_attention_layer_->PrefetchVerifyConvState(layer_ptrs[2 * layer_idx_], conv_stride,
                                                    &verify_meta->state_indices_tensor, verify_meta->q_seq_len,
                                                    state_group_size, snapshot_stream.Get());
    }
  }
#endif

  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
  Tensor& hidden1 = hidden_buffer_tensors_1[0];
  Tensor qkv;
  Tensor beta;
  Tensor output_gate;
  Tensor forget_gate;
  Tensor core_output;
  if (use_fused_qkvbfg_) {
    STATUS_CHECK_RETURN(ProjectFused(hidden, hidden_buffer_tensors_0[0], hidden1, num_tokens,
                                     qkv, beta, forget_gate, output_gate, core_output, forwarding_context));
  } else {
    const size_t qkv_offset = num_tokens * n_local_heads_;
    const size_t gate_offset = qkv_offset + num_tokens * 3 * local_proj_size_;
    const size_t scratch_offset = qkv_offset + num_tokens * 4 * local_proj_size_;
    const size_t core_offset = num_tokens * local_proj_size_;
    qkv = hidden1.GetView({num_tokens, 3 * local_proj_size_}, qkv_offset);
    beta = hidden1.GetView({num_tokens, n_local_heads_}, 0);
    output_gate = hidden1.GetView({num_tokens, n_local_heads_, head_dim_}, gate_offset);

    // b_proj: [T, hidden_size] → [T, num_heads] (hidden_buffer_1)
    STATUS_CHECK_RETURN(b_proj_->Forward(hidden, beta));
    if (use_full_rank_gate_) {
      // fused_qkvg: [T, hidden_size] → [T, 4*P] (hidden_buffer_1)
      Tensor qkvg = hidden1.GetView({num_tokens, 4 * local_proj_size_}, qkv_offset);
      STATUS_CHECK_RETURN(fused_qkvg_proj_->Forward(hidden, qkvg));
    } else {
      // fused_qkv: [T, hidden_size] → [T, 3*P] (hidden_buffer_1)
      STATUS_CHECK_RETURN(fused_qkv_proj_->Forward(hidden, qkv));
      // g_a_proj: [T, hidden_size] → [T, head_dim] (hidden_buffer_1 scratch)
      Tensor g_a = hidden1.GetView({num_tokens, head_dim_}, scratch_offset);
      STATUS_CHECK_RETURN(g_a_proj_->Forward(hidden, g_a));
      // g_b_proj: [T, head_dim] → [T, P] (hidden_buffer_1, after qkv)
      STATUS_CHECK_RETURN(g_b_proj_->Forward(g_a, output_gate));
    }

    // f_a_proj: [T, hidden_size] → [T, head_dim] (hidden_buffer_1 scratch)
    Tensor f_a = hidden1.GetView({num_tokens, head_dim_}, scratch_offset);
    STATUS_CHECK_RETURN(f_a_proj_->Forward(hidden, f_a));
    // f_b_proj: [T, head_dim] → [T, P] (hidden_buffer_0)
    forget_gate = hidden_buffer_tensors_0[0].GetView({num_tokens, n_local_heads_, head_dim_}, 0);
    STATUS_CHECK_RETURN(f_b_proj_->Forward(f_a, forget_gate));
    // core: [T, P] (hidden_buffer_0)
    core_output = hidden_buffer_tensors_0[0].GetView({num_tokens, n_local_heads_, head_dim_}, core_offset);
  }
  KdaAttentionInputs common = common_inputs_;
  common.conv_state = layer_ptrs[2 * layer_idx_];
  common.ssm_state = layer_ptrs[2 * layer_idx_ + 1];
  common.num_cache_lines = static_cast<int>(mamba_meta[0]);
  common.conv_state_slot_stride = static_cast<int>(state_block_size / GetTypeSize(TYPE_BF16));
  common.ssm_state_slot_stride = static_cast<int>(state_block_size / GetTypeSize(TYPE_FP32));

  size_t token_offset = 0;
  if (model_input->dp_context_tokens > 0) {
    auto& flash_meta = static_cast<KimiK3FlashAttentionMeta&>(*model_input->flash_meta);
    const size_t prefill_tokens = model_input->dp_context_tokens;
    const size_t num_sequences = flash_meta.state_indices_host.size();

    Tensor segment_qkv = qkv.GetView({prefill_tokens, 3 * local_proj_size_}, token_offset * 3 * local_proj_size_);
    Tensor segment_forget =
        forget_gate.GetView({prefill_tokens, n_local_heads_, head_dim_}, token_offset * local_proj_size_);
    Tensor segment_beta = beta.GetView({prefill_tokens, n_local_heads_}, token_offset * n_local_heads_);
    Tensor segment_output_gate =
        output_gate.GetView({prefill_tokens, n_local_heads_, head_dim_}, token_offset * local_proj_size_);
    Tensor segment_output =
        core_output.GetView({prefill_tokens, n_local_heads_, head_dim_}, token_offset * local_proj_size_);
    common.qkv = &segment_qkv;
    common.forget_gate = &segment_forget;
    common.beta = &segment_beta;
    common.output_gate = &segment_output_gate;
    common.state_indices = &flash_meta.state_indices_tensor;
    KdaPrefillInputs inputs;
    inputs.common = common;
    inputs.max_seq_len = flash_meta.max_extend_len_host;
    // Packed flash cu_seqlens: ModelInput::dp_prefill_q_offset_* is [B+1].
    Tensor prefill_cu_seqlens = model_input->dp_prefill_q_offset_uint64_tensor.GetView({num_sequences + 1}, 0);
    inputs.cu_seqlens = &prefill_cu_seqlens;
    inputs.chunk_indices = &flash_meta.chunk_indices_tensor;
    inputs.chunk_offsets = &flash_meta.chunk_offsets_tensor;
    inputs.has_initial_state = &flash_meta.has_initial_state_tensor;
#ifdef ENABLE_KUNLUN
    inputs.cu_host = model_input->dp_prefill_q_offset_int32_host_tensor.GetPtr<int32_t>();
    // The backing LoD also contains paged requests; use the same flash-only prefix as the device view.
    inputs.cu_host_count = prefill_cu_seqlens.shape[0];
#endif
    inputs.state_indices_host = flash_meta.state_indices_host.data();
    inputs.state_indices_host_count = flash_meta.state_indices_host.size();
    inputs.has_initial_state_host = flash_meta.has_initial_state_host.data();
    inputs.has_initial_state_host_count = flash_meta.has_initial_state_host.size();
    STATUS_CHECK_RETURN(kda_attention_layer_->ForwardPrefill(inputs, &segment_output));
    token_offset += prefill_tokens;
  }

  // Paged buckets are homogeneous by q_seq_len: one token runs ordinary decode, and more than one
  // runs the chain. A chain bucket holds target verifications when q_seq_len==S=mtp_step_num+1, and
  // short context tails otherwise; the builder tells the layer which of its rows commit immediately.
#ifdef ENABLE_KUNLUN
  bool defer_verify_publish = false;
  for (const auto& page_meta_base : model_input->page_metas) {
    if (static_cast<const KimiK3PagedAttentionMeta&>(*page_meta_base).q_seq_len > 1) {
      defer_verify_publish = true;
    }
  }
  if (defer_verify_publish) kda_attention_layer_->DeferVerifyPublish();
#endif
  for (const auto& page_meta_base : model_input->page_metas) {
    auto& page_meta = static_cast<KimiK3PagedAttentionMeta&>(*page_meta_base);
    const size_t bucket_tokens = page_meta.total_dp_input_ids_len;
    Tensor segment_qkv = qkv.GetView({bucket_tokens, 3 * local_proj_size_}, token_offset * 3 * local_proj_size_);
    Tensor segment_forget =
        forget_gate.GetView({bucket_tokens, n_local_heads_, head_dim_}, token_offset * local_proj_size_);
    Tensor segment_beta = beta.GetView({bucket_tokens, n_local_heads_}, token_offset * n_local_heads_);
    Tensor segment_output_gate =
        output_gate.GetView({bucket_tokens, n_local_heads_, head_dim_}, token_offset * local_proj_size_);
    Tensor segment_output =
        core_output.GetView({bucket_tokens, n_local_heads_, head_dim_}, token_offset * local_proj_size_);
    common.qkv = &segment_qkv;
    common.forget_gate = &segment_forget;
    common.beta = &segment_beta;
    common.output_gate = &segment_output_gate;
    common.state_indices = &page_meta.state_indices_tensor;
    if (page_meta.q_seq_len == 1) {
      KdaDecodeInputs inputs;
      inputs.common = common;
      inputs.state_indices_host =
          page_meta.state_indices_host.empty() ? nullptr : page_meta.state_indices_host.data();
      inputs.state_indices_host_count = page_meta.state_indices_host.size();
      STATUS_CHECK_RETURN(kda_attention_layer_->ForwardDecode(inputs, &segment_output));
    } else {
      KdaVerifyInputs inputs;
      inputs.common = common;
      inputs.state_group_indices = &page_meta.state_group_indices_tensor;
      inputs.cu_seqlens = &page_meta.cu_seqlens_tensor;
      inputs.tokens_per_sequence = page_meta.q_seq_len;
      inputs.state_group_size = state_group_size;
      inputs.commit_dst_indices =
          page_meta.commit_dst_indices_host.empty() ? nullptr : &page_meta.commit_dst_indices_tensor;
      inputs.state_group_base_rows_host = page_meta.state_group_base_rows_host.data();
      inputs.state_group_base_rows_host_count = page_meta.state_group_base_rows_host.size();
      inputs.commit_dst_indices_host =
          page_meta.commit_dst_indices_host.empty() ? nullptr : page_meta.commit_dst_indices_host.data();
      inputs.commit_dst_indices_host_count = page_meta.commit_dst_indices_host.size();
      STATUS_CHECK_RETURN(kda_attention_layer_->ForwardVerify(inputs, &segment_output));
    }
    token_offset += bucket_tokens;
  }
  KLLM_CHECK_WITH_INFO(token_offset == num_tokens, "KDA attention metadata does not cover all input tokens.");
  Tensor output_input = core_output;
  output_input.shape = {num_tokens, local_proj_size_};
  // o_proj: [T, P] → [T, hidden_size] (reduce_buffer or hidden_buffer_0)
  Tensor& output = forwarding_context.GetModelCommunicator() ? reduce_buffer_tensors[0] : hidden_buffer_tensors_0[0];
  STATUS_CHECK_RETURN(o_proj_->Forward(output_input, output));
#ifdef ENABLE_KUNLUN
  if (defer_verify_publish) {
    void* compute = forwarding_context.GetContext()->device->GetPrimaryComputeStream().Get();
    kda_attention_layer_->JoinDeferredVerifyPublish(compute);
  }
#endif

  // Publish after the verify commit so the snapshot is the accepted state.
  if (shared_meta.snapshot_layout != nullptr &&
      kda_layer_idx_ == static_cast<int>(shared_meta.snapshot_layout->NumKdaLayers()) - 1) {
    InvokeKdaSnapshotCopyFor(shared_meta, /*restore=*/false, snapshot_stream);
  }
  return Status();
}

}  // namespace ksana_llm
