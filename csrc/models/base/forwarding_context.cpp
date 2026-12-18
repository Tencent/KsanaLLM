/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/forwarding_context.h"

#include <algorithm>
#include <utility>

#include "models/eagle3/eagle3_draft_config.h"
// GDN 的 per-token 几何（hidden_buffer_1 申报与 module 分区共用一份公式）。
#include "modules/attention/gated_deltanet_attention.h"
#include "runtime/fast_path_controller.h"
#include "runtime/prompt_score.h"
#include "utils/singleton.h"
#ifdef ENABLE_KUNLUN
#  include "kernels/kunlun/rotary_embedding/rotary_embedding.h"
#endif

namespace ksana_llm {

void ForwardingContext::SetModelPerfTensorSaveContext(const ModelPerfTensorSaveContext& context) {
  model_perf_tensor_saver_.reset();
  if (context.enabled) {
    ModelPerfTensorSaveContext rank_context = context;
    rank_context.rank = rank_;
    model_perf_tensor_saver_ = std::make_unique<ModelPerfTensorSaver>(std::move(rank_context));
  }
}

void ForwardingContext::ClearModelPerfTensorSaveContext() { model_perf_tensor_saver_.reset(); }

void ForwardingContext::save_tensor(const Tensor& tensor, const std::string& layer_name,
                                    const std::string& tensor_name) {
  if (model_perf_tensor_saver_ != nullptr) model_perf_tensor_saver_->Save(tensor, layer_name, tensor_name);
}
// 每个线程各自记录正在构建/执行的 ModelInput 槽位。
thread_local size_t ForwardingContext::active_slot_ = kMainModelInputSlot;

size_t ComputeDecodeOnlyStepTokenNum(size_t max_batch_size, size_t max_decode_tokens_per_req,
                                     size_t attn_data_parallel_size) {
  // max_decode_tokens_per_req 已综合 MTP / PTP / generated token，公式与 schedule_config_parser:
  //   max_decode_tokens_per_req = mtp_step_num + 2 * ptp_step_num + 1
  // 一致；至少 1（保护配置异常时 buffer 不为 0）
  const size_t effective = max_decode_tokens_per_req > 0 ? max_decode_tokens_per_req : 1;
  return max_batch_size * effective * attn_data_parallel_size;
}

size_t SelectEffectiveStepTokenNum(const RuntimeConfig& runtime_config,
                                   const BatchSchedulerConfig& batch_scheduler_config) {
  if (runtime_config.is_decode_only) {
    return ComputeDecodeOnlyStepTokenNum(runtime_config.max_batch_size,
                                         batch_scheduler_config.max_decode_tokens_per_req,
                                         runtime_config.parallel_basic_config.attn_data_parallel_size);
  }
  return runtime_config.max_step_token_num;
}

std::string FormatDecodeOnlyShrinkLog(const RuntimeConfig& runtime_config,
                                      const BatchSchedulerConfig& batch_scheduler_config, size_t effective_token_num) {
  return fmt::format(
      "ForwardingBuffers::Init decode-only: shrink token_num {} -> {} "
      "(max_batch_size={}, max_decode_tokens_per_req={} [mtp={}, ptp={}], attn_dp={})",
      runtime_config.max_step_token_num, effective_token_num, runtime_config.max_batch_size,
      batch_scheduler_config.max_decode_tokens_per_req, batch_scheduler_config.mtp_step_num,
      batch_scheduler_config.ptp_step_num, runtime_config.parallel_basic_config.attn_data_parallel_size);
}

size_t AttentionDpGroupCount(size_t tensor_para_size, size_t attn_tensor_parallel_size) {
  // 与 ModelInput::attn_dp_group_size_ 的定义保持一致（model_input.cpp:
  //   route_dp_size = max(1, tp / route_group_width)，add-card 下 route_group_width = tp / cp）。
  // 这里入参直接给 attn_tp 而不是 attn_data_parallel_size：add-card CP 时
  // attn_tensor_parallel_size 仍是 tp（KV block allocator 要保持节点级单组），
  // 而请求路由组数实际是 cp；两者只有非 add-card 时才相等。
  if (attn_tensor_parallel_size == 0) {
    KLLM_LOG_WARNING << "AttentionDpGroupCount: attn_tensor_parallel_size == 0 (tp=" << tensor_para_size
                     << "); falling back to 1 DP group";
    return 1;
  }
  if (tensor_para_size >= attn_tensor_parallel_size && tensor_para_size % attn_tensor_parallel_size != 0) {
    KLLM_LOG_WARNING << "AttentionDpGroupCount: tensor_para_size (" << tensor_para_size
                     << ") is not divisible by attn_tensor_parallel_size (" << attn_tensor_parallel_size
                     << "); integer division yields " << (tensor_para_size / attn_tensor_parallel_size) << " DP groups";
  }
  return std::max<size_t>(1, tensor_para_size / attn_tensor_parallel_size);
}

size_t ComputeDpReduceBufferElements(size_t max_token_num, size_t hidden_units, size_t tensor_para_size,
                                     size_t attn_tensor_parallel_size) {
  if (AttentionDpGroupCount(tensor_para_size, attn_tensor_parallel_size) <= 1) {
    return 0;
  }
  // `+ tensor_para_size` 是 TokenParallelAllGather 的按 TP 向上取整余量，
  // 与 shared_buffer_size 的公式同一口径（见 CalculateBuffersShape 的注释）。
  return (max_token_num + tensor_para_size) * hidden_units;
}

void ForwardingBuffers::CalculateBuffersShape(std::shared_ptr<Context> context, const size_t batch_size,
                                              const size_t max_token_num, const DataType& weight_type,
                                              bool include_logits_workspace) {
  auto env = Singleton<Environment>::GetInstance();
  const size_t tensor_para_size = runtime_config.parallel_basic_config.tensor_parallel_size;
  const size_t head_num = base_cfg->head_num;
  const size_t size_per_head = base_cfg->size_per_head;
  const size_t hidden_units = base_cfg->hidden_units;
  const size_t head_num_per_tp = head_num / runtime_config.parallel_basic_config.attn_tensor_parallel_size;
  const size_t num_kv_heads_per_tp =
      DivRoundUp(base_cfg->num_key_value_heads, runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  size_t vocab_size_pad = DivRoundUp(base_cfg->vocab_size, tensor_para_size) * tensor_para_size;

  BatchSchedulerConfig batch_scheduler_config;
  env->GetBatchSchedulerConfig(batch_scheduler_config);
  const size_t max_logits_tokens = batch_size * batch_scheduler_config.max_decode_tokens_per_req;
  const bool enable_dspark = base_cfg->dspark && base_cfg->dspark->dspark_block_size > 0;
  const bool enable_mtp = (batch_scheduler_config.mtp_step_num > 0 && !enable_dspark);

  size_t inter_size_per_tp = base_cfg->inter_size;
  if (!runtime_config.enable_full_shared_expert) {
    inter_size_per_tp /= tensor_para_size;
  }
  if (base_cfg->moe != nullptr && base_cfg->moe->num_shared_experts > 0) {
    size_t shared = base_cfg->moe->shared_expert_inter_size;
    if (!runtime_config.enable_full_shared_expert) {
      // When enable_full_shared_expert is enabled, each GPU stores the complete shared experts without tensor
      // parallelism sharding across devices.
      shared /= tensor_para_size;
    }
    inter_size_per_tp = std::max(inter_size_per_tp, shared);
  }
  KLLM_LOG_DEBUG << fmt::format("inter_size_per_tp = {}", inter_size_per_tp);

  // inter_size_per_tp * 2 is used for the output of the fused gate_proj and up_proj in mlp
  const size_t qkv_head_num = base_cfg->mla != nullptr ? head_num_per_tp : head_num_per_tp + 2 * num_kv_heads_per_tp;
  size_t max_dim = std::max({qkv_head_num * size_per_head, hidden_units * (base_cfg->mhc ? base_cfg->mhc->hc_mult : 1),
                             hidden_units * (base_cfg->dspark ? base_cfg->dspark->dspark_target_layer_ids.size() : 0),
                             inter_size_per_tp * 2});
  // GDN（linear attention）module 的 workspace 也切在 hidden_buffer_1 上，且每 token 比
  // inter*2 宽。**per-token 几何只在 GatedDeltaNetAttention 那边定义一份**
  // （GdnHiddenBufferElemsPerToken），这里直接调用 —— module 的分区与这里的申报必须同源，
  // 否则 module 侧多切一块 scratch 就是 hidden_buffer_1 越界，且只在特定 T 下暴露。
  // batch shared（intra-batch prefix dedup）激活时 core 按 full 跑、投影输出留在 dedup，
  // 两块（外加 full/dedup 两份 gated_o）必须同时驻留 ⇒ 需求翻倍。用 2 倍上界是安全的：
  // dedup_tokens <= num_tokens。
  if (base_cfg->gdn != nullptr) {
    const auto gdn_dims =
        GdnHiddenBufferDimsFor(*base_cfg->gdn, runtime_config.parallel_basic_config.attn_tensor_parallel_size);
    max_dim = std::max(max_dim, GdnHiddenBufferElemsPerToken(gdn_dims, runtime_config.enable_batch_shared));
  }
  // 2 is for concatenate of embedding_norm and hidden norm in mtp
  // TODO(yancyliu): extract mtp_concat_hidden_size to a configurable constant.
  const size_t mtp_concat_hidden_size = (enable_mtp && context->global->IsSamplingNode()) ? hidden_units * 2 : 0;
  size_t all_to_all_hidden_size = 0;
  if (runtime_config.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_LOW_LATENCY) {
    // Use deepep_low_latency_max_tokens to limit buffer sizing instead of max_step_token_num.
    // shared_buffer = max_token_num * shared_buffer_unit_size, so we scale all_to_all_hidden_size
    // so that: max_token_num * all_to_all_hidden_size >=
    //   local_num_experts * expert_world_size * ll_tokens * max(hidden, inter*2)
    size_t ll_tokens = runtime_config.deepep_low_latency_max_tokens > 0 ? runtime_config.deepep_low_latency_max_tokens
                                                                        : runtime_config.max_step_token_num;
    ExpertParallelConfig expert_parallel_config;
    env->GetExpertParallelConfig(expert_parallel_config);
    size_t local_num_experts = expert_parallel_config.local_num_experts;
    size_t expert_world_size = runtime_config.parallel_basic_config.expert_world_size;
    all_to_all_hidden_size =
        (local_num_experts * expert_world_size * ll_tokens * std::max(hidden_units, inter_size_per_tp * 2) +
         max_token_num - 1) /
        max_token_num;
  } else if (runtime_config.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_NORMAL) {
    all_to_all_hidden_size =
        runtime_config.parallel_basic_config.expert_world_size * std::max(hidden_units, inter_size_per_tp * 2);
  }
  size_t shared_buffer_unit_size =
      std::max({inter_size_per_tp, hidden_units * (base_cfg->mhc ? base_cfg->mhc->hc_mult : 1), mtp_concat_hidden_size,
                all_to_all_hidden_size});

  size_t mla_hidden_buffer_size = 0;
  if (base_cfg->mla != nullptr && base_cfg->dsv4_attn == nullptr) {
    const size_t qk_nope_head_dim = base_cfg->mla->qk_nope_head_dim;
    const size_t qk_rope_head_dim = base_cfg->mla->qk_rope_head_dim;
    const size_t v_head_dim = base_cfg->mla->v_head_dim;
    const size_t kv_lora_rank = base_cfg->mla->kv_lora_rank;

    // For buffer reuse of MlaFlashAtten, see MlaAttenVarlen for details.
    // max (q, k, v)
    const size_t mla_flash_attn_size = std::max((qk_nope_head_dim + qk_rope_head_dim), (v_head_dim));
    // shared_buffer is also used to store one of q,k,v
    shared_buffer_unit_size = std::max(shared_buffer_unit_size, head_num_per_tp * mla_flash_attn_size);
    size_t mla_max_dim = std::max(max_dim, head_num_per_tp * mla_flash_attn_size);
    if (base_cfg->dsa != nullptr) {
      // DeepSeek Sparse MLA applies weight absorption to both prefill and decode tokens
      mla_max_dim = std::max(mla_max_dim, head_num_per_tp * (kv_lora_rank + qk_rope_head_dim));
      shared_buffer_unit_size = std::max(shared_buffer_unit_size, head_num_per_tp * kv_lora_rank);
    }
#ifdef ENABLE_KUNLUN
    // Kunlun uses kv_b_proj_combined_ which concatenates kv_b_nope_proj and v_head_proj output:
    // shape = [tokens, head_num_per_tp * (qk_nope_head_dim + v_head_dim)]
    mla_max_dim = std::max(mla_max_dim, head_num_per_tp * (qk_nope_head_dim + v_head_dim));
#endif
    // For buffer reuse of MlaPageAtten, see MlaPagedAttention for details.
    // [absorb_q_nope][absorb_q_rope][quant_absorb_q_nope][quant_absorb_q_rope][flash_mla_workspace]
    const size_t mla_page_attn_size = head_num_per_tp * (kv_lora_rank + qk_rope_head_dim) * 2;
    vocab_size_pad = std::max(vocab_size_pad, mla_page_attn_size);

    const size_t token_num_per_dp = max_token_num;
    mla_hidden_buffer_size = token_num_per_dp * mla_max_dim;

    KLLM_LOG_INFO << fmt::format(
        "head_num_per_tp = {}, qk_nope_head_dim = {}, qk_rope_head_dim = {}, v_head_dim = {}, kv_lora_rank = {}, "
        "mla_page_attn_size = {}, vocab_size_pad = {}, max_dim = {}, mla_flash_attn_size = {}, mla_max_dim={}, "
        "mla_hidden_buffer_size = {}",
        head_num_per_tp, qk_nope_head_dim, qk_rope_head_dim, v_head_dim, kv_lora_rank, mla_page_attn_size,
        vocab_size_pad, max_dim, mla_flash_attn_size, mla_max_dim, mla_hidden_buffer_size);
  }

  const size_t logits_workspace_size = include_logits_workspace ? max_logits_tokens * vocab_size_pad : 0;
  size_t hidden_buffer_size =
      std::max(std::max(logits_workspace_size, max_token_num * max_dim), mla_hidden_buffer_size);
  if (enable_dspark) {
    hidden_buffer_size = std::max(batch_size * vocab_size_pad, hidden_buffer_size);  // for DSpark logits bias
  }
  // `shared_buffer_` is shared by `gated_buffer_`, `reduce_buffer_` and `paged_buffer_`.
  // +tensor_para_size: AllGather chunks round up to a multiple of TP, so the recv buffer can
  // need up to TP-1 tokens beyond max_token_num (reachable under token-parallel MoE).
  const size_t shared_buffer_size = (max_token_num + tensor_para_size) * shared_buffer_unit_size;
  if (runtime_config.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_NORMAL ||
      runtime_config.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_LOW_LATENCY) {
    hidden_buffer_size = std::max(hidden_buffer_size, shared_buffer_size);
  }
  KLLM_LOG_INFO << "max_batch_size=" << batch_size << ", vocab_size_pad=" << vocab_size_pad
                << ", max_token_num=" << max_token_num << ", max_dim=" << max_dim << ", hidden_units=" << hidden_units
                << ", inter_size_per_tp=" << inter_size_per_tp << ", hidden_buffer_size=" << hidden_buffer_size
                << ", shared_buffer_size=" << shared_buffer_size;
  // attention-DP 的 per-rank 归约中转:shared_buffer 是 multicast/IPC 跨 TP 共享的,
  // 各 DP 组往里 memset/写自己的行会互相踩,所以必须单独一块设备内存。
  // 目前只有 DeepSeek-V4.1 消费该 buffer（DeepSeekV41DecoderLayer::Forward），其他模型不分配，
  // 避免在非 V4.1 的 ADP 模型上白占显存。
  const bool dsv41_needs_dp_reduce = base_cfg->dsv41_attn != nullptr;
  const size_t dp_reduce_buffer_size =
      dsv41_needs_dp_reduce
          ? ComputeDpReduceBufferElements(max_token_num, hidden_units, tensor_para_size,
                                          runtime_config.parallel_basic_config.attn_tensor_parallel_size)
          : 0;
  buffers_shape_map = {{"hidden_buffer_0", {hidden_buffer_size}},
                       {"hidden_buffer_1", {hidden_buffer_size}},
                       {"shared_buffer", {shared_buffer_size}},
                       {"dp_reduce_buffer", {dp_reduce_buffer_size}}};

  // TODO(robertyuan): This buffer is too large
  if (base_cfg->mla != nullptr) {
    buffers_shape_map["kv_cache_buffer"] = {0};
  } else {
    const size_t max_seq_len = runtime_config.max_seq_len;  // max seq len for one request
    const size_t block_token_num = runtime_config.attn_backend_config.block_token_num;

    // Whether to use FlashInfer for the decode stage.
    if (runtime_config.attn_backend_config.use_flashinfer_for_decode) {
      // FlashInfer workspace buffer layout (elements, dtype: int32_t):
      // - kv_last_page_len: [batch_size]
      // - kv_indptr:        [batch_size + 1]
      // - qo_indptr:        [batch_size + 1]
      // - kv_indices:       [sum of actual blocks, upper bound: batch_size * max_blocks_per_seq]
      // Total (upper bound): batch_size + (batch_size + 1) + (batch_size + 1) + batch_size * max_blocks_per_seq
      //                    = batch_size * (3 + max_blocks_per_seq) + 2
      const size_t max_blocks_per_seq = (max_seq_len + block_token_num - 1) / block_token_num;
      buffers_shape_map["kv_cache_buffer"] = {batch_size * (3 + max_blocks_per_seq) + 2};
    } else {
      // PagedAttention V2 workspace buffer layout:
      // - exp_sums:   [batch_size, num_heads_per_tp, max_num_partitions] (dtype: float)
      // - max_logits: [batch_size, num_heads_per_tp, max_num_partitions] (dtype: float)
      // - tmp_out:    [batch_size, num_heads_per_tp, max_num_partitions, head_size] (dtype: SCALAR_T)
      // Total = batch_size * num_heads_per_tp * max_num_partitions * (num_heads_per_tp + 2)
      // - Since CreateBuffer only supports a single dtype, unifying the type as float for calculation.
      constexpr size_t kPagedAttentionPartitionSize = 512;
      const size_t max_num_partitions = (max_seq_len + kPagedAttentionPartitionSize - 1) / kPagedAttentionPartitionSize;
      buffers_shape_map["kv_cache_buffer"] = {batch_size, max_num_partitions, head_num_per_tp, size_per_head + 2};
    }
  }

  buffers_shape_map["prefix_residual_buffer"] = {
      (base_cfg->attn_res && base_cfg->attn_res->attn_res_block_size > 0) ? max_token_num * base_cfg->hidden_units : 0};

  // attn_output_gate 的 gate_proj 输出，跨层共享一份。不适用时给 0，保证 buffer 始终存在。
  const size_t attn_gate_dim =
      (base_cfg->use_linear_attn && base_cfg->gdn != nullptr && base_cfg->gdn->attn_output_gate)
          ? head_num_per_tp * size_per_head
          : 0;
  buffers_shape_map["attn_gate_buffer"] = {max_token_num, attn_gate_dim};
}

void ForwardingBuffers::Init(std::shared_ptr<Context> context, const int rank, const RuntimeConfig& runtime_config,
                             BufferManager* const buffer_mgr) {
  InitWithConfig(std::move(context), rank, runtime_config, *Singleton<Environment>::GetInstance()->GetBaseModelConfig(),
                 buffer_mgr, "",
                 /*include_logits_workspace=*/true);
}

void ForwardingBuffers::InitStandalone(std::shared_ptr<Context> context, const int rank,
                                       const RuntimeConfig& runtime_config, const BaseModelConfig& base_config,
                                       BufferManager* const buffer_mgr, const std::string& buffer_prefix) {
  InitWithConfig(std::move(context), rank, runtime_config, base_config, buffer_mgr, buffer_prefix,
                 /*include_logits_workspace=*/false);
}

void ForwardingBuffers::InitWithConfig(std::shared_ptr<Context> context, const int rank,
                                       const RuntimeConfig& runtime_config, const BaseModelConfig& base_config,
                                       BufferManager* const buffer_mgr, const std::string& buffer_prefix,
                                       bool include_logits_workspace) {
  base_cfg = &base_config;
  this->runtime_config = runtime_config;
  const DataType weight_type = base_cfg->weight_data_type;
  // LCOV_EXCL_START - Singleton fetch requires full Environment init, covered by integration.
  BatchSchedulerConfig batch_scheduler_config;
  Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_scheduler_config);
  // LCOV_EXCL_STOP
  const size_t effective_token_num = SelectEffectiveStepTokenNum(runtime_config, batch_scheduler_config);
  if (runtime_config.is_decode_only) {
    KLLM_LOG_INFO << FormatDecodeOnlyShrinkLog(runtime_config, batch_scheduler_config, effective_token_num);
  }
  CalculateBuffersShape(context, runtime_config.max_batch_size, effective_token_num, weight_type,
                        include_logits_workspace);

  Stream* const stream = &(context->device->GetMemoryManageStream());

  // NOTE(karlluo): all create tensor used dynamic memory pool
  hidden_buffer_0 =
      buffer_mgr->CreateBufferTensor(buffer_prefix + "hidden_buffer_0", buffers_shape_map["hidden_buffer_0"],
                                     weight_type, MemoryLocation::LOCATION_DEVICE, stream);
  hidden_buffer_1 =
      buffer_mgr->CreateBufferTensor(buffer_prefix + "hidden_buffer_1", buffers_shape_map["hidden_buffer_1"],
                                     weight_type, MemoryLocation::LOCATION_DEVICE, stream);
  // When using multicast, place shared_buffer (used for allreduce) at the multicast address
  shared_buffer = buffer_mgr->CreateBufferTensor(
      buffer_prefix + "shared_buffer", buffers_shape_map["shared_buffer"], weight_type,
      context->device->ext->IsMulticastSupported() ? MemoryLocation::LOCATION_MULTICAST
                                                   : MemoryLocation::LOCATION_DEVICE_IPC);
  // 判据必须与 DeepSeekV41DecoderLayer::Forward 选择该 buffer 的条件同源
  // （AttentionDpGroupCount），否则会拿到 nullptr 并在 TensorBufferScope 构造时崩溃。
  if (buffers_shape_map["dp_reduce_buffer"][0] != 0) {
    dp_reduce_buffer = buffer_mgr->CreateBufferTensor("dp_reduce_buffer", buffers_shape_map["dp_reduce_buffer"],
                                                      weight_type, MemoryLocation::LOCATION_DEVICE, stream);
    KLLM_LOG_INFO << "attention-DP enabled ("
                  << AttentionDpGroupCount(runtime_config.parallel_basic_config.tensor_parallel_size,
                                           runtime_config.parallel_basic_config.attn_tensor_parallel_size)
                  << " routing groups): allocated dp_reduce_buffer with " << buffers_shape_map["dp_reduce_buffer"][0]
                  << " elements (shared_buffer has " << buffers_shape_map["shared_buffer"][0] << ")";
  }
  kv_cache_buffer =
      buffer_mgr->CreateBufferTensor(buffer_prefix + "kv_cache_buffer", buffers_shape_map["kv_cache_buffer"], TYPE_FP32,
                                     MemoryLocation::LOCATION_DEVICE, stream);

  prefix_residual_buffer = buffer_mgr->CreateBufferTensor(buffer_prefix + "prefix_residual_buffer",
                                                          buffers_shape_map["prefix_residual_buffer"], weight_type,
                                                          MemoryLocation::LOCATION_DEVICE, stream);

  attn_gate_buffer =
      buffer_mgr->CreateBufferTensor(buffer_prefix + "attn_gate_buffer", buffers_shape_map["attn_gate_buffer"],
                                     weight_type, MemoryLocation::LOCATION_DEVICE, stream);

  StreamSynchronize(*stream);
}

void ModelBuffers::Init(std::shared_ptr<Context> context, int rank, const RuntimeConfig& runtime_config,
                        BufferManager* buffer_mgr) {
  const auto* base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig().get();

  buffers_ = std::make_unique<ForwardingBuffers>();
  buffers_->Init(context, rank, runtime_config, buffer_mgr);

  if (base_cfg->mla && base_cfg->mla->mla_use_nope) {
    // NO_ROPE path: skip cos_sin_cache allocation.
    return;
  }

  int rotary_embedding = base_cfg->rope_scaling_factor_config.use_deepseek_rope ? base_cfg->mla->qk_rope_head_dim
                                                                                : base_cfg->rotary_embedding;
  // Limit the cos/sin table size to runtime_max_seq_len to reduce memory usage
  int max_position_embeddings = base_cfg->max_position_embeddings;
  float scale_factor = base_cfg->rope_scaling_factor_config.factor;

  // cos_sin_cache dtype: use runtime compute type (inter_data_type), not weight storage type.
  // This decouples from weight type conversion and kv-cache quantization.
  // Exception: DeepSeek YARN models require FP32 cos_sin_cache because the
  // dpsk_*_rotary_embedding kernels only have <T, float, float, TID> instantiations.
  DataType cos_sin_cache_type = runtime_config.inter_data_type;
  if (base_cfg->rope_scaling_factor_config.type == "yarn" && base_cfg->rope_scaling_factor_config.use_deepseek_rope) {
    cos_sin_cache_type = DataType::TYPE_FP32;
  }

  // Allocate the layout consumed by attention in the existing model-owned buffer.
  // Both Flash and Paged attention receive this same pointer through LayerCreateInfo.
  bool use_neox_cos_sin_cache = false;
#ifdef ENABLE_KUNLUN
  use_neox_cos_sin_cache =
      kunlun::GetCosSinCacheLayout(base_cfg->use_qk_norm || base_cfg->enable_qk_pre_norm_before_rotary_pos,
                                   base_cfg->rope_scaling_factor_config.use_deepseek_rope) ==
      kunlun::CosSinCacheLayout::kNeox;
#endif
  auto cos_sin_cache_shape = [&](size_t max_positions) {
    const size_t rotary_dim = static_cast<size_t>(rotary_embedding);
    // NeoX initialization and kernel plane strides use AttentionLayer::Init's original max_position_embeddings;
    // supporting scaled max_positions requires updating allocation, initialization, and indexing together.
    return use_neox_cos_sin_cache
               ? std::vector<size_t>{2, 1, static_cast<size_t>(base_cfg->max_position_embeddings), rotary_dim}
               : std::vector<size_t>{rotary_dim, max_positions};
  };

  std::unordered_set<std::string> possible_rope_types = {"su", "longrope", "llama3"};
  if (base_cfg->dsv4_attn != nullptr) {
    // DSV4: cos_sin_cache uses default rope (for compress_ratio==0 layers),
    //       compress_cos_sin_cache uses yarn rope (for compress_ratio>0 layers).
#ifdef ENABLE_KUNLUN
    cos_sin_cache_type = TYPE_FP32;
#else
    cos_sin_cache_type = base_cfg->weight_data_type;
#endif
    max_position_embeddings = base_cfg->rope_scaling_factor_config.original_max_position_embeddings;
    std::vector<size_t> compress_cos_sin_cache_shape = {
        static_cast<size_t>(rotary_embedding),
        static_cast<size_t>(max_position_embeddings) * static_cast<size_t>(scale_factor)};
    TensorBuffer* cos_sin_cache_buffer = buffer_mgr->CreateBufferTensor(
        "cos_sin_cache_tensor_", cos_sin_cache_shape(static_cast<size_t>(base_cfg->max_position_embeddings)),
        cos_sin_cache_type);
    cos_sin_cache_tensor_ = cos_sin_cache_buffer->GetTensors()[0];
    TensorBuffer* compress_cos_sin_cache_buffer = buffer_mgr->CreateBufferTensor(
        "compress_cos_sin_cache_tensor_", compress_cos_sin_cache_shape, cos_sin_cache_type);
    compress_cos_sin_cache_tensor_ = compress_cos_sin_cache_buffer->GetTensors()[0];
  } else if (possible_rope_types.find(base_cfg->rope_scaling_factor_config.type) == possible_rope_types.end() &&
             !base_cfg->rope_scaling_factor_config.has_alpha) {
    if (base_cfg->rope_scaling_factor_config.type == "yarn") {
      max_position_embeddings = base_cfg->rope_scaling_factor_config.original_max_position_embeddings;
    }
    TensorBuffer* cos_sin_cache_buffer = buffer_mgr->CreateBufferTensor(
        "cos_sin_cache_tensor_",
        cos_sin_cache_shape(static_cast<size_t>(max_position_embeddings) * static_cast<size_t>(scale_factor)),
        cos_sin_cache_type);
    cos_sin_cache_tensor_ = cos_sin_cache_buffer->GetTensors()[0];
  } else if (base_cfg->rope_scaling_factor_config.type == "xdrope") {
    TensorBuffer* cos_sin_cache_buffer = buffer_mgr->CreateBufferTensor(
        "cos_sin_cache_tensor_",
        cos_sin_cache_shape(
            static_cast<size_t>(max_position_embeddings * base_cfg->rope_scaling_factor_config.scaling_alpha)),
        cos_sin_cache_type);
    cos_sin_cache_tensor_ = cos_sin_cache_buffer->GetTensors()[0];
  } else {
    TensorBuffer* cos_sin_cache_buffer = buffer_mgr->CreateBufferTensor(
        "cos_sin_cache_tensor_", cos_sin_cache_shape(static_cast<size_t>(max_position_embeddings)), cos_sin_cache_type);
    cos_sin_cache_tensor_ = cos_sin_cache_buffer->GetTensors()[0];
  }
}

void ForwardingContext::Init(std::shared_ptr<Context> context, int rank, const RuntimeConfig& runtime_config,
                             const PipelineConfig& pipeline_config, ForwardingBuffers* buffers,
                             BufferManager* buffer_mgr, std::shared_ptr<BaseModelCacheLayout> block_cache_layout,
                             const ModelInput::AttentionMetaCreatorFactory& creator_factory) {
  const auto* base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig().get();

  pipeline_config_ = pipeline_config;
  context_ = context;
  rank_ = rank;
  attn_data_parallel_size_ = runtime_config.parallel_basic_config.attn_data_parallel_size;
  buffers_ = buffers;

  vocab_size_ = base_cfg->vocab_size;
  vocab_size_pad_ = DivRoundUp(base_cfg->vocab_size, runtime_config.parallel_basic_config.tensor_parallel_size) *
                    runtime_config.parallel_basic_config.tensor_parallel_size;

  // EAGLE3 pruned drafts emit a narrower lm_head. Falls back to vocab_size_.
  draft_vocab_size_ = IsEagle3Active(base_cfg->eagle3, runtime_config.eagle3_step_num)
                          ? base_cfg->eagle3->draft_vocab_size
                          : vocab_size_;
  draft_vocab_size_pad_ = DivRoundUp(draft_vocab_size_, runtime_config.parallel_basic_config.tensor_parallel_size) *
                          runtime_config.parallel_basic_config.tensor_parallel_size;
  const DataType weight_type = base_cfg->weight_data_type;

  int head_num = base_cfg->head_num;
  int size_per_head = base_cfg->size_per_head;
  int hidden_units = size_per_head * head_num;
  int tensor_para_size = runtime_config.parallel_basic_config.tensor_parallel_size;

  size_t max_token_num = runtime_config.max_step_token_num;
  size_t max_batch_size = runtime_config.max_batch_size;
  KLLM_LOG_DEBUG << fmt::format("Max Batch Size = {}, Max Seq Len = {}, Max Token Num = {}",
                                runtime_config.max_batch_size, runtime_config.max_seq_len, max_token_num);

  // TODO(karlluo): we needn't tensor's shape to transfer attribute
  // forward_shape / flag_tensor 每步重写并被本步 kernel 读取，按槽位各持一份。
  for (size_t slot = 0; slot < kModelInputSlotCount; ++slot) {
    TensorBuffer* forward_shape_buffer =
        buffer_mgr->CreateBufferTensor("forward_shape_" + std::to_string(slot), {1}, TYPE_INVALID);
    attn_ctxs_[slot].forward_shape = forward_shape_buffer->GetTensors()[0];
    attn_ctxs_[slot].flag_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_BOOL, {1});
  }

  block_cache_layout_ = block_cache_layout;
  // slot 0：始终分配，慢路径与 build-ahead 偶数步共用。
  model_inputs_[kMainModelInputSlot] =
      std::make_shared<ModelInput>(runtime_config, rank_, context_, block_cache_layout_, creator_factory);

  // FastPath 在所有 PP stage 都用双 slot：下一拍 MM 可以与当前 Forward 重叠，且不会覆盖
  // 当前拍仍在消费的 device input。
  if (FastPathController::GetInstance().IsEnabledAtStartup()) {
    model_inputs_[kBuildAheadModelInputSlot] =
        std::make_shared<ModelInput>(runtime_config, rank_, context_, block_cache_layout_, creator_factory);
    context_->device->EnableDualH2DStreams(true);
    KLLM_LOG_INFO << "ForwardingContext rank=" << rank_ << " allocated dual ModelInput + dual H2D streams (fast path).";
  }
  // 投机草稿（MTP / DSpark）forward 跑在 postprocess 线程上，与 execute 线程的主 forward 存在
  // 设备侧重叠：单独分配一个 ModelInput，使两次 BuildAttentionMetas 各持独立的
  // SharedAttentionMeta（独立 cu_seq_len_end / block_table device base 与 cursor）。
  // FastPath 与投机解码启动期互斥，故本槽与 build-ahead 的槽 1 不会同时分配。
  const bool speculative_draft_forward =
      context_->global->GetMtpStepNum() > 0 || context_->global->GetDSparkBlockSize() > 0;
  if (speculative_draft_forward) {
    model_inputs_[kDraftModelInputSlot] =
        std::make_shared<ModelInput>(runtime_config, rank_, context_, block_cache_layout_, creator_factory, true);
    KLLM_LOG_INFO << "ForwardingContext rank=" << rank_ << " allocated ModelInput slot " << kDraftModelInputSlot
                  << " for the concurrent speculative draft forward.";
  }
  active_slot_ = kMainModelInputSlot;

  BatchSchedulerConfig batch_scheduler_config;
  Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_scheduler_config);
  const size_t max_logits_tokens = max_batch_size * batch_scheduler_config.max_decode_tokens_per_req;
  const size_t max_prompt_scores_num = CanUseCompactTokenId(batch_scheduler_config, runtime_config) ? max_token_num : 0;
  model_output_ = std::make_shared<ModelOutput>(max_logits_tokens, vocab_size_pad_, rank_, context_,
                                                max_token_num * hidden_units, weight_type, max_prompt_scores_num);

  // Model communicator is only required when tp size is greater than 1.
  if (tensor_para_size > 1) {
    CREATE_BUFFER_SCOPE(reduce_buffer_tensors, buffers_->shared_buffer);
    model_communicator_ = std::make_shared<ModelCommunicator>(
        /* input */ &(reduce_buffer_tensors[0]), rank_, runtime_config, context_);
  } else {
    model_communicator_ = nullptr;
  }
}

void ForwardingContext::InitStandalone(std::shared_ptr<Context> context, int rank, const BaseModelConfig& base_config,
                                       const RuntimeConfig& runtime_config, const PipelineConfig& pipeline_config,
                                       ForwardingBuffers* buffers, BufferManager* buffer_mgr,
                                       std::shared_ptr<BaseModelCacheLayout> block_cache_layout,
                                       std::shared_ptr<ModelCommunicator> shared_communicator) {
  pipeline_config_ = pipeline_config;
  context_ = std::move(context);
  rank_ = rank;
  attn_data_parallel_size_ = runtime_config.parallel_basic_config.attn_data_parallel_size;
  buffers_ = buffers;
  block_cache_layout_ = std::move(block_cache_layout);
  vocab_size_ = base_config.vocab_size;
  vocab_size_pad_ = DivRoundUp(base_config.vocab_size, runtime_config.parallel_basic_config.tensor_parallel_size) *
                    runtime_config.parallel_basic_config.tensor_parallel_size;

  TensorBuffer* forward_shape_buffer = buffer_mgr->CreateBufferTensor("dflash_forward_shape", {1}, TYPE_INVALID);
  attn_ctxs_[kMainModelInputSlot].forward_shape = forward_shape_buffer->GetTensors()[0];
  attn_ctxs_[kMainModelInputSlot].flag_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_BOOL, {1});

  model_inputs_[kMainModelInputSlot] =
      std::make_shared<ModelInput>(runtime_config, rank_, context_, block_cache_layout_, base_config, pipeline_config_);
  for (size_t slot = kMainModelInputSlot + 1; slot < model_inputs_.size(); ++slot) model_inputs_[slot] = nullptr;
  active_slot_ = kMainModelInputSlot;
  // DFlash consumes hidden states and uses the target LM head separately; it
  // does not own a normal ModelOutput/logits allocation.
  model_output_ = nullptr;

  const int tensor_para_size = runtime_config.parallel_basic_config.tensor_parallel_size;
  if (tensor_para_size > 1 && shared_communicator != nullptr) {
    model_communicator_ = std::move(shared_communicator);
  } else if (tensor_para_size > 1) {
    CREATE_BUFFER_SCOPE(reduce_buffer_tensors, buffers_->shared_buffer);
    model_communicator_ =
        std::make_shared<ModelCommunicator>(&reduce_buffer_tensors[0], rank_, runtime_config, context_);
  } else {
    model_communicator_ = nullptr;
  }
}

void ForwardingContext::SetGraphCapturing(bool capturing) {
  is_graph_capturing_ = capturing;
  for (const auto& model_input : model_inputs_) {
    if (model_input != nullptr) {
      model_input->SetGraphCapturing(capturing);
    }
  }
}

void ForwardingContext::SetActiveModelInputSlot(size_t slot) {
  KLLM_CHECK_WITH_INFO(slot < model_inputs_.size(),
                       fmt::format("Invalid ModelInput slot {} (max {}).", slot, model_inputs_.size()));
  KLLM_CHECK_WITH_INFO(model_inputs_[slot] != nullptr,
                       fmt::format("ModelInput slot {} is not allocated (fast path likely disabled).", slot));
  active_slot_ = slot;
}

void ForwardingContext::PrepareModelInputGpu(const std::vector<ForwardRequest>& forward_reqs, RunMode run_mode,
                                             size_t model_input_slot) {
  // build-ahead 启用时可传 slot=1；slot 未分配时 hard fail，避免 silent skip。
  KLLM_CHECK_WITH_INFO(
      model_input_slot < model_inputs_.size(),
      fmt::format("PrepareModelInputGpu invalid slot {} (max {}).", model_input_slot, model_inputs_.size()));
  KLLM_CHECK_WITH_INFO(
      model_inputs_[model_input_slot] != nullptr,
      fmt::format("PrepareModelInputGpu slot {} not allocated (enable_executor_build_ahead config mismatch).",
                  model_input_slot));
  model_inputs_[model_input_slot]->SetParseSlot(model_input_slot);
  model_inputs_[model_input_slot]->ParseFromRequests(forward_reqs, run_mode);
}

ModelInput::ConsumptionGuard ForwardingContext::TrackInputConsumption(size_t model_input_slot) {
  auto& input = model_inputs_.at(model_input_slot);
  KLLM_CHECK_WITH_INFO(input != nullptr, "Cannot track consumption of an unallocated model input slot");
  return ModelInput::ConsumptionGuard(*input, context_->device->GetPrimaryComputeStream());
}

void ForwardingContext::UpdateBeforeForward(std::vector<ForwardRequest>& forward_reqs, RunMode run_mode,
                                            size_t model_input_slot, bool gpu_input_already_prepared) {
  PROFILE_EVENT_SCOPE(UpdateBeforeForward, "UpdateBeforeForward", rank_);

  // 慢路径 model_input_slot 恒为 0；build-ahead 传入实际 slot。
  // slot 1 须在构造函数按相同条件分配，缺失即配置不一致，hard fail。
  KLLM_CHECK_WITH_INFO(
      model_input_slot < model_inputs_.size(),
      fmt::format("UpdateBeforeForward invalid slot {} (max {}).", model_input_slot, model_inputs_.size()));
  KLLM_CHECK_WITH_INFO(
      model_inputs_[model_input_slot] != nullptr,
      fmt::format("UpdateBeforeForward slot {} not allocated (enable_executor_build_ahead config mismatch).",
                  model_input_slot));
  active_slot_ = model_input_slot;
  auto& model_input = model_inputs_[active_slot_];
  // 本步的 host 形状只写本槽位自己的一份，避免与另一线程并发 forward 互相覆盖。
  AttentionForwardContext& attn_ctx = attn_ctxs_[model_input_slot];

  if (!gpu_input_already_prepared) {
    model_input->SetParseSlot(model_input_slot);
    model_input->ParseFromRequests(forward_reqs, run_mode);
  }

  // create forward shape tensor
  attn_ctx.forward_shape.shape = {
      model_input->multi_token_request_num,          // request num use flash_attention kernel
      model_input->multi_token_request_max_tokens,   // max request tokens of request that use flash_attention kernel
      model_input->context_kv_cache_block_num,       // total kv cache block num that use flash_attention kernel
      model_input->single_token_request_num,         // request num use page_attention kernel
      model_input->single_token_request_max_tokens,  // max request tokens of request that use page_attention kernel
      model_input->decode_kv_cache_block_num,        // total kv cache block num that use page_attention kernel
      model_input->dp_max_forwarding_tokens,         // used for blocked_prefill
      model_input->dp_multi_token_request_num,
      model_input->dp_multi_token_request_max_tokens,
      model_input->dp_single_token_request_num,
      model_input->dp_single_token_request_max_tokens,
      model_input->dp_total_prefix_len,
      model_input->dp_decode_tokens};  // total decode token count (may differ from single_token_request_num in MTP)
#ifdef ENABLE_ACL
  attn_ctx.forward_shape.shape = {
      std::max(model_input->multi_token_request_num, model_input->single_token_request_num),
      std::max(model_input->multi_token_request_max_tokens, model_input->single_token_request_max_tokens),
      model_input->context_kv_cache_block_num + model_input->decode_kv_cache_block_num};
#elif defined(ENABLE_KUNLUN)
  // Kunlun reuses the CUDA 13D forward_shape layout (above) and appends Kunlun-specific
  // slots at the tail. This avoids maintaining a separate Kunlun layout and lets each Kunlun layer
  // read the same DP-group-scoped slots as its CUDA counterpart:
  //   Kunlun consumers:
  //     PagedAttentionLayer (standard MHA decode): shape[9] = dp_single_token_request_num
  //     FlashMlaAttentionLayer (MLA flash):
  //       shape[7]  = dp_multi_token_request_num      (batch_size, = len(qlod)-1)
  //       shape[8]  = dp_multi_token_request_max_tokens      (max total_len = prefix+new)
  //       shape[11] = dp_total_prefix_len             (total prefix tokens)
  //       shape[13] = dp_multi_token_request_max_prefix_tokens (max prefix_len, flash dp)
  //       shape[14] = dp_multi_token_request_max_new_tokens    (max q_len/new, flash dp;
  //                   flash & flash_mla self-attn max_seq_q/kv)
  //     FlashAttentionLayer (MHA flash): max_seq_q = shape[14]; max_seq_kv = extend ? shape[8] : shape[14]
  //     flash_mla_attention.cpp: shape[11] = dp_total_prefix_len
  //     PagedMlaAttentionLayer: max_context_len = shape[10] = dp_single_token_request_max_tokens
  //       (decode-batch max total_len; replaces the old整批 shape[14]=max_context_len).
  // These two Kunlun-tail slots form, with shape[8], the total_len=prefix_len+q_len triplet.
  // 按 build-ahead 双槽机制写入本槽位的 forward_shape（attn_ctx 而非旧成员 attn_ctx_）。
  attn_ctx.forward_shape.shape.push_back(model_input->dp_multi_token_request_max_prefix_tokens);  // [13]
  attn_ctx.forward_shape.shape.push_back(model_input->dp_multi_token_request_max_new_tokens);     // [14]
#endif
  // Pass the `use_cache` flag to `flag_tensor_`.
  attn_ctx.flag_tensor.template GetPtr<bool>()[0] = model_input->use_cache;
}

void ForwardingContext::UpdateAfterForward(std::vector<ForwardRequest>& forward_reqs, RunMode run_mode) {
  // 用本线程正在执行的槽位，保证与 UpdateBeforeForward 写的是同一份 forward_shape。
  AttentionForwardContext& attn_ctx = attn_ctxs_[active_slot_];
  // Cast to float & Copy to logits buffer
  if (run_mode != RunMode::kMain) {
    attn_ctx.forward_shape.shape = {forward_reqs[0].logits_offset * draft_vocab_size_ * sizeof(float),
                                    draft_vocab_size_, draft_vocab_size_pad_};
  } else {
    attn_ctx.forward_shape.shape = {forward_reqs[0].logits_offset * vocab_size_ * sizeof(float), vocab_size_,
                                    vocab_size_pad_};
  }
}

}  // namespace ksana_llm
