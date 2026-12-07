/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta_creator.h"

#include <algorithm>

#include "configure/dflash_config.h"
#include "executor/inflight_resource.h"
#include "models/base/forwarding_context.h"
#include "models/qwen3_5/attention_meta/qwen3_5_compressor_slot_resource.h"

namespace ksana_llm {

void Qwen35SharedAttentionMeta::Init(const RuntimeConfig& runtime_config, int mtp_step_num) {
  slot_capacity = static_cast<size_t>(std::max(static_cast<int>(runtime_config.max_batch_size), 1));
  cu_seqlens_capacity = slot_capacity + 1;
  slot_indices_buf = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {slot_capacity});
  cu_seqlens_buf = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {cu_seqlens_capacity});
  // prefill conv 的 has_initial_state（昆仑 xpudnn 契约 = int32）。builder 每步上传一次，
  // 全 GDN 层复用 —— 去掉原先每层各传一遍的 3 次 H2D。
  prefill_has_initial_buf = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {slot_capacity});
  // 快照任务表：非 MTP 与 MTP 两个 kernel 共用，按 slot 容量常驻分配。
  snapshot_tasks_buf = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {slot_capacity, 3});
  // Spec-decode buffers (only when MTP is enabled)。
  if (mtp_step_num > 0) {
    spec_capacity = slot_capacity;
    num_accepted_buf = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {spec_capacity});
    // 1+mtp 列：列 j = step j 的状态行（MTP-N 通用）。
    rec_state_indices_buf =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {spec_capacity, static_cast<size_t>(mtp_step_num) + 1});
    decode_query_start_loc_buf = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {spec_capacity + 1});
  }
}

std::unique_ptr<SharedAttentionMeta> Qwen35AttentionMetaCreator::CreateSharedAttentionMeta() {
  auto meta = std::make_unique<Qwen35SharedAttentionMeta>();
  InitStandardSharedAttentionMeta(*meta);
  const int speculative_step_num = static_cast<int>(config_.runtime_config.dflash_config != nullptr
                                                        ? config_.runtime_config.dflash_config->DraftTokenNum()
                                                        : config_.runtime_config.mtp_step_num);
  meta->Init(config_.runtime_config, speculative_step_num);
  // GDN 布局 + state 池随 meta 构建（KimiK3 同款：几何从 block_cache_layout 的
  // "mamba-state" 注册布局取，mamba_state_buffer 在 SharedAttentionMeta::Init 分配）。
  meta->InitGdnStatePool(config_.model_config, config_.runtime_config, config_.block_cache_layout,
                         allocate_state_pool_ && !config_.is_speculative_draft);
  return meta;
}

void Qwen35SharedAttentionMeta::InitGdnStatePool(const BaseModelConfig& model_config,
                                                 const RuntimeConfig& runtime_config,
                                                 std::shared_ptr<BaseModelCacheLayout> block_cache_layout,
                                                 bool allocate_state_buffer) {
  // KimiK3SharedAttentionMeta::Init 同款：mamba-state 注册布局（mamba_cache_layout.h
  // 的 GDN 分支注册 GdnBlockLayout），meta 消费其几何并分配 state 池。
  KLLM_CHECK_WITH_INFO(block_cache_layout != nullptr && block_cache_layout->IsBlockCacheTypeExist("mamba-state"),
                       "Qwen35SharedAttentionMeta::InitGdnStatePool: mamba-state layout not registered.");
  block_layout = static_cast<GdnBlockLayout*>(block_cache_layout->GetBlockCacheLayout("mamba-state").get());
  const size_t total_bytes = block_layout->TotalBytes();
  // 先打印再分配：分配失败（-705）时这行是唯一能看到实际请求量的地方，故必须在 Tensor 之前。
  // allocate=false 表示本次只借几何：build-ahead 第二槽共享 primary 的池，
  // 只执行 FA 的 MTP 草稿槽不消费 GDN state。
  KLLM_LOG_INFO << fmt::format("Qwen35 GDN state pool (meta): slots={} (+1 NULL) bytes={} ({} MB) allocate={}",
                               block_layout->GetNumSlots() - 1, total_bytes, total_bytes >> 20, allocate_state_buffer);
  if (allocate_state_buffer) {
    state_buffer = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {total_bytes});
  }
  // 快照池几何（D2D prefix cache）：未注册 "SWA-cache" 布局时保持 null = 特性关。
  if (block_cache_layout->IsBlockCacheTypeExist("SWA-cache")) {
    snapshot_layout = static_cast<GdnBlockLayout*>(block_cache_layout->GetBlockCacheLayout("SWA-cache").get());
    KLLM_LOG_INFO << fmt::format("Qwen35 GDN snapshot pool (meta): layers={} block_bytes={}",
                                 snapshot_layout->NumLayers(), snapshot_layout->GetBlockCacheSize());
  }
}

std::unique_ptr<FlashAttentionMeta> Qwen35AttentionMetaCreator::CreateFlashAttentionMeta() {
  return std::make_unique<Qwen35FlashAttentionMeta>();
}

AttentionMetaCreator::MetaArrays Qwen35AttentionMetaCreator::BuildAttentionMetas(
    const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id, SharedAttentionMeta& shared_meta) {
  // block layout + state 池由 meta Init 自持（InitGdnStatePool），不再每步注入。
  // shared meta 跨步持久：每步重置 GDN 计数/累积（flash builder 记 prefill，
  // paged builder 累加 decode——与 K3 的 creator 每步重置同构）。
  auto& qwen3_5_shared = static_cast<Qwen35SharedAttentionMeta&>(shared_meta);
  qwen3_5_shared.prefill_request_count = 0;
  qwen3_5_shared.decode_request_count = 0;
  qwen3_5_shared.decode_qstart_total = 0;
  // D2D 快照任务表每步重建（flash/paged builder 填，模型 prologue/epilogue 消费）。
  qwen3_5_shared.snapshot_restore_tasks.clear();
  qwen3_5_shared.snapshot_publish_tasks.clear();
  return AttentionMetaCreator::BuildAttentionMetas(forward_reqs, attn_dp_group_id, shared_meta);
}

std::unique_ptr<FlashAttentionMetaBuilder> Qwen35AttentionMetaCreator::CreateFlashBuilder(
    const AttentionBuilderConfig& config) {
  return std::make_unique<Qwen35FlashAttentionMetaBuilder>(config);
}

std::unique_ptr<PagedAttentionMetaBuilder> Qwen35AttentionMetaCreator::CreatePagedBuilder(
    const AttentionBuilderConfig& config) {
  return std::make_unique<Qwen35PagedAttentionMetaBuilder>(config);
}

void Qwen35AttentionMetaCreator::WireInflightResources(InflightResourceManager* mgr, SharedAttentionMeta* shared_meta) {
  if (!mgr || !shared_meta) {
    return;
  }
  auto* qwen3_5 = dynamic_cast<Qwen35SharedAttentionMeta*>(shared_meta);
  KLLM_CHECK_WITH_INFO(qwen3_5 != nullptr,
                       "Qwen35: expected Qwen35SharedAttentionMeta when wiring inflight resources.");
  qwen3_5->slot_resource = mgr->GetTypedResource<Qwen35CompressorSlotResource>("mamba_slot");
  KLLM_CHECK_WITH_INFO(qwen3_5->slot_resource != nullptr, "Qwen35: mamba_slot resource is not registered.");
}

void AttachQwen35SharedMetaToAllSlots(ForwardingContext* forwarding_context) {
  if (forwarding_context == nullptr || !forwarding_context->HasDoubleModelInput()) {
    return;
  }
  auto& primary_model_input = forwarding_context->GetModelInput(0);
  auto& secondary_model_input = forwarding_context->GetModelInput(1);
  if (primary_model_input == nullptr || secondary_model_input == nullptr) {
    return;
  }
  auto* primary_shared_meta =
      dynamic_cast<Qwen35SharedAttentionMeta*>(primary_model_input->shared_attention_meta.get());
  KLLM_CHECK_WITH_INFO(primary_shared_meta != nullptr, "Qwen35: slot 0 requires Qwen35SharedAttentionMeta.");

  // 只借几何：池不在这里分配，下面直接共享 primary 的，避免瞬时空建一整份 pool。
  secondary_model_input->ReplaceAttentionMetaCreator(std::make_unique<Qwen35AttentionMetaCreator>(
      secondary_model_input->GetCreatorConfig(), /*allocate_state_pool=*/false));

  // GDN state 跨 forward 累积、按 mamba_slot 索引，而两槽相邻两拍轮换使用；各持一份会让请求
  // 读到另一个槽的空池。Tensor 拷贝共享 reference_，故直接赋值即可同池且生命周期正确。
  auto* secondary_shared_meta =
      dynamic_cast<Qwen35SharedAttentionMeta*>(secondary_model_input->shared_attention_meta.get());
  KLLM_CHECK_WITH_INFO(secondary_shared_meta != nullptr, "Qwen35: slot 1 requires Qwen35SharedAttentionMeta.");
  secondary_shared_meta->state_buffer = primary_shared_meta->state_buffer;
}

}  // namespace ksana_llm
