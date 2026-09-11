/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/attention_meta/glm5_next_attention_meta_builder.h"

#include <fmt/core.h>

#include "configure/environment.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

// Resolve layer_kpool_state_ptr_tensor at first Prepare: slot 0 = total_block_num,
// per-layer k/score offsets -> absolute pointers.
void InitKpoolBasePointersIfNeeded(Glm5NextSharedAttentionMeta& glm5_shared) {
  auto& shared_kpool = glm5_shared.kpool;
  if (shared_kpool.layer_kpool_state_ptr_initialized) {
    return;
  }

  KLLM_CHECK_WITH_INFO(shared_kpool.dsa_kpool_state_buffer.GetPtr<void>() != nullptr,
                       "Glm5NextSharedAttentionMeta::dsa_kpool_state_buffer is not allocated (Init was not called).");

  shared_kpool.layer_kpool_state_ptr_initialized = true;

  // Total blocks = slot_pool_capacity.
  const int64_t kpool_block_num = static_cast<int64_t>(shared_kpool.dsa_kpool_state_buffer.shape[0]);

  int64_t* kpool_meta = shared_kpool.layer_kpool_state_ptr_tensor.GetPtr<int64_t>();
  kpool_meta[0] = kpool_block_num;

  int64_t* layer_kpool_ptr = kpool_meta + 1;
  const uintptr_t cache_base = reinterpret_cast<uintptr_t>(shared_kpool.dsa_kpool_state_buffer.GetPtr<uint8_t>());

  KLLM_LOG_INFO << fmt::format("init Glm5Next kpool pool base_ptr={} total_block_num={}",
                               reinterpret_cast<const void*>(cache_base), kpool_block_num);

  for (int i = 0; i < glm5_shared.layer_num_on_node; ++i) {
    layer_kpool_ptr[0] = static_cast<int64_t>(cache_base + static_cast<uintptr_t>(layer_kpool_ptr[0]));  // k
    layer_kpool_ptr[1] = static_cast<int64_t>(cache_base + static_cast<uintptr_t>(layer_kpool_ptr[1]));  // score
    layer_kpool_ptr += 2;
  }
}

}  // namespace

// ── Flash builder ──────────────────────────────────────────────────────────

void Glm5NextFlashAttentionMetaBuilder::Build(FlashAttentionMeta& meta, SharedAttentionMeta& shared_meta,
                                              size_t dp_total_prefix_len) {
  // Inherit full KimiK3 flash build: MLA + DSA + Indexer + mamba + conv1d + chunkKDA.
  KimiK3FlashAttentionMetaBuilder::Build(meta, shared_meta, dp_total_prefix_len);

  auto& glm5_shared = static_cast<Glm5NextSharedAttentionMeta&>(shared_meta);
  InitKpoolBasePointersIfNeeded(glm5_shared);

  auto& glm5_meta = static_cast<Glm5NextFlashAttentionMeta&>(meta);
  PrepareKpoolTailScatterPlan(glm5_meta, glm5_shared);
  PrepareKpoolSeqLens(glm5_meta, glm5_shared);
}

void Glm5NextFlashAttentionMetaBuilder::PrepareKpoolTailScatterPlan(Glm5NextFlashAttentionMeta& meta,
                                                                    Glm5NextSharedAttentionMeta& glm5_shared) {
  auto* slot_resource = glm5_shared.kpool_slot_resource_;
  KLLM_CHECK_WITH_INFO(slot_resource != nullptr,
                       "PrepareKpoolTailScatterPlan: kpool_slot_resource_ is null "
                       "(WireInflightResources not called).");
  const int pool_size = static_cast<int>(config_.model_config.dsa ? config_.model_config.dsa->index_kpool : 1);
  const size_t batch_size = meta.dp_reqs.size();
  const size_t block_token_num = config_.runtime_config.attn_backend_config.block_token_num;
  // Clear all plan host vectors.
  meta.kpool.kpool_tail_req_host.clear();
  meta.kpool.kpool_tail_dst_logical_start_host.clear();
  meta.kpool.kpool_tail_chunk_src_start_host.clear();
  meta.kpool.kpool_tail_n_write_host.clear();
  meta.kpool.kpool_assemble_req_host.clear();
  meta.kpool.kpool_assemble_n_from_tail_host.clear();
  meta.kpool.kpool_assemble_chunk_src_start_host.clear();
  meta.kpool.kpool_assemble_tail_logical_base_host.clear();
  meta.kpool.kpool_assemble_write_loc_host.clear();

  int q_offset = 0;
  for (size_t i = 0; i < batch_size; ++i) {
    const auto* req = meta.dp_reqs[i];
    const int extend_len = static_cast<int>(req->GetInputIdsLength());
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int prefix_len = seq_len - extend_len;
    const int req_idx = slot_resource->Get(req->req_id);  // kpool state slot, baked into the plan.

    const int first_slot = prefix_len % pool_size;
    const int base_pool = prefix_len / pool_size;
    const int n_pool = seq_len / pool_size - base_pool;
    const int consumed = std::max(0, n_pool * pool_size - first_slot);
    const int tail_n = extend_len - consumed;

    // Assemble (writes) path: one row per complete pool.
    if (n_pool > 0) {
      for (int p = 0, bulk_start = q_offset + pool_size - first_slot; p < n_pool; ++p) {
        meta.kpool.kpool_assemble_req_host.push_back(req_idx);
        meta.kpool.kpool_assemble_n_from_tail_host.push_back(p == 0 ? first_slot : 0);
        meta.kpool.kpool_assemble_chunk_src_start_host.push_back(p == 0 ? q_offset
                                                                        : (bulk_start + (p - 1) * pool_size));
        const int pool_id = base_pool + p;
        meta.kpool.kpool_assemble_tail_logical_base_host.push_back(pool_id * pool_size);

        const int32_t write_loc =
            req->atb_kv_cache_base_blk_ids[pool_id / block_token_num] * block_token_num + pool_id % block_token_num;
        meta.kpool.kpool_assemble_write_loc_host.push_back(write_loc);
      }
    }

    // Tail (scatter) path: only for non-divisible remainder.
    if (tail_n > 0) {
      meta.kpool.kpool_tail_req_host.push_back(req_idx);
      meta.kpool.kpool_tail_dst_logical_start_host.push_back(prefix_len + consumed);
      meta.kpool.kpool_tail_chunk_src_start_host.push_back(q_offset + consumed);
      meta.kpool.kpool_tail_n_write_host.push_back(tail_n);
    }
    q_offset += extend_len;
  }

  auto& shared_kpool = glm5_shared.kpool;

  // Assemble (writes) plan.
  const size_t n_assemble = meta.kpool.kpool_assemble_req_host.size();
  meta.kpool.kpool_assemble_req_tensor =
      shared_kpool.kpool_assemble_req_tensor.GetView({n_assemble}, shared_kpool.kpool_assemble_req_tensor.shape[0]);
  shared_kpool.kpool_assemble_req_tensor.shape[0] += meta.kpool.kpool_assemble_req_tensor.GetElementNumber();
  meta.kpool.kpool_assemble_n_from_tail_tensor = shared_kpool.kpool_assemble_n_from_tail_tensor.GetView(
      {n_assemble}, shared_kpool.kpool_assemble_n_from_tail_tensor.shape[0]);
  shared_kpool.kpool_assemble_n_from_tail_tensor.shape[0] +=
      meta.kpool.kpool_assemble_n_from_tail_tensor.GetElementNumber();
  meta.kpool.kpool_assemble_chunk_src_start_tensor = shared_kpool.kpool_assemble_chunk_src_start_tensor.GetView(
      {n_assemble}, shared_kpool.kpool_assemble_chunk_src_start_tensor.shape[0]);
  shared_kpool.kpool_assemble_chunk_src_start_tensor.shape[0] +=
      meta.kpool.kpool_assemble_chunk_src_start_tensor.GetElementNumber();
  meta.kpool.kpool_assemble_tail_logical_base_tensor = shared_kpool.kpool_assemble_tail_logical_base_tensor.GetView(
      {n_assemble}, shared_kpool.kpool_assemble_tail_logical_base_tensor.shape[0]);
  shared_kpool.kpool_assemble_tail_logical_base_tensor.shape[0] +=
      meta.kpool.kpool_assemble_tail_logical_base_tensor.GetElementNumber();
  meta.kpool.kpool_assemble_write_loc_tensor = shared_kpool.kpool_assemble_write_loc_tensor.GetView(
      {n_assemble}, shared_kpool.kpool_assemble_write_loc_tensor.shape[0]);
  shared_kpool.kpool_assemble_write_loc_tensor.shape[0] +=
      meta.kpool.kpool_assemble_write_loc_tensor.GetElementNumber();

  if (n_assemble > 0) {
    MemcpyAsync(meta.kpool.kpool_assemble_req_tensor.GetPtr<void>(), meta.kpool.kpool_assemble_req_host.data(),
                n_assemble * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, config_.context->device->GetH2DStream());
    MemcpyAsync(meta.kpool.kpool_assemble_n_from_tail_tensor.GetPtr<void>(),
                meta.kpool.kpool_assemble_n_from_tail_host.data(), n_assemble * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                config_.context->device->GetH2DStream());
    MemcpyAsync(meta.kpool.kpool_assemble_chunk_src_start_tensor.GetPtr<void>(),
                meta.kpool.kpool_assemble_chunk_src_start_host.data(), n_assemble * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, config_.context->device->GetH2DStream());
    MemcpyAsync(meta.kpool.kpool_assemble_tail_logical_base_tensor.GetPtr<void>(),
                meta.kpool.kpool_assemble_tail_logical_base_host.data(), n_assemble * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, config_.context->device->GetH2DStream());
    MemcpyAsync(meta.kpool.kpool_assemble_write_loc_tensor.GetPtr<void>(),
                meta.kpool.kpool_assemble_write_loc_host.data(), n_assemble * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                config_.context->device->GetH2DStream());
  }

  // Tail (scatter) plan.
  const size_t n_tail = meta.kpool.kpool_tail_n_write_host.size();
  meta.kpool.kpool_tail_req_tensor =
      shared_kpool.kpool_tail_req_tensor.GetView({n_tail}, shared_kpool.kpool_tail_req_tensor.shape[0]);
  shared_kpool.kpool_tail_req_tensor.shape[0] += meta.kpool.kpool_tail_req_tensor.GetElementNumber();
  meta.kpool.kpool_tail_dst_logical_start_tensor = shared_kpool.kpool_tail_dst_logical_start_tensor.GetView(
      {n_tail}, shared_kpool.kpool_tail_dst_logical_start_tensor.shape[0]);
  shared_kpool.kpool_tail_dst_logical_start_tensor.shape[0] +=
      meta.kpool.kpool_tail_dst_logical_start_tensor.GetElementNumber();
  meta.kpool.kpool_tail_chunk_src_start_tensor = shared_kpool.kpool_tail_chunk_src_start_tensor.GetView(
      {n_tail}, shared_kpool.kpool_tail_chunk_src_start_tensor.shape[0]);
  shared_kpool.kpool_tail_chunk_src_start_tensor.shape[0] +=
      meta.kpool.kpool_tail_chunk_src_start_tensor.GetElementNumber();
  meta.kpool.kpool_tail_n_write_tensor =
      shared_kpool.kpool_tail_n_write_tensor.GetView({n_tail}, shared_kpool.kpool_tail_n_write_tensor.shape[0]);
  shared_kpool.kpool_tail_n_write_tensor.shape[0] += meta.kpool.kpool_tail_n_write_tensor.GetElementNumber();

  if (n_tail > 0) {
    MemcpyAsync(meta.kpool.kpool_tail_req_tensor.GetPtr<void>(), meta.kpool.kpool_tail_req_host.data(),
                n_tail * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, config_.context->device->GetH2DStream());
    MemcpyAsync(meta.kpool.kpool_tail_dst_logical_start_tensor.GetPtr<void>(),
                meta.kpool.kpool_tail_dst_logical_start_host.data(), n_tail * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                config_.context->device->GetH2DStream());
    MemcpyAsync(meta.kpool.kpool_tail_chunk_src_start_tensor.GetPtr<void>(),
                meta.kpool.kpool_tail_chunk_src_start_host.data(), n_tail * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                config_.context->device->GetH2DStream());
    MemcpyAsync(meta.kpool.kpool_tail_n_write_tensor.GetPtr<void>(), meta.kpool.kpool_tail_n_write_host.data(),
                n_tail * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, config_.context->device->GetH2DStream());
  }
}

void Glm5NextFlashAttentionMetaBuilder::PrepareKpoolSeqLens(Glm5NextFlashAttentionMeta& meta,
                                                            Glm5NextSharedAttentionMeta& glm5_shared) {
  meta.kpool.kpool_seq_lens_host.clear();
  for (const auto* req : meta.dp_reqs) {
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int extend_len = static_cast<int>(req->GetInputIdsLength());
    const int prefix_len = seq_len - extend_len;
    for (int i = 1; i <= extend_len; ++i) {
      meta.kpool.kpool_seq_lens_host.push_back(prefix_len + i);
    }
  }

  meta.kpool.kpool_seq_lens_tensor = glm5_shared.kpool.kpool_seq_lens_tensor.GetView(
      {meta.kpool.kpool_seq_lens_host.size()}, glm5_shared.kpool.kpool_seq_lens_tensor.shape[0]);
  glm5_shared.kpool.kpool_seq_lens_tensor.shape[0] += meta.kpool.kpool_seq_lens_tensor.GetElementNumber();
  MemcpyAsync(meta.kpool.kpool_seq_lens_tensor.GetPtr<void>(), meta.kpool.kpool_seq_lens_host.data(),
              meta.kpool.kpool_seq_lens_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              config_.context->device->GetH2DStream());
}

// ── Paged builder ──────────────────────────────────────────────────────────

void Glm5NextPagedAttentionMetaBuilder::Build(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) {
  // Inherit full KimiK3 paged build: MLA + DSA + Indexer + mamba.
  KimiK3PagedAttentionMetaBuilder::Build(meta, shared_meta);

  auto& glm5_shared = static_cast<Glm5NextSharedAttentionMeta&>(shared_meta);
  InitKpoolBasePointersIfNeeded(glm5_shared);

  auto& glm5_meta = static_cast<Glm5NextPagedAttentionMeta&>(meta);
  PrepareKpoolStateIndices(glm5_meta, glm5_shared);
  PrepareKpoolSeqLens(glm5_meta, glm5_shared);
}

void Glm5NextPagedAttentionMetaBuilder::PrepareKpoolStateIndices(Glm5NextPagedAttentionMeta& meta,
                                                                 Glm5NextSharedAttentionMeta& glm5_shared) {
  auto* slot_resource = glm5_shared.kpool_slot_resource_;
  KLLM_CHECK_WITH_INFO(slot_resource != nullptr,
                       "PrepareKpoolStateIndices: kpool_slot_resource_ is null "
                       "(WireInflightResources not called).");
  const size_t batch_size = meta.dp_reqs.size();

  auto& state_indices_host = meta.kpool.kpool_state_indices_host;
  state_indices_host.resize(batch_size);

  for (size_t i = 0; i < batch_size; ++i) {
    state_indices_host[i] = slot_resource->Get(meta.dp_reqs[i]->req_id);
  }

  meta.kpool.kpool_state_indices_tensor = glm5_shared.kpool.kpool_state_indices_tensor.GetView(
      {state_indices_host.size()}, glm5_shared.kpool.kpool_state_indices_tensor.shape[0]);
  glm5_shared.kpool.kpool_state_indices_tensor.shape[0] += meta.kpool.kpool_state_indices_tensor.GetElementNumber();
  MemcpyAsync(meta.kpool.kpool_state_indices_tensor.GetPtr<void>(), state_indices_host.data(),
              state_indices_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              config_.context->device->GetH2DStream());
}

void Glm5NextPagedAttentionMetaBuilder::PrepareKpoolSeqLens(Glm5NextPagedAttentionMeta& meta,
                                                            Glm5NextSharedAttentionMeta& glm5_shared) {
  meta.kpool.kpool_seq_lens_host.clear();
  for (const auto* req : meta.dp_reqs) {
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int extend_len = static_cast<int>(req->GetInputIdsLength());
    const int prefix_len = seq_len - extend_len;
    for (int i = 1; i <= extend_len; ++i) {
      meta.kpool.kpool_seq_lens_host.push_back(prefix_len + i);
    }
  }

  meta.kpool.kpool_seq_lens_tensor = glm5_shared.kpool.kpool_seq_lens_tensor.GetView(
      {meta.kpool.kpool_seq_lens_host.size()}, glm5_shared.kpool.kpool_seq_lens_tensor.shape[0]);
  glm5_shared.kpool.kpool_seq_lens_tensor.shape[0] += meta.kpool.kpool_seq_lens_tensor.GetElementNumber();
  MemcpyAsync(meta.kpool.kpool_seq_lens_tensor.GetPtr<void>(), meta.kpool.kpool_seq_lens_host.data(),
              meta.kpool.kpool_seq_lens_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              config_.context->device->GetH2DStream());
}

}  // namespace ksana_llm
