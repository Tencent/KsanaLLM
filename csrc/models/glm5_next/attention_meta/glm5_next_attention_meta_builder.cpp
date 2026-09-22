/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/attention_meta/glm5_next_attention_meta_builder.h"

#include <fmt/core.h>

#include <algorithm>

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
  PrepareKpoolPlan(glm5_meta, glm5_shared);
  PrepareKpoolSeqLens(glm5_meta, glm5_shared);
}

void Glm5NextFlashAttentionMetaBuilder::PrepareKpoolPlan(Glm5NextFlashAttentionMeta& meta,
                                                         Glm5NextSharedAttentionMeta& glm5_shared) {
  auto* slot_resource = glm5_shared.kpool_slot_resource_;
  KLLM_CHECK_WITH_INFO(slot_resource != nullptr,
                       "PrepareKpoolPlan: kpool_slot_resource_ is null "
                       "(WireInflightResources not called).");
  const int pool_size = static_cast<int>(config_.model_config.dsa ? config_.model_config.dsa->index_kpool : 1);
  const size_t block_token_num = config_.runtime_config.attn_backend_config.block_token_num;
  auto& shared_kpool = glm5_shared.kpool;
  auto& kpool = meta.kpool;
  const int slot_capacity = static_cast<int>(shared_kpool.dsa_kpool_state_buffer.shape[0]);
  kpool.kpool_tail_req_host.clear();
  kpool.kpool_tail_dst_logical_start_host.clear();
  kpool.kpool_tail_chunk_src_start_host.clear();
  kpool.kpool_tail_n_write_host.clear();
  kpool.kpool_assemble_req_host.clear();
  kpool.kpool_assemble_n_from_tail_host.clear();
  kpool.kpool_assemble_chunk_src_start_host.clear();
  kpool.kpool_assemble_tail_logical_base_host.clear();
  kpool.kpool_assemble_write_loc_host.clear();

  // Source rows are relative to this bucket's K/score views.
  int q_offset = 0;
  for (const auto* req : meta.dp_reqs) {
    const int extend_len = static_cast<int>(req->GetInputIdsLength());
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int prefix_len = seq_len - extend_len;
    const int req_idx = slot_resource->Get(req->req_id);
    KLLM_CHECK_WITH_INFO(req_idx >= 0 && req_idx < slot_capacity, "GLM kpool slot is out of range");

    const int first_slot = prefix_len % pool_size;
    const int base_pool = prefix_len / pool_size;
    const int n_pool = seq_len / pool_size - base_pool;
    const int consumed = std::max(0, n_pool * pool_size - first_slot);

    for (int p = 0; p < n_pool; ++p) {
      kpool.kpool_assemble_req_host.push_back(req_idx);
      kpool.kpool_assemble_n_from_tail_host.push_back(p == 0 ? first_slot : 0);
      kpool.kpool_assemble_chunk_src_start_host.push_back(q_offset + std::max(0, p * pool_size - first_slot));
      const int pool_id = base_pool + p;
      kpool.kpool_assemble_tail_logical_base_host.push_back(pool_id * pool_size);
      const size_t blk = static_cast<size_t>(pool_id) / block_token_num;
      KLLM_CHECK_WITH_INFO(blk < req->atb_kv_cache_base_blk_ids.size(),
                           "GLM kpool pool write is outside the block table");
      const int32_t write_loc = req->atb_kv_cache_base_blk_ids[blk] * block_token_num + pool_id % block_token_num;
      kpool.kpool_assemble_write_loc_host.push_back(write_loc);
    }

    // Flash retains only the remainder after assembling complete pools.
    for (int offset = consumed; offset < extend_len; offset += pool_size) {
      kpool.kpool_tail_req_host.push_back(req_idx);
      kpool.kpool_tail_dst_logical_start_host.push_back(prefix_len + offset);
      kpool.kpool_tail_chunk_src_start_host.push_back(q_offset + offset);
      kpool.kpool_tail_n_write_host.push_back(std::min(pool_size, extend_len - offset));
    }
    q_offset += extend_len;
  }

  const size_t n_assemble = kpool.kpool_assemble_req_host.size();
  const size_t n_tail = kpool.kpool_tail_req_host.size();
  KLLM_CHECK_WITH_INFO(shared_kpool.assemble_plan_rows + n_assemble <= shared_kpool.max_assemble_plan_rows &&
                           shared_kpool.tail_plan_rows + n_tail <= shared_kpool.max_tail_plan_rows,
                       "GLM kpool metadata plan capacity exceeded");

  // All columns in a plan use the same offset. Advance that plan's cursor once after uploading its columns.
  auto upload_column = [&](const std::vector<int32_t>& host, const Tensor& backing, Tensor& tensor, size_t offset) {
    tensor = backing.GetView({host.size()}, offset);
    if (!host.empty()) {
      MemcpyAsync(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                  config_.context->device->GetH2DStream());
    }
  };
  auto& assemble = kpool.assemble_plan;
  const auto& assemble_backing = shared_kpool.assemble_plan;
  const size_t assemble_offset = shared_kpool.assemble_plan_rows;
  upload_column(kpool.kpool_assemble_req_host, assemble_backing.req, assemble.req, assemble_offset);
  upload_column(kpool.kpool_assemble_n_from_tail_host, assemble_backing.n_from_tail, assemble.n_from_tail,
                assemble_offset);
  upload_column(kpool.kpool_assemble_chunk_src_start_host, assemble_backing.chunk_src_start, assemble.chunk_src_start,
                assemble_offset);
  upload_column(kpool.kpool_assemble_tail_logical_base_host, assemble_backing.tail_logical_base,
                assemble.tail_logical_base, assemble_offset);
  upload_column(kpool.kpool_assemble_write_loc_host, assemble_backing.write_loc, assemble.write_loc, assemble_offset);
  shared_kpool.assemble_plan_rows += n_assemble;

  auto& tail = kpool.tail_scatter_plan;
  const auto& tail_backing = shared_kpool.tail_scatter_plan;
  const size_t tail_offset = shared_kpool.tail_plan_rows;
  upload_column(kpool.kpool_tail_req_host, tail_backing.req, tail.req, tail_offset);
  upload_column(kpool.kpool_tail_dst_logical_start_host, tail_backing.dst_logical_start, tail.dst_logical_start,
                tail_offset);
  upload_column(kpool.kpool_tail_chunk_src_start_host, tail_backing.chunk_src_start, tail.chunk_src_start, tail_offset);
  upload_column(kpool.kpool_tail_n_write_host, tail_backing.n_write, tail.n_write, tail_offset);
  shared_kpool.tail_plan_rows += n_tail;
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
  const size_t decode_token_num = GetDecodeTokenNumThreshold();
  KLLM_CHECK_WITH_INFO(meta.q_seq_len >= 1 && meta.q_seq_len <= decode_token_num,
                       "GLM paged kpool q_seq_len must be in [1,P]");
  for (const auto* req : meta.dp_reqs) {
    KLLM_CHECK_WITH_INFO(static_cast<size_t>(req->GetInputIdsLength()) == meta.q_seq_len &&
                             req->num_accepted_tokens >= 1 &&
                             static_cast<size_t>(req->num_accepted_tokens) <= decode_token_num,
                         "invalid GLM paged kpool extend or accepted token count");
  }

  KimiK3PagedAttentionMetaBuilder::Build(meta, shared_meta);

  auto& glm5_shared = static_cast<Glm5NextSharedAttentionMeta&>(shared_meta);
  InitKpoolBasePointersIfNeeded(glm5_shared);

  auto& glm5_meta = static_cast<Glm5NextPagedAttentionMeta&>(meta);
  if (meta.q_seq_len == 1) {
    PrepareKpoolStateIndices(glm5_meta, glm5_shared);
  } else {
    PrepareKpoolWritePlan(glm5_meta, glm5_shared);
  }
  PrepareKpoolSeqLens(glm5_meta, glm5_shared);
}

void Glm5NextPagedAttentionMetaBuilder::PrepareKpoolWritePlan(Glm5NextPagedAttentionMeta& meta,
                                                              Glm5NextSharedAttentionMeta& glm5_shared) {
  auto* slots = glm5_shared.kpool_slot_resource_;
  KLLM_CHECK_WITH_INFO(slots != nullptr, "PrepareKpoolWritePlan: kpool_slot_resource_ is null");
  auto& shared = glm5_shared.kpool;
  auto& kpool = meta.kpool;
  const size_t batch = meta.dp_reqs.size();
  const size_t offset = shared.write_plan_rows;
  const size_t max_closed_pools = shared.write_plan.write_loc.shape[1];
  const size_t pool_size = config_.model_config.dsa->index_kpool;
  const size_t block_size = config_.runtime_config.attn_backend_config.block_token_num;
  KLLM_CHECK_WITH_INFO(offset + batch <= shared.write_plan.req.shape[0], "GLM kpool write plan capacity exceeded");
  kpool.kpool_write_req_host.resize(batch);
  kpool.kpool_write_start_host.resize(batch);
  // Unclosed candidate pools have no destination and are never read by the kernel.
  kpool.kpool_write_loc_host.assign(batch * max_closed_pools, -1);
  for (size_t b = 0; b < batch; ++b) {
    const auto* req = meta.dp_reqs[b];
    const size_t end = req->forwarding_tokens->size();
    const size_t start = end - req->GetInputIdsLength();
    const int slot = slots->Get(req->req_id);
    KLLM_CHECK_WITH_INFO(slot >= 0 && static_cast<size_t>(slot) < shared.dsa_kpool_state_buffer.shape[0],
                         "GLM kpool slot is out of range");
    kpool.kpool_write_req_host[b] = slot;
    kpool.kpool_write_start_host[b] = start;
    const size_t base_pool = start / pool_size;
    const size_t n_pool = end / pool_size - base_pool;
    KLLM_CHECK_WITH_INFO(n_pool <= max_closed_pools, "GLM kpool write plan pool capacity exceeded");
    for (size_t p = 0; p < n_pool; ++p) {
      const size_t pool_id = base_pool + p;
      KLLM_CHECK_WITH_INFO(pool_id / block_size < req->atb_kv_cache_base_blk_ids.size(),
                           "GLM kpool pool write is outside the block table");
      kpool.kpool_write_loc_host[b * max_closed_pools + p] =
          req->atb_kv_cache_base_blk_ids[pool_id / block_size] * block_size + pool_id % block_size;
    }
  }
  auto upload = [&](const std::vector<int32_t>& host, Tensor& view) {
    if (!host.empty()) {
      MemcpyAsync(view.GetPtr<void>(), host.data(), host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                  config_.context->device->GetH2DStream());
    }
  };
  auto& plan = kpool.write_plan;
  plan.req = shared.write_plan.req.GetView({batch}, offset);
  plan.write_start = shared.write_plan.write_start.GetView({batch}, offset);
  plan.write_loc = shared.write_plan.write_loc.GetView({batch, max_closed_pools}, offset * max_closed_pools);
  upload(kpool.kpool_write_req_host, plan.req);
  upload(kpool.kpool_write_start_host, plan.write_start);
  upload(kpool.kpool_write_loc_host, plan.write_loc);
  shared.write_plan_rows += batch;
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
