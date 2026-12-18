/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/attention_meta/glm5_next_attention_meta_builder.h"

#include <fmt/core.h>

#include <algorithm>
#include <limits>
#include <vector>

#include "cache_manager/cache_layout/glm5_int8_kv.h"
#include "configure/environment.h"
#include "device/device_types.h"
#include "device/device_utils.h"
#include "layers/kpool_types.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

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

#ifdef ENABLE_KUNLUN
// Point each DSA layer at its own contiguous [num_slots, 528] region. KDA slots
// stay null. The slab and the indexer pointer table are left alone.
void InstallGlm5Int8AttentionPool(Glm5NextSharedAttentionMeta& shared, const AttentionBuilderConfig& config) {
  if (!Glm5Int8KvEnabled() || shared.int8_attention_pool_ready || !shared.layer_kv_cache_ptr_initialized) {
    return;
  }
  KLLM_CHECK_WITH_INFO(config.model_config.mla != nullptr, "GLM5 int8 attention pool requires MLA");
  KLLM_CHECK_WITH_INFO(
      Glm5Int8MixedApplies(config.model_config.mla->kv_lora_rank, config.model_config.mla->qk_rope_head_dim),
      "GLM5 int8 attention pool requires rope 0 and a 128-aligned latent");
  const int64_t block_tokens = static_cast<int64_t>(config.runtime_config.attn_backend_config.block_token_num);
  KLLM_CHECK_WITH_INFO(block_tokens == 64, "GLM5 int8 attention pool requires 64-token blocks");

  CacheManagerConfig cache_cfg;
  KLLM_CHECK_WITH_INFO(Singleton<Environment>::GetInstance()->GetCacheManagerConfig(cache_cfg).OK() &&
                           cache_cfg.kunlun_dummy_block_num >= 1,
                       "GLM5 int8 attention pool requires kunlun_dummy_block_num >= 1");

  const auto offsets_it = config.kv_cache_layer_offsets.find("attention");
  KLLM_CHECK_WITH_INFO(offsets_it != config.kv_cache_layer_offsets.end(),
                       "GLM5 int8 attention pool is missing attention offsets");
  const int layers = static_cast<int>((shared.layer_kv_cache_ptr.GetElementNumber() - 1) / 2);
  KLLM_CHECK_WITH_INFO(layers > 0 && static_cast<int>(offsets_it->second.size()) >= layers,
                       "GLM5 int8 attention pointer table does not match the attention offsets");

  int64_t* table = shared.layer_kv_cache_ptr.GetPtr<int64_t>();
  const int64_t num_blocks = table[0];
  KLLM_CHECK_WITH_INFO(num_blocks > 1, "GLM5 int8 attention pool needs the dummy block plus a live block");
  const int64_t num_slots = Glm5Int8NumSlots(num_blocks, block_tokens);
  const size_t token_bytes = Glm5Int8MixedTokenBytes(config.model_config.mla->kv_lora_rank);
  KLLM_CHECK_WITH_INFO(token_bytes == 528, "GLM5 int8 attention row must be 528 bytes");

  const size_t nextn_layers =
      (config.runtime_config.mtp_step_num > 0) ? config.model_config.num_nextn_predict_layers : 0;
  const int layer_begin =
      (shared.is_speculative_draft && nextn_layers > 0 && static_cast<size_t>(layers) > nextn_layers)
          ? (layers - static_cast<int>(nextn_layers))
          : 0;
  std::vector<int> dsa_layers;
  dsa_layers.reserve(static_cast<size_t>(layers - layer_begin));
  for (int layer = layer_begin; layer < layers; ++layer) {
    // Non-full KDA layers are stored with a zero attention offset. A DSA layer's
    // attention region sits after its indexer, so the offset is nonzero.
    // The speculative draft slot only executes NextN layers, so omit backbone DSA layers there.
    if (offsets_it->second[static_cast<size_t>(layer)].k_offset != 0) {
      dsa_layers.push_back(layer);
    }
  }
  KLLM_CHECK_WITH_INFO(!dsa_layers.empty(), "GLM5 int8 attention pool found no DSA layers");

  const size_t layer_bytes = static_cast<size_t>(num_slots) * token_bytes;
  const size_t bytes = dsa_layers.size() * layer_bytes;
  // MTP draft runs on another ModelInput, so the pool has to be the same storage or the draft reads an empty
  // cache. It is owned by the shared attention meta (one per model, outlives every layer and every ModelInput
  // slot) rather than a process-lifetime static, so its lifetime follows the model and the destructor order is
  // no longer tied to static teardown. A geometry change is a configuration error: this builder cannot report a
  // Status (the Build override returns void), so it stays a hard failure with the offending numbers in it.
  Tensor& pool = shared.int8_attention_pool;
  KLLM_CHECK_WITH_INFO(pool.GetPtr<void>(false) == nullptr ||
                           (shared.int8_attention_pool_blocks == num_blocks && pool.GetTotalBytes() == bytes),
                       fmt::format("GLM5 int8 sidecar pool geometry changed: blocks {} -> {}, bytes {} -> {}",
                                   shared.int8_attention_pool_blocks, num_blocks, pool.GetTotalBytes(), bytes));
  if (pool.GetPtr<void>(false) == nullptr) {
    pool = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {bytes});
    Memset(pool.GetPtr<void>(), 0, bytes);
    shared.int8_attention_pool_blocks = num_blocks;
    KLLM_LOG_INFO << fmt::format("GLM5 int8 sidecar attention pool: dsa_layers={} blocks={} slots={} bytes={}",
                                 dsa_layers.size(), num_blocks, num_slots, bytes);
  }
  uint8_t* base = shared.int8_attention_pool.GetPtr<uint8_t>();
  for (int layer = 0; layer < layers; ++layer) {
    table[1 + layer * 2] = 0;
    table[1 + layer * 2 + 1] = 0;
  }
  for (size_t ordinal = 0; ordinal < dsa_layers.size(); ++ordinal) {
    const int layer = dsa_layers[ordinal];
    const int64_t layer_base = reinterpret_cast<int64_t>(base + ordinal * layer_bytes);
    table[1 + layer * 2] = layer_base;
    table[1 + layer * 2 + 1] = layer_base;
  }
  shared.int8_attention_pool_ready = true;
}

// The mixed-cache kernel reads this pool, not the 506880-byte block copied in ModelBuilder.
// Copy one physical block, once, before the first attention read of the private id.
bool CopyInt8SidecarBlockOnce(Glm5NextSharedAttentionMeta& shared, const AttentionBuilderConfig& config, int src,
                              int dst) {
  if (!shared.int8_attention_pool_ready || src < 0 || dst < 0 || src == dst) {
    return false;
  }
  const size_t block_tokens = config.runtime_config.attn_backend_config.block_token_num;
  const size_t pool_bytes = shared.int8_attention_pool.GetTotalBytes();
  uint8_t* base = shared.int8_attention_pool.GetPtr<uint8_t>();
  Stream& stream = config.context->device->GetPrimaryComputeStream();
  const bool copied = CopyGlm5Int8SidecarBlock(base, pool_bytes, shared.int8_attention_pool_blocks, block_tokens, src,
                                               dst, [&](uint8_t* dst_ptr, const uint8_t* src_ptr, size_t bytes) {
                                                 MemcpyAsync(dst_ptr, src_ptr, bytes, MEMCPY_DEVICE_TO_DEVICE, stream);
                                               });
  if (!copied) {
    // CopyGlm5Int8SidecarBlock only fails when the pool geometry does not match (row width, block count or a
    // bad src/dst). Attention reads this private page, so staying quiet would serve the previous occupant's
    // latent/scale/DSA bytes to the hit request. The geometry is fixed at init, so make it a hard error.
    KLLM_CHECK_WITH_INFO(copied, fmt::format("GLM5 int8 sidecar copy failed: src={} dst={} pool_bytes={} blocks={} "
                                             "block_tokens={}",
                                             src, dst, pool_bytes, shared.int8_attention_pool_blocks, block_tokens));
    return false;
  }
  // The copy has to be visible before the attention kernels read the private page: on Kunlun
  // xpu_memcpy_async is DMA and does NOT share the in-stream FIFO with kernel launches
  // (see CopyLayer and the NextN hidden hand-off in common_model for the same constraint),
  // so same-stream order is not enough. The wait costs ~10-50us once per hitting request
  // per pool, against a 40ms+ TTFT.
  StreamSynchronize(stream);
  return true;
}

void CopyInt8SidecarForRequests(Glm5NextSharedAttentionMeta& shared, const AttentionBuilderConfig& config,
                                const std::vector<ForwardRequest*>& reqs) {
  if (!Glm5Int8KvEnabled() || !shared.int8_attention_pool_ready) {
    return;
  }
  // boundary 页是请求私有的：每个池各初始化一次。标志挂在请求对象上（ModelInput 每步重建
  // reqs，放在 ForwardRequest 里会被重置），同一步内多次构建（多 bucket、逐请求 replay）
  // 都不会丢；main/draft 各有自己的 pool，所以两个标志分开。
  for (const auto* req : reqs) {
    if (req == nullptr) {
      continue;
    }
    bool* copied = shared.is_speculative_draft ? req->nextn_sidecar_copied_draft : req->nextn_sidecar_copied_main;
    if (copied == nullptr || *copied) {
      continue;
    }
    if (CopyInt8SidecarBlockOnce(shared, config, req->nextn_boundary_src_block, req->nextn_boundary_dst_block)) {
      *copied = true;
    }
  }
}
#endif

}  // namespace

// ── Flash builder ──────────────────────────────────────────────────────────

void Glm5NextFlashAttentionMetaBuilder::Build(FlashAttentionMeta& meta, SharedAttentionMeta& shared_meta,
                                              size_t dp_total_prefix_len) {
  // Inherit full KimiK3 flash build: MLA + DSA + Indexer + mamba + conv1d + chunkKDA.
  KimiK3FlashAttentionMetaBuilder::Build(meta, shared_meta, dp_total_prefix_len);

  auto& glm5_shared = static_cast<Glm5NextSharedAttentionMeta&>(shared_meta);
  InitKpoolBasePointersIfNeeded(glm5_shared);
#ifdef ENABLE_KUNLUN
  InstallGlm5Int8AttentionPool(glm5_shared, config_);
  CopyInt8SidecarForRequests(glm5_shared, config_, meta.dp_reqs);
#endif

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
#if defined(ENABLE_KUNLUN)
  // Kunlun: the pooled index cache stores one bf16 [index_head_dim] row per pool,
  // while a physical DSA cache block holds every layer's region: this layer's next
  // block starts `attn_backend_config.block_size` bytes later. One block therefore
  // holds block_token_num / pool_size pools and index_rows_per_block rows of the
  // bf16 row space, so KpoolWriteLoc's last argument is the physical row stride.
  KLLM_CHECK_WITH_INFO(config_.model_config.dsa->index_head_dim > 0 &&
                           config_.runtime_config.attn_backend_config.block_size > 0,
                       "GLM kpool needs a positive index head dim and DSA block byte size");
  const int32_t index_rows_per_block = static_cast<int32_t>(
      config_.runtime_config.attn_backend_config.block_size /
      (config_.model_config.dsa->index_head_dim * GetTypeSize(TYPE_BF16)));
  const int pools_per_block = std::max(static_cast<int>(block_token_num) / pool_size, 1);
#else
  // Other backends keep the original slot encoding that their consumers expect:
  // block_token_num slots per page and location = block * block_token_num + slot.
  const int32_t index_rows_per_block = static_cast<int32_t>(block_token_num);
  const int pools_per_block = static_cast<int>(block_token_num);
#endif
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
#ifdef ENABLE_KUNLUN
  kpool.kpool_gather_loc_host.clear();
  kpool.kpool_gather_pool_num = 0;
#endif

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
      const size_t blk = static_cast<size_t>(pool_id) / pools_per_block;
      KLLM_CHECK_WITH_INFO(blk < req->atb_kv_cache_base_blk_ids.size(),
                           "GLM kpool pool write is outside the block table");
      const int32_t write_loc =
          KpoolWriteLoc(req->atb_kv_cache_base_blk_ids[blk], pool_id % pools_per_block, index_rows_per_block);
      kpool.kpool_assemble_write_loc_host.push_back(write_loc);
    }

#ifdef ENABLE_KUNLUN
    // Ranking reads every pool this request has, including earlier chunks.
    const int last_pool = seq_len / pool_size;
    for (int pool_id = 0; pool_id < last_pool; ++pool_id) {
      const size_t blk = static_cast<size_t>(pool_id) / pools_per_block;
      KLLM_CHECK_WITH_INFO(blk < req->atb_kv_cache_base_blk_ids.size(), "GLM kpool gather is outside the block table");
      kpool.kpool_gather_loc_host.push_back(
          KpoolWriteLoc(req->atb_kv_cache_base_blk_ids[blk], pool_id % pools_per_block, index_rows_per_block));
    }
    kpool.kpool_gather_pool_num += last_pool;
#endif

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

#ifdef ENABLE_KUNLUN
  // GetView offsets a pointer without checking the accumulated plan size.
  const size_t gather_rows = kpool.kpool_gather_loc_host.size();
  KLLM_CHECK_WITH_INFO(shared_kpool.gather_plan_rows + gather_rows <= shared_kpool.max_gather_plan_rows,
                       "GLM kpool gather plan capacity exceeded");
  upload_column(kpool.kpool_gather_loc_host, shared_kpool.gather_loc_tensor, kpool.gather_loc_tensor,
                shared_kpool.gather_plan_rows);
  shared_kpool.gather_plan_rows += gather_rows;
#endif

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
  std::vector<int32_t> local_lengths;
  for (const auto* req : meta.dp_reqs) {
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int extend_len = static_cast<int>(req->GetInputIdsLength());
    const int prefix_len = seq_len - extend_len;
    for (int i = 1; i <= extend_len; ++i) {
      meta.kpool.kpool_seq_lens_host.push_back(prefix_len + i);
      // Same loop, same length: row i-1 of this request keeps i columns.
      local_lengths.push_back(i);
    }
  }
  if (!local_lengths.empty() && glm5_shared.kpool.kpool_local_lengths_tensor.GetPtr<void>() != nullptr) {
    meta.kpool.kpool_local_lengths_tensor = glm5_shared.kpool.kpool_local_lengths_tensor.GetView(
        {local_lengths.size()}, glm5_shared.kpool.kpool_local_lengths_tensor.shape[0]);
    glm5_shared.kpool.kpool_local_lengths_tensor.shape[0] +=
        meta.kpool.kpool_local_lengths_tensor.GetElementNumber();
    MemcpyAsync(meta.kpool.kpool_local_lengths_tensor.GetPtr<void>(), local_lengths.data(),
                local_lengths.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                config_.context->device->GetH2DStream());
  }

  meta.kpool.kpool_seq_lens_tensor = glm5_shared.kpool.kpool_seq_lens_tensor.GetView(
      {meta.kpool.kpool_seq_lens_host.size()}, glm5_shared.kpool.kpool_seq_lens_tensor.shape[0]);
  glm5_shared.kpool.kpool_seq_lens_tensor.shape[0] += meta.kpool.kpool_seq_lens_tensor.GetElementNumber();
  MemcpyAsync(meta.kpool.kpool_seq_lens_tensor.GetPtr<void>(), meta.kpool.kpool_seq_lens_host.data(),
              meta.kpool.kpool_seq_lens_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              config_.context->device->GetH2DStream());
#if defined(ENABLE_KUNLUN)
  // The pool count and the tail-ring remainder follow from the same per-token
  // lengths, so derive them here once instead of in every indexer layer.
  const int pool_size =
      static_cast<int>(config_.model_config.dsa ? config_.model_config.dsa->index_kpool : 1);
  const size_t tokens = meta.kpool.kpool_seq_lens_host.size();
  std::vector<int32_t> visible_host(tokens);
  std::vector<int32_t> tail_remainder_host(tokens);
  for (size_t i = 0; i < tokens; ++i) {
    visible_host[i] = meta.kpool.kpool_seq_lens_host[i] / pool_size;
    tail_remainder_host[i] = meta.kpool.kpool_seq_lens_host[i] % pool_size;
  }
  meta.kpool.kpool_visible_lengths_tensor = glm5_shared.kpool.kpool_visible_lengths_tensor.GetView(
      {tokens}, glm5_shared.kpool.kpool_visible_lengths_tensor.shape[0]);
  glm5_shared.kpool.kpool_visible_lengths_tensor.shape[0] += meta.kpool.kpool_visible_lengths_tensor.GetElementNumber();
  MemcpyAsync(meta.kpool.kpool_visible_lengths_tensor.GetPtr<void>(), visible_host.data(),
              visible_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              config_.context->device->GetH2DStream());
  meta.kpool.kpool_tail_lengths_tensor = glm5_shared.kpool.kpool_tail_lengths_tensor.GetView(
      {tokens}, glm5_shared.kpool.kpool_tail_lengths_tensor.shape[0]);
  glm5_shared.kpool.kpool_tail_lengths_tensor.shape[0] += meta.kpool.kpool_tail_lengths_tensor.GetElementNumber();
  MemcpyAsync(meta.kpool.kpool_tail_lengths_tensor.GetPtr<void>(), tail_remainder_host.data(),
              tail_remainder_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              config_.context->device->GetH2DStream());
  // The all-visible expand path reads those same numbers packed in one buffer:
  // [lengths, {0, rows}, pool counts, tail remainders]. Build it here so no indexer
  // layer has to repack and upload it. Lengths are clamped to the width the expand
  // kernel accepts; a step whose longest request is wider than that never enters the
  // path, so it is skipped instead of uploaded.
  const int index_topk = static_cast<int>(config_.model_config.dsa ? config_.model_config.dsa->index_topk : 0);
  const int visible_width = index_topk + pool_size - 1;
  int longest = 0;
  for (size_t i = 0; i < tokens; ++i) {
    longest = std::max(longest, meta.kpool.kpool_seq_lens_host[i]);
  }
  meta.kpool.kpool_visible_row_data_tensor = Tensor();
  if (visible_width > 0 && longest <= visible_width &&
      glm5_shared.kpool.kpool_visible_row_data_tensor.GetPtr<void>() != nullptr) {
    const size_t packed_rows = tokens;
    std::vector<int32_t> packed_host(packed_rows * 3 + 2, 0);
    for (size_t i = 0; i < packed_rows; ++i) {
      const int32_t len = std::min(meta.kpool.kpool_seq_lens_host[i], visible_width);
      packed_host[i] = len;
      packed_host[packed_rows + 2 + i] = len / pool_size;
      packed_host[2 * packed_rows + 2 + i] = len % pool_size;
    }
    packed_host[packed_rows] = 0;
    packed_host[packed_rows + 1] = static_cast<int32_t>(packed_rows);
    meta.kpool.kpool_visible_row_data_tensor = glm5_shared.kpool.kpool_visible_row_data_tensor.GetView(
        {packed_host.size()}, glm5_shared.kpool.kpool_visible_row_data_tensor.shape[0]);
    glm5_shared.kpool.kpool_visible_row_data_tensor.shape[0] +=
        meta.kpool.kpool_visible_row_data_tensor.GetElementNumber();
    MemcpyAsync(meta.kpool.kpool_visible_row_data_tensor.GetPtr<void>(), packed_host.data(),
                packed_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                config_.context->device->GetH2DStream());
  }
  // These copies share the H2D stream with kpool_seq_lens_tensor above and are
  // recorded before h2d_atb_event (model_input PrepareATBKVCache), which layer 0
  // waits on before any attention kernel, so no extra drain is needed here.
  // Request boundaries and the identity page table depend only on the request
  // shapes, so build them here instead of in every indexer layer.
  meta.kpool.kpool_query_starts_host.assign(1, 0);
  for (const auto* req : meta.dp_reqs) {
    meta.kpool.kpool_query_starts_host.push_back(meta.kpool.kpool_query_starts_host.back() +
                                                 static_cast<int32_t>(req->GetInputIdsLength()));
  }
  const size_t starts = meta.kpool.kpool_query_starts_host.size();
  meta.kpool.kpool_query_starts_tensor = glm5_shared.kpool.kpool_query_starts_tensor.GetView(
      {starts}, glm5_shared.kpool.kpool_query_starts_tensor.shape[0]);
  glm5_shared.kpool.kpool_query_starts_tensor.shape[0] +=
      meta.kpool.kpool_query_starts_tensor.GetElementNumber();
  MemcpyAsync(meta.kpool.kpool_query_starts_tensor.GetPtr<void>(), meta.kpool.kpool_query_starts_host.data(),
              starts * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, config_.context->device->GetH2DStream());

  int max_seq = 0;
  for (size_t i = 0; i < tokens; ++i) {
    max_seq = std::max(max_seq, meta.kpool.kpool_seq_lens_host[i]);
  }
  const int page_stride = std::max((max_seq + kKpoolPageSize - 1) / kKpoolPageSize, 1);
  const size_t requests = meta.dp_reqs.size();
  std::vector<int32_t> pages_host(requests * static_cast<size_t>(page_stride));
  // INT8 attention gathers physical slots. fast_topk_transform_expand already
  // does `page_table[t/64] * 64 + t%64`, so the page table has to be the block
  // id. An identity table forces a second full-history transform (21ms on an
  // 8192x32k chunk, more than the INT8 kernel saves over BF16).
  const bool physical_pages = Glm5Int8KvEnabled();
  int table_cols = 0;
  if (physical_pages) {
    KLLM_CHECK_WITH_INFO(meta.block_table.shape.size() == 2,
                         "GLM5 int8 kpool page table needs the attention block table");
    table_cols = static_cast<int>(meta.block_table.shape[1]);
    KLLM_CHECK_WITH_INFO(meta.block_table_host.size() >= requests * static_cast<size_t>(table_cols),
                         "GLM5 int8 block table is shorter than the kpool page table");
  }
  for (size_t seq = 0; seq < requests; ++seq) {
    for (int page = 0; page < page_stride; ++page) {
      int32_t value = page;
      if (physical_pages) {
        const int32_t blk = page < table_cols ? meta.block_table_host[seq * static_cast<size_t>(table_cols) + page] : 0;
        value = blk > 0 ? blk : 0;
      }
      pages_host[seq * static_cast<size_t>(page_stride) + page] = value;
    }
  }
  meta.kpool.kpool_pages_tensor = glm5_shared.kpool.kpool_pages_tensor.GetView(
      {pages_host.size()}, glm5_shared.kpool.kpool_pages_tensor.shape[0]);
  glm5_shared.kpool.kpool_pages_tensor.shape[0] += meta.kpool.kpool_pages_tensor.GetElementNumber();
  MemcpyAsync(meta.kpool.kpool_pages_tensor.GetPtr<void>(), pages_host.data(),
              pages_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              config_.context->device->GetH2DStream());
  // Per-request LoD pairs. Both members follow from the boundaries and the
  // per-token lengths above, so they are step-invariant.
  meta.kpool.kpool_qlod_host.assign(2 * requests, 0);
  meta.kpool.kpool_kvlod_host.assign(2 * requests, 0);
  for (size_t seq = 0; seq < requests; ++seq) {
    const int32_t begin = meta.kpool.kpool_query_starts_host[seq];
    const int32_t end = meta.kpool.kpool_query_starts_host[seq + 1];
    meta.kpool.kpool_qlod_host[2 * seq + 1] = end - begin;
    meta.kpool.kpool_kvlod_host[2 * seq + 1] =
        end > begin ? meta.kpool.kpool_seq_lens_host[end - 1] / pool_size : 0;
  }
  const size_t lods = meta.kpool.kpool_qlod_host.size();
  meta.kpool.kpool_qlod_tensor = glm5_shared.kpool.kpool_qlod_tensor.GetView(
      {lods}, glm5_shared.kpool.kpool_qlod_tensor.shape[0]);
  glm5_shared.kpool.kpool_qlod_tensor.shape[0] += meta.kpool.kpool_qlod_tensor.GetElementNumber();
  MemcpyAsync(meta.kpool.kpool_qlod_tensor.GetPtr<void>(), meta.kpool.kpool_qlod_host.data(),
              lods * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, config_.context->device->GetH2DStream());
  meta.kpool.kpool_kvlod_tensor = glm5_shared.kpool.kpool_kvlod_tensor.GetView(
      {lods}, glm5_shared.kpool.kpool_kvlod_tensor.shape[0]);
  glm5_shared.kpool.kpool_kvlod_tensor.shape[0] += meta.kpool.kpool_kvlod_tensor.GetElementNumber();
  MemcpyAsync(meta.kpool.kpool_kvlod_tensor.GetPtr<void>(), meta.kpool.kpool_kvlod_host.data(),
              lods * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, config_.context->device->GetH2DStream());
#endif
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
#ifdef ENABLE_KUNLUN
  InstallGlm5Int8AttentionPool(glm5_shared, config_);
  CopyInt8SidecarForRequests(glm5_shared, config_, meta.dp_reqs);
#endif

  auto& glm5_meta = static_cast<Glm5NextPagedAttentionMeta&>(meta);
  if (meta.q_seq_len == 1) {
    PrepareKpoolStateIndices(glm5_meta, glm5_shared);
  } else {
    PrepareKpoolWritePlan(glm5_meta, glm5_shared);
  }
  PrepareKpoolSeqLens(glm5_meta, glm5_shared);
#ifdef ENABLE_KUNLUN
  glm5_meta.kpool.kunlun_kpool_verify.clear();
  if (meta.q_seq_len == 1 && !meta.dp_reqs.empty()) {
    PrepareSparseMlaDecode(glm5_meta, glm5_shared);
    PrepareKpoolDecode(glm5_meta, glm5_shared);
  } else if (meta.q_seq_len > 1) {
    const size_t visible_limit = config_.model_config.dsa->index_topk + config_.model_config.dsa->index_kpool - 1;
    if (std::any_of(meta.dp_reqs.begin(), meta.dp_reqs.end(), [visible_limit](const auto* req) {
          return req->forwarding_tokens->size() > visible_limit;
        })) {
      PrepareKpoolDecode(glm5_meta, glm5_shared);
    }
  }
#endif
}

#ifdef ENABLE_KUNLUN
void Glm5NextPagedAttentionMetaBuilder::PrepareSparseMlaDecode(Glm5NextPagedAttentionMeta& meta,
                                                               Glm5NextSharedAttentionMeta& glm5_shared) {
  const size_t batch = meta.dp_reqs.size();
  const size_t max_seq = config_.runtime_config.max_seq_len;
  const size_t block_tokens = config_.runtime_config.attn_backend_config.block_token_num;
  const auto* mla = config_.model_config.mla;
  KLLM_CHECK_WITH_INFO(batch > 0 && batch <= config_.runtime_config.max_batch_size && max_seq > 0 &&
                           block_tokens > 0 && mla != nullptr && mla->kv_lora_rank > 0 &&
                           config_.model_config.head_num > 0 && config_.model_config.dsa != nullptr &&
                           config_.model_config.dsa->index_topk > 0 &&
                           max_seq <= static_cast<size_t>(std::numeric_limits<int32_t>::max() - 1) / batch,
                       "GLM sparse decode workspace dimensions or int32 LoD capacity are invalid");
  const size_t table_cols = DivRoundUp(max_seq, block_tokens);
  // Every decode gather and its attention consumer use the primary stream.
  // Keeping a full max_seq history for every exact batch wastes O(B^2) memory;
  // a shared max-batch buffer is sufficient and retains graph pointer stability.
  auto& workspace = glm5_shared.kpool.kunlun_sparse_decode_workspace;
  const size_t max_batch = static_cast<size_t>(config_.runtime_config.max_batch_size);
  const size_t kv_rank = static_cast<size_t>(mla->kv_lora_rank);
  KLLM_CHECK_WITH_INFO(max_seq <= (std::numeric_limits<size_t>::max() / sizeof(uint16_t) / kv_rank - 1) / max_batch,
                       "GLM sparse decode workspace capacity overflows");
  const std::vector<size_t> workspace_shape{max_batch * max_seq + 1, kv_rank};
  // INT8 decode gathers top-k slots from the sidecar. It does not materialize
  // this BF16 copy of the full history.
  const bool int8_kv = Glm5Int8KvEnabled();
  if (!int8_kv) {
    if (workspace.GetPtr<void>(false) == nullptr) {
      workspace = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, workspace_shape);
    }
    KLLM_CHECK_WITH_INFO(workspace.shape == workspace_shape, "GLM sparse decode shared workspace geometry changed");
  }
  auto& backing = glm5_shared.kpool.kunlun_sparse_decode[batch];
  if (backing.max_seq_len == 0) {
    backing.lod_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2 * (batch + 1)});
    backing.lod_device = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2 * (batch + 1)});
    backing.seq_lens_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {batch});
    backing.seq_lens = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {batch});
    backing.table_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {batch, table_cols});
    backing.table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {batch, table_cols});
    // Row 0 is a zero padding sink. The paged cache layout itself is unchanged.
    if (!int8_kv) {
      backing.dense_kv = workspace.GetView({batch * max_seq + 1, kv_rank}, 0);
    }
    // Match the actual Kunlun producer row width: XFA requires even topk, not
    // the CUDA flash_mla align64 storage width. packed_indices stays 2051 wide.
    const size_t index_cols = DivRoundUp(static_cast<size_t>(config_.model_config.dsa->index_topk +
                                                            config_.model_config.dsa->index_kpool - 1),
                                         size_t{2}) * 2;
    backing.global_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {batch, index_cols});
    // Global head_num is an upper bound for the local TP head count.
    backing.stats = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                           {2 * batch * config_.model_config.head_num});
    backing.max_seq_len = max_seq;
  }
  KLLM_CHECK_WITH_INFO(backing.max_seq_len == max_seq && backing.table.shape[1] == table_cols,
                       "GLM sparse decode workspace geometry changed after allocation");
  auto* qlod = backing.lod_host.GetPtr<int32_t>();
  auto* kvlod = qlod + batch + 1;
  auto* lens = backing.seq_lens_host.GetPtr<int32_t>();
  auto* table = backing.table_host.GetPtr<int32_t>();
  std::fill(table, table + batch * table_cols, -1);
  qlod[0] = 0;
  kvlod[0] = 0;
  for (size_t row = 0; row < batch; ++row) {
    const auto* req = meta.dp_reqs[row];
    const size_t len = req->forwarding_tokens->size();
    const size_t pages = DivRoundUp(len, block_tokens);
    KLLM_CHECK_WITH_INFO(req->GetInputIdsLength() == 1 && len > 0 && len <= max_seq &&
                             req->atb_kv_cache_base_blk_ids.size() >= pages,
                         "GLM sparse decode length or block table is invalid");
    qlod[row + 1] = static_cast<int32_t>(row + 1);
    lens[row] = static_cast<int32_t>(len);
    kvlod[row + 1] = kvlod[row] + lens[row];
    for (size_t page = 0; page < pages; ++page) {
      const int32_t block = req->atb_kv_cache_base_blk_ids[page];
      KLLM_CHECK_WITH_INFO(block >= 0, "GLM sparse decode block id is negative");
      table[row * table_cols + page] = block;
    }
  }
  Stream& h2d = config_.context->device->GetH2DStream();
  MemcpyAsync(backing.lod_device.GetPtr<void>(), qlod, backing.lod_host.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, h2d);
  MemcpyAsync(backing.seq_lens.GetPtr<void>(), lens, backing.seq_lens_host.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, h2d);
  MemcpyAsync(backing.table.GetPtr<void>(), table, backing.table_host.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, h2d);
  meta.kpool.kunlun_sparse_decode = backing;
}

void Glm5NextPagedAttentionMetaBuilder::PrepareKpoolDecode(Glm5NextPagedAttentionMeta& meta,
                                                           Glm5NextSharedAttentionMeta& glm5_shared) {
  const size_t batch = meta.dp_reqs.size();
  if (meta.q_seq_len == 1) {
    auto& b = glm5_shared.kpool.kunlun_kpool_decode[batch];
    PrepareKpoolDecodeStep(meta, glm5_shared, b, 0);
    meta.kpool.kunlun_kpool_decode = b;
    return;
  }
  auto& queries = glm5_shared.kpool.kunlun_kpool_verify[{batch, meta.q_seq_len}];
  queries.resize(meta.q_seq_len);
  for (size_t t = 0; t < meta.q_seq_len; ++t) {
    PrepareKpoolDecodeStep(meta, glm5_shared, queries[t], t);
  }
  meta.kpool.kunlun_kpool_verify = queries;
}

void Glm5NextPagedAttentionMetaBuilder::PrepareKpoolDecodeStep(Glm5NextPagedAttentionMeta& meta,
                                                               Glm5NextSharedAttentionMeta& glm5_shared,
                                                               KunlunKpoolDecodeMeta& b, size_t t) {
  const size_t batch = meta.dp_reqs.size();
  const auto* dsa = config_.model_config.dsa;
  const size_t max_seq = config_.runtime_config.max_seq_len;
  const size_t block_tokens = config_.runtime_config.attn_backend_config.block_token_num;
  const size_t max_req = glm5_shared.kpool.dsa_kpool_state_buffer.shape[0];
  const size_t q_len = meta.q_seq_len;
  const auto& state_indices = q_len == 1 ? meta.kpool.kpool_state_indices_host : meta.kpool.kpool_write_req_host;
  KLLM_CHECK_WITH_INFO(batch > 0 && dsa != nullptr && dsa->index_kpool == 4 && dsa->index_head_dim == 128 &&
                           dsa->index_topk == 2048 && dsa->index_n_heads > 0 && block_tokens == 64 && max_req > 0 &&
                           state_indices.size() == batch &&
                           (q_len > 1 || meta.kpool.kunlun_sparse_decode.max_seq_len == max_seq),
                       fmt::format("GLM kpool decode metadata geometry is invalid: index_kpool={} index_head_dim={} "
                                   "index_topk={} block_token_num={} batch={} max_req={} max_seq={}",
                                   dsa->index_kpool, dsa->index_head_dim, dsa->index_topk, block_tokens, batch, max_req,
                                   max_seq));
  const size_t max_pools = std::max<size_t>(max_seq / static_cast<size_t>(dsa->index_kpool), 1);
  const size_t token_pages = DivRoundUp(max_seq, block_tokens);
  const size_t table_cols = 4 * (token_pages - 1) + 1;
  const size_t page_stride = DivRoundUp(max_seq, static_cast<size_t>(kKpoolPageSize));
  const size_t tail_size = 3 + GetDecodeTokenNumThreshold();
  // The expand kernel only accepts an out_stride of block_topk * ratio + ratio - 1,
  // which is also the packed column count published below.
  const size_t index_out_cols = static_cast<size_t>(dsa->index_topk) + static_cast<size_t>(dsa->index_kpool) - 1;
  const size_t score_stride = std::max(max_pools, index_out_cols);
  const size_t block_bytes = config_.runtime_config.attn_backend_config.block_size;
  KLLM_CHECK_WITH_INFO(block_bytes > 0 && block_bytes % (128 * sizeof(uint16_t)) == 0,
                       "GLM kpool physical block is not a whole bf16 index row");
  const int64_t rows_per_block = static_cast<int64_t>(block_bytes / (128 * sizeof(uint16_t)));
  const auto device = MemoryLocation::LOCATION_DEVICE;
  // One gather backing for every bucket, sized by the configured batch envelope.
  // First decode step allocates it, and it is never grown or freed afterwards so
  // a captured graph keeps valid addresses. Buckets only hold fixed shapes.
  if (kpool_gathered_backing_.GetPtr<void>(false) == nullptr) {
    // Gathered rows are packed by batch row, not by state slot, so the batch
    // envelope is the only bound. max_req sizes the state-slot dimension and
    // would over-allocate by the M>1 factor for no benefit.
    kpool_gathered_batch_capacity_ = static_cast<size_t>(config_.runtime_config.max_batch_size);
    kpool_gathered_pools_capacity_ = max_pools;
    kpool_gathered_backing_ =
        Tensor(device, TYPE_BF16, {kpool_gathered_batch_capacity_, kpool_gathered_pools_capacity_, 128});
  }
  const std::vector<size_t> gathered_shape{kpool_gathered_batch_capacity_, kpool_gathered_pools_capacity_, 128};
  KLLM_CHECK_WITH_INFO(kpool_gathered_pools_capacity_ == max_pools && kpool_gathered_batch_capacity_ >= batch &&
                           kpool_gathered_backing_.shape == gathered_shape,
                       "GLM kpool decode gather backing capacity changed");
  if (b.max_seq_len == 0) {
    const auto host = MemoryLocation::LOCATION_HOST;
    b.params_host = Tensor(host, TYPE_INT64, {3 * batch});
    b.params = Tensor(device, TYPE_INT64, {3 * batch});
    b.table_host = Tensor(host, TYPE_INT32, {max_req, table_cols});
    b.table = Tensor(device, TYPE_INT32, {max_req, table_cols});
    b.meta_host = Tensor(host, TYPE_INT32, {4 * batch + 2});
    b.meta = Tensor(device, TYPE_INT32, {4 * batch + 2});
    b.score_loc_host = Tensor(host, TYPE_INT64, {batch, max_pools});
    b.score_loc = Tensor(device, TYPE_INT64, {batch, max_pools});
    std::fill(b.score_loc_host.GetPtr<int64_t>(), b.score_loc_host.GetPtr<int64_t>() + batch * max_pools, 0);
    Memset(b.score_loc.GetPtr<void>(), 0, b.score_loc.GetTotalBytes());
    if (q_len > 1) {
      b.seq_lens_host = Tensor(host, TYPE_INT32, {batch});
      b.seq_lens = Tensor(device, TYPE_INT32, {batch});
    }
    b.pages = Tensor(device, TYPE_INT32, {batch, page_stride});
    b.tail_k = Tensor(device, TYPE_BF16, {max_req, tail_size, 128});
    b.tail_score = Tensor(device, TYPE_BF16, {max_req, tail_size, 128});
    b.gathered = kpool_gathered_backing_.GetView({batch, max_pools, 128});
    b.rotated = Tensor(device, TYPE_BF16, {batch, static_cast<size_t>(dsa->index_n_heads), 128});
    b.weights = Tensor(device, TYPE_FP32, {batch, static_cast<size_t>(dsa->index_n_heads)});
    b.logits = Tensor(device, TYPE_FP32, {batch, score_stride});
    b.mqa_logits = Tensor(device, TYPE_FP32, {batch, max_pools});
    b.packed_indices = Tensor(device, TYPE_INT32, {batch, index_out_cols});
    std::vector<int32_t> pages(batch * page_stride);
    for (size_t row = 0; row < batch; ++row) {
      for (size_t page = 0; page < page_stride; ++page) pages[row * page_stride + page] = static_cast<int32_t>(page);
    }
    Memcpy(b.pages.GetPtr<void>(), pages.data(), pages.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);
    std::fill(b.table_host.GetPtr<int32_t>(), b.table_host.GetPtr<int32_t>() + max_req * table_cols, 0);
    Memset(b.table.GetPtr<void>(), 0, b.table.GetTotalBytes());
    b.max_seq_len = max_seq;
  }
  KLLM_CHECK_WITH_INFO(b.max_seq_len == max_seq && b.table.shape[0] == max_req && b.table.shape[1] == table_cols,
                       "GLM kpool decode metadata capacity changed");
  auto* params = b.params_host.GetPtr<int64_t>();
  auto* table = b.table_host.GetPtr<int32_t>();
  auto* pools = b.meta_host.GetPtr<int32_t>();
  auto* tails = pools + batch;
  auto* qlod = pools + 2 * batch;
  auto* score_lod = pools + 3 * batch + 1;
  auto* score_loc = b.score_loc_host.GetPtr<int64_t>();
  Stream& h2d = config_.context->device->GetH2DStream();
  score_lod[0] = 0;
  for (size_t row = 0; row < batch; ++row) {
    const auto* req = meta.dp_reqs[row];
    const int slot = state_indices[row];
    const size_t len = req->forwarding_tokens->size() - q_len + t + 1;
    if (q_len > 1) b.seq_lens_host.GetPtr<int32_t>()[row] = static_cast<int32_t>(len);
    const size_t pages_used = DivRoundUp(len, block_tokens);
    KLLM_CHECK_WITH_INFO(slot >= 0 && static_cast<size_t>(slot) < max_req && len > 0 && len <= max_seq &&
                             req->atb_kv_cache_base_blk_ids.size() >= pages_used,
                         "GLM kpool decode state slot, length or block table is invalid");
    params[row] = slot;
    params[batch + row] = static_cast<int64_t>(len - 1);
    params[2 * batch + row] = 1;  // every actual row in this exact-bs bucket is active
    pools[row] = static_cast<int32_t>(len / 4);
    tails[row] = static_cast<int32_t>(len % 4);
    qlod[row] = static_cast<int32_t>(row);
    // The all-visible expansion ignores scores. Keep one safe dummy score row
    // per visible request, and pack ranked requests after it. Both the batch
    // shape and allocation addresses stay fixed; only this device LoD changes.
    score_lod[row + 1] = score_lod[row] + (pools[row] > 512 ? pools[row] : 1);
    const size_t row_off = static_cast<size_t>(slot) * table_cols;
    for (size_t page = 0; page < pages_used; ++page) {
      const int32_t block = req->atb_kv_cache_base_blk_ids[page];
      KLLM_CHECK_WITH_INFO(block >= 0, "GLM kpool decode block id is negative");
      table[row_off + 4 * page] = block;
    }
    // Clear any stale block IDs left behind when a state slot is reused by a shorter request.
    size_t tail_clear = pages_used;
    while (tail_clear < token_pages && table[row_off + 4 * tail_clear] != 0) {
      table[row_off + 4 * tail_clear] = 0;
      ++tail_clear;
    }
    const size_t copy_pages = std::max(pages_used, tail_clear);
    const size_t copy_elems = (copy_pages > 0) ? (4 * (copy_pages - 1) + 1) : 0;
    if (copy_elems > 0) {
      MemcpyAsync(b.table.GetPtr<int32_t>() + row_off, table + row_off, copy_elems * sizeof(int32_t),
                  MEMCPY_HOST_TO_DEVICE, h2d);
    }
    if (pools[row] > 512) {
      for (int pool = 0; pool < pools[row]; ++pool) {
        const int32_t block = req->atb_kv_cache_base_blk_ids[static_cast<size_t>(pool) / 16];
        score_loc[score_lod[row] + pool] = static_cast<int64_t>(block) * rows_per_block + pool % 16;
      }
    } else {
      score_loc[score_lod[row]] = 0;
    }
  }
  qlod[batch] = static_cast<int32_t>(batch);
  MemcpyAsync(b.params.GetPtr<void>(), params, b.params_host.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, h2d);
  MemcpyAsync(b.meta.GetPtr<void>(), pools, b.meta_host.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, h2d);
  if (score_lod[batch] > 0) {
    MemcpyAsync(b.score_loc.GetPtr<void>(), score_loc, static_cast<size_t>(score_lod[batch]) * sizeof(int64_t),
                MEMCPY_HOST_TO_DEVICE, h2d);
  }
  if (q_len > 1) {
    MemcpyAsync(b.seq_lens.GetPtr<void>(), b.seq_lens_host.GetPtr<void>(), b.seq_lens_host.GetTotalBytes(),
                MEMCPY_HOST_TO_DEVICE, h2d);
  } else {
    b.seq_lens = meta.kpool.kunlun_sparse_decode.seq_lens;
  }
}
#endif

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
  const size_t block_token_num = config_.runtime_config.attn_backend_config.block_token_num;
#if defined(ENABLE_KUNLUN)
  // See PrepareKpoolPlan: on Kunlun one physical block holds pools_per_block pools
  // and starts index_rows_per_block rows later in this layer's bf16 row space.
  KLLM_CHECK_WITH_INFO(config_.model_config.dsa->index_head_dim > 0 &&
                           config_.runtime_config.attn_backend_config.block_size > 0,
                       "GLM kpool needs a positive index head dim and DSA block byte size");
  const int32_t index_rows_per_block = static_cast<int32_t>(
      config_.runtime_config.attn_backend_config.block_size /
      (config_.model_config.dsa->index_head_dim * GetTypeSize(TYPE_BF16)));
  const size_t pools_per_block = std::max<size_t>(block_token_num / pool_size, 1);
#else
  // Other backends keep the original slot encoding; see PrepareKpoolPlan.
  const int32_t index_rows_per_block = static_cast<int32_t>(block_token_num);
  const size_t pools_per_block = block_token_num;
#endif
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
      KLLM_CHECK_WITH_INFO(pool_id / pools_per_block < req->atb_kv_cache_base_blk_ids.size(),
                           "GLM kpool pool write is outside the block table");
      kpool.kpool_write_loc_host[b * max_closed_pools + p] =
          KpoolWriteLoc(req->atb_kv_cache_base_blk_ids[pool_id / pools_per_block],
                        static_cast<int>(pool_id % pools_per_block), index_rows_per_block);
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
