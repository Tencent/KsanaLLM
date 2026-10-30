/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/dsv4_swa_kunlun.h"

#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <infer_ops_fusion.h>
#include <infer_ops_rope.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/context.h"
#include "device/common_device.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/tensor.h"

namespace ksana_llm {

namespace {

// Per-step scratch, shared by every DSv4 layer of the same geometry.
//
// Layers and phases run sequentially on the primary compute stream and share the index workspaces.
// Write slots have a separate INT64 buffer for fused cache insertion. Q, KV and compressed
// indices stay in their model-owned input buffers, so head width,
// head count and top-k do not affect these allocations.
struct Dsv4SwaKunlunScratch {
  std::shared_ptr<Tensor> win_indices;
  std::shared_ptr<Tensor> slot_mapping;
  std::shared_ptr<Tensor> q_lod;
  std::shared_ptr<Tensor> kv_len;
  std::shared_ptr<Tensor> positions;
};

// The registry does not own device buffers: layer states release them while XPU is still alive.
struct Dsv4SwaKunlunScratchRefs {
  std::weak_ptr<Tensor> win_indices;
  std::weak_ptr<Tensor> slot_mapping;
  std::weak_ptr<Tensor> q_lod;
  std::weak_ptr<Tensor> kv_len;
  std::weak_ptr<Tensor> positions;
};

std::mutex g_swa_scratch_mutex;
std::unordered_map<std::string, Dsv4SwaKunlunScratchRefs> g_swa_scratch;

std::shared_ptr<Dsv4SwaKunlunScratch> GetSharedScratch(const Dsv4SwaKunlunSpec& spec, Context* context) {
  constexpr size_t kIndexAlignment = 64;
  const size_t window = spec.max_draft_tokens > 0
                            ? RoundUp(static_cast<size_t>(spec.window_size + spec.max_draft_tokens), kIndexAlignment)
                            : static_cast<size_t>(spec.window_size);
  // Keyed by the device context as well: a process has one, but tests create a fresh one per case
  // and buffers allocated from a destroyed context must not be handed to the next one.
  const std::string key =
      fmt::format("{}:{}x{}", reinterpret_cast<uintptr_t>(context->device.get()), spec.max_tokens, window);
  std::lock_guard<std::mutex> lock(g_swa_scratch_mutex);
  auto scratch = std::make_shared<Dsv4SwaKunlunScratch>();
  auto it = g_swa_scratch.find(key);
  if (it != g_swa_scratch.end()) {
    scratch->win_indices = it->second.win_indices.lock();
    scratch->slot_mapping = it->second.slot_mapping.lock();
    scratch->q_lod = it->second.q_lod.lock();
    scratch->kv_len = it->second.kv_len.lock();
    scratch->positions = it->second.positions.lock();
    if (scratch->win_indices && scratch->slot_mapping && scratch->q_lod && scratch->kv_len && scratch->positions) {
      return scratch;
    }
  }

  const size_t tokens = static_cast<size_t>(spec.max_tokens);

  if (!scratch->win_indices) {
    scratch->win_indices =
        std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, std::vector<size_t>{tokens, window});
  }
  if (!scratch->slot_mapping) {
    scratch->slot_mapping =
        std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, std::vector<size_t>{tokens});
  }
  if (!scratch->q_lod) {
    scratch->q_lod =
        std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, std::vector<size_t>{tokens + 1});
  }
  if (!scratch->kv_len) {
    scratch->kv_len =
        std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, std::vector<size_t>{tokens});
  }
  if (!scratch->positions) {
    scratch->positions =
        std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, std::vector<size_t>{tokens});
  }

  g_swa_scratch[key] = {scratch->win_indices, scratch->slot_mapping, scratch->q_lod, scratch->kv_len,
                        scratch->positions};
  return scratch;
}

}  // namespace

Status Dsv4SwaKunlunState::Init(const Dsv4SwaKunlunSpec& spec_in, int max_tokens_in, Context* context,
                                const std::string& layer_name) {
  KLLM_CHECK_WITH_INFO(spec_in.num_heads > 0 && spec_in.head_dim > 0 && spec_in.rope_dim > 0,
                       fmt::format("{}: SWA needs num_heads, head_dim and rope_dim", layer_name));
  KLLM_CHECK_WITH_INFO(spec_in.rope_dim < spec_in.head_dim,
                       fmt::format("{}: the rope tail must be narrower than the head", layer_name));
  KLLM_CHECK_WITH_INFO(max_tokens_in > 0, fmt::format("{}: SWA needs max_tokens", layer_name));
  KLLM_CHECK_WITH_INFO(context != nullptr && context->device != nullptr,
                       fmt::format("{}: SWA needs a device context", layer_name));

  spec = spec_in;
  max_tokens = max_tokens_in;
  spec.max_tokens = max_tokens_in;

  // Device scratch is shared across layers of the same geometry (see the registry above); this
  // state only owns its per-layer plan, the host staging of one step, and its RoPE weight.
  const std::shared_ptr<Dsv4SwaKunlunScratch> scratch = GetSharedScratch(spec, context);
  win_indices = scratch->win_indices;
  slot_mapping = scratch->slot_mapping;
  q_lod = scratch->q_lod;
  kv_len = scratch->kv_len;
  positions = scratch->positions;

  return Status();
}

void PrepareDsv4SwaHost(const Dsv4SwaKunlunSpec& spec, const Dsv4SwaKunlunRequests& reqs, const int32_t* raw_out_loc,
                        const int32_t* prefix_tail_rows, int prefix_tail_stride, const Dsv4SwaPoolGeometry& pool,
                        Dsv4SwaKunlunPlan* plan) {
  const int window = spec.window_size;
  plan->token_num = reqs.batch > 0 ? reqs.q_lod.back() : 0;
  const int64_t token_num = plan->token_num;
  plan->positions.resize(token_num);
  plan->kv_len.clear();
  plan->q_lod.assign(1, 0);
  plan->max_seq_q = 1;
  if (reqs.noncausal) {
    plan->kv_len.resize(token_num);
    plan->q_lod.resize(token_num + 1);
    std::iota(plan->q_lod.begin(), plan->q_lod.end(), 0);
  }
  plan->slot_mapping.resize(token_num);
  plan->window_width = window;
  if (reqs.noncausal) {
    int max_extend = 0;
    for (int b = 0; b < reqs.batch; ++b) {
      max_extend = std::max(max_extend, reqs.q_lod[b + 1] - reqs.q_lod[b]);
    }
    constexpr int kIndexAlignment = 64;
    plan->window_width = RoundUp(window + max_extend, kIndexAlignment);
  }
  plan->win_indices.resize(token_num * plan->window_width);

  // Cache writes and window reads use the same flat rows over the strided pool.
  for (int64_t t = 0; t < token_num; ++t) {
    plan->slot_mapping[t] = Dsv4SwaPoolFlatRow(raw_out_loc[t], pool);
  }
  for (int b = 0; b < reqs.batch; ++b) {
    const int64_t prefix = reqs.prefix_len[b];
    const int64_t begin = reqs.q_lod[b];
    const int64_t end = reqs.q_lod[b + 1];
    if (!reqs.noncausal && end > begin) {
      plan->q_lod.push_back(static_cast<int32_t>(end));
      plan->kv_len.push_back(static_cast<int32_t>(prefix + end - begin));
      plan->max_seq_q = std::max(plan->max_seq_q, end - begin);
    }
    const int32_t* tail = prefix_tail_rows + static_cast<size_t>(b) * prefix_tail_stride;
    for (int64_t t = begin; t < end; ++t) {
      const int64_t pos = prefix + t - begin;
      plan->positions[t] = pos;
      const int64_t visible_end = reqs.noncausal ? prefix + end - begin : pos + 1;
      const int64_t first = std::max<int64_t>(0, reqs.noncausal ? prefix - window : pos - window + 1);
      if (reqs.noncausal) plan->kv_len[t] = static_cast<int32_t>(visible_end - first);
      int32_t* row = plan->win_indices.data() + t * plan->window_width;
      for (int k = 0; k < plan->window_width; ++k) {
        const int64_t position = first + k;
        if (position >= visible_end) {
          // Padding uses a valid row; kv_len excludes these columns.
          row[k] = plan->slot_mapping[t];
        } else if (position < prefix) {
          const int64_t tail_index = position - (prefix - window + !reqs.noncausal);
          row[k] = static_cast<int32_t>(Dsv4SwaPoolFlatRow(tail[tail_index], pool));
        } else {
          row[k] = plan->slot_mapping[begin + position - prefix];
        }
      }
    }
  }
}

Status Dsv4SwaKunlunForward(const Dsv4SwaKunlunSpec& spec, const Dsv4SwaKunlunBuffers& buffers, int64_t token_num,
                            Context* context) {
  if (token_num <= 0) {
    return Status();
  }

  xdnn::Context* xctx = static_cast<xdnn::Context*>(
      context->device->ext->GetXdnnContext(context->device->GetPrimaryComputeStream().Get()));

  auto* kv = reinterpret_cast<bfloat16*>(buffers.kv);
  auto* q = reinterpret_cast<bfloat16*>(buffers.q);

  KLLM_CHECK_WITH_INFO(spec.head_dim == 512 && spec.rope_dim == 64 && spec.num_heads != 2,
                       "Fused SWA RoPE requires head_dim=512, rope_dim=64 and num_heads!=2");
  // Q is already normalized. Fuse RoPE, in-place XB Q output and the paged XB KV write.
  const int ret = infer_ops::fused_deepseek_v4_qnorm_rope_kv_insert<xdnn_t<bfloat16>, xbfloat16_t, xbfloat16_t>(
      xctx, xcast(q), xcast(kv), buffers.cos_sin_cache, buffers.positions, buffers.slot_mapping,
      reinterpret_cast<xbfloat16_t*>(q), reinterpret_cast<xbfloat16_t*>(buffers.pool_base), token_num, token_num,
      spec.num_heads, /*cache_block_size=*/1, /*kv_block_stride=*/spec.head_dim * sizeof(uint16_t),
      /*eps=*/1e-6f, /*scale=*/nullptr, /*force_sdnn=*/false, /*is_compress=*/false, /*apply_qnorm=*/false);
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("Dsv4SwaKunlun: fused SWA RoPE and cache write failed, ret={}", ret));
  }

  // Upload the window rows on the primary compute stream before attention consumes them.
  const int window_width = buffers.window_width > 0 ? buffers.window_width : spec.window_size;
  MemcpyAsync(buffers.win_indices, buffers.win_indices_host,
              static_cast<size_t>(token_num) * window_width * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              context->device->GetPrimaryComputeStream());

  // ── Step 3: joint attention over the window and compressed KV ────────────
  const xbfloat16_t* com_kv_cache = nullptr;
  if (buffers.com_topk_columns > 0) {
    com_kv_cache = reinterpret_cast<const xbfloat16_t*>(buffers.com_pool_base);
  }

  // Causal queries retain their request grouping. XFA bounds each query's window and compressed
  // set using its causal position. One joint softmax includes the sink once; tokens without
  // visible compressed entries naturally attend only their window.
  // DSpark uses the same single-query layout with the full block's visible length and a wider
  // index row; the noncausal mode leaves every draft token visible to every query in the block.
  {
    const int64_t max_seq_kv = *std::max_element(buffers.kv_len_host, buffers.kv_len_host + buffers.batch_num);
    auto* attn_ctx = static_cast<xdnn::Context*>(context->device->ext->GetMultiStreamContext());
    const int ret = XpuHybridAttention<xbfloat16_t, int32_t>(
        attn_ctx, reinterpret_cast<const xbfloat16_t*>(q), reinterpret_cast<const xbfloat16_t*>(buffers.pool_base),
        buffers.win_indices, com_kv_cache, com_kv_cache != nullptr ? buffers.com_indices : nullptr,
        reinterpret_cast<bfloat16*>(buffers.o),
        /*max_logits=*/nullptr, /*lse=*/nullptr, buffers.batch_num, buffers.max_seq_q, max_seq_kv,
        /*max_seq_com_kv=*/buffers.com_topk_columns, spec.num_heads, spec.head_dim, buffers.q_lod_host,
        static_cast<int>(buffers.batch_num + 1), buffers.q_lod_device, buffers.kv_len_host,
        static_cast<int>(buffers.batch_num), buffers.kv_len_device, spec.scale, !buffers.noncausal, window_width,
        /*compress_ratio=*/std::max(spec.compress_ratio, 1), /*com_topk=*/buffers.com_topk_columns, buffers.attn_sink,
        /*total_win_cache_token_num=*/buffers.pool_rows,
        /*total_com_cache_token_num=*/com_kv_cache != nullptr ? buffers.com_rows : -1,
        context->device->GetSecondaryComputeStream().Get());
    if (ret != 0) {
      return Status(RET_INFER_FAILED, fmt::format("Dsv4SwaKunlun: hybrid attention failed, ret={}", ret));
    }
  }

  // ── Step 4: output-side inverse RoPE ──────────────────────────────────────
  // The absorbed output carries the rotation the latent was given, and the model's CUDA
  // counterpart undoes it on the head's rope tail only — the same segment the KV writer rotated on
  // the way in, using the same GPT-J pairing.
  {
    const int64_t rot_offset = spec.head_dim - spec.rope_dim;
    const int ret = infer_ops::rotary_embedding<xdnn_t<bfloat16>, int64_t, float>(
        xctx, buffers.positions, reinterpret_cast<xdnn_t<bfloat16>*>(buffers.o), /*key=*/nullptr, buffers.cos_sin_cache,
        spec.rope_dim,
        /*query_stride=*/static_cast<int64_t>(spec.num_heads) * spec.head_dim, /*key_stride=*/0,
        /*head_stride=*/spec.head_dim, spec.num_heads, /*num_kv_heads=*/0, spec.head_dim, token_num, spec.max_position,
        /*is_neox=*/false, rot_offset, /*inverse=*/true, /*force_sdnn=*/false);
    if (ret != 0) {
      return Status(RET_INFER_FAILED, fmt::format("Dsv4SwaKunlun: output inverse RoPE failed, ret={}", ret));
    }
  }

  return Status();
}

}  // namespace ksana_llm
