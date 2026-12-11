/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/attention_meta/paged_attention_meta_builder.h"

#include <numeric>

#include "profiler/profile_event.h"
#ifdef ENABLE_KUNLUN
#  include "kernels/kunlun/basic_kernel_wrapper.h"
#endif

namespace ksana_llm {

using namespace attention_meta_builder_detail;

StandardPagedAttentionMetaBuilder::StandardPagedAttentionMetaBuilder(const AttentionBuilderConfig& config)
    : config_(config) {}

void StandardPagedAttentionMetaBuilder::Build(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) {
  auto& standard_shared = *shared_meta.GetStandard();
  auto& standard_meta = static_cast<StandardAttentionMeta&>(meta);
  PrepareInputLength(meta, shared_meta);
#ifdef ENABLE_KUNLUN
  // Kunlun paged attention reads layers_block_table from PrepareATBKVCache, not CUDA
  // kv_list / kv_cache_offset. The per-step H2D + EventRecord would make every decode
  // graph launch StreamWaitEvent an unused H2D stream (XpuWait / bubble).
#else
  PrepareKVCacheBlocks(standard_meta, standard_shared, config_);
#endif
  OnPrepareKVCacheBlockTable(standard_meta, standard_shared);
  PrepareDecodeRotary(meta, shared_meta);
}

void StandardPagedAttentionMetaBuilder::OnPrepareKVCacheBlockTable(StandardAttentionMeta& meta,
                                                                   StandardSharedAttentionMeta& shared_meta) {
  const auto occupied_layers = config_.runtime_config.attn_backend_config.full_attention_layer_num;
  PrepareKVCacheBlockTable(meta, shared_meta, config_,
                           occupied_layers > 0 ? occupied_layers : config_.layer_num_on_node, 2);
}

void StandardPagedAttentionMetaBuilder::PrepareInputLength(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) {
  PROFILE_EVENT_SCOPE(PrepareInputLength, "PrepareInputLength", config_.rank);
  const auto& reqs = meta.dp_reqs;
  auto& standard_shared = *shared_meta.GetStandard();

  standard_shared.input_length_host.resize(reqs.size());
  for (size_t i = 0; i < reqs.size(); ++i) {
    standard_shared.input_length_host[i] = reqs[i]->forwarding_tokens->size();
  }

  KLLM_LOG_DEBUG << "input_length_host " << standard_shared.input_length_host;
  meta.input_length_host.assign(standard_shared.input_length_host.begin(), standard_shared.input_length_host.end());
  meta.input_length = standard_shared.input_length.GetView({standard_shared.input_length_host.size()},
                                                           standard_shared.input_length.shape[0]);
  standard_shared.input_length.shape[0] += meta.input_length.GetElementNumber();
  const auto& cur_len = standard_shared.input_length_host;
  bool inc_len = !cur_len.empty() && standard_shared.decode_input_length_cache.size() == cur_len.size();
  if (inc_len) {
    for (size_t i = 0; i < cur_len.size(); ++i) {
      if (cur_len[i] != standard_shared.decode_input_length_cache[i] + 1) {
        inc_len = false;
        break;
      }
    }
  }
#ifdef ENABLE_KUNLUN
  if (inc_len) {
    Stream& inc_stream = config_.xpu_graph_mode ? config_.context->device->GetPrimaryComputeStream()
                                                : config_.context->device->GetH2DStream();
    XpuAddOneI32(inc_stream.Get(), meta.input_length.GetPtr<int32_t>(), static_cast<int64_t>(cur_len.size()));
  } else {
    MemcpyAsync(
        meta.input_length.GetPtr<void>(), standard_shared.input_length_host.data(),
        standard_shared.input_length_host.size() * sizeof(decltype(standard_shared.input_length_host)::value_type),
        MEMCPY_HOST_TO_DEVICE, config_.context->device->GetH2DStream());
  }
#else
  MemcpyAsync(
      meta.input_length.GetPtr<void>(), standard_shared.input_length_host.data(),
      standard_shared.input_length_host.size() * sizeof(decltype(standard_shared.input_length_host)::value_type),
      MEMCPY_HOST_TO_DEVICE, config_.context->device->GetH2DStream());
#endif
  standard_shared.decode_input_length_cache = cur_len;
}

void StandardPagedAttentionMetaBuilder::PrepareDecodeRotary(PagedAttentionMeta& meta,
                                                            SharedAttentionMeta& shared_meta) {
  auto& standard_shared = static_cast<StandardSharedAttentionMeta&>(shared_meta);
  PROFILE_EVENT_SCOPE(PrepareDecodeRotary, "PrepareDecodeRotary", config_.rank);
  size_t total_input_len = 0;
  for (const auto& req : meta.dp_reqs) {
    total_input_len += req->forwarding_tokens->size() - req->kv_cached_token_num;
  }

  // prepare mask. Decode is always all ones. Prefill dirties rotary_embedding_mask, so decode uses a
  // dedicated device buffer filled once (not rebuilt/uploaded every step).
  if (!standard_shared.decode_rotary_mask_ones_ready) {
    const size_t n = standard_shared.decode_rotary_mask_ones_device.GetElementNumber();
    if (standard_shared.decode_rotary_mask_ones.size() < n) {
      standard_shared.decode_rotary_mask_ones.assign(n, 1);
    }
#ifdef ENABLE_KUNLUN
    Stream& fill_stream = config_.xpu_graph_mode ? config_.context->device->GetPrimaryComputeStream()
                                                 : config_.context->device->GetH2DStream();
#else
    Stream& fill_stream = config_.context->device->GetH2DStream();
#endif
    MemcpyAsync(standard_shared.decode_rotary_mask_ones_device.GetPtr<void>(),
                standard_shared.decode_rotary_mask_ones.data(), sizeof(int64_t) * n, MEMCPY_HOST_TO_DEVICE,
                fill_stream);
    standard_shared.decode_rotary_mask_ones_ready = true;
  }
  meta.rotary_embedding_mask = standard_shared.decode_rotary_mask_ones_device.GetView({total_input_len}, 0);

  // prepare pos. Backed by the persistent decode_rotary_pos_host buffer rather than a function local
  // vector: on KUNLUN this function no longer host-syncs after the H2D below, so the copy source has to
  // stay alive past the enqueue. The buffer may be larger than this step needs, so every consumer below
  // is sized by total_input_len instead of by size().
  std::vector<int64_t>& rotary_pos_host = standard_shared.decode_rotary_pos_host;
  if (rotary_pos_host.size() < total_input_len) {
    rotary_pos_host.resize(total_input_len, 1);
  }
  size_t rotary_data_offset = 0;
  for (const auto& req : meta.dp_reqs) {
    const size_t input_len = req->forwarding_tokens->size() - req->kv_cached_token_num;
    const size_t rotary_start = req->kv_cached_token_num;
    auto pos_offset =
        !config_.model_config.rope_scaling_factor_config.mrope_section.empty() ? *req->mrotary_embedding_pos_offset : 0;
    pos_offset = config_.model_config.type == "arc_hunyuan_video" ? *req->xdrotary_embedding_pos_offset : pos_offset;
    std::iota(rotary_pos_host.begin() + rotary_data_offset, rotary_pos_host.begin() + rotary_data_offset + input_len,
              rotary_start + pos_offset);
    rotary_data_offset += input_len;
  }
  KLLM_LOG_DEBUG << "rotary_pos_host (first " << total_input_len << " entries in use) " << rotary_pos_host;
  if (config_.xpu_graph_mode) {
    meta.rotary_embedding_pos = config_.graph_rotary_pos_buf_ptr->GetView({total_input_len}, 0);
  } else {
    meta.rotary_embedding_pos =
        standard_shared.rotary_embedding_pos.GetView({total_input_len}, standard_shared.rotary_embedding_pos.shape[0]);
    standard_shared.rotary_embedding_pos.shape[0] += meta.rotary_embedding_pos.GetElementNumber();
  }
#ifdef ENABLE_KUNLUN
  // Capture skips rotary AddOne/H2D; DecodeForwardWithGraph stages pos on the H2D stream and waits
  // rotary_embedding_event before launch.
  if (config_.xpu_graph_mode && config_.graph_capturing) {
    const auto pos_end = rotary_pos_host.begin() + static_cast<std::ptrdiff_t>(total_input_len);
    standard_shared.decode_rotary_pos_cache.assign(rotary_pos_host.begin(), pos_end);
    return;
  }
#endif
  // Builder-side rotary write: the in-page +1 kernel stays on compute so it shares the replay FIFO;
  // the per-step absolute upload is staged on H2D by UploadDecodeRotaryPos.
#ifdef ENABLE_KUNLUN
  Stream& rotary_h2d_stream = config_.xpu_graph_mode ? config_.context->device->GetPrimaryComputeStream()
                                                     : config_.context->device->GetH2DStream();
#else
  Stream& rotary_h2d_stream = config_.context->device->GetH2DStream();
#endif
  // The in-place device +1 (XpuAddOneI64 below) rewrites meta.rotary_embedding_pos *on device* and
  // therefore is only valid when that view sits at a STABLE device location across steps — i.e. graph
  // mode's graph_rotary_pos_buf (always offset 0, see above). In non-graph (prefill-containing / 混部)
  // batches the view is bump-allocated from the shared rotary pool at offset = flash prefill token count
  // (see the `else` branch above), which VARIES every step. That device slot does NOT hold this decode
  // request's previous position (it may never have been written at all, e.g. the first batch whose
  // prefill reaches that offset), so +1'ing it yields a stale/garbage position. A garbage position then
  // indexes cos_sin far out of range in the fused split_norm_rope kernel → 显存越界 (surfaces as an XPU
  // `axi rresp` fault attributed to split_norm_rope). Only take the AddOne shortcut under graph mode;
  // every other path falls through to the full H2D of the freshly-computed positions.
  bool inc_pos = config_.xpu_graph_mode && total_input_len > 0 &&
                 standard_shared.decode_rotary_pos_cache.size() == total_input_len;
  if (inc_pos) {
    for (size_t i = 0; i < total_input_len; ++i) {
      if (rotary_pos_host[i] != standard_shared.decode_rotary_pos_cache[i] + 1) {
        inc_pos = false;
        break;
      }
    }
  }
#ifdef ENABLE_KUNLUN
  if (inc_pos) {
    XpuAddOneI64(rotary_h2d_stream.Get(), meta.rotary_embedding_pos.GetPtr<int64_t>(),
                 static_cast<int64_t>(total_input_len));
  } else {
    MemcpyAsync(meta.rotary_embedding_pos.GetPtr<void>(), rotary_pos_host.data(), sizeof(int64_t) * total_input_len,
                MEMCPY_HOST_TO_DEVICE, rotary_h2d_stream);
  }
#else
  MemcpyAsync(meta.rotary_embedding_pos.GetPtr<void>(), rotary_pos_host.data(), sizeof(int64_t) * total_input_len,
              MEMCPY_HOST_TO_DEVICE, rotary_h2d_stream);
#endif
  const auto pos_end = rotary_pos_host.begin() + static_cast<std::ptrdiff_t>(total_input_len);
  standard_shared.decode_rotary_pos_cache.assign(rotary_pos_host.begin(), pos_end);

  if (config_.cp_size > 1 && !config_.xpu_graph_mode &&
      standard_shared.cp_full_rotary_embedding_pos.GetPtr<void>(false) != nullptr) {
    Tensor cp_decode_view = standard_shared.cp_full_rotary_embedding_pos.GetView(
        {total_input_len}, standard_shared.cp_full_rotary_embedding_pos.shape[0]);
    standard_shared.cp_full_rotary_embedding_pos.shape[0] += total_input_len;
    if (total_input_len > 0) {
      MemcpyAsync(cp_decode_view.GetPtr<void>(), rotary_pos_host.data(), sizeof(int64_t) * total_input_len,
                  MEMCPY_HOST_TO_DEVICE, rotary_h2d_stream);
    }
  }
  EventRecord(config_.rotary_embedding_event, rotary_h2d_stream);
#if defined(ENABLE_ACL)
  // ACL needs host-side sync; KUNLUN uses StreamWaitEvent in common_attention instead.
  StreamSynchronize(config_.context->device->GetH2DStream());
#endif
}

}  // namespace ksana_llm
