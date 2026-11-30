/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/dsa_indexer_kernel_wrapper.h"

#include <flash_api.h>
#include <infer_ops.h>
#include <xpu/refactor/context/buffer_mgr.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>

#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "utils/logger.h"

namespace xfa = baidu::xpu::xfa;

namespace ksana_llm {

template <typename T>
int XpuDsaMqaLogits(baidu::xpu::api::Context* ctx, const T* q, const float* weights, const T* k, float* logits,
                    int64_t batch_num, int64_t max_seq_q, int64_t max_seq_k, int64_t num_heads, int64_t head_dim,
                    const int* qlod_host, const int* qlod_device, const int* klod_host, const int* klod_device,
                    bool causal) {
  KLLM_CHECK_WITH_INFO(ctx != nullptr && q != nullptr && weights != nullptr && k != nullptr && logits != nullptr &&
                           qlod_host != nullptr && qlod_device != nullptr && klod_host != nullptr &&
                           klod_device != nullptr,
                       "DSA MQA logits is missing a device pointer or a host/device LoD");
  // num_heads/head_dim come from the indexer layer, whose Init already requires a
  // positive multiple of 16 and a positive head dim. batch_num is per call.
  KLLM_CHECK_WITH_INFO(batch_num > 0, "DSA MQA logits requires a positive batch");
  xdnn::VectorParam<int> qlod{const_cast<int*>(qlod_host), static_cast<int64_t>(batch_num + 1),
                              const_cast<int*>(qlod_device)};
  xdnn::VectorParam<int> klod{const_cast<int*>(klod_host), static_cast<int64_t>(batch_num + 1),
                              const_cast<int*>(klod_device)};
  return xfa::dsa_mqa_logits<xdnn_t<T>, float, float, float, int>(ctx, xcast(q), weights, xcast(k), /*k_scale=*/nullptr,
                                                                  logits, batch_num, max_seq_q, max_seq_k, num_heads,
                                                                  head_dim, /*kv_head_num=*/1, qlod, klod, causal,
                                                                  /*clean_logits=*/true);
}

int XpuDsaMqaLogitsXbf16(baidu::xpu::api::Context* ctx, const void* q, const float* weights, const void* k,
                         float* logits, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_k, int64_t num_heads,
                         int64_t head_dim, const int* qlod_host, const int* qlod_device, const int* klod_host,
                         const int* klod_device, bool causal) {
  KLLM_CHECK_WITH_INFO(ctx != nullptr && q != nullptr && weights != nullptr && k != nullptr && logits != nullptr &&
                           qlod_host != nullptr && qlod_device != nullptr && klod_host != nullptr &&
                           klod_device != nullptr,
                       "DSA MQA logits xbf16 is missing a device pointer or a host/device LoD");
  KLLM_CHECK_WITH_INFO(batch_num > 0, "DSA MQA logits xbf16 requires a positive batch");
  xdnn::VectorParam<int> qlod{const_cast<int*>(qlod_host), static_cast<int64_t>(batch_num + 1),
                              const_cast<int*>(qlod_device)};
  xdnn::VectorParam<int> klod{const_cast<int*>(klod_host), static_cast<int64_t>(batch_num + 1),
                              const_cast<int*>(klod_device)};
  return xfa::dsa_mqa_logits<xbfloat16_t, float, xbfloat16_t, float, int>(
      ctx, reinterpret_cast<const xbfloat16_t*>(q), weights, reinterpret_cast<const xbfloat16_t*>(k),
      /*k_scale=*/nullptr, logits, batch_num, max_seq_q, max_seq_k, num_heads, head_dim, /*kv_head_num=*/1, qlod,
      klod, causal, /*clean_logits=*/false);
}

// xsglang keeps one 90MB L3 arena for the multi-stream gather and puts the
// context's own arena back as soon as the launch returns. The kernel has
// already captured this pointer; later ops must not see it.
constexpr size_t kDsaPrefillL3Bytes = 94371840;

// Leave L3 unreserved so the 90MB gather arena can be allocated. The XPU runtime reads this at first device use
// and no other hook runs earlier, so a static initializer is the only place that can set it. overwrite=0 keeps an
// explicit user/platform value; MixedCacheL3EnvReady() then rejects the launch with a readable error instead of
// fighting over the value, and L3EnvForcedByUs() lets the launcher warn once about the process-global change.
struct DsaL3Env {
  DsaL3Env() : was_unset(std::getenv("XMLIR_D_XPU_L3_SIZE") == nullptr) { setenv("XMLIR_D_XPU_L3_SIZE", "0", 0); }
  const bool was_unset;
};
static DsaL3Env dsa_l3_env;

bool L3EnvForcedByUs() { return dsa_l3_env.was_unset; }

struct ScopedL3Arena {
  baidu::xpu::api::Context* ctx = nullptr;
  void* prev_ptr = nullptr;
  size_t prev_size = 0;

  void Install(baidu::xpu::api::Context* context, void* buf, size_t size) {
    ctx = context;
    prev_ptr = context->_l3_mgr.get_ptr();
    prev_size = context->_l3_mgr.get_size();
    context->_l3_mgr.set(buf, size, false);
  }
  ~ScopedL3Arena() {
    if (ctx != nullptr) {
      ctx->_l3_mgr.set(prev_ptr, prev_size, false);
    }
  }
};

void* DsaPrefillL3() {
  static void* buf = nullptr;
  if (buf == nullptr) {
    void* allocated = nullptr;
    if (xpu_malloc(&allocated, kDsaPrefillL3Bytes, XPU_MEM_L3) != 0) {
      return nullptr;
    }
    buf = allocated;
  }
  return buf;
}

bool MixedCacheL3EnvReady() {
  const char* value = std::getenv("XMLIR_D_XPU_L3_SIZE");
  return value != nullptr && std::strcmp(value, "0") == 0;
}

// Fork/join events for the side-stream gather, mirroring xsglang's
// side_stream.wait_stream(cur) / cur.wait_stream(side_stream).
XPUEvent DsaStreamEvent(int slot) {
  static XPUEvent events[2] = {nullptr, nullptr};
  if (events[slot] == nullptr && xpu_event_create(&events[slot]) != 0) {
    events[slot] = nullptr;
  }
  return events[slot];
}

template <typename TQ, typename TO, typename TGEMM>
int LaunchMixedCache(baidu::xpu::api::Context* ctx, const void* q, const void* kv, const int* indices, void* out,
                     float* max_logits, float* lse, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_kv,
                     int64_t num_heads, int64_t kv_lora_rank, const int* qlod_host, const int* qlod_device,
                     const int* klod_host, const int* klod_device, float softmax_scale, bool is_causal, int64_t topk,
                     int64_t total_kv_tokens, void* side_stream) {
  KLLM_CHECK_WITH_INFO(ctx != nullptr && q != nullptr && kv != nullptr && indices != nullptr && out != nullptr &&
                           max_logits != nullptr && lse != nullptr && qlod_host != nullptr && qlod_device != nullptr &&
                           klod_host != nullptr && klod_device != nullptr,
                       "XpuDsaPrefillMixedCache requires tensors and LoDs");
  xdnn::VectorParam<int> qlod{const_cast<int*>(qlod_host), static_cast<int64_t>(batch_num + 1),
                              const_cast<int*>(qlod_device)};
  xdnn::VectorParam<int> klod{const_cast<int*>(klod_host), static_cast<int64_t>(batch_num + 1),
                              const_cast<int*>(klod_device)};
  // INT8 mixed-cache asserts when the side stream or the 90MB arena is missing.
  // Refuse that launch instead of falling back to a 4MB arena.
  XPUStream side = static_cast<XPUStream>(side_stream);
  if (side == nullptr) {
    KLLM_LOG_ERROR << "DSA mixed-cache requires one side stream";
    return -1;
  }
  if (!MixedCacheL3EnvReady()) {
    KLLM_LOG_ERROR << "DSA mixed-cache requires XMLIR_D_XPU_L3_SIZE=0 before the first device call";
    return -1;
  }
  if (L3EnvForcedByUs()) {
    static bool warned = false;
    if (!warned) {
      KLLM_LOG_WARNING << "DSA mixed-cache forced XMLIR_D_XPU_L3_SIZE=0 for the whole process (was unset)";
      warned = true;
    }
  }
  void* l3 = DsaPrefillL3();
  if (l3 == nullptr) {
    KLLM_LOG_ERROR << "DSA mixed-cache 90MB L3 arena allocation failed";
    return -1;
  }
  ScopedL3Arena arena;
  arena.Install(ctx, l3, kDsaPrefillL3Bytes);
  // The vendor reads this on every launch. Setting it once avoids a process-wide
  // lock on each of the 11 DSA layers of a decode step.
  static bool gather_multistream_set = false;
  if (!gather_multistream_set) {
    setenv("XPU_DSA_USE_GATHER_MULTISTREAM", "1", 1);
    gather_multistream_set = true;
  }
  XPUStream compute = ctx->xpu_stream;
  if (side != nullptr) {
    XPUEvent fork_event = DsaStreamEvent(/*slot=*/0);
    if (fork_event == nullptr || xpu_event_record(fork_event, compute) != 0 ||
        xpu_stream_wait_event(side, fork_event) != 0) {
      return -1;
    }
  }
  // Rope is the vendor bfloat16 struct. ksana_llm::bfloat16 is uint16_t and
  // would select an instantiation XFA does not export. use_xfa_boost is false
  // on the xsglang default, so bf16 Q uses TGEMM=float.
  const int ret = xfa::dsa_prefill_with_mixed_cache<TQ, int8_t, ::bfloat16, TO, TGEMM, float, int>(
      ctx, static_cast<const TQ*>(q), kv, indices, static_cast<TO*>(out), max_logits, lse, batch_num, max_seq_q,
      max_seq_kv, num_heads, kv_lora_rank, /*rope_head_dim=*/0, qlod, klod, softmax_scale, is_causal, topk, nullptr,
      nullptr, total_kv_tokens, side, nullptr);
  if (side != nullptr) {
    XPUEvent join_event = DsaStreamEvent(/*slot=*/1);
    if (join_event == nullptr || xpu_event_record(join_event, side) != 0 ||
        xpu_stream_wait_event(compute, join_event) != 0) {
      return -1;
    }
  }
  return ret;
}

int XpuDsaPrefillMixedCache(baidu::xpu::api::Context* ctx, const void* q, const void* kv, const int* indices, void* out,
                            float* max_logits, float* lse, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_kv,
                            int64_t num_heads, int64_t kv_lora_rank, const int* qlod_host, const int* qlod_device,
                            const int* klod_host, const int* klod_device, float softmax_scale, bool is_causal,
                            int64_t topk, int64_t total_kv_tokens, void* side_stream) {
  return LaunchMixedCache<xbfloat16_t, xbfloat16_t, xbfloat16_t>(
      ctx, q, kv, indices, out, max_logits, lse, batch_num, max_seq_q, max_seq_kv, num_heads, kv_lora_rank, qlod_host,
      qlod_device, klod_host, klod_device, softmax_scale, is_causal, topk, total_kv_tokens, side_stream);
}

int XpuDsaPrefillMixedCacheBf16(baidu::xpu::api::Context* ctx, const void* q, const void* kv, const int* indices,
                                void* out, float* max_logits, float* lse, int64_t batch_num, int64_t max_seq_q,
                                int64_t max_seq_kv, int64_t num_heads, int64_t kv_lora_rank, const int* qlod_host,
                                const int* qlod_device, const int* klod_host, const int* klod_device,
                                float softmax_scale, bool is_causal, int64_t topk, int64_t total_kv_tokens,
                                void* side_stream) {
  return LaunchMixedCache<::bfloat16, ::bfloat16, float>(
      ctx, q, kv, indices, out, max_logits, lse, batch_num, max_seq_q, max_seq_kv, num_heads, kv_lora_rank, qlod_host,
      qlod_device, klod_host, klod_device, softmax_scale, is_causal, topk, total_kv_tokens, side_stream);
}

template <typename T>
int XpuDsaPrefill(baidu::xpu::api::Context* ctx, const T* q, const T* kv, const int* indices, T* out, float* max_logits,
                  float* lse, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_kv, int64_t num_heads,
                  int64_t kv_lora_rank, int64_t rope_head_dim, const int* qlod_host, const int* qlod_device,
                  const int* klod_host, const int* klod_device, float softmax_scale, bool is_causal, int64_t topk,
                  void* side_stream) {
  // Validate before constructing LoD or mutating the context's L3 arena.
  // Keep the tensor/shape guards until the installed vendor implementation's
  // validation coverage is confirmed; a declaration alone does not prove it.
  KLLM_CHECK_WITH_INFO(ctx != nullptr, "XpuDsaPrefill requires a context");
  KLLM_CHECK_WITH_INFO(q != nullptr && kv != nullptr && indices != nullptr && out != nullptr &&
                           max_logits != nullptr && lse != nullptr,
                       "XpuDsaPrefill requires non-null tensors and float scratch");
  KLLM_CHECK_WITH_INFO(qlod_host != nullptr && qlod_device != nullptr && klod_host != nullptr &&
                           klod_device != nullptr,
                       "XpuDsaPrefill requires host/device query and KV LoD");
  KLLM_CHECK_WITH_INFO(batch_num > 0 && num_heads > 0 && kv_lora_rank > 0 && rope_head_dim >= 0 && topk > 0,
                       "XpuDsaPrefill requires positive dimensions (rope_head_dim may be zero)");
  xdnn::VectorParam<int> qlod{const_cast<int*>(qlod_host), static_cast<int64_t>(batch_num + 1),
                              const_cast<int*>(qlod_device)};
  xdnn::VectorParam<int> klod{const_cast<int*>(klod_host), static_cast<int64_t>(batch_num + 1),
                              const_cast<int*>(klod_device)};
  XPUStream side = static_cast<XPUStream>(side_stream);
  ScopedL3Arena arena;
  if (side != nullptr) {
    void* l3 = DsaPrefillL3();
    if (l3 == nullptr) {
      // Falling back silently here would leave the caller's plan diagnostics
      // reporting a gather that runs without its L3 arena.
      KLLM_LOG_WARNING << "DSA prefill L3 arena unavailable; falling back to single-stream gather";
      side = nullptr;
    } else {
      arena.Install(ctx, l3, kDsaPrefillL3Bytes);
    }
  }
  // Process-wide switch, so it is only safe because this rank runs one executor
  // thread; the vendor reads it with getenv() on every launch (no first-read
  // cache), which is what makes the per-call value effective.
  setenv("XPU_DSA_USE_GATHER_MULTISTREAM", side != nullptr ? "1" : "0", 1);
  // Installed XFA case: <bfloat16, bfloat16, float, float, int>, rope may be 0.
  // The 5-type entry forwards to the 7-type xsglang launches, with total_kv=-1
  // and attn_sink=nullptr.
  // Match xsglang: fork the side stream off the compute stream before the
  // launch, and join it back after. The kernel forks internally with raw events
  // that are invisible to the stream API, so without the explicit pair the
  // gather is not ordered after q/kv/indices and downstream consumers do not
  // wait for it. The join is also what keeps the shared L3 arena and the
  // process env var safe when the next layer mutates them on the host.
  XPUStream compute = ctx->xpu_stream;
  if (side != nullptr) {
    XPUEvent fork_event = DsaStreamEvent(/*slot=*/0);
    if (fork_event == nullptr || xpu_event_record(fork_event, compute) != 0 ||
        xpu_stream_wait_event(side, fork_event) != 0) {
      return -1;
    }
  }
  int ret = xfa::dsa_prefill<xdnn_t<T>, xdnn_t<T>, float, float, int>(
      ctx, xcast(q), xcast(kv), indices, xcast_m(out), max_logits, lse, batch_num, max_seq_q, max_seq_kv, num_heads,
      kv_lora_rank, rope_head_dim, qlod, klod, softmax_scale, is_causal, topk, nullptr, nullptr, nullptr, side);
  if (side != nullptr) {
    XPUEvent join_event = DsaStreamEvent(/*slot=*/1);
    if (join_event == nullptr || xpu_event_record(join_event, side) != 0 ||
        xpu_stream_wait_event(compute, join_event) != 0) {
      return -1;
    }
  }
  return ret;
}

template <typename T>
int XpuDsaPagedMqaLogits(baidu::xpu::api::Context* ctx, const T* q, const float* weight, const T* k_cache,
                         float* logits, int64_t batch_num, int64_t max_context_len, int64_t head_num,
                         int64_t head_dim, int64_t block_size, int64_t max_block_num_per_seq,
                         int64_t k_block_stride, bool clean_logits, const int* ctx_lens_host,
                         int* ctx_lens_device, const int* block_table, const int* qlod_host,
                         int* qlod_device, int64_t total_q) {
  KLLM_CHECK_WITH_INFO(ctx != nullptr && q != nullptr && weight != nullptr && k_cache != nullptr && logits != nullptr,
                       "XpuDsaPagedMqaLogits requires non-null tensors");
  KLLM_CHECK_WITH_INFO(ctx_lens_host != nullptr && ctx_lens_device != nullptr && block_table != nullptr,
                       "XpuDsaPagedMqaLogits requires context lengths and a block table");
  KLLM_CHECK_WITH_INFO(batch_num > 0 && max_context_len > 0 && head_num > 0 && head_dim > 0 && block_size > 0 &&
                           max_block_num_per_seq > 0 && k_block_stride > 0,
                       "XpuDsaPagedMqaLogits requires positive sizes");
  // An empty qlod means one query per request, which is the decode case.
  const int64_t qlod_len = (qlod_host != nullptr && qlod_device != nullptr) ? batch_num + 1 : 0;
  xdnn::VectorParam<int> ctx_lens{const_cast<int*>(ctx_lens_host), batch_num, ctx_lens_device};
  xdnn::VectorParam<int> qlod{const_cast<int*>(qlod_host), qlod_len, qlod_device};
  (void)total_q;
  return xfa::dsa_paged_mqa_logits_strided<xdnn_t<T>, float, float, float, int>(
      ctx, xcast(q), weight, xcast(k_cache), /*k_cache_scale=*/nullptr, logits, batch_num, /*max_seq_q=*/1,
      max_context_len, head_num, head_dim, /*kv_head_num=*/1, ctx_lens, block_table, block_size,
      max_block_num_per_seq, k_block_stride, clean_logits, qlod);
}

// The installed XFA entries used by this path support bf16 activations.
template int XpuDsaMqaLogits<bfloat16>(baidu::xpu::api::Context*, const bfloat16*, const float*, const bfloat16*,
                                       float*, int64_t, int64_t, int64_t, int64_t, int64_t, const int*, const int*,
                                       const int*, const int*, bool);
template int XpuDsaPagedMqaLogits<bfloat16>(baidu::xpu::api::Context*, const bfloat16*, const float*, const bfloat16*,
                                            float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                            bool, const int*, int*, const int*, const int*, int*, int64_t);
template int XpuDsaPrefill<bfloat16>(baidu::xpu::api::Context*, const bfloat16*, const bfloat16*, const int*, bfloat16*,
                                     float*, float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, const int*,
                                     const int*, const int*, const int*, float, bool, int64_t, void*);

template <typename T>
int XpuKpoolDecodeUpdateWrite(baidu::xpu::api::Context* ctx, T* cache,
                               T* tail_k, T* tail_score, const T* key,
                               const T* score, const float* ape, const int32_t* table,
                               const int64_t* req, const int64_t* pos, const int32_t* seq_lens,
                               const int64_t* active, int64_t batch, int64_t max_req, int64_t tail_size,
                               int64_t table_cols, int64_t rows_per_block, int64_t pools_per_block,
                               int64_t cache_rows) {
  KLLM_CHECK_WITH_INFO(ctx && cache && tail_k && tail_score && key && score && ape && table && req && pos &&
                           seq_lens && active && batch > 0 && max_req > 0 && tail_size >= 4 && table_cols > 0 &&
                           rows_per_block >= pools_per_block && pools_per_block > 0 && cache_rows > 0,
                       "Kunlun kpool F1 decode inputs or fixed dimensions are invalid");
  return infer_ops::kpool_decode_update_write<xdnn_t<T>, xdnn_t<T>>(
      ctx, reinterpret_cast<xdnn_t<T>*>(cache), reinterpret_cast<xdnn_t<T>*>(tail_k),
      reinterpret_cast<xdnn_t<T>*>(tail_score), reinterpret_cast<const xdnn_t<T>*>(key),
      reinterpret_cast<const xdnn_t<T>*>(score), ape, table, req, pos, seq_lens, active,
      batch, max_req, tail_size, table_cols, table_cols, rows_per_block, pools_per_block, cache_rows,
      /*buf_bytes_per_page=*/0, /*pool_size=*/4, /*head_dim=*/128);
}

template int XpuKpoolDecodeUpdateWrite<bfloat16>(baidu::xpu::api::Context*, bfloat16*, bfloat16*, bfloat16*,
                                                  const bfloat16*, const bfloat16*, const float*, const int32_t*,
                                                  const int64_t*, const int64_t*, const int32_t*, const int64_t*,
                                                  int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);

template <typename T>
int XpuKpoolWriteTailCompress(baidu::xpu::api::Context* ctx, T* cache, T* tail_k, T* tail_score, const T* key,
                              const T* score, const float* ape, const int64_t* req, const int32_t* write_start,
                              const int32_t* tail_logical_start, const int64_t* write_loc, const int64_t* out_cache_loc,
                              int64_t batch, int64_t max_req, int64_t tail_size, int64_t num_draft, int64_t max_closed,
                              int64_t cache_rows) {
  KLLM_CHECK_WITH_INFO(ctx && cache && tail_k && tail_score && key && score && ape && req && write_start &&
                           tail_logical_start && write_loc && out_cache_loc && batch > 0 && max_req > 0 &&
                           tail_size >= 4 && num_draft > 0 && max_closed > 0 && cache_rows > 0,
                       "Kunlun kpool F2 verify inputs or fixed dimensions are invalid");
  return infer_ops::kpool_write_tail_compress<xdnn_t<T>, xdnn_t<T>>(
      ctx, reinterpret_cast<xdnn_t<T>*>(cache), reinterpret_cast<xdnn_t<T>*>(tail_k),
      reinterpret_cast<xdnn_t<T>*>(tail_score), reinterpret_cast<const xdnn_t<T>*>(key),
      reinterpret_cast<const xdnn_t<T>*>(score), ape, req, write_start, tail_logical_start, write_loc, out_cache_loc,
      /*effective_n_per_batch=*/nullptr, batch, max_req, tail_size, num_draft, max_closed, /*pool_size=*/4,
      /*head_dim=*/128, cache_rows, /*slots_per_page=*/0, /*buf_bytes_per_page=*/0);
}

template int XpuKpoolWriteTailCompress<bfloat16>(baidu::xpu::api::Context*, bfloat16*, bfloat16*, bfloat16*,
                                                 const bfloat16*, const bfloat16*, const float*, const int64_t*,
                                                 const int32_t*, const int32_t*, const int64_t*, const int64_t*,
                                                 int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);

template <typename T>
int XpuKpoolAssembleCompressWrite(baidu::xpu::api::Context* ctx, T* buf, const T* chunk_k, const T* chunk_score,
                                  const T* tail_k, const T* tail_score, const float* ape, const int64_t* req,
                                  const int* n_from_tail, const int64_t* chunk_src, const int* tail_logical_base,
                                  const int64_t* loc, int64_t n_pools, int64_t max_req, int64_t tail_size,
                                  int64_t chunk_rows, int64_t buf_rows) {
  KLLM_CHECK_WITH_INFO(ctx != nullptr, "XpuKpoolAssembleCompressWrite requires a context");
  return infer_ops::kpool_assemble_compress_write<xdnn_t<T>, xdnn_t<T>>(
      ctx, reinterpret_cast<xdnn_t<T>*>(buf), reinterpret_cast<const xdnn_t<T>*>(chunk_k),
      reinterpret_cast<const xdnn_t<T>*>(chunk_score), reinterpret_cast<const xdnn_t<T>*>(tail_k),
      reinterpret_cast<const xdnn_t<T>*>(tail_score), ape, req, n_from_tail, chunk_src, tail_logical_base, loc,
      /*write_mask=*/nullptr, n_pools, max_req, tail_size, chunk_rows, buf_rows,
      /*slots_per_page=*/0, /*buf_bytes_per_page=*/0, /*pool_size=*/4, /*head_dim=*/128);
}

template int XpuKpoolAssembleCompressWrite<bfloat16>(baidu::xpu::api::Context*, bfloat16*, const bfloat16*,
                                                    const bfloat16*, const bfloat16*, const bfloat16*, const float*,
                                                    const int64_t*, const int*, const int64_t*, const int*,
                                                    const int64_t*, int64_t, int64_t, int64_t, int64_t, int64_t);

template <typename T>
int XpuKpoolScatterTailUpdates(baidu::xpu::api::Context* ctx, const T* chunk_k, const T* chunk_score, T* tail_k,
                               T* tail_score, const int64_t* req, const int* dst, const int64_t* chunk_src,
                               const int* n_write, int64_t n_rows, int64_t max_req, int64_t tail_size, int64_t kv_len) {
  KLLM_CHECK_WITH_INFO(ctx != nullptr, "XpuKpoolScatterTailUpdates requires a context");
  return infer_ops::kpool_scatter_tail_updates<xdnn_t<T>>(
      ctx, reinterpret_cast<const xdnn_t<T>*>(chunk_k), reinterpret_cast<const xdnn_t<T>*>(chunk_score),
      reinterpret_cast<xdnn_t<T>*>(tail_k), reinterpret_cast<xdnn_t<T>*>(tail_score), req, dst, chunk_src, n_write,
      n_rows, max_req, tail_size, /*pool_size=*/4, /*head_dim=*/128, kv_len);
}

template int XpuKpoolScatterTailUpdates<bfloat16>(baidu::xpu::api::Context*, const bfloat16*, const bfloat16*,
                                                 bfloat16*, bfloat16*, const int64_t*, const int*, const int64_t*,
                                                 const int*, int64_t, int64_t, int64_t, int64_t);

int XpuFastTopkTransformExpand(baidu::xpu::api::Context* ctx, const float* score, const int* lengths,
                               const int* tail_lengths, const int* page_table, int* dst, int64_t rows,
                               int64_t prefill_bs, int64_t input_stride, int64_t page_stride, int64_t out_stride,
                               const int* cu_host, const int* cu_device, int64_t block_topk, int64_t compress_ratio,
                               int64_t page_size) {
  KLLM_CHECK_WITH_INFO(ctx != nullptr && cu_host != nullptr && cu_device != nullptr,
                       "XpuFastTopkTransformExpand requires a context and host/device prefix sums");
  int64_t gmem = 4096;
  if (rows > 65536) {
    gmem = 12288;
  } else if (rows > 32768) {
    gmem = 8192;
  }
  xdnn::VectorParam<int> cu{const_cast<int*>(cu_host), prefill_bs + 1, const_cast<int*>(cu_device)};
  return infer_ops::fast_topk_transform_expand<float>(ctx, score, lengths, tail_lengths, page_table, dst, rows,
                                                      prefill_bs, input_stride, page_stride, out_stride, cu, block_topk,
                                                      compress_ratio, page_size, gmem);
}

namespace {
constexpr int kTopkTransformCores = 768;
constexpr size_t kTopkTransformAlignment = 256;
}  // namespace

template <typename T, typename TID>
int XpuFastTopkTransformFused(baidu::xpu::api::Context* ctx, const T* score, const TID* lengths,
                              const TID* page_table, TID* dst, int64_t topk, int64_t rows, int64_t input_stride,
                              int64_t page_stride, const TID* cu_host, const TID* cu_device, int64_t prefill_bs,
                              int64_t block_size, const TID* row_starts, void* workspace, size_t workspace_bytes) {
  KLLM_CHECK_WITH_INFO(ctx != nullptr && score != nullptr && lengths != nullptr && page_table != nullptr &&
                           dst != nullptr && cu_host != nullptr && cu_device != nullptr && workspace != nullptr,
                       "XpuFastTopkTransformFused is missing a device pointer or a host/device prefix sum");
  KLLM_CHECK_WITH_INFO(rows > 0 && topk > 0 && input_stride >= topk && page_stride > 0 && prefill_bs > 0,
                       "XpuFastTopkTransformFused requires positive shapes and input_stride >= topk");
  KLLM_CHECK_WITH_INFO(workspace_bytes >= XpuFastTopkTransformFusedWorkspaceSize(rows, topk),
                       "XpuFastTopkTransformFused workspace is too small");
  // Same gmem tier as the block-granularity launcher above: wider rows need a
  // bigger per-core cache or the kernel spills.
  int64_t gmem = 4096;
  if (rows > 65536) {
    gmem = 12288;
  } else if (rows > 32768) {
    gmem = 8192;
  }
  uint8_t* cursor = static_cast<uint8_t*>(workspace);
  auto take = [&cursor](size_t bytes) {
    uint8_t* out = cursor;
    cursor += (bytes + kTopkTransformAlignment - 1) / kTopkTransformAlignment * kTopkTransformAlignment;
    return out;
  };
  const size_t index_bytes = static_cast<size_t>(kTopkTransformCores) * static_cast<size_t>(topk) * sizeof(int32_t);
  const size_t cache_rows = static_cast<size_t>(kTopkTransformCores) * 2 * static_cast<size_t>(gmem);
  int* topk_index = reinterpret_cast<int*>(take(index_bytes));
  int* g_local_index = reinterpret_cast<int*>(take(index_bytes));
  int* g_input_idx = reinterpret_cast<int*>(take(cache_rows * sizeof(int32_t)));
  float* g_input_val = reinterpret_cast<float*>(take(cache_rows * sizeof(float)));
  xdnn::VectorParam<int> cu{const_cast<int*>(cu_host), prefill_bs + 1, const_cast<int*>(cu_device)};
  return infer_ops::fast_topk_transform_fused<T>(
      ctx, score, lengths, page_table, dst, topk, rows, input_stride, page_stride, cu, prefill_bs, block_size, gmem,
      row_starts, topk_index, g_input_idx, g_input_val, g_local_index);
}

template int XpuFastTopkTransformFused<float, int>(baidu::xpu::api::Context*, const float*, const int*, const int*,
                                                   int*, int64_t, int64_t, int64_t, int64_t, const int*, const int*,
                                                   int64_t, int64_t, const int*, void*, size_t);

size_t XpuFastTopkTransformFusedWorkspaceSize(int64_t rows, int64_t topk, int64_t gmem) {
  KLLM_CHECK_WITH_INFO(rows > 0 && topk > 0 && gmem > 0,
                       "XpuFastTopkTransformFusedWorkspaceSize needs positive shapes");
  const size_t index_bytes = static_cast<size_t>(kTopkTransformCores) * static_cast<size_t>(topk) * sizeof(int32_t);
  const size_t cache_rows = static_cast<size_t>(kTopkTransformCores) * 2 * static_cast<size_t>(gmem);
  return index_bytes * 2 + cache_rows * sizeof(int32_t) + cache_rows * sizeof(float) + 4 * kTopkTransformAlignment;
}

namespace {
constexpr size_t kVisibleAlignment = 256;
constexpr int kVisibleTopk = 2048;
constexpr int kVisiblePool = 4;
constexpr int kVisibleWidth = kVisibleTopk + kVisiblePool - 1;
constexpr int kVisiblePageSize = 64;
constexpr int kVisiblePageStride = (kVisibleWidth + kVisiblePageSize - 1) / kVisiblePageSize;

size_t AlignVisibleBytes(size_t bytes) {
  return (bytes + kVisibleAlignment - 1) & ~(kVisibleAlignment - 1);
}

// One layout for sizing and binding. No per-layer or process-static allocation.
struct KpoolVisibleWorkspace {
  float* score;
  int32_t* packed;
  size_t bytes = 0;

  KpoolVisibleWorkspace(void* base, size_t rows) {
    auto take = [&](size_t count) -> void* {
      void* ptr = base == nullptr ? nullptr : static_cast<uint8_t*>(base) + bytes;
      bytes += AlignVisibleBytes(count);
      return ptr;
    };
    score = static_cast<float*>(take(rows * kVisibleWidth * sizeof(float)));
    packed = static_cast<int32_t*>(take(rows * kVisibleWidth * sizeof(int32_t)));
  }
};
}  // namespace

int XpuInitKpoolVisiblePageTable(int32_t* pages) {
  KLLM_CHECK_WITH_INFO(pages != nullptr, "Kunlun visible-index identity page table is null");
  std::array<int32_t, kKpoolVisiblePageCount> host;
  std::iota(host.begin(), host.end(), 0);
  return xpu_memcpy(pages, host.data(), host.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE);
}

void PackKpoolVisibleRowData(std::vector<int32_t>* row_data) {
  KLLM_CHECK_WITH_INFO(row_data != nullptr, "Kunlun visible-index CPU lengths are null");
  const size_t rows = row_data->size();
  KLLM_CHECK_WITH_INFO(rows <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                       "Kunlun visible-index CPU row count exceeds int32");
  row_data->resize(KpoolVisibleRowDataElements(rows));
  for (size_t row = 0; row < rows; ++row) {
    const int32_t length = (*row_data)[row];
    KLLM_CHECK_WITH_INFO(length >= 0 && length <= kVisibleWidth,
                         "Kunlun all-visible kpool length must be in [0,2051]");
    (*row_data)[rows + 2 + row] = length / kVisiblePool;
    (*row_data)[2 * rows + 2 + row] = length % kVisiblePool;
  }
  (*row_data)[rows] = 0;
  (*row_data)[rows + 1] = static_cast<int32_t>(rows);
}

size_t XpuKpoolVisibleIndicesWorkspaceSize(size_t rows, int stride) {
  KLLM_CHECK_WITH_INFO(rows <= static_cast<size_t>(std::numeric_limits<int>::max()) && stride >= kVisibleWidth,
                       "Kunlun visible-index workspace row count or stride is invalid");
  return KpoolVisibleWorkspace(nullptr, rows).bytes;
}

int XpuKpoolVisibleIndices(baidu::xpu::api::Context* ctx, int32_t* dst, const int32_t* row_data,
                           const int32_t* identity_pages, int rows, int stride, void* workspace,
                           size_t workspace_bytes) {
  if (rows <= 0) return 0;
  KLLM_CHECK_WITH_INFO(ctx != nullptr && dst != nullptr && row_data != nullptr && identity_pages != nullptr,
                       "Kunlun fused visible indices requires context, output, packed lengths and identity pages");
  KLLM_CHECK_WITH_INFO(stride >= kVisibleWidth && workspace != nullptr &&
                           workspace_bytes >= XpuKpoolVisibleIndicesWorkspaceSize(rows, stride),
                       "Kunlun fused visible-index output stride or caller workspace is too small");
  KpoolVisibleWorkspace ws(workspace, rows);
  const int32_t lod_host[] = {0, rows};
  // Every row uses the same identity map; real request/chunk metadata is untouched.
  const int32_t* lod_device = row_data + rows;
  const int32_t* pools = row_data + rows + 2;
  const int32_t* tails = row_data + 2 * rows + 2;
  // gl <= 512: the documented all-visible branch never reads ws.score.
  int rc = XpuFastTopkTransformExpand(ctx, ws.score, pools, tails, identity_pages, ws.packed, rows, 1,
                                      kVisibleWidth, kVisiblePageStride, kVisibleWidth, lod_host, lod_device,
                                      kVisibleTopk / kVisiblePool, kVisiblePool, kVisiblePageSize);
  if (rc != 0) return rc;
  rc = infer_ops::constant<int32_t>(ctx, dst, static_cast<int64_t>(rows) * stride, -1);
  if (rc != 0) return rc;
  return infer_ops::copy2d<int32_t>(ctx, ws.packed, dst, rows, kVisibleWidth, stride, kVisibleWidth);
}

}  // namespace ksana_llm
