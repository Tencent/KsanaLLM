/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "csrc/kernels/nvidia/others/flashinfer/main/v2/sparse_mla_sm120/llm_flashinfer_sparse_mla_sm120_v2.h"

#ifdef LLM_KERNELS_HAS_SM120A

#include <flashinfer/attention/sparse_mla_sm120/execution/attention_params.cuh>
#include <flashinfer/attention/sparse_mla_sm120/execution/attention_plan.h>
#include <flashinfer/attention/sparse_mla_sm120/model/model_type.h>
#include <stdexcept>
#include <cstdio>

namespace flashinfer::sparse_mla_sm120 {
// From the vendored dispatch translation units (upstream 6870e3f, TVM-FFI
// binding layer removed; see ../README.md).
cudaError_t dispatch_decode(const execution::AttentionParams& params,
                            const execution::ExecutionPlan& plan, cudaStream_t stream);
PrefillLaunchResult dispatch_prefill(const execution::AttentionParams& params,
                                     const execution::ExecutionPlan& plan, cudaStream_t stream);
}  // namespace flashinfer::sparse_mla_sm120

namespace flashinfer::sparse_mla_sm120::execution {
// Ported from upstream attention_resolve.cu (attention_resolve_ported.cu).
ExecutionPlan resolve_attention(const AttentionMetadata& metadata, NumericRoute requested,
                                int requested_cpb, DeviceCaps caps);
}  // namespace flashinfer::sparse_mla_sm120::execution

namespace llm_kernels {
namespace nvidia {
namespace {

using flashinfer::sparse_mla_sm120::execution::AttentionMetadata;
using flashinfer::sparse_mla_sm120::execution::AttentionParams;
using flashinfer::sparse_mla_sm120::execution::DeviceCaps;
using flashinfer::sparse_mla_sm120::execution::ExecutionPlan;
using flashinfer::sparse_mla_sm120::execution::NumericRoute;
::ModelType;

DeviceCaps QueryCaps() {
  int device = 0;
  int sm_count = 0;
  int max_shared = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
  cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  return {sm_count, static_cast<size_t>(max_shared)};
}

constexpr int kBI = 64;  // DSV4 decode candidate window

}  // namespace

bool IsFlashinferSparseMlaSm120V2Supported() { return true; }

int FlashinferSparseMlaSm120V2DecodeNumSplits(int topk, int extra_topk) {
  return (topk + kBI - 1) / kBI + (extra_topk + kBI - 1) / kBI;
}

size_t FlashinferSparseMlaSm120V2DecodeMidOutElems(int num_tokens, int num_heads, int num_splits) {
  // scratch_heads pads num_heads up to 16 (decode_scratch_heads upstream).
  const int scratch_heads = num_heads == 8 ? 8 : (num_heads + 15) / 16 * 16;
  return static_cast<size_t>(num_tokens) * scratch_heads * num_splits * 512;
}

size_t FlashinferSparseMlaSm120V2DecodeMidLseElems(int num_tokens, int num_heads, int num_splits) {
  const int scratch_heads = num_heads == 8 ? 8 : (num_heads + 15) / 16 * 16;
  return static_cast<size_t>(num_tokens) * scratch_heads * num_splits;
}

bool InvokeFlashinferSparseMlaSm120V2DecodeDsv4(
    const void* q, const void* kv_cache, const int32_t* indices, const int* topk_length,
    int num_tokens, int num_heads, int topk, int page_block_size, const void* extra_kv_cache,
    const int32_t* extra_indices, const int* extra_topk_length, int extra_topk,
    int extra_page_block_size, size_t stride_extra_kv_block, void* mid_out, void* mid_lse,
    void* output, float* out_lse, const float* attn_sink, float sm_scale, size_t stride_kv_block,
    cudaStream_t stream) {
  if (num_tokens <= 0 || num_heads <= 0 || topk <= 0) return false;
  if (num_heads > 128) return false;
  if (extra_kv_cache != nullptr && extra_indices == nullptr) return false;

  const size_t bpt = 584;  // DSV4 bytes_per_token (footer)
  if (stride_kv_block < static_cast<size_t>(page_block_size) * bpt) return false;

  // chunk_capacity covers every candidate chunk; the resolved cpb never
  // exceeds it, so budget scratch at the capacity (upper bound).
  const int chunk_capacity = FlashinferSparseMlaSm120V2DecodeNumSplits(topk, extra_topk);

  const AttentionMetadata metadata{
      /*model=*/static_cast<int>(::ModelType::DSV4),
      num_tokens,
      num_heads,
      topk,
      extra_topk,
      page_block_size,
      extra_page_block_size,
      stride_kv_block,
      extra_kv_cache != nullptr ? stride_extra_kv_block : 0,
      /*row_stride_bytes=*/static_cast<int>(bpt),
      /*indices_stride=*/static_cast<size_t>(topk),
      /*extra_indices_stride=*/static_cast<size_t>(extra_topk),
      /*lse_stride=*/static_cast<size_t>(num_heads),
      topk_length != nullptr,
      extra_topk_length != nullptr,
      attn_sink != nullptr,
      /*extra_fp4=*/false,
      /*variant=*/0};

  try {
    const ExecutionPlan plan =
        flashinfer::sparse_mla_sm120::execution::resolve_attention(metadata, NumericRoute::FP8,
                                                                    /*requested_cpb=*/0,
                                                                    QueryCaps());
    // The caller reserves chunk_capacity, but this invocation can use a
    // compact layout. allocated_splits drives the grid, kernel write stride
    // and merge read stride together; unused capacity need not be launched.
    if (plan.active_splits <= 0 || plan.active_splits > chunk_capacity) return false;

    AttentionParams params{};
    params.num_heads = num_heads;
    params.topk = topk;
    params.q = static_cast<const __nv_bfloat16*>(q);
    params.kv = static_cast<const uint8_t*>(kv_cache);
    params.indices = indices;
    params.mid_out = static_cast<__nv_bfloat16*>(mid_out);
    params.mid_lse = static_cast<float*>(mid_lse);
    params.topk_length = topk_length;
    params.output = static_cast<__nv_bfloat16*>(output);
    params.out_lse = out_lse;
    params.attn_sink = attn_sink;
    params.extra_kv = static_cast<const uint8_t*>(extra_kv_cache);
    params.extra_indices = extra_indices;
    params.extra_topk_length = extra_topk_length;
    params.extra_topk = extra_topk;
    params.extra_page_size = extra_page_block_size;
    params.extra_page_stride_bytes = extra_kv_cache != nullptr ? stride_extra_kv_block : 0;
    params.num_tokens = num_tokens;
    params.allocated_splits = plan.active_splits;
    params.chunks_per_block = plan.cpb;
    params.sm_scale = sm_scale;
    params.page_stride_bytes = stride_kv_block;
    params.indices_stride_elems = static_cast<size_t>(topk);
    params.extra_indices_stride_elems = static_cast<size_t>(extra_topk);
    params.out_lse_stride_elems = static_cast<size_t>(num_heads);
    params.page_size = page_block_size;
    params.extra_fp4 = false;

    return flashinfer::sparse_mla_sm120::dispatch_decode(params, plan, stream) == cudaSuccess;
  } catch (const std::exception& e) {
    fprintf(stderr, "[sm120 v2 decode] resolve/dispatch failed: %s\n", e.what());
    return false;
  }
}

bool InvokeFlashinferSparseMlaSm120V2PrefillDsv4(
    const void* q, const void* kv_cache, const int32_t* indices, const int* topk_length,
    int num_tokens, int num_heads, int topk, int page_block_size, const void* extra_kv_cache,
    const int32_t* extra_indices, const int* extra_topk_length, int extra_topk,
    int extra_page_block_size, size_t stride_extra_kv_block, void* output, float* out_lse,
    const float* attn_sink, float sm_scale, size_t stride_kv_block, cudaStream_t stream) {
  if (num_tokens <= 64) return false;  // decode-sized batches route to decode
  if (num_heads <= 0 || topk <= 0 || topk % 64 != 0) return false;
  if (extra_topk % 64 != 0 && extra_kv_cache != nullptr) return false;
  if (extra_kv_cache != nullptr && extra_indices == nullptr) return false;

  const size_t bpt = 584;
  if (stride_kv_block < static_cast<size_t>(page_block_size) * bpt) return false;

  // MG dual is the DSV4 prefill form (variant 3); single-cache uses variant 2.
  const int variant = extra_kv_cache != nullptr ? 3 : 2;
  const AttentionMetadata metadata{
      static_cast<int>(::ModelType::DSV4),
      num_tokens,
      num_heads,
      topk,
      extra_topk,
      page_block_size,
      extra_page_block_size,
      stride_kv_block,
      extra_kv_cache != nullptr ? stride_extra_kv_block : 0,
      static_cast<int>(bpt),
      static_cast<size_t>(topk),
      static_cast<size_t>(extra_topk),
      static_cast<size_t>(num_heads),
      topk_length != nullptr,
      extra_topk_length != nullptr,
      attn_sink != nullptr,
      false,
      variant};

  try {
    // NumericRoute::FP8 would be rejected when the resolver prefers the
    // QkBF16PvFP8 hybrid (DSV4 dual / topk<=256); QkBF16PvFP8 as a request
    // still permits FP8, so pass the permissive one.
    const ExecutionPlan plan =
        flashinfer::sparse_mla_sm120::execution::resolve_attention(
            metadata, NumericRoute::QkBF16PvFP8, 0, QueryCaps());

    AttentionParams params{};
    params.num_heads = num_heads;
    params.topk = topk;
    params.q = static_cast<const __nv_bfloat16*>(q);
    params.kv = static_cast<const uint8_t*>(kv_cache);
    params.indices = indices;
    params.topk_length = topk_length;
    params.output = static_cast<__nv_bfloat16*>(output);
    params.out_lse = out_lse;
    params.attn_sink = attn_sink;
    params.extra_kv = static_cast<const uint8_t*>(extra_kv_cache);
    params.extra_indices = extra_indices;
    params.extra_topk_length = extra_topk_length;
    params.extra_topk = extra_topk;
    params.extra_page_size = extra_page_block_size;
    params.extra_page_stride_bytes = extra_kv_cache != nullptr ? stride_extra_kv_block : 0;
    params.num_tokens = num_tokens;
    params.sm_scale = sm_scale;
    params.page_stride_bytes = stride_kv_block;
    params.indices_stride_elems = static_cast<size_t>(topk);
    params.extra_indices_stride_elems = static_cast<size_t>(extra_topk);
    params.out_lse_stride_elems = static_cast<size_t>(num_heads);
    params.page_size = page_block_size;

    const auto result =
        flashinfer::sparse_mla_sm120::dispatch_prefill(params, plan, stream);
    return result.supported;
  } catch (const std::exception& e) {
    fprintf(stderr, "[sm120 v2 prefill] resolve/dispatch failed: %s\n", e.what());
    return false;
  }
}

}  // namespace nvidia
}  // namespace llm_kernels

#else  // !LLM_KERNELS_HAS_SM120A

namespace llm_kernels {
namespace nvidia {

bool IsFlashinferSparseMlaSm120V2Supported() { return false; }
int FlashinferSparseMlaSm120V2DecodeNumSplits(int topk, int extra_topk) {
  return (topk + 63) / 64 + (extra_topk + 63) / 64;
}
size_t FlashinferSparseMlaSm120V2DecodeMidOutElems(int, int, int) { return 0; }
size_t FlashinferSparseMlaSm120V2DecodeMidLseElems(int, int, int) { return 0; }
bool InvokeFlashinferSparseMlaSm120V2DecodeDsv4(const void*, const void*, const int32_t*,
                                                const int*, int, int, int, int, const void*,
                                                const int32_t*, const int*, int, int, size_t,
                                                void*, void*, void*, float*, const float*, float,
                                                size_t, cudaStream_t) {
  return false;
}
bool InvokeFlashinferSparseMlaSm120V2PrefillDsv4(const void*, const void*, const int32_t*,
                                                 const int*, int, int, int, int, const void*,
                                                 const int32_t*, const int*, int, int, size_t,
                                                 void*, float*, const float*, float, size_t,
                                                 cudaStream_t) {
  return false;
}

}  // namespace nvidia
}  // namespace llm_kernels

#endif  // LLM_KERNELS_HAS_SM120A
