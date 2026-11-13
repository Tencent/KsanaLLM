/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/nvidia/qsa_aux_kernels.h"

#include <cstdint>

namespace ksana_llm {
namespace {

// One CTA per row: copy `row_bytes` from the row's source to its cache slot as
// 16-byte vectors.
//
// The vector path needs every row of BOTH buffers 16-byte aligned, which holds
// only when row_bytes is a multiple of 16: row `i` starts at `i * row_bytes`.
// Callers with an arbitrary row size (see QsaScatterRows and the int64[3] RoPE
// ring) fall back to a byte copy rather than faulting on a misaligned int4.
__global__ void qsa_store_kv_kernel(const char* __restrict__ k, const char* __restrict__ v,
                                    const int32_t* __restrict__ slots, char* __restrict__ k_cache,
                                    char* __restrict__ v_cache, int row_bytes, int vec_bytes, int vec_count) {
  const int row = blockIdx.x;
  const int64_t slot = slots[row];
  if (slot < 0) {
    return;
  }
  const char* src_k = k + static_cast<int64_t>(row) * row_bytes;
  const char* src_v = v + static_cast<int64_t>(row) * row_bytes;
  char* dst_k = k_cache + slot * row_bytes;
  char* dst_v = v_cache + slot * row_bytes;

  const uintptr_t align_mask = (reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v) |
                                reinterpret_cast<uintptr_t>(dst_k) | reinterpret_cast<uintptr_t>(dst_v));
  const bool vec_ok = (row_bytes % vec_bytes == 0) && (align_mask % vec_bytes == 0);
  if (!vec_ok) {
    for (int i = threadIdx.x; i < row_bytes; i += blockDim.x) {
      dst_k[i] = src_k[i];
      dst_v[i] = src_v[i];
    }
    return;
  }

  for (int i = threadIdx.x; i < vec_count; i += blockDim.x) {
    reinterpret_cast<int4*>(dst_k)[i] = reinterpret_cast<const int4*>(src_k)[i];
    reinterpret_cast<int4*>(dst_v)[i] = reinterpret_cast<const int4*>(src_v)[i];
  }
}

__global__ void qsa_expand_block_table_kernel(const int32_t* __restrict__ block_table,
                                              int32_t* __restrict__ req_to_token, int max_blocks,
                                              int block_token_num, int block_stride_rows, int cols_per_row,
                                              int req_stride) {
  const int64_t total = static_cast<int64_t>(gridDim.y) * cols_per_row;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int row = static_cast<int>(i / cols_per_row);
    const int pos = static_cast<int>(i % cols_per_row);
    const int32_t block_id = block_table[static_cast<int64_t>(row) * max_blocks + pos / block_token_num];
    req_to_token[static_cast<int64_t>(row) * req_stride + pos] =
        block_id < 0 ? -1
                     : static_cast<int32_t>(static_cast<int64_t>(block_id) * block_stride_rows +
                                            (pos % block_token_num));
  }
}

// One (grid.y = row) block per token row; copies the request's block ids,
// biased by page_offset so a real compressed page is block_id + page_offset
// and an absent block maps onto the reserved inert page 0.
__global__ void qsa_gather_block_rows_kernel(const int32_t* __restrict__ block_table,
                                             const int32_t* __restrict__ req_of_row, int32_t* __restrict__ out,
                                             int max_blocks, int stride, int32_t page_offset) {
  const int row = blockIdx.y;
  const int req = req_of_row[row];
  int32_t* dst = out + static_cast<int64_t>(row) * stride;
  if (req < 0) {
    for (int b = threadIdx.x; b < max_blocks; b += blockDim.x) {
      dst[b] = 0;
    }
    return;
  }
  const int32_t* src = block_table + static_cast<int64_t>(req) * max_blocks;
  for (int b = threadIdx.x; b < max_blocks; b += blockDim.x) {
    const int32_t block_id = src[b];
    dst[b] = block_id < 0 ? 0 : block_id + page_offset;
  }
}

// One (blockIdx.y = request) block per request; tiles that request's
// compressed rows into the packed buffer.
__global__ void qsa_gather_compressed_k_kernel(const char* __restrict__ comp_k,
                                               const int32_t* __restrict__ block_table,
                                               const int32_t* __restrict__ req_indices,
                                               const int32_t* __restrict__ cu_c, char* __restrict__ out,
                                               int row_bytes, int vec_bytes, int vec_count, int max_blocks,
                                               int comp_page, int32_t page_offset) {
  const int r = blockIdx.y;
  const int req = req_indices[r];
  const int start = cu_c[r];
  const int len = cu_c[r + 1] - start;
  const int tail = row_bytes - vec_count * vec_bytes;
  const int row_slots = vec_count + (tail > 0 ? 1 : 0);
  const int32_t* block_row = block_table + static_cast<int64_t>(req) * max_blocks;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < len * row_slots; i += gridDim.x * blockDim.x) {
    const int j = i / row_slots;
    const int part = i % row_slots;
    const int32_t block_id = block_row[j / comp_page];
    const int64_t dst_off = (static_cast<int64_t>(start) + j) * row_bytes;
    if (block_id < 0) {
      // Absent block: zero-fill so the MQA never scores stale bytes. The
      // window mask keeps these columns out of the top-k anyway.
      if (part < vec_count) {
        reinterpret_cast<int4*>(out + dst_off)[part] = make_int4(0, 0, 0, 0);
      } else if (threadIdx.x == 0) {
        for (int b = vec_count * vec_bytes; b < row_bytes; ++b) {
          out[dst_off + b] = 0;
        }
      }
      continue;
    }
    const int64_t src_off =
        (static_cast<int64_t>(block_id + page_offset) * comp_page + j % comp_page) * row_bytes;
    if (part < vec_count) {
      reinterpret_cast<int4*>(out + dst_off)[part] = reinterpret_cast<const int4*>(comp_k + src_off)[part];
    } else {
      for (int b = vec_count * vec_bytes + threadIdx.x; b < row_bytes; b += blockDim.x) {
        out[dst_off + b] = comp_k[src_off + b];
      }
    }
  }
}

// One CTA per (moved) row: dst[dst_rows[i]] = src[src_rows[i]].
//
// Like qsa_store_kv_kernel, the vector path needs both rows 16-byte aligned,
// which only holds when row_bytes is a multiple of 16. Production calls this
// for the int64[3] RoPE ring (row_bytes == 24), where odd rows land 8 bytes off
// the 16-byte boundary — fall back to a byte copy there instead of faulting.
__global__ void qsa_scatter_rows_kernel(const char* __restrict__ src, const int32_t* __restrict__ src_rows,
                                        const int32_t* __restrict__ dst_rows, char* __restrict__ dst, int row_bytes,
                                        int vec_bytes, int vec_count) {
  const int i = blockIdx.x;
  const char* s = src + static_cast<int64_t>(src_rows[i]) * row_bytes;
  char* d = dst + static_cast<int64_t>(dst_rows[i]) * row_bytes;

  const uintptr_t align_mask = reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(d);
  if ((row_bytes % vec_bytes != 0) || (align_mask % vec_bytes != 0)) {
    for (int v = threadIdx.x; v < row_bytes; v += blockDim.x) {
      d[v] = s[v];
    }
    return;
  }

  for (int v = threadIdx.x; v < vec_count; v += blockDim.x) {
    reinterpret_cast<int4*>(d)[v] = reinterpret_cast<const int4*>(s)[v];
  }
}

// One (blockIdx.y) per request; blockIdx.x tiles that request's context rows.
__global__ void qsa_gather_context_kv_kernel(const char* __restrict__ k_cache, const char* __restrict__ v_cache,
                                             const int32_t* __restrict__ req_to_token,
                                             const int32_t* __restrict__ req_indices, const int32_t* __restrict__ cu_k,
                                             char* __restrict__ out_k, char* __restrict__ out_v, int row_bytes,
                                             int vec_bytes, int vec_count, int req_stride) {
  const int r = blockIdx.y;
  const int req = req_indices[r];
  const int start = cu_k[r];
  const int len = cu_k[r + 1] - start;
  const int tail = row_bytes - vec_count * vec_bytes;
  const int row_slots = vec_count + (tail > 0 ? 1 : 0);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < len * row_slots; i += gridDim.x * blockDim.x) {
    const int row = i / row_slots;
    const int part = i % row_slots;
    const int32_t slot = req_to_token[static_cast<int64_t>(req) * req_stride + row];
    const int64_t dst_off = (static_cast<int64_t>(start) + row) * row_bytes;
    if (slot < 0) {
      // Hole beyond the request's block table: zero-fill so the sparse kernel
      // never reads stale bytes.
      if (part < vec_count) {
        reinterpret_cast<int4*>(out_k + dst_off)[part] = make_int4(0, 0, 0, 0);
        reinterpret_cast<int4*>(out_v + dst_off)[part] = make_int4(0, 0, 0, 0);
      } else if (threadIdx.x == 0) {
        for (int b = vec_count * vec_bytes; b < row_bytes; ++b) {
          out_k[dst_off + b] = 0;
          out_v[dst_off + b] = 0;
        }
      }
      continue;
    }
    const int64_t src_off = static_cast<int64_t>(slot) * row_bytes;
    if (part < vec_count) {
      reinterpret_cast<int4*>(out_k + dst_off)[part] = reinterpret_cast<const int4*>(k_cache + src_off)[part];
      reinterpret_cast<int4*>(out_v + dst_off)[part] = reinterpret_cast<const int4*>(v_cache + src_off)[part];
    } else {
      for (int b = vec_count * vec_bytes + threadIdx.x; b < row_bytes; b += blockDim.x) {
        out_k[dst_off + b] = k_cache[src_off + b];
        out_v[dst_off + b] = v_cache[src_off + b];
      }
    }
  }
}

// One thread per token row: its raw-K pool slot (staged in the chunk region)
// plus its ring-refresh entry when the row survives into the ring.
__global__ void qsa_build_row_meta_kernel(const int32_t* __restrict__ req_of_row,
                                          const int32_t* __restrict__ slot_indices,
                                          const int32_t* __restrict__ req_seq_len,
                                          const int32_t* __restrict__ req_row_start, int64_t* __restrict__ cache_loc,
                                          int32_t* __restrict__ tail_src, int32_t* __restrict__ tail_dst,
                                          int32_t* __restrict__ tail_count, int rows, int ratio, int ring_slots) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) {
    return;
  }
  const int req = req_of_row[r];
  cache_loc[r] = static_cast<int64_t>(ring_slots) + r;
  const int len = req_seq_len[req];
  const int start = req_row_start[req];
  const int nq = req_row_start[req + 1] - start;
  const int tc = nq < ratio ? nq : ratio;
  const int local = r - start;
  if (local == 0) {
    tail_count[req] = tc;
  }
  if (local >= nq - tc) {
    const int k = local - (nq - tc);
    tail_src[req * ratio + k] = ring_slots + r;
    tail_dst[req * ratio + k] = slot_indices[req] * ratio + ((len - tc + k) % ratio);
  }
}

// One CTA per request (thread 0 does the work; ratio <= 16).
__global__ void qsa_build_group_plan_kernel(const int32_t* __restrict__ req_prefix_len,
                                            const int32_t* __restrict__ req_seq_len,
                                            const int32_t* __restrict__ req_row_start,
                                            const int32_t* __restrict__ slot_indices,
                                            const int32_t* __restrict__ block_table,
                                            const int32_t* __restrict__ req_group_start,
                                            int32_t* __restrict__ group_locs,
                                            int32_t* __restrict__ write_locs, int num_reqs, int num_prefill,
                                            int ratio, int ring_slots, int max_blocks, int block_token_num,
                                            int comp_page, int32_t page_offset) {
  const int req = blockIdx.x;
  if (threadIdx.x != 0 || req >= num_reqs) {
    return;
  }
  const int len = req_seq_len[req];
  const int pre = req_prefix_len[req];
  const int slot = slot_indices[req];
  const bool is_extend = req < num_prefill;
  const int end = len / ratio;
  if (end <= 0) {
    return;
  }
  int start = is_extend ? pre / ratio : end - ((len % ratio) == 0 ? 1 : 0);
  if (start < 0) {
    start = 0;
  }
  const int32_t* block_row = block_table + static_cast<int64_t>(req) * max_blocks;
  const int row_start = req_row_start[req];
  int gi = req_group_start[req];
  for (int g = start; g < end; ++g) {
    int32_t* locs = group_locs + static_cast<int64_t>(gi) * ratio;
    for (int m = 0; m < ratio; ++m) {
      const int p = g * ratio + m;
      // Members below the prefix were staged by an earlier forward and live in
      // the ring; the rest were staged by THIS forward in the chunk region.
      locs[m] = (p < pre) ? (slot * ratio + (p % ratio)) : (ring_slots + row_start + (p - pre));
    }
    const int32_t block_id = block_row[(g * ratio) / block_token_num];
    write_locs[gi] =
        (block_id < 0 ? 0 : block_id + page_offset) * comp_page + ((g * ratio) % block_token_num) / ratio;
    ++gi;
  }
}

__global__ void qsa_fill_f32_kernel(float* __restrict__ dst, float value, int64_t n) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = value;
  }
}

__global__ void qsa_scale_f32_kernel(float* __restrict__ dst, float scale, int64_t n) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] *= scale;
  }
}

// Re-base one top-k row onto its own window, pack the survivors to the front,
// sort them ascending and -1 fill the tail. One CTA per row.
//
// The sort is a determinism requirement, not cosmetic: topk_v2 assigns output
// positions with an intra-CTA atomic counter (topk_impl.cuh,
// `write_pos[i] = atomicAdd(&smem->counter, 1)`), so the same logits yield the
// same selected set in a different order from run to run. Every QSA consumer
// below folds over this order (the sparse attention accumulates its softmax
// numerator in index order), which made long prefills nondeterministic once the
// selection path was taken instead of the trivial `seq_len <= topk` identity.
// Canonical ascending order gives a run-independent summation order.
__global__ void qsa_topk_compact_kernel(int32_t* __restrict__ block_indices, const int32_t* __restrict__ starts,
                                        int64_t k, int64_t sort_size) {
  extern __shared__ int32_t row_values[];
  const int64_t row = blockIdx.x;
  const int32_t start = starts[row];
  int32_t* __restrict__ out = block_indices + row * k;
  // The selected columns are unique, so compaction order does not change the
  // set; a single-thread scan is enough to move the survivors before the sort.
  if (threadIdx.x == 0) {
    int64_t write = 0;
    for (int64_t i = 0; i < k; ++i) {
      // topk_v2 emits raw columns of [0, row_ends[row)); only the ones from the
      // window's own start on are window-relative indices (-1 padding is < start
      // and drops out here for every start >= 0).
      const int32_t index = out[i];
      if (index >= start) {
        row_values[write++] = index - start;
      }
    }
    for (; write < sort_size; ++write) {
      row_values[write] = INT32_MAX;
    }
  }
  __syncthreads();
  // Bitonic sort over sort_size = next_pow2(k) shared-memory slots. Padding is
  // INT32_MAX so it lands after every real index.
  for (int64_t size = 2; size <= sort_size; size <<= 1) {
    for (int64_t stride = size >> 1; stride > 0; stride >>= 1) {
      for (int64_t i = threadIdx.x; i < sort_size; i += blockDim.x) {
        const int64_t partner = i ^ stride;
        if (partner > i) {
          const int32_t a = row_values[i];
          const int32_t b = row_values[partner];
          const bool ascending = (i & size) == 0;
          if (ascending ? (a > b) : (a < b)) {
            row_values[i] = b;
            row_values[partner] = a;
          }
        }
      }
      __syncthreads();
    }
  }

  for (int64_t i = threadIdx.x; i < k; i += blockDim.x) {
    const int32_t value = row_values[i];
    out[i] = value == INT32_MAX ? -1 : value;
  }
}

}  // namespace

void QsaStoreKvCache(const void* k, const void* v, const void* slots, void* k_cache, void* v_cache, size_t rows,
                     size_t row_bytes, cudaStream_t stream) {
  if (rows == 0 || row_bytes == 0) {
    return;
  }
  constexpr int kVecBytes = 16;
  const int vec_count = static_cast<int>(row_bytes / kVecBytes);
  const int threads = 128;
  qsa_store_kv_kernel<<<static_cast<unsigned>(rows), threads, 0, stream>>>(
      static_cast<const char*>(k), static_cast<const char*>(v), static_cast<const int32_t*>(slots),
      static_cast<char*>(k_cache), static_cast<char*>(v_cache), static_cast<int>(row_bytes), kVecBytes, vec_count);
}

void QsaExpandBlockTable(const void* block_table, void* req_to_token, size_t rows, size_t max_blocks,
                         size_t block_token_num, size_t block_stride_rows, size_t cols_per_row, size_t req_stride,
                         cudaStream_t stream) {
  if (rows == 0 || cols_per_row == 0) {
    return;
  }
  const int threads = 256;
  const int64_t total = static_cast<int64_t>(rows) * static_cast<int64_t>(cols_per_row);
  int blocks = static_cast<int>((total + threads - 1) / threads);
  if (blocks > 65535) {
    blocks = 65535;
  }
  dim3 grid(blocks, static_cast<unsigned>(rows));
  qsa_expand_block_table_kernel<<<grid, threads, 0, stream>>>(
      static_cast<const int32_t*>(block_table), static_cast<int32_t*>(req_to_token), static_cast<int>(max_blocks),
      static_cast<int>(block_token_num), static_cast<int>(block_stride_rows), static_cast<int>(cols_per_row),
      static_cast<int>(req_stride));
}

void QsaGatherBlockRows(const void* block_table, const void* req_of_row, void* out, size_t rows, size_t max_blocks,
                        size_t stride, int32_t page_offset, cudaStream_t stream) {
  if (rows == 0 || max_blocks == 0) {
    return;
  }
  const int threads = 256;
  dim3 grid(1, static_cast<unsigned>(rows));
  qsa_gather_block_rows_kernel<<<grid, threads, 0, stream>>>(
      static_cast<const int32_t*>(block_table), static_cast<const int32_t*>(req_of_row), static_cast<int32_t*>(out),
      static_cast<int>(max_blocks), static_cast<int>(stride), page_offset);
}

void QsaGatherCompressedK(const void* comp_k, const void* block_table, const void* req_indices, const void* cu_c,
                          void* out, size_t batch, size_t row_elems, size_t max_blocks, size_t comp_page,
                          int32_t page_offset, cudaStream_t stream) {
  if (batch == 0 || row_elems == 0) {
    return;
  }
  constexpr int kVecBytes = 16;
  const int row_bytes = static_cast<int>(row_elems);
  const int vec_count = row_bytes / kVecBytes;
  const int threads = 256;
  dim3 grid(8, static_cast<unsigned>(batch));
  qsa_gather_compressed_k_kernel<<<grid, threads, 0, stream>>>(
      static_cast<const char*>(comp_k), static_cast<const int32_t*>(block_table),
      static_cast<const int32_t*>(req_indices), static_cast<const int32_t*>(cu_c), static_cast<char*>(out), row_bytes,
      kVecBytes, vec_count, static_cast<int>(max_blocks), static_cast<int>(comp_page), page_offset);
}

void QsaScatterRows(const void* src, const void* src_rows, const void* dst_rows, void* dst, size_t n, size_t row_bytes,
                    cudaStream_t stream) {
  if (n == 0 || row_bytes == 0) {
    return;
  }
  constexpr int kVecBytes = 16;
  const int vec_count = static_cast<int>(row_bytes / kVecBytes);
  qsa_scatter_rows_kernel<<<static_cast<unsigned>(n), 128, 0, stream>>>(
      static_cast<const char*>(src), static_cast<const int32_t*>(src_rows), static_cast<const int32_t*>(dst_rows),
      static_cast<char*>(dst), static_cast<int>(row_bytes), kVecBytes, vec_count);
}

void QsaBuildRowMeta(const void* req_of_row, const void* slot_indices, const void* req_seq_len,
                     const void* req_row_start, void* cache_loc, void* tail_src, void* tail_dst, void* tail_count,
                     size_t rows, size_t num_reqs, size_t ratio, size_t ring_slots, cudaStream_t stream) {
  if (rows == 0 || num_reqs == 0) {
    return;
  }
  const int threads = 256;
  const int blocks = static_cast<int>((rows + threads - 1) / threads);
  qsa_build_row_meta_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<const int32_t*>(req_of_row), static_cast<const int32_t*>(slot_indices),
      static_cast<const int32_t*>(req_seq_len), static_cast<const int32_t*>(req_row_start),
      static_cast<int64_t*>(cache_loc), static_cast<int32_t*>(tail_src), static_cast<int32_t*>(tail_dst),
      static_cast<int32_t*>(tail_count), static_cast<int>(rows), static_cast<int>(ratio),
      static_cast<int>(ring_slots));
}

void QsaBuildGroupPlan(const void* req_prefix_len, const void* req_seq_len, const void* req_row_start,
                       const void* slot_indices, const void* block_table, const void* req_group_start,
                       void* group_locs, void* write_locs, size_t num_reqs, size_t num_prefill, size_t ratio,
                       size_t ring_slots, size_t max_blocks, size_t block_token_num, size_t comp_page,
                       int32_t page_offset, cudaStream_t stream) {
  if (num_reqs == 0) {
    return;
  }
  qsa_build_group_plan_kernel<<<static_cast<unsigned>(num_reqs), 32, 0, stream>>>(
      static_cast<const int32_t*>(req_prefix_len), static_cast<const int32_t*>(req_seq_len),
      static_cast<const int32_t*>(req_row_start), static_cast<const int32_t*>(slot_indices),
      static_cast<const int32_t*>(block_table), static_cast<const int32_t*>(req_group_start),
      static_cast<int32_t*>(group_locs), static_cast<int32_t*>(write_locs), static_cast<int>(num_reqs),
      static_cast<int>(num_prefill), static_cast<int>(ratio), static_cast<int>(ring_slots),
      static_cast<int>(max_blocks), static_cast<int>(block_token_num), static_cast<int>(comp_page), page_offset);
}

void QsaFillF32(void* dst, float value, size_t n, cudaStream_t stream) {
  if (n == 0) {
    return;
  }
  const int threads = 256;
  const int64_t total = static_cast<int64_t>(n);
  int blocks = static_cast<int>((total + threads - 1) / threads);
  if (blocks > 65535) {
    blocks = 65535;
  }
  qsa_fill_f32_kernel<<<blocks, threads, 0, stream>>>(static_cast<float*>(dst), value, total);
}

void QsaScaleF32(void* dst, float scale, size_t n, cudaStream_t stream) {
  if (n == 0) {
    return;
  }
  const int threads = 256;
  const int64_t total = static_cast<int64_t>(n);
  int blocks = static_cast<int>((total + threads - 1) / threads);
  if (blocks > 65535) {
    blocks = 65535;
  }
  qsa_scale_f32_kernel<<<blocks, threads, 0, stream>>>(static_cast<float*>(dst), scale, total);
}

void QsaTopkCompact(void* block_indices, const void* starts, size_t rows, size_t k, cudaStream_t stream) {
  if (rows == 0 || k == 0) {
    return;
  }
  // One CTA per row: canonicalising the row order takes the whole block.
  // Dynamic shared memory holds next_pow2(k) indices (k itself for the fixed
  // 512-wide QSA selection).
  size_t sort_size = 1;
  while (sort_size < k) {
    sort_size <<= 1;
  }
  const int threads = 128;
  qsa_topk_compact_kernel<<<static_cast<unsigned>(rows), threads, sort_size * sizeof(int32_t), stream>>>(
      static_cast<int32_t*>(block_indices), static_cast<const int32_t*>(starts), static_cast<int64_t>(k),
      static_cast<int64_t>(sort_size));
}

void QsaGatherContextKv(const void* k_cache, const void* v_cache, const void* req_to_token, const void* req_indices,
                        const void* cu_k, void* out_k, void* out_v, size_t batch, size_t row_elems,
                        size_t req_stride, cudaStream_t stream) {
  if (batch == 0 || row_elems == 0) {
    return;
  }
  constexpr int kVecBytes = 16;
  const int row_bytes = static_cast<int>(row_elems);
  const int vec_count = row_bytes / kVecBytes;
  const int threads = 256;
  dim3 grid(8, static_cast<unsigned>(batch));
  qsa_gather_context_kv_kernel<<<grid, threads, 0, stream>>>(
      static_cast<const char*>(k_cache), static_cast<const char*>(v_cache),
      static_cast<const int32_t*>(req_to_token), static_cast<const int32_t*>(req_indices),
      static_cast<const int32_t*>(cu_k), static_cast<char*>(out_k), static_cast<char*>(out_v), row_bytes, kVecBytes,
      vec_count, static_cast<int>(req_stride));
}

}  // namespace ksana_llm
