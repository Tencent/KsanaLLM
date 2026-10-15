/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "configure/context.h"
#include "runtime/threadpool.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

struct EngramTableConfig {
  int rank = 0;
  int tensor_parallel_size = 1;

  // Where the table lives. Host keeps the caller's buffer (the checkpoint is mmap'ed already,
  // so nothing is copied); device uploads only this rank's shard.
  bool embed_on_device = false;

  // fp8 scale granularity along the embedding dim. Named so callers can keep a non-zero value for fp16
  // tables, which carry no scale: two sites treat 0 as "geometry not known yet" and reject the layer.
  static constexpr int kDefaultBlockSize = 32;

  // fp8 scale granularity along the embedding dim.
  int block_size = kDefaultBlockSize;

  // Worker pool for the host-side gather. Borrowed, not owned: the module hands in one pool
  // shared by every layer, because the layers are gathered back to back, never concurrently.
  // Null gathers serially on the caller's thread.
  ThreadPool* gather_threads = nullptr;
};

// One engram layer's n-gram hash table, sharded over its rows.
//
// Rows are split along dim 0 across the tensor-parallel ranks. Ids owned by another shard gather
// as zeros, so the partial results can simply be summed with an all-reduce.
class EngramEmbeddingTable {
 public:
  // `weight` is [rows_total, head_dim], either fp8 e4m3 with a `scale` of [rows_total, head_dim / block_size]
  // fp8 e8m0, or fp16 with no scale (pass an empty `scale`; the checkpoint's Engram tables are fp16). Both live
  // on the host and are unsharded. The host buffers must outlive this object in host mode, since only a view of
  // them is kept.
  Status Init(const Tensor& weight, const Tensor& scale, const EngramTableConfig& config,
              std::shared_ptr<Context> context);

  bool on_device() const { return on_device_; }
  size_t rows_total() const { return rows_total_; }
  size_t rows_local() const { return rows_local_; }
  size_t row_offset() const { return row_offset_; }
  size_t head_dim() const { return head_dim_; }
  size_t scale_dim() const { return scale_dim_; }
  // Bytes per gathered weight row (head_dim * element size).
  size_t row_bytes() const { return row_bytes_; }
  DataType weight_dtype() const { return weight_dtype_; }
  // False for an fp16 table, which carries no per-block scale and must not call GatherScale.
  bool has_scale() const { return has_scale_; }

  // Translate global hash ids into this rank's row numbers. Ids owned by another shard map to
  // rows_local(), the sentinel zero row.
  void BuildLocalIndices(const int64_t* hash_ids, size_t count, std::vector<int32_t>& local_indices) const;

  // Gather `count` rows. `out` must be host memory in host mode and device memory otherwise,
  // with room for count * head_dim (resp. count * scale_dim) bytes. `stream` is required in
  // device mode and ignored in host mode.
  Status GatherWeight(const int32_t* local_indices, size_t count, void* out, Stream* stream = nullptr);
  Status GatherScale(const int32_t* local_indices, size_t count, void* out, Stream* stream = nullptr);

 private:
  Status GatherImpl(const uint8_t* table, size_t row_bytes, const int32_t* local_indices, size_t count, void* out,
                    Stream* stream);
  Status GatherHost(const uint8_t* table, size_t row_bytes, const int32_t* local_indices, size_t count, void* out);
  Status GatherDevice(const uint8_t* table, size_t row_bytes, const int32_t* local_indices, size_t count, void* out,
                      Stream* stream);
  Status EnsureDeviceIndices(size_t count, Stream* stream);

  bool on_device_ = false;
  size_t rows_total_ = 0;
  size_t rows_local_ = 0;
  size_t row_offset_ = 0;
  size_t head_dim_ = 0;
  size_t scale_dim_ = 0;
  DataType weight_dtype_ = TYPE_FP8_E4M3;
  size_t row_bytes_ = 0;
  bool has_scale_ = true;

  // Host mode: views into the caller's buffers, starting at this rank's shard.
  const uint8_t* weight_host_ = nullptr;
  const uint8_t* scale_host_ = nullptr;

  // Device mode: this rank's shard plus one trailing zero row for the out-of-shard sentinel.
  Tensor weight_dev_;
  Tensor scale_dev_;

  // Reusable staging for the local row numbers, device mode only.
  Tensor indices_dev_;

  // Borrowed from EngramTableConfig.
  ThreadPool* gather_threads_ = nullptr;
  std::shared_ptr<Context> context_;
};

}  // namespace ksana_llm
