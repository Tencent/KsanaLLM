/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_embedding_table.h"

#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <future>

#include "utils/logger.h"
#include "utils/memory_utils.h"

#ifdef ENABLE_CUDA
#  include "layers/engram_gather.h"
#endif

namespace ksana_llm {
namespace {

// Below this many rows the thread pool wakeup overhead outweighs parallel gather speedup.
constexpr size_t kMinParallelRows = 128;

}  // namespace

Status EngramEmbeddingTable::Init(const Tensor& weight, const Tensor& scale, const EngramTableConfig& config,
                                  std::shared_ptr<Context> context) {
  if (weight.shape.size() != 2) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram table expects a 2-D weight tensor");
  }
  if (weight.dtype != TYPE_FP8_E4M3 && weight.dtype != TYPE_FP16) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram table weight must be fp8 e4m3 or fp16");
  }
  // fp16 tables are stored unscaled; fp8 tables need a per-block e8m0 scale.
  has_scale_ = weight.dtype == TYPE_FP8_E4M3;
  if (has_scale_ && scale.shape.size() != 2) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram fp8 table expects a 2-D scale tensor");
  }
  if (weight.location != MemoryLocation::LOCATION_HOST ||
      (has_scale_ && scale.location != MemoryLocation::LOCATION_HOST)) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram table must be initialized from host tensors");
  }
  // fp16 tables carry no scale, so block_size does not describe them and is not required to be set.
  if (has_scale_ && config.block_size <= 0) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram fp8 table block_size must be positive");
  }
  const size_t tp = config.tensor_parallel_size > 0 ? static_cast<size_t>(config.tensor_parallel_size) : 1;
  if (static_cast<size_t>(config.rank) >= tp) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram rank is outside the tensor parallel group");
  }

  on_device_ = config.embed_on_device;
  rows_total_ = weight.shape[0];
  head_dim_ = weight.shape[1];
  weight_dtype_ = weight.dtype;
  row_bytes_ = head_dim_ * GetTypeSize(weight_dtype_);
  scale_dim_ = has_scale_ ? scale.shape[1] : 0;
  context_ = context;

  if (head_dim_ == 0 || rows_total_ == 0 || (has_scale_ && scale_dim_ == 0)) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram table has an empty dimension");
  }
  if (has_scale_ &&
      (scale.shape[0] != rows_total_ || scale.shape[1] != head_dim_ / static_cast<size_t>(config.block_size))) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram scale shape does not match weight and block_size");
  }

  const size_t part = (rows_total_ + tp - 1) / tp;
  row_offset_ = std::min(static_cast<size_t>(config.rank) * part, rows_total_);
  rows_local_ = std::min(part, rows_total_ - row_offset_);

  if (!on_device_) {
    weight_host_ = weight.GetPtr<uint8_t>() + row_offset_ * row_bytes_;
    scale_host_ = has_scale_ ? scale.GetPtr<uint8_t>() + row_offset_ * scale_dim_ : nullptr;
    gather_threads_ = config.gather_threads;
    return PopulateHost();
  }

  if (context_ == nullptr) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram device table needs a context");
  }
  auto& stream = context_->device->GetMemoryManageStream();

  // One extra row so the out-of-shard sentinel can be gathered like any other index.
  weight_dev_ = Tensor(MemoryLocation::LOCATION_DEVICE, weight.dtype, {rows_local_ + 1, head_dim_});
  MemcpyAsync(weight_dev_.GetPtr<void>(), weight.GetPtr<uint8_t>() + row_offset_ * row_bytes_, rows_local_ * row_bytes_,
              MEMCPY_HOST_TO_DEVICE, stream);
  MemsetAsync(weight_dev_.GetPtr<uint8_t>() + rows_local_ * row_bytes_, 0, row_bytes_, stream);
  if (has_scale_) {
    scale_dev_ = Tensor(MemoryLocation::LOCATION_DEVICE, scale.dtype, {rows_local_ + 1, scale_dim_});
    MemcpyAsync(scale_dev_.GetPtr<void>(), scale.GetPtr<uint8_t>() + row_offset_ * scale_dim_, rows_local_ * scale_dim_,
                MEMCPY_HOST_TO_DEVICE, stream);
    MemsetAsync(scale_dev_.GetPtr<uint8_t>() + rows_local_ * scale_dim_, 0, scale_dim_, stream);
  }
  StreamSynchronize(stream);

  KLLM_LOG_INFO << fmt::format("Engram table on device: rank {}/{}, rows {}..{} of {}", config.rank, tp, row_offset_,
                               row_offset_ + rows_local_, rows_total_);
  return Status();
}

Status EngramEmbeddingTable::PopulateHost() {
  const int64_t page_size = sysconf(_SC_PAGESIZE);
  if (page_size <= 0) {
    return Status(RetCode::RET_RUNTIME_FAILED, "engram cannot determine host page size");
  }
  auto populate = [page_size](const uint8_t* ptr, size_t bytes) {
    if (bytes == 0) {
      return;
    }
    const uintptr_t begin = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = begin - begin % static_cast<uintptr_t>(page_size);
    // Linux MADV_POPULATE_READ; older libc headers may omit its name.
    constexpr int kPopulateRead = 22;
    if (madvise(reinterpret_cast<void*>(aligned), bytes + begin - aligned, kPopulateRead) != 0) {
      KLLM_LOG_WARNING << "Engram MADV_POPULATE_READ unavailable: " << std::strerror(errno)
                       << "; falling back to reading each host page";
      // Touch each page within the view, including unaligned endpoints.
      const volatile uint8_t* pages = ptr;
      static_cast<void>(pages[0]);
      for (size_t offset = static_cast<size_t>(page_size) - begin % static_cast<size_t>(page_size); offset < bytes;
           offset += static_cast<size_t>(page_size)) {
        static_cast<void>(pages[offset]);
      }
    }
  };
  populate(weight_host_, rows_local_ * row_bytes_);
  populate(scale_host_, rows_local_ * scale_dim_);
  return Status();
}

void EngramEmbeddingTable::BuildLocalIndices(const int64_t* hash_ids, size_t count,
                                             std::vector<int32_t>& local_indices) const {
  local_indices.resize(count);
  const int64_t begin = static_cast<int64_t>(row_offset_);
  const int64_t end = begin + static_cast<int64_t>(rows_local_);
  for (size_t i = 0; i < count; ++i) {
    const int64_t id = hash_ids[i];
    local_indices[i] = (id < begin || id >= end) ? static_cast<int32_t>(rows_local_) : static_cast<int32_t>(id - begin);
  }
}

Status EngramEmbeddingTable::GatherWeight(const int32_t* local_indices, size_t count, void* out, Stream* stream) {
  const uint8_t* table = on_device_ ? weight_dev_.GetPtr<uint8_t>() : weight_host_;
  return GatherImpl(table, row_bytes_, local_indices, count, out, stream);
}

Status EngramEmbeddingTable::GatherScale(const int32_t* local_indices, size_t count, void* out, Stream* stream) {
  if (!has_scale_) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram fp16 table has no scale to gather");
  }
  const uint8_t* table = on_device_ ? scale_dev_.GetPtr<uint8_t>() : scale_host_;
  return GatherImpl(table, scale_dim_, local_indices, count, out, stream);
}

Status EngramEmbeddingTable::GatherImpl(const uint8_t* table, size_t row_bytes, const int32_t* local_indices,
                                        size_t count, void* out, Stream* stream) {
  if (table == nullptr) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram table is not initialized");
  }
  if (count == 0) {
    return Status();
  }
  return on_device_ ? GatherDevice(table, row_bytes, local_indices, count, out, stream)
                    : GatherHost(table, row_bytes, local_indices, count, out);
}

Status EngramEmbeddingTable::GatherHost(const uint8_t* table, size_t row_bytes, const int32_t* local_indices,
                                        size_t count, void* out) {
  auto copy_range = [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      uint8_t* dst = static_cast<uint8_t*>(out) + i * row_bytes;
      const int32_t index = local_indices[i];
      if (index < 0 || static_cast<size_t>(index) >= rows_local_) {
        std::memset(dst, 0, row_bytes);
      } else {
        std::memcpy(dst, table + static_cast<size_t>(index) * row_bytes, row_bytes);
      }
    }
  };

  const size_t thread_num = gather_threads_ ? gather_threads_->Size() : 0;
  if (thread_num <= 1 || count < kMinParallelRows) {
    copy_range(0, count);
    return Status();
  }

  const size_t chunk = (count + thread_num - 1) / thread_num;
  const size_t task_count = (count + chunk - 1) / chunk;
  // 只向线程池提交前 task_count - 1 份 chunk，最后 1 份由当前预取线程直接执行，减少 1 次唤醒与 future 分配。
  std::vector<std::future<void>> futures;
  futures.reserve(task_count > 0 ? task_count - 1 : 0);
  for (size_t t = 0; t + 1 < task_count; ++t) {
    const size_t begin = t * chunk;
    futures.push_back(gather_threads_->Submit(copy_range, begin, std::min(count, begin + chunk)));
  }
  if (task_count > 0) {
    const size_t last_begin = (task_count - 1) * chunk;
    copy_range(last_begin, count);
  }
  for (auto& future : futures) {
    future.get();
  }
  return Status();
}

Status EngramEmbeddingTable::GatherDevice(const uint8_t* table, size_t row_bytes, const int32_t* local_indices,
                                          size_t count, void* out, Stream* stream) {
#ifdef ENABLE_CUDA
  if (stream == nullptr) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram device gather needs a stream");
  }
  if (indices_dev_.GetPtr<void>() == nullptr || indices_dev_.shape[0] < count) {
    indices_dev_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {count});
  }
  MemcpyAsync(indices_dev_.GetPtr<void>(), local_indices, count * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, *stream);
  LaunchEngramGather(table, indices_dev_.GetPtr<int32_t>(), static_cast<int64_t>(count),
                     static_cast<int64_t>(row_bytes), out, stream->Get());
  return Status();
#else
  (void)table;
  (void)row_bytes;
  (void)local_indices;
  (void)count;
  (void)out;
  (void)stream;
  return Status(RetCode::RET_INVALID_ARGUMENT, "engram device gather requires a CUDA build");
#endif
}

}  // namespace ksana_llm
