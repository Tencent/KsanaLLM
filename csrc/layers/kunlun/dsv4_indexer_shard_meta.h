/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>

namespace ksana_llm {

struct RuntimeConfig;
struct Dsv4IndexerBatchMeta;
struct Dsv4IndexerRatioMeta;

// Initialized with the model's runtime config; prepares each batch/ratio once.
class Dsv4IndexerShardMeta {
 public:
  // The ratio's chunks and LOD tensors describe the selected layout; layer
  // calls only need whether to shard, the output offset and the gather size.
  struct Layout {
    bool enabled = false;
    size_t token_begin = 0;
    size_t padded_rows = 0;
  };

  void Init(const RuntimeConfig& runtime_config, int rank);
  static size_t GetGatherBufferSize(const RuntimeConfig& runtime_config, uint32_t compress_ratio, int index_topk);

  void Prepare(const Dsv4IndexerBatchMeta& batch, Dsv4IndexerRatioMeta& ratio) const;

 private:
  static bool SupportsSharding(const RuntimeConfig& runtime_config, uint32_t compress_ratio);
  void PrepareLayout(const Dsv4IndexerBatchMeta& batch, Dsv4IndexerRatioMeta& ratio) const;

  // Sharding thresholds were selected through offline performance tests on 4 P800 devices.
  static constexpr size_t kMinRows = 512;
  static constexpr int kMinKv = 2048;

  size_t world_size_ = 1;
  int rank_ = 0;
  bool enabled_ = false;
};

}  // namespace ksana_llm
