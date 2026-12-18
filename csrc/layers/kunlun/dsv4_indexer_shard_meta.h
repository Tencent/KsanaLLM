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
  // Both paths use equal-width token ranges; C1 decode also keeps the
  // requests intersecting that range for its local Q LOD and KV endpoints.
  struct Layout {
    bool enabled = false;
    // Describe the full batch when sharding is disabled.
    size_t token_begin = 0;
    size_t padded_rows = 0;
    size_t token_num = 0;
    size_t request_begin = 0;
    size_t request_num = 0;
  };

  void Init(const RuntimeConfig& runtime_config, int rank);
  static bool SupportsSharding(const RuntimeConfig& runtime_config);
  bool Enabled() const { return enabled_; }

  void Prepare(const Dsv4IndexerBatchMeta& batch, Dsv4IndexerRatioMeta& ratio) const;

 private:
  void PrepareLayout(const Dsv4IndexerBatchMeta& batch, Dsv4IndexerRatioMeta& ratio) const;

  // Prefill thresholds selected through offline performance tests on 4 P800 devices.
  static constexpr size_t kMinRows = 512;
  static constexpr int kMinPrefillKv = 2048;
  static constexpr int64_t kMinPrefillWork = 262144;
  static constexpr int kMinDecodeKv = 4096;
  static constexpr int64_t kMinDecodeWork = 1048576;
  // CP4 head-TP makes replicated indexer scoring a larger decode bottleneck.
  // Keep the CP1 policy unchanged; allow smaller CP4 work to use token shards.
  static constexpr int64_t kMinPcpDecodeWork = 262144;

  size_t world_size_ = 1;
  int rank_ = 0;
  bool enabled_ = false;
  bool decode_only_ = false;  // PCP prefill is already query-sharded by its own metadata.
};

}  // namespace ksana_llm
