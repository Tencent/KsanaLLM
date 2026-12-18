/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "global_cache_connector/global_cache_connector_interface.h"
#include "global_cache_connector/global_cache_key_utils.h"
#include "mooncake/store.h"

namespace ksana_llm {

/**
 * @brief 基于 mooncake-mock-store 的 Mock GlobalCacheConnector 后端实现。
 *
 * 使用 mooncake::MockStore 作为全局 KV cache 存储后端（基于共享目录的本地 mock）。
 * config.service_endpoint 对应 MockStore 的 metadata_server（共享目录路径）。
 *
 * Exist 对外统一走 StoreBatchIsExist（与真机 BatchIsExist 同形）；MockStore 仅有单 key
 * API，默认实现在内部展开。测试子类可重写 StoreBatchIsExist 做统计 / 注入。
 *
 * 存储 key 格式: "kv2_{prefix_hash}_tp{tp_rank}_pp{pp_rank}_l{layer_index}_b{block_idx}"
 * 其中 prefix_hash 是 token_ids[0..(block_idx+1)*block_size] 的哈希值，
 * 保证相同前缀的请求共享相同的缓存条目；pp_rank 隔离不同 PP stage。
 */
class MooncakeMockConnector : public GlobalCacheConnectorInterface {
 public:
  MooncakeMockConnector() = default;
  ~MooncakeMockConnector() override;

  Status Initialize(const GlobalCacheConnectorConfig& config) override;

  Status QueryAndFetch(const std::vector<int>& token_ids, size_t local_cached_len, int tp_size, int tp_rank,
                       int layer_index, int block_size, size_t block_byte_size, const std::vector<void*>& block_ptrs,
                       std::vector<int>& matched_ranges, bool retry_until_full_hit = false, int timeout_ms = 5000,
                       const GlobalCacheSwaContext* swa_ctx = nullptr,
                       GlobalCacheSwaResult* swa_result = nullptr) override;

  Status PutGlobalCacheBlocks(const std::vector<int>& token_ids, int tp_size, int tp_rank, int layer_index,
                              int block_size, size_t block_byte_size, const std::vector<int>& block_ranges,
                              const std::vector<void*>& block_ptrs, int* put_ok_out = nullptr) override;

  Status PutSwaBlocks(const std::vector<int>& token_ids, int tp_rank, int layer_index, int block_size,
                      size_t swa_block_byte_size, const std::vector<size_t>& block_idxs,
                      const std::vector<void*>& block_ptrs, int* put_ok_out = nullptr) override;

  Status PutFirstTokens(const std::vector<int>& token_ids, const std::vector<int>& tokens) override;

  Status QueryFirstTokens(const std::vector<int>& token_ids, std::vector<int>& tokens, bool& found) override;

  Status Shutdown() override;

 protected:
  // 可在测试子类中重写，以模拟 Memcpy 异常。kind 对应 MemcpyKind 枚举值。
  virtual void DoMemcpy(void* dst, const void* src, size_t count, int kind);

  // 与真机 BatchIsExist 对齐的统一 Exist 入口；默认对 MockStore 逐 key 展开。
  virtual std::vector<bool> StoreBatchIsExist(const std::vector<std::string>& keys);

  // 可在测试子类中重写，以构造 key/digest 不同源的异常样本验证写前语义自检。
  virtual void TransformPutBlockMetaForTest(int block_idx, std::string& key, GcDigest& digest) {
    (void)block_idx;
    (void)key;
    (void)digest;
  }

  // 单 key 便捷封装，内部仍走 StoreBatchIsExist。
  bool StoreIsExist(const std::string& key);

 private:
  // 在已查到的主 KV 连续前缀 fa_contig_end 上再查 SWA、裁边界并拉窗口；不再查主 KV。
  int AlignHitBoundaryBySwa(const std::vector<int>& token_ids, int tp_rank, int layer_index, int block_size,
                            int start_block, int fa_contig_end, const GlobalCacheSwaContext& swa_ctx,
                            GlobalCacheSwaResult* swa_result, const std::vector<std::string>& block_hashes,
                            const std::vector<GcDigest>& block_digests, int hash_start_block);

  std::unique_ptr<mooncake::MockStore> store_;
  bool initialized_ = false;
  // 与真机 connector 相同：key 带节点号，blob 仍按本机打包。
  int pp_rank_ = 0;
  int pp_size_ = 1;
  // 写入方元信息，与真机 MooncakeConnector 保持同构。
  uint32_t local_ip_v4_ = 0;
  int32_t executor_id_ = -1;
};

}  // namespace ksana_llm
