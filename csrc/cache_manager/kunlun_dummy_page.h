/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <vector>

#include "utils/logger.h"
#include "utils/string_utils.h"

namespace ksana_llm {

// 昆仑 xfa paged_attention 不接受昇腾 block_table 的 -1 pad。
// 从空闲池扣下物理设备块 [0, n) 作为 dummy KV page：
//   - 永不分配给请求，不进 prefix 树
//   - 物理 0 在池分配时 memset 为 0（ExecutorBlockAllocator）
// decode 填表先 assign(0)，再只写真列 `blk_ids[i] + layer_idx`。
// 空列保持 0 = ATB page 0 = 物理 0、第 0 层。dummy 整页为零，
// 第 L 层读到 L0 dummy 切片仍是零向量。
template <typename CachedBlockType>
class KunlunDummyPageHolder {
 public:
  explicit KunlunDummyPageHolder(size_t dummy_block_num)
      : dummy_block_num_(std::max<size_t>(dummy_block_num, 1)) {}

  ~KunlunDummyPageHolder() { DeleteAll(); }

  KunlunDummyPageHolder(const KunlunDummyPageHolder&) = delete;
  KunlunDummyPageHolder& operator=(const KunlunDummyPageHolder&) = delete;

  // 物理 id 落在 [0, n) 时扣下该块，不进空闲池。
  bool TryReserve(CachedBlockType* cached_block, int memory_block_id) {
    if (cached_block == nullptr || memory_block_id < 0) {
      return false;
    }
    if (static_cast<size_t>(memory_block_id) >= dummy_block_num_) {
      return false;
    }
    dummy_blocks_.push_back(cached_block);
    return true;
  }

  void CheckComplete() const {
    KLLM_CHECK_WITH_INFO(
        dummy_blocks_.size() == dummy_block_num_,
        FormatStr("昆仑 dummy page: 已预留 %zu 个物理块，期望 %zu "
                  "(kunlun_dummy_block_num)。物理 0 必须在预留集合中，"
                  "因为空列 pad 写死 ATB page 0。",
                  dummy_blocks_.size(), dummy_block_num_));
    bool has_physical_zero = false;
    for (const auto* block : dummy_blocks_) {
      if (block != nullptr && block->memory_block_id == 0) {
        has_physical_zero = true;
        break;
      }
    }
    KLLM_CHECK_WITH_INFO(has_physical_zero,
                         "昆仑 dummy pad 使用 ATB page 0，物理块 0 必须保持预留");
  }

  void DeleteAll() {
    for (auto* block : dummy_blocks_) {
      delete block;
    }
    dummy_blocks_.clear();
  }

  size_t dummy_block_num() const { return dummy_block_num_; }
  size_t reserved_count() const { return dummy_blocks_.size(); }

 private:
  size_t dummy_block_num_ = 1;
  std::vector<CachedBlockType*> dummy_blocks_;
};

}  // namespace ksana_llm
