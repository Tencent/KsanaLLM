/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <unordered_set>

#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"

namespace ksana_llm {

// GDN 槽池：加一次性标记，供快照恢复判断本请求是否已恢复过（放 meta 会被 build-ahead 双槽轮换误判）。
class Qwen35CompressorSlotResource : public CompressorSlotResource {
 public:
  // 本请求生命周期内首次询问返回 true，此后 false；Free 后重新武装（recompute 同款）。
  // 不重写 Alloc：Alloc 每步都会幂等调用一次，在其中置位会每步重新武装。
  bool TakeFirstForward(int64_t req_id) {
    auto lock = LockForWrite();
    return first_forward_.insert(req_id).second;
  }

  void Free(int64_t req_id) override {
    CompressorSlotResource::Free(req_id);
    auto lock = LockForWrite();
    first_forward_.erase(req_id);
  }

 private:
  std::unordered_set<int64_t> first_forward_;
};

}  // namespace ksana_llm
