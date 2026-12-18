/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <unordered_set>

#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"

namespace ksana_llm {

// KDA 槽池：加一次性标记，供快照恢复判断本请求是否已恢复过（放 meta 会被 build-ahead 双槽轮换误判）。
class KimiK3CompressorSlotResource : public CompressorSlotResource {
 public:
  // 本请求首次询问返回 true，此后 false；Free 后重新武装。不重写 Alloc：它每步幂等调用，在其中置位会每步失效。
  bool TakeFirstForward(int64_t req_id) {
    {
      // 稳态每步都会问一次，命中过之后只读即可，不必每步抢写锁。
      auto lock = LockForRead();
      if (first_forward_.find(req_id) != first_forward_.end()) {
        return false;
      }
    }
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
