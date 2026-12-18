/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

namespace ksana_llm {

enum class EngramKvLayoutType { kTokenMajor, kRankMajor };

// The live token count is supplied to Gate separately, never inferred from allocation capacity.
struct EngramKvLayout {
  EngramKvLayoutType type = EngramKvLayoutType::kTokenMajor;
  int rank_count = 1;
};

}  // namespace ksana_llm
