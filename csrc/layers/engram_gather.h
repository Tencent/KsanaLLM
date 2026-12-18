/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

namespace ksana_llm {

// Gather `count` rows of `row_bytes` bytes each out of `table` into `out`.
//
// Deliberately free of programmatic dependent launch: the caller sequences this right after a
// host-to-device copy, and a PDL kernel would then wait forever for a trigger that no preceding
// grid ever issues. Rows are addressed by `indices`; out-of-shard ids are expected to have been
// mapped by the caller to a zero row, so this kernel needs no bounds check.
void LaunchEngramGather(const void* table, const int32_t* indices, int64_t count, int64_t row_bytes, void* out,
                        void* stream);

}  // namespace ksana_llm
