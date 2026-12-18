/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>

namespace ksana_llm {

// One [conv|recurrent] block per task. `tasks` is a packed host array of
// {working_slot, swa_mem_id, src_row}. `copy(dst, src, bytes)` is the device memcpy.
// Restore reads the snapshot into the working row. Publish writes the working row into
// the snapshot.
//
// A negative slot or memory id means "no work" and is skipped. A row outside either pool
// capacity is a defect: the device memcpy would write outside the pool and the damage only
// shows up later, as a device-level fault (Xid) on an unrelated collective. Those rows are
// not copied and are counted, so the caller can fail loudly instead of continuing with a
// half-written state pool.
template <typename CopyFn>
size_t CopyKdaSnapshotBlocks(uint8_t* work_base, uint8_t* snap_base, size_t block_bytes, int64_t work_slot_num,
                             int64_t swa_block_num, const int32_t* tasks, size_t task_count, bool restore,
                             CopyFn&& copy) {
  if (work_base == nullptr || snap_base == nullptr || tasks == nullptr || block_bytes == 0) {
    // Nothing was copied. Returning 0 here would read as "no row was dropped" to the caller, which treats
    // dropped == 0 as proof that every task landed in the pool.
    return SIZE_MAX;
  }
  size_t dropped = 0;
  for (size_t i = 0; i < task_count; ++i) {
    const int32_t slot = tasks[i * 3];
    const int32_t mem = tasks[i * 3 + 1];
    if (slot < 0 || mem < 0) {
      continue;
    }
    if (slot >= work_slot_num || mem >= swa_block_num) {
      ++dropped;
      continue;
    }
    uint8_t* work_row = work_base + static_cast<size_t>(slot) * block_bytes;
    uint8_t* snap_row = snap_base + static_cast<size_t>(mem) * block_bytes;
    if (restore) {
      copy(work_row, snap_row, block_bytes);
    } else {
      copy(snap_row, work_row, block_bytes);
    }
  }
  return dropped;
}

}  // namespace ksana_llm
