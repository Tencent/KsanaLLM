/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ksana_llm {

// GDN state 快照搬运（publish：working → 快照池；restore：快照池 → working）。
//
// 触发点：本 pipeline 窗口内 **首个 GDN 层** 的 forward 开头（restore，须早于任何层读 state）
// 与 **末个 GDN 层** 的 forward 末尾（publish，须晚于所有层写 state）。其余层不触发。
//
// 与 dsv4_tail_copy 同形态：纯 POD 入参 + device 索引表驱动，不依赖模型类型
// （任务表由调用方 H2D 到常驻 device buffer）。两个 kernel 各管一条路，按 state_versions 分派：
//   - 非 MTP（state_versions == 1，slot-major）：两侧几何同构 ⇒ 每层 [conv|rec] 一段连续字节整段拷；
//   - MTP（> 1）：working 多版本行 + conv 列错位 ⇒ 每层 rec 整行 + conv 的 KW-1 列。
struct GdnSnapshotCopyParams {
  uint8_t* work_base = nullptr;    // 工作池 base
  uint8_t* snap_base = nullptr;    // 快照池 base
  const int32_t* tasks = nullptr;  // device [num_tasks][3] = {working_slot, swa_mem_id, src_row}
  int num_tasks = 0;               // slot < 0 或 swa_mem_id < 0 的任务跳过
  int num_layers = 0;              // grid = num_tasks × num_layers
  int state_versions = 1;
  int num_slots = 0;  // working 槽数（MTP 行号 = row * num_slots + slot）
  int conv_dim = 0;   // conv 行数
  int taps = 0;       // 每行要搬的 conv 列数
  // working 侧几何
  size_t work_slot_stride = 0;       // 非 MTP：槽步长（层段 × 层数）
  size_t work_layer_stride = 0;      // MTP：层步长
  size_t work_conv_slot_stride = 0;  // MTP：层内 conv 区按槽排
  size_t work_conv_region = 0;       // MTP：层内 conv 区大小
  size_t work_rec_row = 0;
  size_t work_conv_pitch = 0;  // conv 一行的字节跨度
  // 快照侧几何
  size_t snap_block = 0;
  size_t snap_layer_stride = 0;
  size_t snap_conv_pitch = 0;
  size_t snap_rec_offset_in_layer = 0;
};

void InvokeGdnSnapshotCopy(const GdnSnapshotCopyParams& params, bool restore, hipStream_t stream);

}  // namespace ksana_llm
