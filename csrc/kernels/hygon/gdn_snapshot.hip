/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "kernels/hygon/gdn_snapshot.h"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

#include "fmt/core.h"

#include "utils/logger.h"
#include "utils/ret_code.h"

namespace ksana_llm {

namespace {

constexpr int kVecBytes = 16;  // uint4

// ── 非 MTP（slot-major）：working 单槽每层 [conv|rec] 连续段 ↔ 快照块同名段 ──────────
// 两侧几何同构：槽步长 = 层段 × 层数、块字节 = 同一乘积 ⇒ layer_stride 两侧通用。
// grid = 任务数 × 层数；每个 block 负责 (task, layer)。任务表 slot<=0 / mem<0 跳过。
__global__ void GdnSnapshotCopySlotMajorKernel(uint8_t* __restrict__ work_base, uint8_t* __restrict__ snap_base,
                                               const int32_t* __restrict__ tasks, int num_tasks, int num_layers,
                                               bool restore, size_t work_slot_stride, size_t snap_block,
                                               size_t layer_stride) {
  const int layer = blockIdx.x % num_layers;
  const int task = blockIdx.x / num_layers;
  if (task >= num_tasks) return;

  const int32_t slot = tasks[task * 3 + 0];
  const int32_t mem = tasks[task * 3 + 1];
  // slot < 0 才跳过：GDN 的 0 号槽是 NULL 哨兵（填充侧已过滤），KDA 的 0 号槽是合法槽。
  if (slot < 0 || mem < 0) return;

  uint8_t* work = work_base + static_cast<size_t>(slot) * work_slot_stride + static_cast<size_t>(layer) * layer_stride;
  uint8_t* snap = snap_base + static_cast<size_t>(mem) * snap_block + static_cast<size_t>(layer) * layer_stride;
  uint8_t* dst = restore ? work : snap;
  const uint8_t* src = restore ? snap : work;

  const size_t n_vec = layer_stride / kVecBytes;
  for (size_t v = threadIdx.x; v < n_vec; v += blockDim.x) {
    reinterpret_cast<uint4*>(dst)[v] = reinterpret_cast<const uint4*>(src)[v];
  }
  for (size_t b = n_vec * kVecBytes + threadIdx.x; b < layer_stride; b += blockDim.x) {
    dst[b] = src[b];
  }
}

// ── MTP：每层 rec 整行 + conv 的 KW-1 个 tap 列（发布时源列错位）──────────────────
// 任务表 [num_tasks][3] = {working_slot, swa_mem_id, src_row}；working_slot <= 0 或 swa_mem_id < 0 跳过。
//
// 地址（与 host 版 InvokeGdnSnapshotTasks 的 MTP 分支逐字对应）：
//   work conv = work_base + layer*work_layer_stride + slot*work_conv_slot_stride
//   work rec  = work_base + layer*work_layer_stride + work_conv_region
//               + (row*num_slots + slot)*work_rec_row
//   snap conv = snap_base + mem*snap_block + layer*snap_layer_stride
//   snap rec  = snap conv + snap_rec_offset_in_layer
// row：发布取真值版本行 src_row；恢复固定行 0（恢复后首轮恒读行 0 / 列 0 起）。
__global__ void GdnSnapshotCopyKernel(uint8_t* __restrict__ work_base, uint8_t* __restrict__ snap_base,
                                      const int32_t* __restrict__ tasks, int num_tasks, int num_layers, bool restore,
                                      int num_slots, size_t work_layer_stride, size_t work_conv_slot_stride,
                                      size_t work_conv_region, size_t work_rec_row, size_t work_conv_pitch,
                                      size_t snap_block, size_t snap_layer_stride, size_t snap_conv_pitch,
                                      size_t snap_rec_offset_in_layer, int conv_dim, int taps) {
  const int layer = blockIdx.x % num_layers;
  const int task = blockIdx.x / num_layers;
  if (task >= num_tasks) return;

  const int32_t slot = tasks[task * 3 + 0];
  const int32_t mem = tasks[task * 3 + 1];
  const int32_t src_row = tasks[task * 3 + 2];
  if (slot <= 0 || mem < 0) return;

  const size_t row = restore ? 0 : static_cast<size_t>(src_row < 0 ? 0 : src_row);

  uint8_t* work_conv =
      work_base + static_cast<size_t>(layer) * work_layer_stride + static_cast<size_t>(slot) * work_conv_slot_stride;
  uint8_t* work_rec = work_base + static_cast<size_t>(layer) * work_layer_stride + work_conv_region +
                      (row * static_cast<size_t>(num_slots) + static_cast<size_t>(slot)) * work_rec_row;
  uint8_t* snap_conv =
      snap_base + static_cast<size_t>(mem) * snap_block + static_cast<size_t>(layer) * snap_layer_stride;
  uint8_t* snap_rec = snap_conv + snap_rec_offset_in_layer;

  // ── rec：整行拷（16B 向量化 + 尾字节）────────────────────────────────────
  {
    uint8_t* dst = restore ? work_rec : snap_rec;
    const uint8_t* src = restore ? snap_rec : work_rec;
    const size_t n_vec = work_rec_row / kVecBytes;
    for (size_t v = threadIdx.x; v < n_vec; v += blockDim.x) {
      reinterpret_cast<uint4*>(dst)[v] = reinterpret_cast<const uint4*>(src)[v];
    }
    for (size_t b = n_vec * kVecBytes + threadIdx.x; b < work_rec_row; b += blockDim.x) {
      dst[b] = src[b];
    }
  }

  // ── conv：conv_dim 行 × taps 列（uint16 粒度；发布时 working 源列错位 row）──
  {
    const uint8_t* src_row_base = restore ? snap_conv : work_conv + row * sizeof(uint16_t);
    uint8_t* dst_row_base = restore ? work_conv : snap_conv;
    const size_t src_pitch = restore ? snap_conv_pitch : work_conv_pitch;
    const size_t dst_pitch = restore ? work_conv_pitch : snap_conv_pitch;
    for (int d = threadIdx.x; d < conv_dim; d += blockDim.x) {
      const uint8_t* src = src_row_base + static_cast<size_t>(d) * src_pitch;
      uint8_t* dst = dst_row_base + static_cast<size_t>(d) * dst_pitch;
      for (int t = 0; t < taps; ++t) {
        reinterpret_cast<uint16_t*>(dst)[t] = reinterpret_cast<const uint16_t*>(src)[t];
      }
    }
  }
}

}  // namespace

void InvokeGdnSnapshotCopy(const GdnSnapshotCopyParams& params, bool restore, hipStream_t stream) {
  if (params.num_tasks <= 0 || params.tasks == nullptr || params.work_base == nullptr || params.snap_base == nullptr) {
    return;  // 空表 / 特性未启用 = no-op
  }
  const int grid = params.num_tasks * params.num_layers;
  constexpr int kThreads = 256;

  if (params.state_versions == 1) {
    // ── 非 MTP：逐层整段 continuous copy，两侧 per-layer stride 必须相等（几何同构）。──
    const size_t layer_stride = params.work_layer_stride;
    KLLM_CHECK_WITH_INFO(layer_stride == params.snap_layer_stride,
                         fmt::format("GdnSnapshotCopy slot-major stride mismatch: work {} vs snap {}.", layer_stride,
                                     params.snap_layer_stride));
    // uint4 要求 16B 对齐：几何都是 dims 的整数积，正常配置恒成立。
    KLLM_CHECK_WITH_INFO(
        params.work_slot_stride % kVecBytes == 0 && layer_stride % kVecBytes == 0 && params.snap_block % kVecBytes == 0,
        "GdnSnapshotCopy slot-major geometry is not 16B aligned.");
    GdnSnapshotCopySlotMajorKernel<<<grid, kThreads, 0, stream>>>(
        params.work_base, params.snap_base, params.tasks, params.num_tasks, params.num_layers, restore,
        params.work_slot_stride, params.snap_block, layer_stride);
  } else {
    // ── MTP：逐层 rec 行 + conv 列（发布时 working 源列左移，见 kernel 内说明）。──────
    GdnSnapshotCopyKernel<<<grid, kThreads, 0, stream>>>(
        params.work_base, params.snap_base, params.tasks, params.num_tasks, params.num_layers, restore,
        params.num_slots, params.work_layer_stride, params.work_conv_slot_stride, params.work_conv_region,
        params.work_rec_row, params.work_conv_pitch, params.snap_block, params.snap_layer_stride,
        params.snap_conv_pitch, params.snap_rec_offset_in_layer, params.conv_dim, params.taps);
  }
  const hipError_t status = hipGetLastError();
  KLLM_CHECK_WITH_INFO(status == hipSuccess, hipGetErrorString(status));
}

}  // namespace ksana_llm
