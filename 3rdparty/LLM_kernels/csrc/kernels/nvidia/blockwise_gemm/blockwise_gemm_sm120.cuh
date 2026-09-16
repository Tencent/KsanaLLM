/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * Native 128x128 blockwise FP8 GEMM for SM120 (consumer / workstation Blackwell,
 * e.g. RTX PRO 5000, GeForce RTX 50xx).
 *
 * SM120 does have FP8 tensor cores (`mma.sync.aligned...kind::f8f6f4`), but it has
 * neither Hopper's `wgmma` nor datacenter-Blackwell's `tcgen05.mma`. The SM90 path in
 * blockwise_gemm.cuh is built on `wgmma` and therefore cannot be reused here -- ptxas
 * rejects those instructions for `-arch=sm_120a`. CUTLASS >= 4.0 ships a dedicated
 * SM120 blockwise collective (`MainloopSm120TmaWarpSpecializedBlockwiseScaling`, selected
 * through `KernelScheduleSm120Blockwise`) that applies the per-block scales around
 * `mma.sync`, which is what this file drives. So FP8 stays FP8: no dequantization to
 * BF16, and the FP8 weight/bandwidth savings are preserved.
 *
 * The scale layouts deduced by `Sm120BlockwiseScaleConfig` match byte-for-byte what the
 * rest of the stack already produces, so no re-layout pass is needed:
 *   - A scales: per-token-group, (M, K/128) column-major -> SFA with UMMA::Major::MN
 *     (what InvokePerTokenGroupQuantFp8E4m3(..., is_column_major=true, ...) writes)
 *   - B scales: (N/128, K/128) row-major -> SFB with UMMA::Major::K
 *     (the checkpoint's `weight_scale_inv`)
 *
 * Reference: SGLang's fp8_blockwise_scaled_mm_sm120.cuh.
 * ==============================================================================*/

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"

#include "cute/tensor.hpp"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

#include <cuda_runtime.h>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ksana_llm {

using namespace cute;

// Throw instead of exit(): these entry points run inside a long-lived serving process.
#ifndef CUTLASS_CHECK_THROW
#  define CUTLASS_CHECK_THROW(status)                                                          \
    {                                                                                          \
      cutlass::Status _error = (status);                                                        \
      if (_error != cutlass::Status::kSuccess) {                                                \
        std::ostringstream _oss;                                                                \
        _oss << "SM120 blockwise FP8 GEMM cutlass error: " << cutlassGetStatusString(_error)    \
             << " at " << __FILE__ << ":" << __LINE__;                                          \
        throw std::runtime_error(_oss.str());                                                   \
      }                                                                                        \
    }
#endif

// DeepSeek-style blockwise scaling: A is quantized per token group (1 x 128), B per
// 128 x 128 block. GroupSizeK must equal the tile's K extent, so TileShape is fixed at
// (128, 128, 128) -- see the static_asserts in sm120_blockwise_mma_builder.inl.
template <typename OutType, class MmaTileShape_ = Shape<_128, _128, _128>, class ClusterShape_ = Shape<_1, _1, _1>>
struct Sm120GemmFp8Blockwise {
  using MmaTileShape = MmaTileShape_;
  using ClusterShape = ClusterShape_;

  using ElementAB = cutlass::float_e4m3_t;

  // Activation: [M, K] row-major.
  using ElementA = ElementAB;
  using LayoutATag = cutlass::layout::RowMajor;
  static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;

  // Weight: [N, K] row-major, i.e. column-major as CUTLASS's B operand (TN layout).
  using ElementB = ElementAB;
  using LayoutBTag = cutlass::layout::ColumnMajor;
  static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;

  using ElementD = OutType;
  using ElementC = void;
  using LayoutCTag = cutlass::layout::RowMajor;
  using LayoutDTag = cutlass::layout::RowMajor;
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
  static constexpr int AlignmentC = AlignmentD;

  using ElementAccumulator = float;
  using ElementBlockScale = float;
  using ArchTag = cutlass::arch::Sm120;
  using OperatorClass = cutlass::arch::OpClassTensorOp;

  static constexpr int GroupSizeM = 1;
  static constexpr int GroupSizeN = 128;
  static constexpr int GroupSizeK = 128;

  using ScaleConfig = cutlass::detail::Sm120BlockwiseScaleConfig<GroupSizeM, GroupSizeN, GroupSizeK,
                                                                 cute::UMMA::Major::MN, cute::UMMA::Major::K>;
  using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
  using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, OperatorClass, MmaTileShape, ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator, ElementAccumulator, ElementC, LayoutCTag, AlignmentC, ElementD, LayoutDTag, AlignmentD,
      cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag, OperatorClass, ElementA, cute::tuple<LayoutATag, LayoutSFA>, AlignmentA, ElementB,
      cute::tuple<LayoutBTag, LayoutSFB>, AlignmentB, ElementAccumulator, MmaTileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::KernelScheduleSm120Blockwise>::CollectiveOp;

  // `void` selects the default tile scheduler, which needs no global workspace. StreamK
  // would, and the caller sizes its workspace once against max_m, so keep it off here.
  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop,
                                                          CollectiveEpilogue, void>;
  using GemmOp = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

// The persistent tile scheduler sizes its grid from the SM count. Left unset, the kernel
// re-queries it through the CUDA runtime on every launch, so cache it per device instead.
inline int GetSm120DeviceSmCount() {
  int device_id = 0;
  if (cudaGetDevice(&device_id) != cudaSuccess) {
    return 0;  // Let CUTLASS fall back to its own query.
  }
  static constexpr int kMaxDevices = 32;
  static int sm_counts[kMaxDevices] = {};
  if (device_id < 0 || device_id >= kMaxDevices) {
    return cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device_id);
  }
  if (sm_counts[device_id] == 0) {
    sm_counts[device_id] = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device_id);
  }
  return sm_counts[device_id];
}

template <typename Gemm>
typename Gemm::GemmOp::Arguments GetSm120GemmBlockwiseKernelArgs(const void* a, const float* a_scales, const void* b,
                                                                 const float* b_scales, void* out, int m, int k,
                                                                 int n) {
  using GemmKernel = typename Gemm::GemmKernel;
  using ElementAB = typename Gemm::ElementAB;
  using ElementD = typename Gemm::ElementD;
  using ScaleConfig = typename Gemm::ScaleConfig;

  using StrideA = typename GemmKernel::StrideA;
  using StrideB = typename GemmKernel::StrideB;
  using StrideD = typename GemmKernel::StrideD;

  StrideA a_stride = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
  StrideB b_stride = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
  StrideD d_stride = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));

  // Fills in the dynamic extents/strides: SFA becomes (M, K/128) column-major and SFB
  // (N/128, K/128) row-major, matching the buffers the caller already has.
  auto layout_SFA = ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1));
  auto layout_SFB = ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1));

  auto a_ptr = static_cast<ElementAB*>(const_cast<void*>(a));
  auto b_ptr = static_cast<ElementAB*>(const_cast<void*>(b));
  auto a_scales_ptr = const_cast<float*>(a_scales);
  auto b_scales_ptr = const_cast<float*>(b_scales);
  auto d_ptr = static_cast<ElementD*>(out);

  typename GemmKernel::MainloopArguments mainloop_args{a_ptr,        a_stride,   b_ptr,       b_stride,
                                                       a_scales_ptr, layout_SFA, b_scales_ptr, layout_SFB};

  typename GemmKernel::EpilogueArguments epilogue_args{{}, d_ptr, d_stride, d_ptr, d_stride};
  epilogue_args.thread.alpha = 1.0f;

  typename Gemm::GemmOp::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k, 1}, mainloop_args,
                                        epilogue_args};
  args.hw_info.sm_count = GetSm120DeviceSmCount();
  return args;
}

// SM120 blockwise collective needs N/K multiples of 128. Throw rather than skip: a skipped GEMM
// leaves `out` stale and a zero workspace undersizes the kernel.
inline void CheckSm120GemmBlockwiseSupported(int m, int k, int n) {
  if (n % 128 != 0 || k % 128 != 0) {
    std::ostringstream oss;
    oss << "SM120 blockwise FP8 GEMM requires n % 128 == 0 and k % 128 == 0, got m=" << m << " k=" << k << " n=" << n
        << ". This shape has no blockwise-FP8 kernel on SM120; quantize the layer per-tensor or pad it to a "
           "multiple of 128.";
    throw std::runtime_error(oss.str());
  }
}

template <typename OutType>
void DispatchCutlassGemmBlockwiseSm120Fp8(void* a, float* a_scales, void* b, float* b_scales, void* out,
                                          void* workspace, size_t workspace_size, int m, int k, int n,
                                          cudaStream_t& stream) {
  CheckSm120GemmBlockwiseSupported(m, k, n);

  using Gemm = Sm120GemmFp8Blockwise<OutType>;
  auto args = GetSm120GemmBlockwiseKernelArgs<Gemm>(a, a_scales, b, b_scales, out, m, k, n);

  typename Gemm::GemmOp gemm_op;
  CUTLASS_CHECK_THROW(gemm_op.can_implement(args));
  // No PDL: the SM120 target is not compiled with CUTLASS_ENABLE_GDC_FOR_SM90, so the
  // kernel has no grid-dependency sync and must not be launched programmatically.
  CUTLASS_CHECK_THROW(gemm_op.run(args, workspace, stream, /*cuda_adapter*/ nullptr, /*launch_with_pdl*/ false));
}

template <typename OutType>
size_t GetCutlassGemmBlockwiseSm120Fp8Workspace(int m, int k, int n) {
  CheckSm120GemmBlockwiseSupported(m, k, n);

  using Gemm = Sm120GemmFp8Blockwise<OutType>;
  auto args = GetSm120GemmBlockwiseKernelArgs<Gemm>(nullptr, nullptr, nullptr, nullptr, nullptr, m, k, n);

  typename Gemm::GemmOp gemm_op;
  return gemm_op.get_workspace_size(args);
}

}  // namespace ksana_llm
