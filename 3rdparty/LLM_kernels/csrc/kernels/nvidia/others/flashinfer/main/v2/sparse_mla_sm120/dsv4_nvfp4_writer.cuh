// Copyright 2026 Tencent Inc. All rights reserved.
#pragma once

#include "../include/flashinfer/attention/sparse_mla_sm120/compute/nvfp4_quantization.cuh"
#include "../include/flashinfer/attention/sparse_mla_sm120/model/dsv4_nvfp4_layout.cuh"

namespace llm_kernels::nvidia {
using Dsv4Nvfp4Layout = flashinfer::sparse_mla_sm120::Dsv4Nvfp4Layout;

// Write one g16 group to the same footer layout consumed by the SM120 reader.
__device__ __forceinline__ void StoreDsv4Nvfp4Group(const float* values, void* page, int row, int page_size,
                                                    int group) {
  auto* data = static_cast<uint8_t*>(page) + size_t(row) * Dsv4Nvfp4Layout::DATA_BYTES_PER_TOKEN +
               group * (Dsv4Nvfp4Layout::SCALE_GROUP_SIZE / 2);
  auto* scale = static_cast<uint8_t*>(page) + size_t(page_size) * Dsv4Nvfp4Layout::DATA_BYTES_PER_TOKEN +
                size_t(row) * Dsv4Nvfp4Layout::SCALE_BYTES_PER_TOKEN + group;
  // Preserve the model writer's BF16 rounding before native E2M1 quantization.
  float rounded[Dsv4Nvfp4Layout::SCALE_GROUP_SIZE];
#pragma unroll
  for (int i = 0; i < Dsv4Nvfp4Layout::SCALE_GROUP_SIZE; ++i)
    rounded[i] = __bfloat162float(__float2bfloat16_rn(values[i]));
  flashinfer::sparse_mla_sm120::nvfp4::quantize_fp32_group16_to_nvfp4(rounded, data, scale);
}
}  // namespace llm_kernels::nvidia
