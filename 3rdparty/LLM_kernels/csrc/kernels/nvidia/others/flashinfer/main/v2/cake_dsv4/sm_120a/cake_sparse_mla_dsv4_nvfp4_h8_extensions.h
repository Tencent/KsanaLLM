// Copyright 2026 Tencent Inc. All rights reserved.
#pragma once
#include "cake_sparse_mla_dsv4_nvfp4_kernels.h"
namespace cake_sm120_dsv4_nvfp4 {
namespace h8_prefill_padding {
cudaError_t configure_prefill(int stages);
cudaError_t launch_prefill(const PrefillArgs&, bool dual, int head_tiles, int stages, dim3, cudaStream_t);
}  // namespace h8_prefill_padding
}  // namespace cake_sm120_dsv4_nvfp4
