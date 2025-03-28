/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#include "machete_wrapper.h"
#include "machete_mm_launcher.cuh"
#include "machete_prepack_launcher.cuh"

namespace llm_kernels {
namespace nvidia {
namespace machete {

std::vector<std::string> machete_supported_schedules(
    machete::ScalarType a_type,
    machete::ScalarType b_type,
    std::optional<machete::ScalarType> maybe_group_scales_type,
    std::optional<machete::ScalarType> maybe_group_zeros_type) {
#if defined(ENABLE_MACHETE)
  return supported_schedules_dispatch({
      .a_type = a_type,
      .b_type = b_type,
      .maybe_group_scales_type = maybe_group_scales_type,
      .maybe_group_zeros_type = maybe_group_zeros_type,
      .maybe_channel_scales_type = std::nullopt,
      .maybe_token_scales_type = std::nullopt,
      .maybe_out_type = std::nullopt});
#else
  std::cerr << "SM version is lower than 90. skipping Machete Kernel." << std::endl;
  return {};
#endif
}

void machete_gemm(int64_t& workspace_size, void* workspace, cudaStream_t stream,
        int M, int N, int K,
        const void* Aptr, const void* Bptr, void* Dptr,
        machete::ScalarType const& a_type,
        machete::ScalarType const& b_type,
        std::optional<void*> const& maybe_group_scales_ptr,
        std::optional<std::vector<size_t>> const& maybe_group_scales_shape,
        std::optional<machete::ScalarType> const& maybe_group_scales_type,
        std::optional<void*> const& maybe_group_zeros_ptr,
        std::optional<std::vector<size_t>> const& maybe_group_zeros_shape,
        std::optional<machete::ScalarType> const& maybe_group_zeros_type,
        std::optional<int64_t> maybe_group_size,
        std::optional<std::string> maybe_schedule) {
#if defined(ENABLE_MACHETE)
  mm_dispatch({.workspace_size = workspace_size, .workspace = workspace,
               .stream = stream,
               .M = M, .N = N, .K = K,
               .Aptr = Aptr, .A_shape = {static_cast<size_t>(M), static_cast<size_t>(K)},
               .Bptr = Bptr,
               .Dptr = Dptr, .D_shape = {static_cast<size_t>(M), static_cast<size_t>(N)},
               .a_type = a_type, .b_type = b_type, .maybe_out_type = std::nullopt,
               .maybe_group_scales_ptr = maybe_group_scales_ptr, .maybe_group_scales_shape = maybe_group_scales_shape, .maybe_group_scales_type = maybe_group_scales_type,
               .maybe_group_zeros_ptr = maybe_group_zeros_ptr, .maybe_group_zeros_shape = maybe_group_zeros_shape, .maybe_group_zeros_type = maybe_group_zeros_type,
               .maybe_group_size = maybe_group_size,
               .maybe_channel_scales_ptr = std::nullopt, .maybe_channel_scales_numel = std::nullopt, .maybe_channel_scales_type = std::nullopt,
               .maybe_token_scales_ptr = std::nullopt, .maybe_token_scales_numel = std::nullopt, .maybe_token_scales_type = std::nullopt,
               .maybe_schedule = maybe_schedule});
#else
  std::cerr << "SM version is lower than 90. skipping Machete Kernel." << std::endl;
#endif
}

void machete_prepack_weight(const void* B_ptr, const std::vector<size_t>& B_shape, void* out_ptr,
               ScalarType const& a_type, ScalarType const& b_type,
               std::optional<ScalarType> const& maybe_group_scales_type, cudaStream_t stream) {
#if defined(ENABLE_MACHETE)
  prepack_B_dispatch({.B_ptr = B_ptr,
                      .B_shape = B_shape,
                      .a_type = a_type,
                      .b_type = b_type,
                      .maybe_group_scales_type = maybe_group_scales_type}, out_ptr, stream);
#else
  std::cerr << "SM version is lower than 90. skipping Machete Kernel." << std::endl;
#endif
}

}  // namespace machete
}  // namespace nvidia
}  // namespace llm_kernels
