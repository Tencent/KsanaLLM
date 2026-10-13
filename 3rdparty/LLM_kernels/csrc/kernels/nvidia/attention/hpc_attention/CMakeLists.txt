# Copyright 2026 Tencent Inc.  All rights reserved.
#
# hpc-ops attention kernels (decode + prefill).
# Source: https://github.com/Tencent/hpc-ops (submodule pinned to 1cd3329)
# Compiled with hpc's own cutlass (PRIVATE include, isolated from KsanaLLM's cutlass).
#
# The bridges (hpc_*_impl.cu) call hpc-ops' low-level *_async symbols directly rather than its
# torch-dependent entry points, so only the specific kernel sources they reach are compiled.
# ==============================================================================

set(HPC_OPS_ROOT "${PROJECT_SOURCE_DIR}/3rdparty/hpc-ops")

set(HPC_ATTN_SRCS
  ${CMAKE_CURRENT_SOURCE_DIR}/hpc_decode_impl.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/hpc_paged_prefill_impl.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/hpc_decode_fp8_impl.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/hpc_paged_prefill_fp8_impl.cu
  # bf16 decode (static split-k).
  ${HPC_OPS_ROOT}/src/attention/decode/sm90/static/smallm_bf16_dim128_static.cu
  # fp8 (E4M3) per-tensor decode (dynamic split-k, the only fp8 decode schedule) + its task
  # scheduler. The dynamic kernel and assign_attention_decode_task_async live here.
  ${HPC_OPS_ROOT}/src/attention/decode/sm90/dynamic/smallm_fp8_qpertoken_perhead_kvpertensor_dim128_dynamic.cu
  ${HPC_OPS_ROOT}/src/attention/decode/assign_task.cu
  # prefill (bf16 + fp8 per-tensor kernels live in warp_spec_with_kvcache_fp8_dim128.cu).
  ${HPC_OPS_ROOT}/src/attention/prefill/prefill.cc
  ${HPC_OPS_ROOT}/src/attention/prefill/warp_spec_dim128.cu
  ${HPC_OPS_ROOT}/src/attention/prefill/multi_stage_dim128.cu
  ${HPC_OPS_ROOT}/src/attention/prefill/warp_spec_with_kvcache_dim128.cu
  ${HPC_OPS_ROOT}/src/attention/prefill/multi_stage_with_kvcache_dim128.cu
  ${HPC_OPS_ROOT}/src/attention/prefill/warp_spec_with_kvcache_fp8_dim128.cu
  # prefill.cc is a monolithic dispatcher that also references the block-sparse fp8 kernels,
  # so this source must be linked even though no path here calls it.
  ${HPC_OPS_ROOT}/src/attention/prefill/warp_spec_with_kvcache_blocksparse_fp8_dim128.cu
  ${HPC_OPS_ROOT}/src/utils/utils.cc
)

add_library(llm_kernels_nvidia_kernel_hpc_attention STATIC ${HPC_ATTN_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_hpc_attention PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_hpc_attention PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
set_target_properties(llm_kernels_nvidia_kernel_hpc_attention PROPERTIES
  CUDA_ARCHITECTURES "90a"
  CXX_STANDARD 17
  CUDA_STANDARD 17
)

target_include_directories(llm_kernels_nvidia_kernel_hpc_attention PRIVATE
  ${HPC_OPS_ROOT}
  ${HPC_OPS_ROOT}/3rd/cutlass/include
)

target_compile_options(llm_kernels_nvidia_kernel_hpc_attention PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:
    -O3
    --expt-relaxed-constexpr
    -std=c++17
    -DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
    -DNDEBUG
    -DHPC_GIT_HASH_STR="1cd3329"
    -DHPC_VERSION_STR="external"
  >
  $<$<COMPILE_LANGUAGE:CXX>:
    -Wno-unused-result
  >
)

target_link_libraries(llm_kernels_nvidia_kernel_hpc_attention PUBLIC
  -lcuda -lcudart llm_kernels_nvidia_utils)

# for test
cc_test(llm_kernels_nvidia_kernel_hpc_attention_test
  SRCS ${CMAKE_CURRENT_SOURCE_DIR}/hpc_attention_test.cu
  DEPS llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_hpc_attention)
