# Copyright 2026 Tencent Inc.  All rights reserved.

# dsv4_sparse_idx: KsanaLLM DSv4 sparse-index adapter kernels for the vendored
# flashinfer SM120 sparse MLA (prefix-valid compaction + per-token lengths).
file(GLOB DSV4_SPARSE_IDX_SRCS *.cu)
list(FILTER DSV4_SPARSE_IDX_SRCS EXCLUDE REGEX ".*test.cu")

add_library(llm_kernels_nvidia_kernel_dsv4_sparse_idx STATIC ${DSV4_SPARSE_IDX_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_dsv4_sparse_idx PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_dsv4_sparse_idx PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_include_directories(llm_kernels_nvidia_kernel_dsv4_sparse_idx PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(llm_kernels_nvidia_kernel_dsv4_sparse_idx PUBLIC -lcudart)

file(GLOB_RECURSE DSV4_SPARSE_IDX_TEST_SRCS *test.cu)
if(DSV4_SPARSE_IDX_TEST_SRCS)
  cc_test(llm_kernels_nvidia_kernel_dsv4_sparse_idx_test SRCS ${DSV4_SPARSE_IDX_TEST_SRCS} DEPS
      llm_kernels_nvidia_kernel_dsv4_sparse_idx)
endif()
