# Copyright 2026 Tencent Inc.  All rights reserved.

# flashinfer sparse MLA SM120 v2: post-refactor revision (upstream 6870e3f,
# #5197 "unify SM120 execution"), vendored after v0.6.18 showed a decode
# numeric bug (output ×4 in deterministic testing). Two-stage resolve+dispatch
# API; TVM-FFI binding layer replaced by llm_*_v2.cu wrappers.
#
# Production and regression callers use this v2 implementation.

file(GLOB V2_SPARSE_MLA_SRCS
  sparse_mla_sm120/llm_sm120_cake_mla.cu
  sparse_mla_sm120/llm_sm120_dense_mla.cu
  sparse_mla_sm120/llm_flashinfer_sparse_mla_sm120_v2.cu)

if(HAS_SM120A)
  if(CUDA_VERSION VERSION_LESS "12.8")
    message(FATAL_ERROR "flashinfer sparse_mla_sm120 v2 needs CUDA >= 12.8, got ${CUDA_VERSION}")
  endif()
  list(APPEND V2_SPARSE_MLA_SRCS
       csrc/sparse_mla_sm120/attention_resolve_ported.cu
       cake_dsv4/sm_120a/cake_sparse_mla_dsv4_nvfp4_h16.cu
       cake_dsv4/sm_120a/cake_sparse_mla_dsv4_nvfp4_h8.cu
       cake_dsv4/sm_120a/cake_sparse_mla_dsv4_nvfp4_prefill_h16.cu
       cake_dsv4/sm_120a/cake_sparse_mla_dsv4_nvfp4_prefill_h8_padding.cu
       csrc/sparse_mla_sm120/decode_dispatch.cu
       csrc/sparse_mla_sm120/prefill_dispatch.cu)
endif()

add_library(llm_kernels_nvidia_kernel_flashinfer_sparse_mla_v2 STATIC ${V2_SPARSE_MLA_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_flashinfer_sparse_mla_v2 PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_flashinfer_sparse_mla_v2 PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_include_directories(llm_kernels_nvidia_kernel_flashinfer_sparse_mla_v2 PRIVATE
  ${PROJECT_SOURCE_DIR}
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(HAS_SM120A)
  target_compile_definitions(llm_kernels_nvidia_kernel_flashinfer_sparse_mla_v2 PRIVATE LLM_KERNELS_HAS_SM120A=1)
  set_target_properties(llm_kernels_nvidia_kernel_flashinfer_sparse_mla_v2 PROPERTIES CUDA_ARCHITECTURES "120a")
endif()
target_link_libraries(llm_kernels_nvidia_kernel_flashinfer_sparse_mla_v2 PUBLIC -lcudart)
