# Copyright 2026 Tencent Inc.  All rights reserved.
#
# Build rules for the fused QSA indexer-prep kernels ported from SGLang
# Qwen4-Exp (PR #36497):
#   python/sglang/kernels/jit/csrc/attention/qsa_indexer.cuh
#
# qsa_indexer.cu provides plain C++ launchers (raw device pointers +
# cudaStream_t) so that .cpp callers do not need to touch CUDA syntax; the
# device kernel bodies are kept semantically identical to upstream.

file(GLOB_RECURSE QWEN4_EXP_QSA_SRCS
  ${CMAKE_CURRENT_SOURCE_DIR}/*.cu)
list(FILTER QWEN4_EXP_QSA_SRCS EXCLUDE REGEX ".*test\\.cu$")
message(STATUS "QWEN4_EXP_QSA_SRCS: ${QWEN4_EXP_QSA_SRCS}")

add_library(llm_kernels_nvidia_kernel_sglang_qwen4_exp_qsa STATIC ${QWEN4_EXP_QSA_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_sglang_qwen4_exp_qsa PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_sglang_qwen4_exp_qsa PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_include_directories(llm_kernels_nvidia_kernel_sglang_qwen4_exp_qsa PUBLIC
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/csrc/kernels/nvidia/others/sglang/main/include)
target_link_libraries(llm_kernels_nvidia_kernel_sglang_qwen4_exp_qsa PUBLIC -lcudart
    llm_kernels_nvidia_utils)

# for test
file(GLOB_RECURSE QWEN4_EXP_QSA_TEST_SRCS *test.cu)
if(QWEN4_EXP_QSA_TEST_SRCS)
  cc_test(llm_kernels_nvidia_kernel_sglang_qwen4_exp_qsa_test
          SRCS ${QWEN4_EXP_QSA_TEST_SRCS}
          DEPS llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_sglang_qwen4_exp_qsa)
endif()
