# Copyright 2026 Tencent Inc. All rights reserved.
#
# Build rules for the top-K transform kernels ported from SGLang DeepSeek-V4:
#   https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/jit/csrc/deepseek_v4
#
# The kernels themselves live in header-only .cuh files. We additionally
# compile topk_wrapper.cu which provides a templated C++ entry point so that
# .cpp callers do not need to touch CUDA syntax.

file(GLOB_RECURSE TOPK_SRCS
  ${CMAKE_CURRENT_SOURCE_DIR}/*.cu)
list(FILTER TOPK_SRCS EXCLUDE REGEX ".*test\\.cu$")
message(STATUS "TOPK_SRCS: ${TOPK_SRCS}")

add_library(llm_kernels_nvidia_kernel_sglang_topk STATIC ${TOPK_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_sglang_topk PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_sglang_topk PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_include_directories(llm_kernels_nvidia_kernel_sglang_topk PUBLIC
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/csrc/kernels/nvidia/others/sglang/main/include)
target_link_libraries(llm_kernels_nvidia_kernel_sglang_topk PUBLIC -lcublas -lcudart -lcublasLt llm_kernels_nvidia_utils)

# The cluster kernels (__cluster_dims__, DSMEM) need SM90+. Gate them on a
# compile definition so the host and device passes agree: enable only when
# every requested arch is 90/90a.
set(_topk_all_cluster_archs TRUE)
foreach(_sm_val IN LISTS SM_LIST)
  if(NOT (_sm_val STREQUAL "90" OR _sm_val STREQUAL "90a"))
    set(_topk_all_cluster_archs FALSE)
  endif()
endforeach()
if(_topk_all_cluster_archs AND SM_LIST)
  target_compile_definitions(llm_kernels_nvidia_kernel_sglang_topk PRIVATE SUPPORT_CLUSTER=1)
  message(STATUS "topk_v2 cluster path enabled (SM_LIST=${SM_LIST})")
else()
  message(STATUS "topk_v2 cluster path disabled (SM_LIST=${SM_LIST})")
endif()

# for test
file(GLOB_RECURSE TOPK_TEST_SRCS *test.cu)
cc_test(llm_kernels_nvidia_kernel_sglang_topk_test SRCS ${TOPK_TEST_SRCS} DEPS llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_sglang_topk)
