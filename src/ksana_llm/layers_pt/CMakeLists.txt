# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

file(GLOB_RECURSE layers_pt_SRCS
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/layers_pt/*.cpp)

list(FILTER layers_pt_SRCS EXCLUDE REGEX ".*test.cpp")

set(kernels_nvidia_LIBS, "")
set(kernels_ascend_LIBS, "")

if(WITH_CUDA)
  list(APPEND kernels_nvidia_LIBS llm_kernels_nvidia_kernel_asymmetric_gemm)
endif()

add_library(layers_pt STATIC ${layers_pt_SRCS})
target_link_libraries(layers_pt PUBLIC block_manager layers samplers runtime data_hub "${TORCH_LIBRARIES}" ${TORCH_PYTHON_LIBRARY} ${kernels_nvidia_LIBS})


