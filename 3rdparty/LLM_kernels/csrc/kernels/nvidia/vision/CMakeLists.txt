# Copyright 2026 Tencent Inc. All rights reserved.

# 此目录保留 eager BF16 的中间舍入和极小值；排除父项目的 fast-math，
# 同时禁止乘加收缩。变量仅在此目录及其测试中生效，不改变其他算子。
foreach(_flags CMAKE_CUDA_FLAGS CMAKE_CUDA_FLAGS_RELEASE CMAKE_CUDA_FLAGS_DEBUG
               CMAKE_CUDA_FLAGS_RELWITHDEBINFO CMAKE_CUDA_FLAGS_MINSIZEREL)
  while("${${_flags}}" MATCHES "(^|[ \t])--?use_fast_math([ \t]|$)")
    string(REGEX REPLACE "(^|[ \t])--?use_fast_math([ \t]|$)" " " ${_flags} "${${_flags}}")
  endwhile()
endforeach()

file(GLOB_RECURSE VISION_SRCS *.cu)
list(FILTER VISION_SRCS EXCLUDE REGEX ".*test.cu")
add_library(llm_kernels_nvidia_kernel_vision STATIC ${VISION_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_vision PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_vision PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_include_directories(llm_kernels_nvidia_kernel_vision PUBLIC "${CMAKE_CURRENT_LIST_DIR}/../../../..")
target_compile_options(llm_kernels_nvidia_kernel_vision PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_link_libraries(llm_kernels_nvidia_kernel_vision PUBLIC -lcudart PRIVATE llm_kernels_nvidia_utils)

file(GLOB_RECURSE VISION_TEST_SRCS *test.cu)
cc_test(llm_kernels_nvidia_kernel_vision_test SRCS ${VISION_TEST_SRCS} DEPS
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_vision)
if(TARGET llm_kernels_nvidia_kernel_vision_test)
  target_compile_options(llm_kernels_nvidia_kernel_vision_test PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
endif()
