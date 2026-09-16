# Copyright 2026 Tencent Inc. All rights reserved.

# Host dispatcher is arch-agnostic. SM90/SM120 kernels are separate OBJECT
# libraries so -DSM=90a,120a embeds both cubins; runtime GetSMVersion() selects.

set(_blockwise_gemm_src blockwise_gemm.cu)

macro(_blockwise_gemm_object name src)
  add_library(${name} OBJECT ${src})
  set_property(TARGET ${name} PROPERTY POSITION_INDEPENDENT_CODE ON)
  set_property(TARGET ${name} PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  target_link_libraries(${name} PRIVATE cutlass_c4x)
  list(APPEND _blockwise_gemm_src $<TARGET_OBJECTS:${name}>)
endmacro()

if(HAS_SM90 OR HAS_SM90A)
  _blockwise_gemm_object(llm_kernels_nvidia_kernel_blockwise_gemm_sm90 blockwise_gemm_sm90.cu)
  target_compile_definitions(llm_kernels_nvidia_kernel_blockwise_gemm_sm90 PRIVATE CUTLASS_ENABLE_GDC_FOR_SM90=1)
  set(_blockwise_gemm_sm90_archs "")
  if(HAS_SM90)
    list(APPEND _blockwise_gemm_sm90_archs 90)
  endif()
  if(HAS_SM90A)
    list(APPEND _blockwise_gemm_sm90_archs 90a)
  endif()
  set_target_properties(llm_kernels_nvidia_kernel_blockwise_gemm_sm90 PROPERTIES
                        CUDA_ARCHITECTURES "${_blockwise_gemm_sm90_archs}")
else()
  _blockwise_gemm_object(llm_kernels_nvidia_kernel_blockwise_gemm_sm90_stub blockwise_gemm_stubs.cu)
  target_compile_definitions(llm_kernels_nvidia_kernel_blockwise_gemm_sm90_stub PRIVATE BLOCKWISE_GEMM_STUB_SM90)
endif()

if(HAS_SM120 OR HAS_SM120A)
  if(CUDA_VERSION VERSION_LESS "12.8")
    message(FATAL_ERROR
            "blockwise_gemm on SM120 needs CUDA >= 12.8 for CUTE_ARCH_F8F6F4_MMA_ENABLED, got ${CUDA_VERSION}")
  endif()
  _blockwise_gemm_object(llm_kernels_nvidia_kernel_blockwise_gemm_sm120 blockwise_gemm_sm120.cu)
  set_target_properties(llm_kernels_nvidia_kernel_blockwise_gemm_sm120 PROPERTIES CUDA_ARCHITECTURES "120a")
else()
  _blockwise_gemm_object(llm_kernels_nvidia_kernel_blockwise_gemm_sm120_stub blockwise_gemm_stubs.cu)
  target_compile_definitions(llm_kernels_nvidia_kernel_blockwise_gemm_sm120_stub PRIVATE BLOCKWISE_GEMM_STUB_SM120)
endif()

add_library(llm_kernels_nvidia_kernel_blockwise_gemm STATIC ${_blockwise_gemm_src})
set_property(TARGET llm_kernels_nvidia_kernel_blockwise_gemm PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_blockwise_gemm PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_link_libraries(llm_kernels_nvidia_kernel_blockwise_gemm PUBLIC -lcublas -lcudart -lcublasLt)
target_link_libraries(llm_kernels_nvidia_kernel_blockwise_gemm PRIVATE cutlass_c4x ${TORCH_LIBRARIES})

file(GLOB_RECURSE BLOCKWISE_GEMM_TEST_SRCS *test.cu)
cc_test(llm_kernels_nvidia_kernel_blockwise_gemm_test SRCS ${BLOCKWISE_GEMM_TEST_SRCS} DEPS
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_blockwise_gemm)
