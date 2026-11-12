# Copyright 2026 Tencent Inc. All rights reserved.
#
# Humming MoE GEMM operator with load-time JIT compilation.
# Source: https://github.com/inclusionAI/humming

if(HAS_SM90 OR HAS_SM90A OR HAS_SM120 OR HAS_SM120A)
  if(HAS_SM120 OR HAS_SM120A)
    set(HUMMING_KERNELS_REQUIRED_VERSION "0.1.13")
    execute_process(
      COMMAND ${Python3_EXECUTABLE} -c "import importlib.metadata,sys;sys.exit(0 if importlib.metadata.version('humming-kernels')=='${HUMMING_KERNELS_REQUIRED_VERSION}' else 1)"
      RESULT_VARIABLE _humming_version_ok
      OUTPUT_QUIET ERROR_QUIET)
    if(NOT _humming_version_ok EQUAL 0)
      message(FATAL_ERROR "humming-kernels==${HUMMING_KERNELS_REQUIRED_VERSION} required (codegen must match vendored include/). Fix: pip install humming-kernels==${HUMMING_KERNELS_REQUIRED_VERSION}")
    endif()
  endif()
  add_subdirectory(jit)
  add_subdirectory(launcher)
  add_subdirectory(ops)
  add_subdirectory(preprocess)

  # Unified interface target — consumers only need to link this one target
  add_library(llm_kernels_nvidia_kernel_humming INTERFACE)
  target_link_libraries(llm_kernels_nvidia_kernel_humming INTERFACE
      llm_kernels_nvidia_kernel_humming_jit
      llm_kernels_nvidia_kernel_humming_launcher
      llm_kernels_nvidia_kernel_humming_ops
      llm_kernels_nvidia_kernel_humming_preprocess
  )
else()
  # Stub library for non-SM90 platforms — provides no-op implementations
  # so that callers link successfully but any runtime use logs an error.
  add_library(llm_kernels_nvidia_kernel_humming_stubs STATIC humming_stubs.cpp)
  set_property(TARGET llm_kernels_nvidia_kernel_humming_stubs PROPERTY POSITION_INDEPENDENT_CODE ON)
  target_include_directories(llm_kernels_nvidia_kernel_humming_stubs PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
  )
  target_link_libraries(llm_kernels_nvidia_kernel_humming_stubs PUBLIC
    -lcuda -lcudart llm_kernels_nvidia_utils)

  add_library(llm_kernels_nvidia_kernel_humming INTERFACE)
  target_link_libraries(llm_kernels_nvidia_kernel_humming INTERFACE
      llm_kernels_nvidia_kernel_humming_stubs
  )
endif()
