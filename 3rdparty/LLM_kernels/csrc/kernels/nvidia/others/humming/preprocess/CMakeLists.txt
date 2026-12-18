# Copyright 2026 Tencent Inc. All rights reserved.
#
# Preprocessing kernels for humming weight format conversion
file(GLOB HUMMING_PREPROCESS_SRCS *.cu)
if(HUMMING_PREPROCESS_SRCS)
  add_library(llm_kernels_nvidia_kernel_humming_preprocess STATIC ${HUMMING_PREPROCESS_SRCS})
  set_property(TARGET llm_kernels_nvidia_kernel_humming_preprocess PROPERTY POSITION_INDEPENDENT_CODE ON)
  set_property(TARGET llm_kernels_nvidia_kernel_humming_preprocess PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)

  # humming-kernels version this tree was migrated to.  Keep in sync with:
  #   - the local include/ .cuh copy
  #   - humming_jit_compiler.cpp kHummingTargetVersion (fallback cache keys)
  set(HUMMING_KERNELS_VERSION "0.1.13")

  # Resolve Python3 interpreter, prefer find_package result
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_FOUND)
    set(_HUMMING_PYTHON "${Python3_EXECUTABLE}")
  else()
    find_program(_HUMMING_PYTHON python3)
  endif()

  if(NOT _HUMMING_PYTHON)
    message(FATAL_ERROR "python3 interpreter not found, required for humming-kernels installation")
  endif()

  if(DEFINED ENV{DISABLE_FORCE_INSTALL_HUMMING} OR HAS_SM120 OR HAS_SM120A)
    message(STATUS "Skipping Humming auto-install for SM120 or DISABLE_FORCE_INSTALL_HUMMING")
  else()
    # Install: the JIT compiler (humming_tool.py) drives humming at service
    # startup, and the local include/ copy must match its version.
    # --no-deps: humming's deps (torch/triton/jinja2/numpy/safetensors/
    # nvidia-ml-py/cuda-bindings/tqdm/tabulate) are provided by the KsanaLLM
    # env; skip them here so pip doesn't perturb already-pinned versions. A
    # missing dep then surfaces as an ImportError at JIT startup, not at install.
    message(STATUS "Installing humming-kernels==${HUMMING_KERNELS_VERSION} (no-deps) ...")
    execute_process(
      COMMAND ${_HUMMING_PYTHON} -m pip install --no-deps humming-kernels==${HUMMING_KERNELS_VERSION}
      RESULT_VARIABLE HUMMING_INSTALL_RESULT
    )
    if(NOT HUMMING_INSTALL_RESULT EQUAL 0)
      message(FATAL_ERROR "Failed to install humming-kernels==${HUMMING_KERNELS_VERSION} (exit code: ${HUMMING_INSTALL_RESULT}). "
                          "Please install manually: pip install humming-kernels==${HUMMING_KERNELS_VERSION} "
                          "(or set DISABLE_FORCE_INSTALL_HUMMING to skip this check)")
    endif()
  endif()

  message(STATUS "Using humming local include: ${CMAKE_CURRENT_SOURCE_DIR}/../include")

  target_include_directories(llm_kernels_nvidia_kernel_humming_preprocess PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_link_libraries(llm_kernels_nvidia_kernel_humming_preprocess PUBLIC
    -lcudart llm_kernels_nvidia_utils ${TORCH_LIBRARIES})
endif()
