# Copyright 2026 Tencent Inc.  All rights reserved.

# V4.1 candidate filtering is needed by both Hopper and the SM120 backend.
if(HAS_SM90 OR HAS_SM90A OR ((HAS_SM120 OR HAS_SM120A) AND (HAS_SM120 OR HAS_SM120A)))
# MD5 tracks operator / generator sources only. Colocated *_test.py files must
# not trigger AOT regeneration.
file(GLOB_RECURSE DEEPSEEK_V41_ALL_FILES
  *.sh
  *.py
)
list(FILTER DEEPSEEK_V41_ALL_FILES EXCLUDE REGEX "_test\\.py$")

ksana_triton_kernel_md5_file(deepseek_v41 DEEPSEEK_V41_MD5_FILE)

set(DEEPSEEK_V41_NEED_REGENERATE TRUE)

if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
  set(DEEPSEEK_V41_NEED_REGENERATE FALSE)
  message(STATUS "DISABLE_GENERATE_TRITON_KERNEL is set, skipping deepseek_v41 kernel generation")
endif()

if(EXISTS ${DEEPSEEK_V41_MD5_FILE})
  file(READ ${DEEPSEEK_V41_MD5_FILE} PREV_MD5)
  calculate_files_md5("${DEEPSEEK_V41_ALL_FILES}" CURRENT_MD5)
  if(${PREV_MD5} STREQUAL ${CURRENT_MD5})
    set(DEEPSEEK_V41_NEED_REGENERATE FALSE)
    message(STATUS "deepseek_v41 files MD5 unchanged, skipping regeneration")
  else()
    message(STATUS "deepseek_v41 files MD5 changed, regenerating")
  endif()
endif()

if(DEEPSEEK_V41_NEED_REGENERATE)
  message(STATUS "Queue generate deepseek_v41 triton kernels")
  calculate_files_md5("${DEEPSEEK_V41_ALL_FILES}" NEW_MD5)
  ksana_enqueue_triton_gen(
    NAME deepseek_v41
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    MD5_FILE ${DEEPSEEK_V41_MD5_FILE}
    MD5_VALUE ${NEW_MD5}
    COMMAND bash candidate_blocks_creator.sh ${CMAKE_CURRENT_SOURCE_DIR} ${TRITON_KERNEL_PATH})
endif()
endif()

# ─────────────────────────────────────────────────────────────────────────────
# CUDA kernels: c2.cu holds the kernel + template definitions (c2.h is the
# host-only declaration header, like deepseek_v4's compressor_wrapper split).
# c2: ratio-2 Compressor pair pooling + parking (V4.1).
file(GLOB_RECURSE DEEPSEEK_V41_CU_SRCS *.cu)
list(FILTER DEEPSEEK_V41_CU_SRCS EXCLUDE REGEX ".*test\\.cu$")

add_library(llm_kernels_nvidia_kernel_sglang_deepseek_v41 STATIC ${DEEPSEEK_V41_CU_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_sglang_deepseek_v41 PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_sglang_deepseek_v41 PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_include_directories(llm_kernels_nvidia_kernel_sglang_deepseek_v41 PUBLIC
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/csrc/kernels/nvidia/others/sglang/main/include)
target_link_libraries(llm_kernels_nvidia_kernel_sglang_deepseek_v41 PUBLIC -lcudart llm_kernels_nvidia_utils)

# for test
file(GLOB_RECURSE DEEPSEEK_V41_TEST_SRCS *test.cu)
if(DEEPSEEK_V41_TEST_SRCS)
  cc_test(llm_kernels_nvidia_kernel_sglang_deepseek_v41_test SRCS ${DEEPSEEK_V41_TEST_SRCS} DEPS
          llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_sglang_deepseek_v41)
endif()
