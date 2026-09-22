# Copyright 2026 Tencent Inc. All rights reserved.

file(GLOB_RECURSE DSA_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/*.cu)
list(FILTER DSA_SRCS EXCLUDE REGEX ".*test\\.cu$")
message(STATUS "DSA_SRCS: ${DSA_SRCS}")

add_library(llm_kernels_nvidia_kernel_sglang_dsa STATIC ${DSA_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_sglang_dsa PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_sglang_dsa PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_include_directories(llm_kernels_nvidia_kernel_sglang_dsa PUBLIC
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/csrc/kernels/nvidia/others/sglang/main/include)
target_link_libraries(llm_kernels_nvidia_kernel_sglang_dsa PUBLIC -lcudart llm_kernels_nvidia_utils)

# for test
file(GLOB_RECURSE DSA_TEST_SRCS *test.cu)
if(DSA_TEST_SRCS)
  cc_test(llm_kernels_nvidia_kernel_sglang_dsa_test SRCS ${DSA_TEST_SRCS} DEPS llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_sglang_dsa)
endif()

# Triton AOT kernel for kpool_decode_update; SM90+ only.
if(HAS_SM90 OR HAS_SM90A)
file(GLOB_RECURSE KPOOL_DECODE_UPDATE_FILES
  kpool_decode_update_creator.sh
  generate_kpool_decode_update.py
  kpool_decode_update_kernel.py
)

ksana_triton_kernel_md5_file(kpool_decode_update KPOOL_DECODE_UPDATE_MD5_FILE)

set(KPOOL_DECODE_UPDATE_NEED_REGENERATE TRUE)

if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
  set(KPOOL_DECODE_UPDATE_NEED_REGENERATE FALSE)
  message(STATUS "DISABLE_GENERATE_TRITON_KERNEL is set, skipping kpool_decode_update kernel generation")
endif()

if(EXISTS ${KPOOL_DECODE_UPDATE_MD5_FILE})
  file(READ ${KPOOL_DECODE_UPDATE_MD5_FILE} PREV_MD5)
  calculate_files_md5("${KPOOL_DECODE_UPDATE_FILES}" CURRENT_MD5)
  if(PREV_MD5 STREQUAL CURRENT_MD5)
    set(KPOOL_DECODE_UPDATE_NEED_REGENERATE FALSE)
    message(STATUS "kpool_decode_update files MD5 unchanged, skipping regeneration")
  else()
    message(STATUS "kpool_decode_update files MD5 changed, regenerating")
  endif()
endif()

if(KPOOL_DECODE_UPDATE_NEED_REGENERATE)
  message(STATUS "Queue generate kpool_decode_update triton kernel")
  calculate_files_md5("${KPOOL_DECODE_UPDATE_FILES}" NEW_MD5)
  ksana_enqueue_triton_gen(
    NAME kpool_decode_update
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    MD5_FILE ${KPOOL_DECODE_UPDATE_MD5_FILE}
    MD5_VALUE ${NEW_MD5}
    COMMAND bash kpool_decode_update_creator.sh ${CMAKE_CURRENT_SOURCE_DIR} ${TRITON_KERNEL_PATH})
endif()
endif()

# Triton AOT kernel for kpool_assemble_scatter; SM90+ only.
if(HAS_SM90 OR HAS_SM90A)
file(GLOB_RECURSE KPOOL_ASSEMBLE_SCATTER_FILES
  kpool_assemble_scatter_creator.sh
  generate_kpool_assemble_scatter.py
  kpool_assemble_scatter_kernel.py
)

ksana_triton_kernel_md5_file(kpool_assemble_scatter KPOOL_ASSEMBLE_SCATTER_MD5_FILE)

set(KPOOL_ASSEMBLE_SCATTER_NEED_REGENERATE TRUE)

if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
  set(KPOOL_ASSEMBLE_SCATTER_NEED_REGENERATE FALSE)
  message(STATUS "DISABLE_GENERATE_TRITON_KERNEL is set, skipping kpool_assemble_scatter kernel generation")
endif()

if(EXISTS ${KPOOL_ASSEMBLE_SCATTER_MD5_FILE})
  file(READ ${KPOOL_ASSEMBLE_SCATTER_MD5_FILE} PREV_MD5)
  calculate_files_md5("${KPOOL_ASSEMBLE_SCATTER_FILES}" CURRENT_MD5)
  if(PREV_MD5 STREQUAL CURRENT_MD5)
    set(KPOOL_ASSEMBLE_SCATTER_NEED_REGENERATE FALSE)
    message(STATUS "kpool_assemble_scatter files MD5 unchanged, skipping regeneration")
  else()
    message(STATUS "kpool_assemble_scatter files MD5 changed, regenerating")
  endif()
endif()

if(KPOOL_ASSEMBLE_SCATTER_NEED_REGENERATE)
  message(STATUS "Queue generate kpool_assemble_scatter triton kernel")
  calculate_files_md5("${KPOOL_ASSEMBLE_SCATTER_FILES}" NEW_MD5)
  ksana_enqueue_triton_gen(
    NAME kpool_assemble_scatter
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    MD5_FILE ${KPOOL_ASSEMBLE_SCATTER_MD5_FILE}
    MD5_VALUE ${NEW_MD5}
    COMMAND bash kpool_assemble_scatter_creator.sh ${CMAKE_CURRENT_SOURCE_DIR} ${TRITON_KERNEL_PATH})
endif()
endif()

# Triton AOT kernel for kpool_write_tail; SM90+ only.
if(HAS_SM90 OR HAS_SM90A)
file(GLOB_RECURSE KPOOL_WRITE_TAIL_FILES
  kpool_write_tail_creator.sh
  generate_kpool_write_tail.py
  kpool_write_tail_kernel.py
  kpool_assemble_scatter_kernel.py # shared quantization helper
)

ksana_triton_kernel_md5_file(kpool_write_tail KPOOL_WRITE_TAIL_MD5_FILE)

set(KPOOL_WRITE_TAIL_NEED_REGENERATE TRUE)

if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
  set(KPOOL_WRITE_TAIL_NEED_REGENERATE FALSE)
  message(STATUS "DISABLE_GENERATE_TRITON_KERNEL is set, skipping kpool_write_tail kernel generation")
endif()

if(EXISTS ${KPOOL_WRITE_TAIL_MD5_FILE})
  file(READ ${KPOOL_WRITE_TAIL_MD5_FILE} PREV_MD5)
  calculate_files_md5("${KPOOL_WRITE_TAIL_FILES}" CURRENT_MD5)
  if(PREV_MD5 STREQUAL CURRENT_MD5)
    set(KPOOL_WRITE_TAIL_NEED_REGENERATE FALSE)
    message(STATUS "kpool_write_tail files MD5 unchanged, skipping regeneration")
  else()
    message(STATUS "kpool_write_tail files MD5 changed, regenerating")
  endif()
endif()

if(KPOOL_WRITE_TAIL_NEED_REGENERATE)
  message(STATUS "Queue generate kpool_write_tail triton kernel")
  calculate_files_md5("${KPOOL_WRITE_TAIL_FILES}" NEW_MD5)
  ksana_enqueue_triton_gen(
    NAME kpool_write_tail
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    MD5_FILE ${KPOOL_WRITE_TAIL_MD5_FILE}
    MD5_VALUE ${NEW_MD5}
    COMMAND bash kpool_write_tail_creator.sh ${CMAKE_CURRENT_SOURCE_DIR} ${TRITON_KERNEL_PATH})
endif()
endif()
