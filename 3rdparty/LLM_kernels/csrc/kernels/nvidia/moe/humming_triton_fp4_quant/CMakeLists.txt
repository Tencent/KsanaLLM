# Copyright 2026 Tencent Inc.  All rights reserved.

set(TRITON_FP4_QUANT_ALL_FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/triton_fp4_quant_creator.py
  ${CMAKE_CURRENT_SOURCE_DIR}/generate_triton_fp4_quant.py
  ${CMAKE_CURRENT_SOURCE_DIR}/generate_triton_silu_mul_fp4_quant.py
  ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt
  ${CMAKE_CURRENT_SOURCE_DIR}/../common.py)
calculate_files_md5("${TRITON_FP4_QUANT_ALL_FILES}" TRITON_FP4_QUANT_SOURCE_MD5)
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import triton; print(triton.__version__, end='')"
  OUTPUT_VARIABLE TRITON_FP4_QUANT_VERSION RESULT_VARIABLE TRITON_FP4_QUANT_STATUS)
if(NOT TRITON_FP4_QUANT_STATUS EQUAL 0)
  message(FATAL_ERROR "Cannot determine Triton version for FP4 quantization AOT")
endif()
string(MD5 TRITON_FP4_QUANT_MD5
  "${TRITON_FP4_QUANT_SOURCE_MD5};${SM};${Python3_EXECUTABLE};${TRITON_FP4_QUANT_VERSION};abi-v1")
ksana_triton_kernel_md5_file(triton_fp4_quant TRITON_FP4_QUANT_MD5_FILE)
set(TRITON_FP4_QUANT_NEED_REGENERATE TRUE)
if(EXISTS "${TRITON_FP4_QUANT_MD5_FILE}")
  file(READ "${TRITON_FP4_QUANT_MD5_FILE}" PREV_MD5)
  if(PREV_MD5 STREQUAL TRITON_FP4_QUANT_MD5)
    set(TRITON_FP4_QUANT_NEED_REGENERATE FALSE)
    message(STATUS "triton_fp4_quant files MD5 unchanged, skipping regeneration")
  else()
    message(STATUS "triton_fp4_quant files MD5 changed, regenerating")
  endif()
endif()

if(TRITON_FP4_QUANT_NEED_REGENERATE)
  if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
    message(FATAL_ERROR "FP4 quantization artifacts are absent/stale; generation is disabled")
  endif()
  message(STATUS "Queue generate triton_fp4_quant triton kernel")
  ksana_enqueue_triton_gen(
    NAME triton_fp4_quant
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    MD5_FILE ${TRITON_FP4_QUANT_MD5_FILE}
    MD5_VALUE ${TRITON_FP4_QUANT_MD5}
    COMMAND ${Python3_EXECUTABLE} triton_fp4_quant_creator.py ${TRITON_KERNEL_PATH})
endif()
