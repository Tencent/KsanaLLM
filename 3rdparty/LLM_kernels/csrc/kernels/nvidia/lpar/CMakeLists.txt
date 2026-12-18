# Copyright 2026 Tencent Inc. All rights reserved.
# Queue AOT generation with the other Triton kernels.
set(LPAR_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/generate_lpar.py
                 ${CMAKE_CURRENT_SOURCE_DIR}/lpar_kernels.py
                 ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt
                 ${CMAKE_CURRENT_SOURCE_DIR}/../moe/common.py)
calculate_files_md5("${LPAR_SOURCES}" LPAR_SOURCE_MD5)
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import triton; print(triton.__version__, end='')"
                OUTPUT_VARIABLE LPAR_TRITON_VERSION RESULT_VARIABLE LPAR_PYTHON_STATUS)
if(NOT LPAR_PYTHON_STATUS EQUAL 0)
  message(FATAL_ERROR "Cannot determine Triton version for LPAR AOT")
endif()
string(MD5 LPAR_MD5 "${LPAR_SOURCE_MD5};${SM};${LPAR_TRITON_VERSION};abi-v1")
ksana_triton_kernel_md5_file(lpar LPAR_MD5_FILE)
set(LPAR_REGENERATE TRUE)
if(EXISTS "${LPAR_MD5_FILE}")
  file(READ "${LPAR_MD5_FILE}" LPAR_PREVIOUS_MD5)
  if(LPAR_PREVIOUS_MD5 STREQUAL LPAR_MD5)
    set(LPAR_REGENERATE FALSE)
  endif()
endif()
if(LPAR_REGENERATE)
  if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
    message(FATAL_ERROR "LPAR artifacts are absent/stale; generation is disabled")
  endif()
  ksana_enqueue_triton_gen(NAME lpar WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      MD5_FILE ${LPAR_MD5_FILE} MD5_VALUE ${LPAR_MD5}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/generate_lpar.py --output-dir ${TRITON_KERNEL_PATH})
else()
  message(STATUS "LPAR AOT sources, SM, Triton and artifact manifest verified; skip generation")
endif()
