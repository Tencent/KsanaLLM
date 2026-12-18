# Copyright 2026 Tencent Inc.  All rights reserved.

# GDN (Gated DeltaNet) Triton cubins for Qwen3.5/3.6. Can be generated for every SM.
# MD5 tracks generator sources only; colocated *_test.py files must not trigger regeneration.
file(GLOB_RECURSE GDN_ALL_FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/*.py
)
list(FILTER GDN_ALL_FILES EXCLUDE REGEX "_test\\.py$")

ksana_triton_kernel_md5_file(gdn GDN_MD5_FILE)

set(GDN_NEED_REGENERATE TRUE)

if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
  set(GDN_NEED_REGENERATE FALSE)
  message(STATUS "DISABLE_GENERATE_TRITON_KERNEL is set, skipping GDN kernel generation")
endif()

if(EXISTS ${GDN_MD5_FILE})
  file(READ ${GDN_MD5_FILE} PREV_MD5)
  calculate_files_md5("${GDN_ALL_FILES}" CURRENT_MD5)
  if(${PREV_MD5} STREQUAL ${CURRENT_MD5})
    set(GDN_NEED_REGENERATE FALSE)
    message(STATUS "GDN files MD5 unchanged, skipping regeneration")
  else()
    message(STATUS "GDN files MD5 changed, regenerating")
  endif()
endif()

if(GDN_NEED_REGENERATE)
  message(STATUS "Queue generate GDN triton kernels")
  calculate_files_md5("${GDN_ALL_FILES}" NEW_MD5)
  if(NOT Python3_EXECUTABLE)
    set(GDN_PYTHON_EXECUTABLE python3)
  else()
    set(GDN_PYTHON_EXECUTABLE ${Python3_EXECUTABLE})
  endif()
  # The generator round-robins its compiles over every GPU in the pool, hence MULTI_GPU.
  ksana_enqueue_triton_gen(
    NAME gdn
    MULTI_GPU
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/tools
    MD5_FILE ${GDN_MD5_FILE}
    MD5_VALUE ${NEW_MD5}
    COMMAND ${GDN_PYTHON_EXECUTABLE} gen_gdn_cubins.py ${TRITON_KERNEL_PATH})
endif()
