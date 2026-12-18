# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE QWEN4_EXP_PLE_TRITON_ALL_FILES
  ple_ngram_hash_creator.py
  generate_ple_ngram_hash.py
  ple_ngram_hash_triton.py
)

ksana_triton_kernel_md5_file(qwen4_exp_ple_triton QWEN4_EXP_PLE_TRITON_MD5_FILE)

set(QWEN4_EXP_PLE_TRITON_NEED_REGENERATE TRUE)

if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
  set(QWEN4_EXP_PLE_TRITON_NEED_REGENERATE FALSE)
  message(STATUS "DISABLE_GENERATE_TRITON_KERNEL is set, skipping qwen4_exp_ple_triton kernel generation")
endif()

if(EXISTS ${QWEN4_EXP_PLE_TRITON_MD5_FILE})
  file(READ ${QWEN4_EXP_PLE_TRITON_MD5_FILE} PREV_MD5)
  calculate_files_md5("${QWEN4_EXP_PLE_TRITON_ALL_FILES}" CURRENT_MD5)
  if(${PREV_MD5} STREQUAL ${CURRENT_MD5})
    set(QWEN4_EXP_PLE_TRITON_NEED_REGENERATE FALSE)
    message(STATUS "qwen4_exp_ple_triton files MD5 unchanged, skipping regeneration")
  else()
    message(STATUS "qwen4_exp_ple_triton files MD5 changed, regenerating")
  endif()
endif()

if(QWEN4_EXP_PLE_TRITON_NEED_REGENERATE)
  message(STATUS "Queue generate qwen4_exp_ple_triton triton kernel")
  calculate_files_md5("${QWEN4_EXP_PLE_TRITON_ALL_FILES}" NEW_MD5)
  ksana_enqueue_triton_gen(
    NAME qwen4_exp_ple_triton
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    MD5_FILE ${QWEN4_EXP_PLE_TRITON_MD5_FILE}
    MD5_VALUE ${NEW_MD5}
    COMMAND python ple_ngram_hash_creator.py ${TRITON_KERNEL_PATH})
endif()
