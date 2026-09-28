# Copyright 2026 Tencent Inc. All rights reserved.

if(HAS_SM90 OR HAS_SM90A)
  file(GLOB_RECURSE W8A8_BLOCK_FP8_MATMUL_ALL_FILES
    w8a8_block_fp8_matmul.py
    w8a8_block_fp8_matmul_creator.sh
  )

  ksana_triton_kernel_md5_file(w8a8_block_fp8_matmul W8A8_BLOCK_FP8_MATMUL_MD5_FILE)

  set(W8A8_BLOCK_FP8_MATMUL_NEED_REGENERATE TRUE)

  if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
    set(W8A8_BLOCK_FP8_MATMUL_NEED_REGENERATE FALSE)
    message(STATUS "DISABLE_GENERATE_TRITON_KERNEL is set, skipping w8a8_block_fp8_matmul kernel generation")
  endif()

  if(EXISTS ${W8A8_BLOCK_FP8_MATMUL_MD5_FILE})
    file(READ ${W8A8_BLOCK_FP8_MATMUL_MD5_FILE} PREV_MD5)
    calculate_files_md5("${W8A8_BLOCK_FP8_MATMUL_ALL_FILES}" CURRENT_MD5)
    if(${PREV_MD5} STREQUAL ${CURRENT_MD5})
      set(W8A8_BLOCK_FP8_MATMUL_NEED_REGENERATE FALSE)
      message(STATUS "w8a8_block_fp8_matmul files MD5 unchanged, skipping regeneration")
    else()
      message(STATUS "w8a8_block_fp8_matmul files MD5 changed, regenerating")
    endif()
  endif()

  if(W8A8_BLOCK_FP8_MATMUL_NEED_REGENERATE)
    message(STATUS "Queue generate w8a8_block_fp8_matmul triton kernel")
    calculate_files_md5("${W8A8_BLOCK_FP8_MATMUL_ALL_FILES}" NEW_MD5)
    ksana_enqueue_triton_gen(
      NAME w8a8_block_fp8_matmul
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      MD5_FILE ${W8A8_BLOCK_FP8_MATMUL_MD5_FILE}
      MD5_VALUE ${NEW_MD5}
      COMMAND bash w8a8_block_fp8_matmul_creator.sh ${CMAKE_CURRENT_SOURCE_DIR} ${TRITON_KERNEL_PATH})
  endif()
endif()
