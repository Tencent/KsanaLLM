# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE QWEN4_EXP_HC_MIX_ALL_FILES
  hc_mix_creator.py
  generate_hc_mix.py
  hc_mix_triton.py
)

ksana_triton_kernel_md5_file(qwen4_exp_hc_mix QWEN4_EXP_HC_MIX_MD5_FILE)

set(QWEN4_EXP_HC_MIX_NEED_REGENERATE TRUE)

if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
  set(QWEN4_EXP_HC_MIX_NEED_REGENERATE FALSE)
  message(STATUS "DISABLE_GENERATE_TRITON_KERNEL is set, skipping qwen4_exp_hc_mix kernel generation")
endif()

if(EXISTS ${QWEN4_EXP_HC_MIX_MD5_FILE})
  file(READ ${QWEN4_EXP_HC_MIX_MD5_FILE} PREV_MD5)
  calculate_files_md5("${QWEN4_EXP_HC_MIX_ALL_FILES}" CURRENT_MD5)
  if(${PREV_MD5} STREQUAL ${CURRENT_MD5})
    set(QWEN4_EXP_HC_MIX_NEED_REGENERATE FALSE)
    message(STATUS "qwen4_exp_hc_mix files MD5 unchanged, skipping regeneration")
  else()
    message(STATUS "qwen4_exp_hc_mix files MD5 changed, regenerating")
  endif()
endif()

if(QWEN4_EXP_HC_MIX_NEED_REGENERATE)
  message(STATUS "Queue generate qwen4_exp_hc_mix triton kernel")
  calculate_files_md5("${QWEN4_EXP_HC_MIX_ALL_FILES}" NEW_MD5)
  ksana_enqueue_triton_gen(
    NAME qwen4_exp_hc_mix
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    MD5_FILE ${QWEN4_EXP_HC_MIX_MD5_FILE}
    MD5_VALUE ${NEW_MD5}
    COMMAND python hc_mix_creator.py ${TRITON_KERNEL_PATH})
endif()
