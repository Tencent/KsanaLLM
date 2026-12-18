# Copyright 2026 Tencent Inc.  All rights reserved.

# Qwen GDN AOT kernels currently support one target. Other DCU models may
# still build on other architectures; selecting GDN validates its artifact at Init.
set(QWEN_GDN_ARCH "${HIP_ARCHITECTURES}")
if(QWEN_GDN_ARCH STREQUAL "")
  set(QWEN_GDN_ARCH "${CMAKE_HIP_ARCHITECTURES}")
endif()
if(NOT QWEN_GDN_ARCH STREQUAL "gfx936")
  message(STATUS "Skipping Qwen GDN prefill AOT for unsupported target '${QWEN_GDN_ARCH}'")
  return()
endif()

set(QWEN_GDN_PREFILL_GEN_FILES
  ${CMAKE_CURRENT_LIST_FILE}
  ${CMAKE_CURRENT_SOURCE_DIR}/qwen_gdn_prefill_creator.sh
  ${CMAKE_CURRENT_SOURCE_DIR}/qwen_gdn_prefill.py)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${QWEN_GDN_PREFILL_GEN_FILES})

ksana_triton_kernel_md5_file(qwen_gdn_prefill QWEN_GDN_PREFILL_MD5_FILE)
set(QWEN_GDN_PREFILL_NEED_REGENERATE TRUE)

if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
  set(QWEN_GDN_PREFILL_NEED_REGENERATE FALSE)
  message(STATUS "DISABLE_GENERATE_TRITON_KERNEL is set, skipping Qwen GDN prefill HSACO generation")
endif()

if(EXISTS ${QWEN_GDN_PREFILL_MD5_FILE})
  file(READ ${QWEN_GDN_PREFILL_MD5_FILE} PREV_MD5)
  calculate_files_md5("${QWEN_GDN_PREFILL_GEN_FILES}" CURRENT_MD5)
  if(${PREV_MD5} STREQUAL ${CURRENT_MD5})
    set(QWEN_GDN_PREFILL_NEED_REGENERATE FALSE)
    message(STATUS "Qwen GDN prefill generator unchanged, skipping regeneration")
  endif()
endif()

if(QWEN_GDN_PREFILL_NEED_REGENERATE)
  calculate_files_md5("${QWEN_GDN_PREFILL_GEN_FILES}" NEW_MD5)
  ksana_enqueue_triton_gen(
    NAME qwen_gdn_prefill
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    MD5_FILE ${QWEN_GDN_PREFILL_MD5_FILE}
    MD5_VALUE ${NEW_MD5}
    COMMAND bash qwen_gdn_prefill_creator.sh ${CMAKE_CURRENT_SOURCE_DIR} ${TRITON_KERNEL_PATH} ${QWEN_GDN_ARCH})
endif()
