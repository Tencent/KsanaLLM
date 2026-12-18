# Copyright 2026 Tencent Inc.  All rights reserved.

# Qwen GDN AOT kernels currently support one target. Other DCU models may
# still build on other architectures; selecting GDN validates its artifact at Init.
set(QWEN_GDN_ARCH "${HIP_ARCHITECTURES}")
if(QWEN_GDN_ARCH STREQUAL "")
  set(QWEN_GDN_ARCH "${CMAKE_HIP_ARCHITECTURES}")
endif()
if(NOT QWEN_GDN_ARCH STREQUAL "gfx936")
  message(STATUS "Skipping Qwen GDN verify AOT for unsupported target '${QWEN_GDN_ARCH}'")
  return()
endif()

set(QWEN_GDN_VERIFY_GEN_FILES
  ${CMAKE_CURRENT_LIST_FILE}
  ${CMAKE_CURRENT_SOURCE_DIR}/qwen_gdn_verify_creator.sh
  ${CMAKE_CURRENT_SOURCE_DIR}/qwen_gdn_verify.py)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${QWEN_GDN_VERIFY_GEN_FILES})

if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
  message(STATUS "DISABLE_GENERATE_TRITON_KERNEL is set, skipping Qwen GDN verify HSACO generation")
  return()
endif()

ksana_triton_kernel_md5_file(qwen_gdn_verify QWEN_GDN_VERIFY_MD5_FILE)
calculate_files_md5("${QWEN_GDN_VERIFY_GEN_FILES}" QWEN_GDN_VERIFY_MD5)
if(EXISTS ${QWEN_GDN_VERIFY_MD5_FILE})
  file(READ ${QWEN_GDN_VERIFY_MD5_FILE} QWEN_GDN_VERIFY_PREV_MD5)
  if(QWEN_GDN_VERIFY_PREV_MD5 STREQUAL QWEN_GDN_VERIFY_MD5)
    message(STATUS "Qwen GDN verify generator unchanged, skipping regeneration")
    return()
  endif()
endif()

ksana_enqueue_triton_gen(
  NAME qwen_gdn_verify
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  MD5_FILE ${QWEN_GDN_VERIFY_MD5_FILE}
  MD5_VALUE ${QWEN_GDN_VERIFY_MD5}
  COMMAND bash qwen_gdn_verify_creator.sh ${CMAKE_CURRENT_SOURCE_DIR}
          ${TRITON_KERNEL_PATH} ${QWEN_GDN_ARCH})
