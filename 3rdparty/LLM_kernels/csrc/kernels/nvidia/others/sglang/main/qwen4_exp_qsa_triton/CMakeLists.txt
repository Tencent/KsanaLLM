# Copyright 2026 Tencent Inc.  All rights reserved.

# Two independent AOT pipelines live in this directory:
#   * triton kernels (sparse attention + fa2 packing + expand):
#       qsa_triton_creator.py -> generate_qsa_triton.py (ple_triton pattern)
#   * tilelang kernels (indexer MQA):
#       qsa_mqa_compile.py -> qsa_mqa_tilelang.py (mhc pattern)

if(NOT Python3_EXECUTABLE)
  set(QWEN4_EXP_QSA_PYTHON_EXECUTABLE python)
else()
  set(QWEN4_EXP_QSA_PYTHON_EXECUTABLE ${Python3_EXECUTABLE})
endif()

# ---------------------------------------------------------------------------
# Triton kernels: sparse GQA prefill / chunk prefill, fa2 valid counts /
# prefix sum, compact KV gather, block-index expansion.
# ---------------------------------------------------------------------------
file(GLOB_RECURSE QWEN4_EXP_QSA_TRITON_ALL_FILES
  qsa_triton_creator.py
  generate_qsa_triton.py
  qsa_sparse_attn_triton.py
  qsa_expand_triton.py
)

ksana_triton_kernel_md5_file(qwen4_exp_qsa_triton QWEN4_EXP_QSA_TRITON_MD5_FILE)

set(QWEN4_EXP_QSA_TRITON_NEED_REGENERATE TRUE)

if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
  set(QWEN4_EXP_QSA_TRITON_NEED_REGENERATE FALSE)
  message(STATUS "DISABLE_GENERATE_TRITON_KERNEL is set, skipping qwen4_exp_qsa_triton kernel generation")
endif()

if(EXISTS ${QWEN4_EXP_QSA_TRITON_MD5_FILE})
  file(READ ${QWEN4_EXP_QSA_TRITON_MD5_FILE} PREV_MD5)

  calculate_files_md5("${QWEN4_EXP_QSA_TRITON_ALL_FILES}" CURRENT_MD5)

  if(${PREV_MD5} STREQUAL ${CURRENT_MD5})
    set(QWEN4_EXP_QSA_TRITON_NEED_REGENERATE FALSE)
    message(STATUS "qwen4_exp_qsa_triton files MD5 unchanged, skipping regeneration")
  else()
    message(STATUS "qwen4_exp_qsa_triton files MD5 changed, regenerating")
  endif()
endif()

if(QWEN4_EXP_QSA_TRITON_NEED_REGENERATE)
  message(STATUS "Queue generate qwen4_exp_qsa_triton triton kernel")
  calculate_files_md5("${QWEN4_EXP_QSA_TRITON_ALL_FILES}" NEW_MD5)
  ksana_enqueue_triton_gen(
    NAME qwen4_exp_qsa_triton
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    MD5_FILE ${QWEN4_EXP_QSA_TRITON_MD5_FILE}
    MD5_VALUE ${NEW_MD5}
    COMMAND ${QWEN4_EXP_QSA_PYTHON_EXECUTABLE} qsa_triton_creator.py ${TRITON_KERNEL_PATH})
endif()

# ---------------------------------------------------------------------------
# TileLang kernels: QSA indexer MQA prefill / mask / decode (sm_90 only).
# ---------------------------------------------------------------------------
if(HAS_SM90 OR HAS_SM90A)
file(GLOB_RECURSE QWEN4_EXP_QSA_MQA_ALL_FILES
  qsa_mqa_compile.py
  qsa_mqa_tilelang.py
)

ksana_triton_kernel_md5_file(qwen4_exp_qsa_mqa QWEN4_EXP_QSA_MQA_MD5_FILE)

# TileLang needs libnvrtc symbols visible globally, otherwise kernel generation
# aborts with "libnvrtc symbols not found globally". Prefer an explicit
# QSA_MQA_LD_PRELOAD from the environment, otherwise auto-detect libnvrtc from
# the CUDA toolkit (never the stubs/ dir, whose stub carries no real symbols).
if(DEFINED ENV{QSA_MQA_LD_PRELOAD})
  set(QSA_MQA_LD_PRELOAD $ENV{QSA_MQA_LD_PRELOAD})
else()
  find_library(QSA_MQA_NVRTC_LIBRARY
    NAMES nvrtc libnvrtc.so.12
    HINTS ${CUDA_TOOLKIT_ROOT_DIR} ${CUDA_PATH}
    PATH_SUFFIXES lib64 lib targets/x86_64-linux/lib)
  if(QSA_MQA_NVRTC_LIBRARY)
    set(QSA_MQA_LD_PRELOAD ${QSA_MQA_NVRTC_LIBRARY})
  endif()
endif()

set(QWEN4_EXP_QSA_MQA_NEED_REGENERATE TRUE)

if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
  set(QWEN4_EXP_QSA_MQA_NEED_REGENERATE FALSE)
  message(STATUS "DISABLE_GENERATE_TRITON_KERNEL is set, skipping qwen4_exp_qsa_mqa kernel generation")
endif()

if(EXISTS ${QWEN4_EXP_QSA_MQA_MD5_FILE})
  file(READ ${QWEN4_EXP_QSA_MQA_MD5_FILE} PREV_MD5)

  calculate_files_md5("${QWEN4_EXP_QSA_MQA_ALL_FILES}" CURRENT_MD5)

  if(${PREV_MD5} STREQUAL ${CURRENT_MD5})
    set(QWEN4_EXP_QSA_MQA_NEED_REGENERATE FALSE)
    message(STATUS "qwen4_exp_qsa_mqa files MD5 unchanged, skipping regeneration")
  else()
    message(STATUS "qwen4_exp_qsa_mqa files MD5 changed, regenerating")
  endif()
endif()

if(QWEN4_EXP_QSA_MQA_NEED_REGENERATE)
  message(STATUS "Queue generate qwen4_exp_qsa_mqa tilelang kernel")
  calculate_files_md5("${QWEN4_EXP_QSA_MQA_ALL_FILES}" NEW_MD5)
  if(QSA_MQA_LD_PRELOAD)
    message(STATUS "qwen4_exp_qsa_mqa compile with LD_PRELOAD=${QSA_MQA_LD_PRELOAD}")
    ksana_enqueue_triton_gen(
      NAME qwen4_exp_qsa_mqa
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      MD5_FILE ${QWEN4_EXP_QSA_MQA_MD5_FILE}
      MD5_VALUE ${NEW_MD5}
      ENV "LD_PRELOAD=${QSA_MQA_LD_PRELOAD}"
      COMMAND ${QWEN4_EXP_QSA_PYTHON_EXECUTABLE} qsa_mqa_compile.py ${TRITON_KERNEL_PATH})
  else()
    ksana_enqueue_triton_gen(
      NAME qwen4_exp_qsa_mqa
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      MD5_FILE ${QWEN4_EXP_QSA_MQA_MD5_FILE}
      MD5_VALUE ${NEW_MD5}
      COMMAND ${QWEN4_EXP_QSA_PYTHON_EXECUTABLE} qsa_mqa_compile.py ${TRITON_KERNEL_PATH})
  endif()
endif()
endif()
