# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

file(GLOB_RECURSE models_SRCS
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/base/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/common/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/quant/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/llama/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/qwen/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/qwen2_vl/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/baichuan/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/chatglm/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/gpt/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/common_moe/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/common_mla/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/mixtral/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/qwen2_moe/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/internlm2/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/hunyuan_large/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/deepseek_v3/*.cpp)

list(FILTER models_SRCS EXCLUDE REGEX ".*test.cpp")

set(kernels_nvidia_LIBS, "")
set(kernels_ascend_LIBS, "")

if(WITH_CUDA)
  list(APPEND kernels_nvidia_LIBS llm_kernels_nvidia_kernel_asymmetric_gemm)
endif()

add_library(models STATIC ${models_SRCS})
target_link_libraries(models PUBLIC block_manager layers samplers runtime data_hub "${TORCH_LIBRARIES}" ${TORCH_PYTHON_LIBRARY} ${kernels_nvidia_LIBS})

# for test
file(GLOB_RECURSE models_test_SRCS
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/base/*test.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/llama/*test.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/common_mla/*test.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/common_moe/*test.cpp
  ${PROJECT_SOURCE_DIR}/tests/test.cpp)
if(WITH_ACL)
  # TODO(karlluo): NPU support MLA and MOE
  list(FILTER models_test_SRCS EXCLUDE REGEX ".*common_mla/.*test.cpp")
  list(FILTER models_test_SRCS EXCLUDE REGEX ".*common_moe/.*test.cpp")
endif()
message(STATUS "models_test_SRCS: ${models_test_SRCS}")

if(WITH_STANDALONE_TEST)
  set(MODELS_TEST_DEPS models runtime data_hub)
  set(MODEL_TEST_MAIN ${PROJECT_SOURCE_DIR}/tests/test.cpp)

  if(WITH_VLLM_FLASH_ATTN)
    set(MODELS_TEST_LIBS "${TORCH_LIBRARIES}"  ${TORCH_PYTHON_LIBRARY})
  else()
    set(MODELS_TEST_LIBS "")
  endif()
  # 调用 cpp_test
  cpp_test(models_test SRCS ${models_test_SRCS} ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(llama_test SRCS ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/llama/llama_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
endif()

if(WITH_CUDA)
  file(GLOB_RECURSE internlm2_test_SRCS
    ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/internlm2/*test.cpp)
  message(STATUS "internlm2_test_SRCS: ${internlm2_test_SRCS} ")
  if(WITH_STANDALONE_TEST)
    if(WITH_VLLM_FLASH_ATTN)
      cpp_test(internlm2_test SRCS ${internlm2_test_SRCS} DEPS models runtime LIBS "${TORCH_LIBRARIES}" ${TORCH_PYTHON_LIBRARY})
    else()
      cpp_test(internlm2_test SRCS ${internlm2_test_SRCS} DEPS models runtime)
    endif()
  endif()
endif()

if(WITH_CUDA)
  file(GLOB_RECURSE hunyuan_large_test_SRCS
    ${PROJECT_SOURCE_DIR}/src/ksana_llm/models/hunyuan_large/*test.cpp)
  message(STATUS "hunyuan_large_test_SRCS: ${hunyuan_large_test_SRCS} ")
  if(WITH_STANDALONE_TEST)
    if(WITH_VLLM_FLASH_ATTN)
      cpp_test(hunyuan_large_test SRCS ${hunyuan_large_test_SRCS} DEPS models runtime LIBS "${TORCH_LIBRARIES}" ${TORCH_PYTHON_LIBRARY})
    else()
      cpp_test(hunyuan_large_test SRCS ${hunyuan_large_test_SRCS} DEPS models runtime)
    endif()
  endif()
endif()
