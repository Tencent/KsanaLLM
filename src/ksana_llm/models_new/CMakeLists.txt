# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

file(GLOB_RECURSE models_new_SRCS
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models_new/common/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models_new/communicator/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models_new/llama/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models_new/hunyuan_large/*.cpp 
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models_new/deepseek_v3/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models_new/qwen/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models_new/baichuan/*.cpp
  ${PROJECT_SOURCE_DIR}/src/ksana_llm/models_new/chatglm/*.cpp
)

list(FILTER models_new_SRCS EXCLUDE REGEX ".*test.cpp")

set(kernels_nvidia_LIBS, "")
set(kernels_ascend_LIBS, "")

if(WITH_CUDA)
  list(APPEND kernels_nvidia_LIBS llm_kernels_nvidia_kernel_asymmetric_gemm)
endif()


if(WITH_ACL)
 list(APPEND kernels_ascend_LIBS atb_plugin_operations)
endif()

add_library(models_new STATIC ${models_new_SRCS})
target_link_libraries(models_new PUBLIC modules model_base data_hub "${TORCH_LIBRARIES}" ${TORCH_PYTHON_LIBRARY} ${kernels_nvidia_LIBS})

# for test
if(WITH_STANDALONE_TEST)
  set(MODELS_TEST_DEPS models_new models runtime data_hub)
  set(MODEL_TEST_MAIN ${PROJECT_SOURCE_DIR}/tests/test.cpp)

  if(WITH_VLLM_FLASH_ATTN)
    set(MODELS_TEST_LIBS "${TORCH_LIBRARIES}"  ${TORCH_PYTHON_LIBRARY})
  else()
    set(MODELS_TEST_LIBS  samplers ${kernels_ascend_LIBS})
  endif()
  # 调用 cpp_test
  cpp_test(new_llama_test SRCS ${PROJECT_SOURCE_DIR}/src/ksana_llm/models_new/llama/new_llama_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(simple_decoder_layer_test SRCS ${PROJECT_SOURCE_DIR}/src/ksana_llm/models_new/common/simple_decoder_layer_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})  

 if(WITH_CUDA)
  cpp_test(new_hunyuan_large_test SRCS ${PROJECT_SOURCE_DIR}/src/ksana_llm/models_new/hunyuan_large/new_hunyuan_large_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})

  if(DEFINED SM AND "${SM}" STREQUAL "90a")
  cpp_test(new_deepseek_v3_test SRCS ${PROJECT_SOURCE_DIR}/src/ksana_llm/models_new/deepseek_v3/new_deepseek_v3_model_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  endif()
 endif()
endif()

