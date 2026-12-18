# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

file(GLOB_RECURSE model_base_SRCS
  ${PROJECT_SOURCE_DIR}/csrc/models/base/*.cpp
)

list(FILTER model_base_SRCS EXCLUDE REGEX ".*test.cpp")

set(kernels_nvidia_LIBS "")
set(kernels_ascend_LIBS "")

if(WITH_CUDA)
  list(APPEND kernels_nvidia_LIBS llm_kernels_nvidia_kernel_asymmetric_gemm)
endif()

if(WITH_ACL)
 list(APPEND kernels_ascend_LIBS atb_plugin_operations)
endif()

add_library(model_base STATIC ${model_base_SRCS})
target_link_libraries(model_base PUBLIC ${kernels_nvidia_LIBS} ${kernels_ascend_LIBS})


# for test
if(WITH_STANDALONE_TEST)
  set(MODEL_TEST_MAIN ${PROJECT_SOURCE_DIR}/tests/test.cpp)
  if(WITH_CUDA)
    set(MODELS_TEST_LIBS ${TORCH_LIBRARIES}  ${TORCH_PYTHON_LIBRARY})
  else()
    set(MODELS_TEST_LIBS "")
  endif()
  cpp_test(model_input_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/base/model_input_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(model_input_cur_pairs_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/base/model_input_cur_pairs_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(prepare_chunk_kv_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/base/attention_meta/mla_shared_attention_meta_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(indexer_attention_meta_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/base/attention_meta/indexer_attention_meta_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  # cpp_test(model_base_utils_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/base/utils_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(common_model_weight_loader_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/base/common_model_weight_loader_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(host_weight_utils_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/models/base/host_weight_utils_test.cpp ${MODEL_TEST_MAIN}
    DEPS ${MODELS_TEST_DEPS}
    LIBS ${MODELS_TEST_LIBS} ${TORCH_LIBRARIES})
  cpp_test(forwarding_context_decode_only_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/base/forwarding_context_decode_only_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(forwarding_context_dp_reduce_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/base/forwarding_context_dp_reduce_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(cp_coordinator_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/base/cp_coordinator_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(layer_creation_context_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/base/layer_creation_context_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(paged_attention_meta_builder_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/base/attention_meta/paged_attention_meta_builder_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})

endif()
