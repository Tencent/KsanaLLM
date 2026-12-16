# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

file(GLOB_RECURSE modules_SRCS
  ${PROJECT_SOURCE_DIR}/csrc/modules/*.cpp
)

list(FILTER modules_SRCS EXCLUDE REGEX ".*test.cpp")

set(kernels_nvidia_LIBS "")
set(kernels_ascend_LIBS "")

if(WITH_CUDA)
  # gather: engram embedding table lookup on device.
  list(APPEND kernels_nvidia_LIBS llm_kernels_nvidia_kernel_asymmetric_gemm llm_kernels_nvidia_kernel_gather)
endif()

if(WITH_ACL)
 list(APPEND kernels_ascend_LIBS atb_plugin_operations)
endif()

add_library(modules STATIC ${modules_SRCS})
target_link_libraries(modules PUBLIC
  ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY} ${kernels_nvidia_LIBS})

# for test
if(WITH_STANDALONE_TEST)
  set(MODELS_TEST_DEPS modules models executor ipc distributed)
  set(MODEL_TEST_MAIN ${PROJECT_SOURCE_DIR}/tests/test.cpp)

  if(WITH_CUDA)
    set(MODELS_TEST_LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
    cpp_test(module_mla_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/attention/multihead_latent_attention_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_kda_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/attention/kimi_delta_attention_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    # KDA state 快照（prefix cache）验收：publish/restore 逐字节对拍 + 冷热等价 + 变异。
    # 单开一个 binary：它需要 decode_token_num == 1（mtp=0），而 module_kda_test 固定 mtp=2。
    cpp_test(module_kda_snapshot_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/attention/kimi_delta_attention_snapshot_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    # R1a：MTP（多版本行）下的快照验收，需 decode_token_num == 2。
    cpp_test(module_kda_snapshot_mtp_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/attention/kimi_delta_attention_snapshot_mtp_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_bmm_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/basic/bmm_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_attention_scale_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/basic/attention_scale_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_layernorm_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/basic/layernorm_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_add_norm_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/basic/add_norm_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    if(ENABLE_DEEPSEEK_DEEPGEMM_FLAG)
      cpp_test(module_dsv4_mqa_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/attention/dsv4_mqa_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_sparse_mla_indexer_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/attention/sparse_mla_indexer_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(module_compressor_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/attention/compressor_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(module_compressor_v41_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/attention/compressor_v41_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(module_mhc_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/basic/mhc_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(module_attn_res_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/basic/attn_res_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    endif()
    # 这几项源文件直接包含 cuda_bf16.h / nccl.h，只能在 CUDA 构建里编。
    cpp_test(module_engram_compute_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/engram/engram_compute_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_engram_prefetch_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/engram/engram_prefetch_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_engram_integration_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/engram/engram_integration_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_engram_real_weights_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/engram/engram_real_weights_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_engram_error_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/engram/engram_module_error_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_engram_numeric_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/engram/engram_module_numeric_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  endif()

  if(WITH_KUNLUN)
    # Kunlun XPU 复用同一份 MLA 测试(通过 ENABLE_KUNLUN 门控 ForwardWithKunlunMlaTest)。
    set(MODELS_TEST_LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
    cpp_test(module_mla_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/attention/multihead_latent_attention_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_sparse_mla_indexer_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/attention/sparse_mla_indexer_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_add_norm_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/basic/add_norm_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  endif()

  # 昆仑和 CUDA 共用的测试。
  set(MODELS_TEST_LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
  if(WITH_KUNLUN OR (WITH_CUDA AND ENABLE_DEEPSEEK_DEEPGEMM_FLAG))
    cpp_test(module_dsv41_mqa_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/attention/dsv41_mqa_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(module_dsv41_mqa_parallel_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/attention/dsv41_mqa_parallel_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  endif()
  cpp_test(module_shared_expert_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/ffn/shared_expert_layer_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(module_dspark_markov_head_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/basic/dspark_markov_head_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})

  # 主机侧 Engram：不包含 CUDA / NCCL 头。
  cpp_test(module_engram_meta_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/engram/engram_meta_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(module_engram_hash_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/engram/engram_hash_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(module_engram_table_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/engram/engram_embedding_table_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(module_engram_interface_test SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/engram/engram_module_interface_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
endif()

if(WITH_DCU)
  cpp_test(hygon_attention_graph_runner_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/modules/attention/hygon/hygon_attention_graph_runner_test.cpp
    DEPS utils runtime)
endif()
