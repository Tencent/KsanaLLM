# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

file(GLOB_RECURSE models_SRCS
  ${PROJECT_SOURCE_DIR}/csrc/models/common/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/communicator/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/draft_model/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/quant/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/weight_method/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/llama/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/qwen/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/bge_reranker_minicpm/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/chatglm/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/gpt_moe/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/common_moe/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/mixtral/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/qwen2_moe/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/qwen3_moe/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/qwen3_5/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/qwen3_5_moe/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/qwen4_exp/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/internlm2/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/internlmxcomposer2/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v3/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v4/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v41/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/kimi_k3/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/kimi_linear/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/eagle3/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/glm4_moe/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/glm5_next/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/hy_v3/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/hunyuan_turbo/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/models/arc_hunyuan_video/*.cpp)

list(FILTER models_SRCS EXCLUDE REGEX ".*test.cpp")

set(kernels_nvidia_LIBS "")
set(kernels_ascend_LIBS "")

if(WITH_CUDA)
  list(APPEND kernels_nvidia_LIBS llm_kernels_nvidia_kernel_asymmetric_gemm
                                  llm_kernels_nvidia_kernel_gemm_finegrained_mixed_dtype_gemm
                                  llm_kernels_nvidia_kernel_pooling)
endif()

add_library(models STATIC ${models_SRCS})
target_link_libraries(models PUBLIC modules model_base cache_manager
  samplers ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY} ${kernels_nvidia_LIBS})

# for test
if(WITH_STANDALONE_TEST)
  set(MODELS_TEST_DEPS models runtime executor)
  set(MODEL_TEST_MAIN ${PROJECT_SOURCE_DIR}/tests/test.cpp)

  if(WITH_CUDA OR WITH_DCU)
    set(MODELS_TEST_LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
  else()
    set(MODELS_TEST_LIBS "")
  endif()

  if(WITH_DCU)
    cpp_test(gpt_moe_config_parser_test
      SRCS ${PROJECT_SOURCE_DIR}/csrc/models/gpt_moe/gpt_moe_config_parser_test.cpp
      DEPS ${MODELS_TEST_DEPS}
      LIBS ${MODELS_TEST_LIBS})
  endif()

  # 调用 cpp_test
  cpp_test(eagle3_draft_config_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/models/eagle3/eagle3_draft_config_test.cpp ${MODEL_TEST_MAIN}
    DEPS ${MODELS_TEST_DEPS}
    LIBS ${MODELS_TEST_LIBS})
  if(WITH_CUDA)
    cpp_test(eagle3_llama_decoder_layer_test
      SRCS ${PROJECT_SOURCE_DIR}/csrc/models/eagle3/eagle3_llama_decoder_layer_test.cpp ${MODEL_TEST_MAIN}
      DEPS ${MODELS_TEST_DEPS}
      LIBS ${MODELS_TEST_LIBS})
  endif()
  # eagle3 draft runtime / weight-loader tests build on both CUDA and Kunlun.
  # (weight-loader test synthesizes checkpoints via pybind, so it needs the torch libs.)
  if(WITH_CUDA OR WITH_KUNLUN)
    if(WITH_CUDA)
      set(EAGLE3_DRAFT_TEST_LIBS ${MODELS_TEST_LIBS})
      # Torch_DIR -> <site-packages>/torch/share/cmake/Torch; site-packages is four levels up.
      get_filename_component(EAGLE3_TEST_TORCH_SITE_PACKAGES "${Torch_DIR}/../../../.." ABSOLUTE)
    else()
      set(EAGLE3_DRAFT_TEST_LIBS ${TORCH_LIBRARIES})
      # Kunlun (cmake/kunlun.cmake) sets _TORCH_DIR = <site-packages>/torch; site-packages is one level up.
      get_filename_component(EAGLE3_TEST_TORCH_SITE_PACKAGES "${_TORCH_DIR}/.." ABSOLUTE)
    endif()
    cpp_test(eagle3_draft_runtime_test
      SRCS ${PROJECT_SOURCE_DIR}/csrc/models/eagle3/eagle3_draft_runtime_test.cpp ${MODEL_TEST_MAIN}
      DEPS ${MODELS_TEST_DEPS}
      LIBS ${EAGLE3_DRAFT_TEST_LIBS})
    cpp_test(eagle3_draft_weight_loader_test
      SRCS ${PROJECT_SOURCE_DIR}/csrc/models/eagle3/eagle3_draft_weight_loader_test.cpp ${MODEL_TEST_MAIN}
      DEPS ${MODELS_TEST_DEPS}
      LIBS ${EAGLE3_DRAFT_TEST_LIBS})
    target_compile_definitions(eagle3_draft_weight_loader_test PRIVATE
      EAGLE3_TEST_TORCH_SITE_PACKAGES="${EAGLE3_TEST_TORCH_SITE_PACKAGES}")
    # Registered for both backends: the GLM loader's name/shape/filter logic is
    # host-only, and its GPU part is guarded inside the test source.
    cpp_test(glm5_next_config_parser_test
      SRCS ${PROJECT_SOURCE_DIR}/csrc/models/glm5_next/glm5_next_config_parser_test.cpp ${MODEL_TEST_MAIN}
      DEPS ${MODELS_TEST_DEPS}
      LIBS ${EAGLE3_DRAFT_TEST_LIBS})
    cpp_test(glm5_next_weight_loader_test
      SRCS ${PROJECT_SOURCE_DIR}/csrc/models/glm5_next/glm5_next_weight_loader_test.cpp ${MODEL_TEST_MAIN}
      DEPS ${MODELS_TEST_DEPS}
      LIBS ${EAGLE3_DRAFT_TEST_LIBS})
    # w8a8_klx method tests: load/split/merge run on host tensors plus device copies, so they need
    # a device context but no model directory. Built on both CUDA and Kunlun.
    cpp_test(w8a8_klx_method_test
      SRCS ${PROJECT_SOURCE_DIR}/csrc/models/weight_method/w8a8_klx_method_test.cpp ${MODEL_TEST_MAIN}
      DEPS ${MODELS_TEST_DEPS}
      LIBS ${EAGLE3_DRAFT_TEST_LIBS})
  endif()
  if(WITH_CUDA)
    cpp_test(fake_weight_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/base/fake_weight_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(cp_communicator_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/communicator/cp_communicator_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  endif()
  if(WITH_CUDA OR WITH_KUNLUN)
    cpp_test(deepseek_v41_dspark_test
      SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v41/deepseek_v41_dspark_test.cpp ${MODEL_TEST_MAIN}
      DEPS ${MODELS_TEST_DEPS}
      LIBS ${MODELS_TEST_LIBS})
  endif()
  if(WITH_KUNLUN)
    cpp_test(glm5_next_attention_meta_builder_test
      SRCS ${PROJECT_SOURCE_DIR}/csrc/models/glm5_next/attention_meta/glm5_next_attention_meta_builder_test.cpp ${MODEL_TEST_MAIN}
      DEPS ${MODELS_TEST_DEPS}
      LIBS ${EAGLE3_DRAFT_TEST_LIBS})
    cpp_test(sp_communicator_test
      SRCS ${PROJECT_SOURCE_DIR}/csrc/models/communicator/sp_communicator_test.cpp ${MODEL_TEST_MAIN}
      DEPS ${MODELS_TEST_DEPS}
      LIBS ${MODELS_TEST_LIBS})
  endif()
  cpp_test(qwen3_5_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen3_5/qwen3_5_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(qwen3_5_moe_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen3_5_moe/qwen3_5_moe_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(qwen3_moe_weight_loader_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen3_moe/qwen3_moe_weight_loader_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(qwen4_exp_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen4_exp/qwen4_exp_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(qwen4_exp_weight_loader_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen4_exp/qwen4_exp_weight_loader_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(hy_v3_w8a8_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/hy_v3/hy_v3_w8a8_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  # cpp_test(expert_para_weight_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/common_moe/common_moe_weight_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS}  LIBS ${MODELS_TEST_LIBS})
  # cpp_test(llama_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/llama/llama_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS} ${TORCH_LIBRARIES})
  # cpp_test(simple_decoder_layer_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/common/simple_decoder_layer_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  # loader 单测分两段：设备段在 ENABLE_CUDA 内，CPU 段（配置/权重名过滤/FP8 scale 绑定）
  # 在昆仑上也能跑（见测试文件里的 "CPU-only tests" 注释）⇒ 昆仑构建也编这个目标。
  if(WITH_CUDA OR WITH_KUNLUN OR WITH_DCU)
    cpp_test(qwen3_5_weight_loader_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen3_5/qwen3_5_weight_loader_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    # late-layer tail（decoder SWA bounded replay）：布局/mixed layout/indexer 的宿主侧用例与后端无关，
    # 设备段分别在 ENABLE_CUDA / ENABLE_KUNLUN 内（Kunlun 有自己的 RestoreRows 用例）⇒ 两种构建都编。
    cpp_test(deepseek_v41_late_layer_tail_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  endif()
  # qwen-dense 的载入期 INT8 量化（enable_mlp_int8 / enable_lm_head_int8）只有昆仑后端实现
  # （QuantizeWeightToInt8 → klx_int8_scaled_mm），测试文件本身也在 ENABLE_KUNLUN 内。
  if(WITH_KUNLUN)
    cpp_test(qwen_weight_loader_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen/qwen_weight_loader_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  endif()
  if(WITH_CUDA)
    cpp_test(qwen3_5_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen3_5/qwen3_5_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(qwen3_5_moe_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen3_5_moe/qwen3_5_moe_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    # Use distinct GPU-forward target names: CI caches the old smoke-test names
    # as CPU-only. New targets enter its GPU queue and are probed for card count.
    cpp_test(qwen4_exp_gpu_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen4_exp/qwen4_exp_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(qwen4_exp_qsa_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen4_exp/qwen4_exp_qsa_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(qwen4_exp_ple_weight_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen4_exp/qwen4_exp_ple_weight_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    # 每个二进制只放一个"建 env + 跑真模型 forward"的用例：同一进程里第二次
    # InitializeTestEnvironment 之后 forward 会踩非法访存（实测 Qwen4-Exp 的
    # 两个 env 用例同进程必然崩第二次，与用例内容无关），故 PLE forward 测试
    # 独立成二进制。
    cpp_test(qwen4_exp_ple_gpu_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen4_exp/qwen4_exp_dispatch_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(qwen_deepstack_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen/qwen_deepstack_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(qwen_embedding_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen/qwen_embedding_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(hunyuan_turbo_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/hunyuan_turbo/hunyuan_turbo_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(chatglm_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/chatglm/chatglm_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(hy_v3_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/hy_v3/hy_v3_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(kimi_linear_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/kimi_linear/kimi_linear_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(deepseek_v41_model_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v41/deepseek_v41_model_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    # Keep the replay forward in its own process: each fixture initializes the model environment.
    cpp_test(deepseek_v41_decoder_replay_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v41/deepseek_v41_decoder_replay_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(deepseek_v41_compressor_builder_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v41/attention_meta/deepseek_v41_compressor_builder_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(deepseek_v41_mqa_builder_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v41/attention_meta/deepseek_v41_mqa_builder_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(kimi_linear_weight_loader_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/kimi_linear/kimi_linear_weight_loader_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    cpp_test(glm5_next_model_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/glm5_next/glm5_next_model_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    if(DEFINED SM AND ("${SM}" STREQUAL "90a" OR "${SM}" STREQUAL "120a"))
      cpp_test(mixtral_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/mixtral/mixtral_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(qwen_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen/qwen_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(qwen3_moe_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen3_moe/qwen3_moe_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(bge_reranker_minicpm_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/bge_reranker_minicpm/bge_reranker_minicpm_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(gpt_moe_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/gpt_moe/gpt_moe_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(internlm2_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/internlm2/internlm2_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(internlmxcomposer2_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/internlmxcomposer2/internlmxcomposer2_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(deepseek_v3_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v3/deepseek_v3_model_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(deepseek_v4_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v4/deepseek_v4_model_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(deepseek_v4_dspark_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v4/deepseek_v4_dspark_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(deepseek_v3_w4afp8_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v3/deepseek_v3_w4afp8_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(deepseek_v4_weight_loader_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v4/deepseek_v4_weight_loader_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(deepseek_v4_attention_meta_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v4/attention_meta/deepseek_v4_attention_meta_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(kimi_k3_weight_loader_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/kimi_k3/kimi_k3_weight_loader_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(kimi_k3_attention_meta_builder_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/kimi_k3/attention_meta/kimi_k3_attention_meta_builder_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(deepseek_v41_attention_meta_creator_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} pd_v2_public LIBS ${MODELS_TEST_LIBS})
      cpp_test(deepseek_v4_attention_meta_creator_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v4/attention_meta/deepseek_v4_attention_meta_creator_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} pd_v2_public LIBS ${MODELS_TEST_LIBS})
      cpp_test(glm5_next_attention_meta_builder_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/glm5_next/attention_meta/glm5_next_attention_meta_builder_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(glm4_moe_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/glm4_moe/glm4_moe_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      # cpp_test(deepseek_v3_dp_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v3/deepseek_v3_dp_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(arc_hunyuan_video_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/arc_hunyuan_video/arc_hunyuan_video_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(arc_hunyuan_video_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/arc_hunyuan_video/arc_hunyuan_video_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(deepseek_v4_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v4/deepseek_v4_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(llama_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/llama/llama_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(internlm2_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/internlm2/internlm2_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(internlmxcomposer2_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/internlmxcomposer2/internlmxcomposer2_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(bge_reranker_minicpm_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/bge_reranker_minicpm/bge_reranker_minicpm_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(chatglm_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/chatglm/chatglm_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(gpt_moe_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/gpt_moe/gpt_moe_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(deepseek_v3_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v3/deepseek_v3_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(kimi_k3_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/kimi_k3/kimi_k3_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(qwen3_moe_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen3_moe/qwen3_moe_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(new_qwen2_moe_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen2_moe/new_qwen2_moe_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(mixtral_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/mixtral/mixtral_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(glm4_moe_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/glm4_moe/glm4_moe_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(hunyuan_turbo_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/hunyuan_turbo/hunyuan_turbo_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      cpp_test(qwen_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/qwen/qwen_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
      # cpp_test(quant_int4_weight_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/quant/quant_int4_weight_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
    endif()
  endif()
  cpp_test(deepseek_v41_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v41/deepseek_v41_config_parser_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
  cpp_test(deepseek_v41_weight_loader_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v41/deepseek_v41_weight_loader_test.cpp ${MODEL_TEST_MAIN} DEPS ${MODELS_TEST_DEPS} LIBS ${MODELS_TEST_LIBS})
endif()

if(WITH_CUDA)
  file(GLOB_RECURSE quant_test_SRCS
    ${PROJECT_SOURCE_DIR}/csrc/models/quant/quant_fp8_weight_test.cpp)
  message(STATUS "quant_test_SRCS: ${quant_test_SRCS} ")

  if(WITH_STANDALONE_TEST)
    # cpp_test(cutlass_utils_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/quant/cutlass_utils_test.cpp DEPS models runtime LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
    # cpp_test(marlin_utils_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/quant/marlin_utils_test.cpp DEPS models runtime LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
    # cpp_test(quant_fp8_weight_test SRCS ${quant_test_SRCS} DEPS models runtime LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
    cpp_test(common_method_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/weight_method/common_method_test.cpp DEPS models runtime executor LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
    cpp_test(awq_method_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/weight_method/awq_method_test.cpp ${MODEL_TEST_MAIN} DEPS models runtime executor LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
    cpp_test(gptq_method_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/weight_method/gptq_method_test.cpp ${MODEL_TEST_MAIN} DEPS models runtime executor LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
    cpp_test(fp8_e4m3_method_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/weight_method/fp8_e4m3_method_test.cpp ${MODEL_TEST_MAIN} DEPS models runtime executor LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
    # if(${CUDA_VERSION} VERSION_GREATER_EQUAL "12.8")
    #   cpp_test(w4a8_awq_method_test SRCS ${PROJECT_SOURCE_DIR}/csrc/models/weight_method/w4a8_awq_method_test.cpp DEPS models runtime LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
    # endif()
  endif()
endif()
