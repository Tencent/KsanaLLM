
file(GLOB_RECURSE TRITON_SRCS *.cpp)
list(FILTER TRITON_SRCS EXCLUDE REGEX ".*test.cpp")

find_package(CUDAToolkit REQUIRED)

# Native-CUDA glue kernels (raw .cu sources; the .cpp glob above misses them).
# A separate small target keeps the triton wrapper library free of CUDA sources.
file(GLOB_RECURSE QSA_AUX_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/qsa_aux_kernels.cu)
add_library(llm_kernels_nvidia_kernel_qsa_aux STATIC ${QSA_AUX_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_qsa_aux PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_qsa_aux PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_link_libraries(llm_kernels_nvidia_kernel_qsa_aux PUBLIC -lcudart ${CUDA_LIBRARIES})

add_library(llm_kernels_nvidia_kernel_triton STATIC ${TRITON_SRCS})
# Do not PUBLIC-link ksana_llm_libs here: cc_test/static dependents would embed the
# whole serving stack (~4.2GB debug + CUDA fatbin per exe). Tests use cpp_test()
# and resolve symbols via libtorch_serving.so; production links these sources via kernels.a.
target_link_libraries(llm_kernels_nvidia_kernel_triton PUBLIC utils ${TORCH_LIBRARIES} -lcuda -lcudart
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_moe_utils
    ${CUDA_LIBRARIES} llm_kernels_nvidia_kernel_vision llm_kernels_nvidia_kernel_gemm_wrapper
    llm_kernels_nvidia_kernel_mhc)
# Bake cmake's absolute TRITON_KERNEL_PATH so InitKernelsDir does not depend on cwd
# (ctest WORKING_DIRECTORY is CMAKE_CURRENT_BINARY_DIR, not CMAKE_BINARY_DIR).
if(NOT TRITON_KERNEL_PATH)
  message(FATAL_ERROR "TRITON_KERNEL_PATH is empty; cannot compile default kernel dir into TritonWrapper")
endif()
target_compile_definitions(llm_kernels_nvidia_kernel_triton PUBLIC
  "TRITON_KERNEL_PATH=\"${TRITON_KERNEL_PATH}\"")

# file(GLOB_RECURSE KERNEL_WRAPPER_TEST_SRCS kernel_wrapper_test.cpp)
# cc_test(kernel_wrapper_test SRCS ${KERNEL_WRAPPER_TEST_SRCS} DEPS
#     llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton LINKS ${TORCH_LIBRARIES})

# file(GLOB_RECURSE GROUPED_TOPK_TEST_SRCS grouped_topk_test.cpp)
# cc_test(grouped_topk_test SRCS ${GROUPED_TOPK_TEST_SRCS} DEPS
#     llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton LINKS ${TORCH_LIBRARIES})

file(GLOB_RECURSE FUSED_MOE_TEST_SRCS fused_moe_test.cpp)
cpp_test(fused_moe_test SRCS ${FUSED_MOE_TEST_SRCS} DEPS
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton)

# file(GLOB_RECURSE FUSED_MOE_GPTQ_AWQ_TEST_SRCS fused_moe_gptq_awq_test.cpp)
# cc_test(fused_moe_gptq_awq_test SRCS ${FUSED_MOE_GPTQ_AWQ_TEST_SRCS} DEPS
#     llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton)

cpp_test(humming_fp8_quant_test SRCS tests/humming_fp8_quant_test.cpp DEPS
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton)

set(MOE_SUM_DISPATCH_TEST_SRCS moe_sum_dispatch_test.cpp)
cpp_test(moe_sum_dispatch_test SRCS ${MOE_SUM_DISPATCH_TEST_SRCS} DEPS
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton)

cpp_test(humming_moe_fused_mul_sum_test SRCS tests/humming_moe_fused_mul_sum_test.cpp DEPS
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton)

# if (SM STREQUAL "90" OR SM STREQUAL "90a")
#     file(GLOB_RECURSE FUSED_MOE_GPTQ_INT4_FP8_TEST_SRCS fused_moe_gptq_int4_fp8_test.cpp)
#     cc_test(fused_moe_gptq_int4_fp8_test SRCS ${FUSED_MOE_GPTQ_INT4_FP8_TEST_SRCS} DEPS
#         llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton)
# endif()

# set(FLASH_ATTN_CPP_WRAPPER_TEST_SRCS flash_attn_cpp_wrapper_test.cpp)
# cc_test(flash_attn_cpp_wrapper_test SRCS ${FLASH_ATTN_CPP_WRAPPER_TEST_SRCS} DEPS
#     llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton LINKS ${TORCH_LIBRARIES})

set(FUSED_MOE_TUNED_CONFIG_TEST_SRCS fused_moe_tuned_config_test.cpp)
cpp_test(fused_moe_tuned_config_test SRCS ${FUSED_MOE_TUNED_CONFIG_TEST_SRCS} DEPS
    llm_kernels_nvidia_kernel_triton LIBS ${TORCH_LIBRARIES})

set(TRITON_WRAPPER_TEST_SRCS triton_wrapper_test.cpp)
cpp_test(triton_wrapper_test SRCS ${TRITON_WRAPPER_TEST_SRCS} DEPS
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton LIBS ${TORCH_LIBRARIES})
if(TARGET triton_wrapper_test)
  target_compile_definitions(triton_wrapper_test PRIVATE
    "TRITON_KERNEL_PATH=\"${TRITON_KERNEL_PATH}\"")
endif()

# QSA golden producer: dumps inputs + outputs of the native-CUDA glue kernels
# and QsaFastTopk under $QSA_GOLDEN_DIR; tools/qsa_golden_check.py is the oracle.
set(QSA_AUX_KERNELS_TEST_SRCS qsa_aux_kernels_test.cpp)
cpp_test(qsa_aux_kernels_test SRCS ${QSA_AUX_KERNELS_TEST_SRCS} DEPS
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_qsa_aux llm_kernels_nvidia_kernel_triton
    LIBS ${TORCH_LIBRARIES})
if(TARGET qsa_aux_kernels_test)
  target_compile_definitions(qsa_aux_kernels_test PRIVATE
    "TRITON_KERNEL_PATH=\"${TRITON_KERNEL_PATH}\"")
  target_include_directories(qsa_aux_kernels_test PRIVATE ${CMAKE_SOURCE_DIR})
endif()

# QSA indexer-prep differential test: the fused q_prep / k_compress kernels vs
# the eager SGLang chain recomputed on the host (norm/rope/mean step by step,
# bf16 rounding at every op boundary).
set(QSA_INDEXER_TEST_SRCS qsa_indexer_test.cpp)
cpp_test(qsa_indexer_test SRCS ${QSA_INDEXER_TEST_SRCS} DEPS
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_sglang_qwen4_exp_qsa
    LIBS ${TORCH_LIBRARIES})
if(TARGET qsa_indexer_test)
  target_include_directories(qsa_indexer_test PRIVATE ${CMAKE_SOURCE_DIR})
endif()

# QSA AOT triton / tilelang wrapper producer: dumps inputs + outputs of the
# InvokeQsa* wrappers under $QSA_GOLDEN_DIR; tools/qsa_triton_golden_check.py
# re-runs the in-tree triton / tilelang sources as the oracle.
set(TRITON_QSA_WRAPPER_TEST_SRCS triton_qsa_wrapper_test.cpp)
cpp_test(triton_qsa_wrapper_test SRCS ${TRITON_QSA_WRAPPER_TEST_SRCS} DEPS
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_qsa_aux llm_kernels_nvidia_kernel_triton
    LIBS ${TORCH_LIBRARIES})
if(TARGET triton_qsa_wrapper_test)
  target_compile_definitions(triton_qsa_wrapper_test PRIVATE
    "TRITON_KERNEL_PATH=\"${TRITON_KERNEL_PATH}\"")
  target_include_directories(triton_qsa_wrapper_test PRIVATE ${CMAKE_SOURCE_DIR})
endif()

if(HAS_SM90 OR HAS_SM90A)
    set(KDA_KERNEL_WRAPPER_TEST_SRCS kda_kernel_wrapper_test.cpp)
    cpp_test(kda_kernel_wrapper_test SRCS ${KDA_KERNEL_WRAPPER_TEST_SRCS} DEPS
        llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton LIBS ${TORCH_LIBRARIES})

    set(KPOOL_KERNEL_WRAPPER_TEST_SRCS kpool_kernel_wrapper_test.cpp)
    cpp_test(kpool_kernel_wrapper_test SRCS ${KPOOL_KERNEL_WRAPPER_TEST_SRCS} DEPS
        llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton LIBS ${TORCH_LIBRARIES})

    set(MHC_KERNEL_WRAPPER_TEST_SRCS mhc_kernel_wrapper_test.cpp)
    cpp_test(mhc_kernel_wrapper_test SRCS ${MHC_KERNEL_WRAPPER_TEST_SRCS} DEPS
        llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton LIBS ${TORCH_LIBRARIES})
endif()
# GDN cubins are generated per-SM at runtime; L40/H20 (SM89/90) run the test,
# A10 CI (sm86) is not a target platform — the canary skips without artifacts.
if(HAS_SM89 OR HAS_SM90 OR HAS_SM90A)
    set(GDN_KERNEL_LAUNCH_TEST_SRCS gdn_kernel_launch_test.cpp)
    cpp_test(gdn_kernel_launch_test SRCS ${GDN_KERNEL_LAUNCH_TEST_SRCS} DEPS
        llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton LIBS ${TORCH_LIBRARIES})
endif()

# GDN key-map helper 与 Init 期 cubin 存在性检查的单测（纯文件系统判定，无需 GPU，
# 不依赖真实 cubin 产物）。
set(GDN_KERNEL_WRAPPER_TEST_SRCS gdn_kernel_wrapper_test.cpp)
cpp_test(gdn_kernel_wrapper_test SRCS ${GDN_KERNEL_WRAPPER_TEST_SRCS} DEPS
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton LIBS ${TORCH_LIBRARIES})
if(TARGET gdn_kernel_wrapper_test)
    target_compile_definitions(gdn_kernel_wrapper_test PRIVATE
        "TRITON_KERNEL_PATH=\"${TRITON_KERNEL_PATH}\"")
endif()

set(CANDIDATE_BLOCKS_TEST_SRCS candidate_blocks_test.cpp)
cpp_test(candidate_blocks_test SRCS ${CANDIDATE_BLOCKS_TEST_SRCS} DEPS
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton llm_kernels_nvidia_kernel_sglang_topk
    LIBS ${TORCH_LIBRARIES})

if((HAS_SM90 OR HAS_SM90A) AND NOT DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})
  foreach(test_target IN ITEMS candidate_blocks_test triton_wrapper_test)
    if(TARGET ${test_target})
      target_compile_definitions(${test_target} PRIVATE KSANA_REQUIRE_INDEXER_CANDIDATE_ARTIFACTS)
    endif()
  endforeach()
endif()

if(ENABLE_DEEPSEEK_DEEPGEMM_FLAG)
    file(GLOB_RECURSE DEEPSEEK_DEEPGEMM_WRAPPER_TEST_SRCS deepseek_deepgemm_wrapper_test.cpp)
    cpp_test(deepseek_deepgemm_wrapper_test SRCS ${DEEPSEEK_DEEPGEMM_WRAPPER_TEST_SRCS} DEPS
        llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton LIBS ${TORCH_LIBRARIES})

    set(FUSED_BATCHED_MOE_TEST_SRCS fused_batched_moe_test.cpp)
    cpp_test(fused_batched_moe_test SRCS ${FUSED_BATCHED_MOE_TEST_SRCS} DEPS
        llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton LIBS ${TORCH_LIBRARIES})

    set(LOW_LATENCY_ADAPTER_TEST_SRCS low_latency_adapter_test.cpp)
    cpp_test(low_latency_adapter_test SRCS ${LOW_LATENCY_ADAPTER_TEST_SRCS} DEPS
        llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton llm_kernels_nvidia_kernel_moe_cutlass_moe
        LIBS ${TORCH_LIBRARIES})
endif()
