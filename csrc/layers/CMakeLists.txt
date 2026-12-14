# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

file(GLOB_RECURSE layers_SRCS
  ${PROJECT_SOURCE_DIR}/csrc/layers/cpu/*.cpp
  ${PROJECT_SOURCE_DIR}/csrc/layers/*.cpp)
list(FILTER layers_SRCS EXCLUDE REGEX ".*test.cpp")
list(FILTER layers_SRCS EXCLUDE REGEX ".*/nvidia/.*.cpp")
list(FILTER layers_SRCS EXCLUDE REGEX ".*/ascend/.*.cpp")
list(FILTER layers_SRCS EXCLUDE REGEX ".*/zixiao/.*.cpp")
list(FILTER layers_SRCS EXCLUDE REGEX ".*/kunlun/.*.cpp")
list(FILTER layers_SRCS EXCLUDE REGEX ".*/hygon/.*.cpp")
if(NOT WITH_CUDA)
  list(FILTER layers_SRCS EXCLUDE REGEX ".*/flashinfer_.*\\.cpp")
endif()
# CUDA links the NCCL implementation under layers/nvidia/. Other engines keep the throw stub.
if(WITH_CUDA)
  list(FILTER layers_SRCS EXCLUDE REGEX ".*/token_parallel_allgather\\.cpp$")
endif()
# BaseMoeLayer methods exist only for CUDA and Kunlun.
if(NOT WITH_CUDA AND NOT WITH_KUNLUN)
  list(FILTER layers_SRCS EXCLUDE REGEX ".*/token_parallel_moe\\.cpp$")
endif()

message(STATUS "layers_SRCS: ${layers_SRCS}")

set(layers_nvidia_SRCS "")
set(layers_nvidia_LIBS "")

if(WITH_CUDA)
  file(GLOB_RECURSE layers_nvidia_SRCS CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/csrc/layers/nvidia/*.cpp
    ${PROJECT_SOURCE_DIR}/csrc/layers/nvidia/*.cu)
  if(NOT (HAS_SM120 OR HAS_SM120A))
    list(FILTER layers_nvidia_SRCS EXCLUDE REGEX "humming_grouped_wfp4a4_moe_layer|humming_fused_wfp4a4_moe_layer")
    list(FILTER layers_nvidia_SRCS EXCLUDE REGEX "/low_precision_all_reduce(_sum_layer)?\\.cpp$")
  endif()
  list(FILTER layers_nvidia_SRCS EXCLUDE REGEX ".*test\.cpp")
  list(FILTER layers_nvidia_SRCS EXCLUDE REGEX ".*test\.cu")
  list(APPEND layers_nvidia_LIBS ${NCCL_LIBRARIES} -lcudart -lcublas -lcublasLt)
endif()

set(layers_ascend_SRCS "")
set(layers_ascend_LIBS "")

if(WITH_ACL)
  file(GLOB_RECURSE layers_ascend_SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/ascend/*.cpp)
  list(APPEND layers_ascend_LIBS ${ACL_SHARED_LIBS} llm_kernels_ascend_utils_common
    atb_attention)
endif()

set(layers_zixiao_SRCS "")
set(layers_zixiao_LIBS "")

if(WITH_TOPS)
  file(GLOB_RECURSE layers_zixiao_SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/zixiao/*.cpp)
  list(APPEND layers_zixiao_LIBS ${TOPS_SHARED_LIBS})
endif()

# NOTE(fangtang, kunlun-adapt): Kunlun XPU layers.
set(layers_kunlun_SRCS "")
set(layers_kunlun_LIBS "")

if(WITH_KUNLUN)
  # CONFIGURE_DEPENDS：cmake 之后新增的 cpp 也会重新扫描进库（同 cache_manager）。
  file(GLOB_RECURSE layers_kunlun_SRCS CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/csrc/layers/kunlun/*.cpp)
  list(FILTER layers_kunlun_SRCS EXCLUDE REGEX ".*test.cpp")
  list(APPEND layers_kunlun_LIBS ${XPU_SHARED_LIBS})
endif()

set(layers_hygon_SRCS "")
set(layers_hygon_LIBS "")
if(WITH_DCU)
  file(GLOB_RECURSE layers_hygon_SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/hygon/*.cpp)
  list(FILTER layers_hygon_SRCS EXCLUDE REGEX ".*test.cpp")
  list(APPEND layers_hygon_LIBS ${RCCL_LIBRARIES} DCU::hip_runtime)
endif()

add_library(layers STATIC ${layers_SRCS} ${layers_nvidia_SRCS} ${layers_ascend_SRCS}
                          ${layers_zixiao_SRCS} ${layers_kunlun_SRCS} ${layers_hygon_SRCS})

target_link_libraries(layers PUBLIC
  kernels ${layers_nvidia_LIBS} ${layers_ascend_LIBS} ${layers_kunlun_LIBS} ${layers_hygon_LIBS}
  layer_progress_tracker pd_v2_layer_event_tracker
)

# for test
set(layers_test_ascend_SRCS "")
set(layers_test_zixiao_SRCS "")

if(WITH_ACL)
  file(GLOB_RECURSE layers_test_ascend_SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/ascend/*test.cpp)
endif()

set(layers_test_common_DEPS layers runtime utils executor)

cpp_test(batch_meta_upload_test
  SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/tests/batch_meta_upload_test.cpp
  DEPS ${layers_test_common_DEPS})

option(KSANA_ENABLE_FOUR_GPU_INTEGRATION_TESTS "Enable four-GPU integration tests on dedicated devices" OFF)

if(WITH_CUDA)
  cpp_test(custom_all_reduce_sum_layer_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/tests/custom_all_reduce_sum_layer_test.cpp
    DEPS ${layers_test_common_DEPS})
  if(WITH_TESTING)
    if(KSANA_ENABLE_FOUR_GPU_INTEGRATION_TESTS)
      target_compile_definitions(custom_all_reduce_sum_layer_test PRIVATE KSANA_ENABLE_FOUR_GPU_INTEGRATION_TESTS=1)
      add_test(NAME custom_all_reduce_ipc_test
        COMMAND ${PYTHON_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/custom_all_reduce_ipc_launcher.py
          --binary $<TARGET_FILE:custom_all_reduce_sum_layer_test>
          --output-dir ${PROJECT_BINARY_DIR}/log/custom_all_reduce_ipc)
      set_tests_properties(custom_all_reduce_ipc_test PROPERTIES
        LABELS "cuda;integration;gpu4" PROCESSORS 4 RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 630)
    endif()
    # The CI runner expects each registered unit test to have a matching executable in build/bin.
    add_executable(python_tooling_test ${PROJECT_SOURCE_DIR}/tests/python_tooling_test.cpp)
    target_link_libraries(python_tooling_test PRIVATE gtest_main)
    target_compile_definitions(python_tooling_test PRIVATE
      KSANA_TEST_PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE}"
      KSANA_TEST_SCRIPT_DIR="${PROJECT_SOURCE_DIR}/tests")
    add_test(NAME python_tooling_test COMMAND python_tooling_test)
  endif()
endif()

if(WITH_DCU)
  cpp_test(hygon_unsupported_layers_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/hygon/unsupported_layers_stub_test.cpp
    DEPS ${layers_test_common_DEPS})
  cpp_test(hygon_layers_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/hygon/hygon_layer_test.cpp
    DEPS ${layers_test_common_DEPS})
  if(WITH_TESTING)
    set_tests_properties(hygon_layers_test PROPERTIES ENVIRONMENT "KSANA_DCU_GEMM_BACKEND=rocblas")
    add_test(NAME hygon_layers_hipblaslt_test
      COMMAND hygon_layers_test --gtest_filter=HygonLayerTest.MatMulLayerTest)
    set_tests_properties(hygon_layers_hipblaslt_test PROPERTIES
      ENVIRONMENT "KSANA_DCU_GEMM_BACKEND=hipblaslt")
  endif()
endif()

if(WITH_CUDA AND (HAS_SM120 OR HAS_SM120A))
  cpp_test(low_precision_all_reduce_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/tests/low_precision_all_reduce_test.cpp
    DEPS ${layers_test_common_DEPS})
endif()

cpp_test(matmul_layers_test
  SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/matmul_layer_test.cpp
  DEPS ${layers_test_common_DEPS})

set(moe_layers_test_SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/moe_layer_test.cpp)
if(WITH_CUDA)
  list(APPEND moe_layers_test_SRCS
    ${PROJECT_SOURCE_DIR}/csrc/layers/nvidia/moe_layer_test.cpp
    ${PROJECT_SOURCE_DIR}/csrc/layers/nvidia/cutlass_group_wint4afp8_moe_layer_test.cpp)
endif()
cpp_test(moe_layers_test
  SRCS ${moe_layers_test_SRCS}
  DEPS ${layers_test_common_DEPS})

if(WITH_CUDA)
  cpp_test(nvidia_dsv4_indexer_meta_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/nvidia/dsv4_indexer_meta_test.cpp
    DEPS ${layers_test_common_DEPS})

  cpp_test(nvidia_dsv41_mqa_meta_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/nvidia/dsv41_mqa_meta_test.cpp
    DEPS ${layers_test_common_DEPS})

  cpp_test(nvidia_compressor_v41_meta_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/nvidia/compressor_v41_meta_test.cpp
    DEPS ${layers_test_common_DEPS})

  cpp_test(kda_attention_layer_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/nvidia/kda_attention_layer_test.cpp
    DEPS ${layers_test_common_DEPS})

  cpp_test(replace_last_token_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/nvidia/replace_last_token_test.cpp
    DEPS ${layers_test_common_DEPS})

  cpp_test(dsv4_tail_copy_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/nvidia/dsv4_tail_copy_test.cpp
    DEPS ${layers_test_common_DEPS})

  if(HAS_SM120 OR HAS_SM120A)
    cpp_test(dsv4_attention_workspace_test
      SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/tests/dsv4_attention_workspace_test.cpp
      DEPS ${layers_test_common_DEPS})
  endif()

  # Host-side stats math of the EP expert load monitor; no GPU needed.
  cpp_test(expert_load_monitor_stats_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/nvidia/expert_load_monitor_stats_test.cpp
    DEPS ${layers_test_common_DEPS})
endif()

if(WITH_CUDA)
  cpp_test(gated_deltanet_layers_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/gated_deltanet_layer_test.cpp
    DEPS ${layers_test_common_DEPS})
endif()

# 双进程 fork + 真实 NCCL TP2:父进程零 CUDA,两个子进程各占一张 GPU 对拍
# TokenParallelAllGather 成功路径(见 token_parallel_allgather_test.cpp 头部说明)。
if(WITH_CUDA)
  cpp_test(token_parallel_allgather_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/token_parallel_allgather_test.cpp
    DEPS ${layers_test_common_DEPS})
endif()

# attention_layers_test drives the flash-attn dispatch, incl. the SM120 FA4 Python fallback in
# flash_attn_cpp_wrapper.cpp. On CUDA it links tests/test.cpp so the process runs an embedded
# python interpreter (py::initialize_interpreter) before gtest starts; without it the FA4 path
# crashes on py::gil_scoped_acquire. Same pattern as module_*_test (csrc/modules/CMakeLists.txt).
set(attention_layers_test_SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/attention_layer_test.cpp)
set(attention_layers_test_LIBS "")
if(WITH_CUDA)
  list(APPEND attention_layers_test_SRCS ${PROJECT_SOURCE_DIR}/tests/test.cpp)
  list(APPEND attention_layers_test_LIBS ${TORCH_PYTHON_LIBRARY})
endif()
cpp_test(attention_layers_test
  SRCS ${attention_layers_test_SRCS}
  DEPS ${layers_test_common_DEPS}
  LIBS ${attention_layers_test_LIBS})

cpp_test(misc_layers_test
  SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/misc_layer_test.cpp
       ${layers_test_ascend_SRCS}
  DEPS ${layers_test_common_DEPS})

set(wfp4_moe_layers_test_SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/tests/wfp4_moe_layer_test.cpp)
if(WITH_CUDA)
  list(APPEND wfp4_moe_layers_test_SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/tests/humming_wfp4afp8_decode_moe_test.cpp)
endif()
cpp_test(wfp4_moe_layers_test
  SRCS ${wfp4_moe_layers_test_SRCS}
  DEPS ${layers_test_common_DEPS})

cpp_test(humming_search_cache_test
  SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/tests/humming_search_cache_test.cpp
  DEPS ${layers_test_common_DEPS})
if(TARGET humming_search_cache_test AND WITH_CUDA AND (HAS_SM90 OR HAS_SM90A))
  # The default-directory test may call the real Humming resolver even when CI
  # runs this CPU test without a GPU. Non-SM90 builds link a throwing stub.
  target_compile_definitions(humming_search_cache_test PRIVATE HUMMING_SEARCH_REAL_BACKEND=1)
endif()

# topk_layers_test and grouped_topk_layer_test are CUDA-only: they include nvtx / cuda_runtime.h
# and use cudaStream APIs + CUDA-only GroupedTopkLayer, so they only build under WITH_CUDA.
if(WITH_CUDA)
  cpp_test(topk_layers_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/nvidia/topk_layer_test.cpp
    DEPS ${layers_test_common_DEPS})

  cpp_test(grouped_topk_layer_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/layers/tests/grouped_topk_layer_test.cpp
    DEPS ${layers_test_common_DEPS})
endif()

# Kunlun XPU layer tests: after runtime/models/layers cycle break, static subset
# linking (layers+configure without runtime) misses SpeculativeRegistry etc.
# Match GPU cpp_test: dynamically link torch_serving (holds whole-archived libs).
if(WITH_KUNLUN AND WITH_TESTING)
  # Get torch lib path (used for XPU rpath on standalone bkcl_comm_test).
  # Use find_spec instead of import torch to avoid stdout pollution from
  # torch_xmlir import hooks ("WARNING: Libraries loaded from different
  # directories!").  Corrupted _TORCH_LIB_DIR breaks -L flags and rpaths.
  execute_process(
    COMMAND ${_PYBIN} -c "import importlib.util;spec=importlib.util.find_spec('torch');print(spec.submodule_search_locations[0]+'/lib',end='')"
    OUTPUT_VARIABLE _TORCH_LIB_DIR ERROR_QUIET)

  set(_KUNLUN_TEST_RPATH
    "${CMAKE_BINARY_DIR}/lib;${_TORCH_LIB_DIR};${XMLIR_DIR};${XMLIR_DIR}/xre/so;${XMLIR_DIR}/xhpc/xblas/dependency_so")

  # Separate bkcl_comm_test (standalone, no gtest dependency)
  if(EXISTS ${PROJECT_SOURCE_DIR}/csrc/layers/kunlun/kunlun_bkcl_comm_test.cpp)
    add_executable(bkcl_comm_test
      ${PROJECT_SOURCE_DIR}/csrc/layers/kunlun/kunlun_bkcl_comm_test.cpp)
    target_include_directories(bkcl_comm_test PRIVATE
      ${PROJECT_SOURCE_DIR}/csrc
      ${PROJECT_SOURCE_DIR}/tests)
    target_link_libraries(bkcl_comm_test
      -Wl,--copy-dt-needed-entries -Wl,--allow-shlib-undefined
      torch_serving
      -pthread
      -Wl,--no-as-needed -lxpuml -lxpucuda -Wl,--as-needed)
    target_link_directories(bkcl_comm_test PRIVATE ${XPU_LIB_DIRS} ${_TORCH_LIB_DIR})
    add_dependencies(bkcl_comm_test torch_serving ksana_llm_libs)
    set_target_properties(bkcl_comm_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
      BUILD_RPATH "${_KUNLUN_TEST_RPATH}")
  endif()

  # Other kunlun layer tests (exclude bkcl_comm_test)
  file(GLOB kunlun_layers_test_SRCS CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/csrc/layers/kunlun/*test.cpp)
  list(FILTER kunlun_layers_test_SRCS EXCLUDE REGEX ".*bkcl_comm_test.cpp")
  if(kunlun_layers_test_SRCS)
    # LIBS (not a second target_link_libraries): cpp_test uses the plain
    # signature; mixing PRIVATE would fail CMake keyword/plain checks.
    cpp_test(kunlun_layer_test
      SRCS ${kunlun_layers_test_SRCS}
      DEPS ${layers_test_common_DEPS}
      LIBS -Wl,--no-as-needed -lxpuml -lxpucuda -Wl,--as-needed)
    # libbkcl.so lives in ${XMLIR_DIR}, but libxpuml/libxpucuda are in xre/so
    # and sometimes xhpc/xblas/dependency_so; keep them searchable at runtime.
    target_link_options(kunlun_layer_test PRIVATE
      -Wl,--disable-new-dtags
      -Wl,-rpath,${XMLIR_DIR}/xre/so
      -Wl,-rpath,${XMLIR_DIR}/xhpc/xblas/dependency_so)
    target_link_directories(kunlun_layer_test PRIVATE ${XPU_LIB_DIRS} ${_TORCH_LIB_DIR})
    set_target_properties(kunlun_layer_test PROPERTIES
      BUILD_RPATH "${_KUNLUN_TEST_RPATH};${_INFER_OPS_LIB_DIR}")
  endif()
endif()
