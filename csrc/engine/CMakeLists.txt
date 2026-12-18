# Copyright 2025 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

file(GLOB_RECURSE engine_SRCS
	${PROJECT_SOURCE_DIR}/csrc/engine/*.cpp)
list(FILTER engine_SRCS EXCLUDE REGEX ".*test.cpp")
message(STATUS "engine_SRCS: ${engine_SRCS}")

add_library(engine STATIC ${engine_SRCS})
# pd_v2 Decode hook + Prefill intake are referenced by name in
# inference_engine.cpp (dlopen of libpd_v2_connector_<backend>.so for the
# transport-only ABI; the hook + intake business logic live in
# pd_v2_decode / pd_v2_prefill which are linked statically). libdl
# provides dlopen/dlsym for the runtime backend load.
target_link_libraries(engine PUBLIC pd_v2_decode pd_v2_prefill pd_v2_public endpoints ${CMAKE_DL_LIBS})

# for test
file(GLOB_RECURSE engine_test_SRCS
  ${PROJECT_SOURCE_DIR}/csrc/engine/*test.cpp)

message(STATUS "runtime_test_SRCS: ${runtime_test_SRCS}")
cpp_test(engine_test SRCS ${engine_test_SRCS} DEPS engine executor)

if(WITH_CUDA AND WITH_TESTING)
  add_executable(router_cache_event_reporting_test
    ${PROJECT_SOURCE_DIR}/tests/router_cache_event_reporting_test.cpp)
  target_link_libraries(router_cache_event_reporting_test PRIVATE gtest_main)
  target_compile_definitions(router_cache_event_reporting_test PRIVATE
    KSANA_TEST_PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE}"
    KSANA_TEST_REPO_ROOT="${PROJECT_SOURCE_DIR}"
    KSANA_TEST_BUILD_DIR="${PROJECT_BINARY_DIR}")
  add_test(NAME router_cache_event_reporting_test COMMAND router_cache_event_reporting_test)
  set_tests_properties(router_cache_event_reporting_test PROPERTIES
    LABELS "cuda;integration;router" RUN_SERIAL TRUE TIMEOUT 240)
endif()
