# Copyright 2025 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)
option(WITH_TRPC_ENDPOINT "Build with trpc endpoint" OFF)
# gRPC request plane plugin (libgrpc_endpoint.so); see grpc/cmake/grpc.cmake
# for KSANA_GRPC_SOURCE_DIR (offline gRPC source tree).
option(WITH_GRPC_ENDPOINT "Build the gRPC endpoint plugin" OFF)

file(GLOB_RECURSE endpoints_SRCS
  ${PROJECT_SOURCE_DIR}/csrc/endpoints/*.cpp)
# 排除 wrapper 目录下所有文件
list(FILTER endpoints_SRCS EXCLUDE REGEX ".*/wrapper/.*")
# gRPC 插件单独编译为 libgrpc_endpoint.so，不进入 endpoints 静态库
list(FILTER endpoints_SRCS EXCLUDE REGEX ".*/endpoints/grpc/.*")
list(FILTER endpoints_SRCS EXCLUDE REGEX ".*test.cpp")
message(STATUS "endpoints_SRCS: ${endpoints_SRCS}")

add_library(endpoints STATIC ${endpoints_SRCS})
target_link_libraries(endpoints PUBLIC pd_v2_public pd_v2_wire utils)

# 按需引入 trpc 子目录
if(WITH_TRPC_ENDPOINT)
    add_subdirectory(wrapper/trpc)
endif()

if(WITH_GRPC_ENDPOINT)
    add_subdirectory(grpc)
endif()

# The gRPC request plane's KsanaLLM adapter (MapSamplingParams, KsanaEnginePort,
# LocalEndpoint::SubmitStreamingAsync) has no gRPC dependency, so it is tested
# with or without WITH_GRPC_ENDPOINT.
cpp_test(ksana_engine_port_test
    SRCS ${CMAKE_CURRENT_SOURCE_DIR}/grpc/ksana_engine_port.cpp
         ${CMAKE_CURRENT_SOURCE_DIR}/grpc/tests/ksana_engine_port_test.cpp
         ${PROJECT_SOURCE_DIR}/tests/test.cpp
    DEPS endpoints runtime)

# pd_v2 prefill endpoint/completion unit tests (CPU-only, no GPU required).
cpp_test(pd_v2_prefill_completion_test
    SRCS ${CMAKE_CURRENT_SOURCE_DIR}/pd_v2/pd_v2_prefill_completion_test.cpp
    DEPS endpoints)

cpp_test(pd_v2_prefill_endpoint_test
    SRCS ${CMAKE_CURRENT_SOURCE_DIR}/pd_v2/pd_v2_prefill_endpoint_test.cpp
    DEPS endpoints)
