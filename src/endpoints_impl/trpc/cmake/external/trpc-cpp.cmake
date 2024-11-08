# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================

include(FetchContent)

set(TRPC_CPP_INSTALL_DIR ${THIRD_PARTY_PATH}/install/trpc-cpp)

FetchContent_Declare(trpc_cpp
    GIT_REPOSITORY https://git.woa.com/trpc-cpp/trpc-cpp.git
    GIT_TAG v0.19.5
    SOURCE_DIR ${TRPC_CPP_INSTALL_DIR}
)

# Add library alias for trpc-cpp
if(TARGET fmt)
    add_library(trpc_fmt ALIAS fmt)
endif()
if(TARGET yaml-cpp)
    add_library(trpc_yaml ALIAS yaml-cpp)
endif()
if(TARGET gflags)
    add_library(trpc_gflags ALIAS gflags_nothreads_static)
endif()
if(TARGET gtest)
    add_library(trpc_gmock ALIAS gmock)
    add_library(trpc_gtest ALIAS gtest)
endif()
if(TARGET protoc)
    add_library(trpc-protobuf ALIAS libprotobuf)
    add_library(trpc-protoc ALIAS libprotoc)
    add_library(trpc_protobuf ALIAS libprotobuf)
    add_library(trpc_protoc ALIAS libprotoc)
endif()

FetchContent_MakeAvailable(trpc_cpp)

message(STATUS "Trpc-cpp source directory: ${trpc_cpp_SOURCE_DIR}")
message(STATUS "Trpc-cpp binary directory: ${trpc_cpp_BINARY_DIR}")

include_directories(${trpc_cpp_SOURCE_DIR})
