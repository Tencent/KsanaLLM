# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

include(external/trpc-cpp)

include_directories(
    ${PROJECT_SOURCE_DIR}/src
)

file(GLOB_RECURSE trpc_endpoint_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
message(STATUS "trpc_endpoint_SRCS: ${trpc_endpoint_SRCS}")

add_library(trpc_endpoint SHARED ${trpc_endpoint_SRCS})
target_link_libraries(trpc_endpoint PRIVATE
    trpc
)
