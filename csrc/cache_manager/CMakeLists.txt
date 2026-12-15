# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

# CONFIGURE_DEPENDS：cmake 之后新增的 cpp 也会重新扫描进库。
file(GLOB_RECURSE cache_manager_SRCS CONFIGURE_DEPENDS
     ${PROJECT_SOURCE_DIR}/csrc/cache_manager/block_allocator/*.cpp
     ${PROJECT_SOURCE_DIR}/csrc/cache_manager/batch_shared/*.cpp
     ${PROJECT_SOURCE_DIR}/csrc/cache_manager/*.cpp)

list(FILTER cache_manager_SRCS EXCLUDE REGEX ".*test.cpp")
if(NOT WITH_KUNLUN)
  list(FILTER cache_manager_SRCS EXCLUDE REGEX "kunlun_.*cache_manager\\.cpp$")
endif()

message(STATUS "cache_manager_SRCS: ${cache_manager_SRCS}")

add_library(cache_manager STATIC ${cache_manager_SRCS})
target_link_libraries(cache_manager PUBLIC utils PRIVATE cppzmq)

# cache_manager_test
file(GLOB cache_manager_test_SRCS CONFIGURE_DEPENDS
  ${PROJECT_SOURCE_DIR}/csrc/cache_manager/*test.cpp)

message(STATUS "cache_manager_test_SRCS: ${cache_manager_test_SRCS}")
cpp_test(cache_manager_test
  SRCS ${cache_manager_test_SRCS} tests/cache_event_publisher_test.cpp
  DEPS cache_manager runtime
  LIBS cppzmq)

# cache_block_allocator_test
file(GLOB_RECURSE cache_block_allocator_test_SRCS CONFIGURE_DEPENDS
  ${PROJECT_SOURCE_DIR}/csrc/cache_manager/block_allocator/*test.cpp)

message(STATUS "cache_block_allocator_test_SRCS: ${cache_block_allocator_test_SRCS}")
# cpp_test(cache_block_allocator_test SRCS ${cache_block_allocator_test_SRCS} DEPS cache_manager runtime)

# cache_layout_test
file(GLOB_RECURSE cache_layout_test_SRCS CONFIGURE_DEPENDS
  ${PROJECT_SOURCE_DIR}/csrc/cache_manager/cache_layout/*test.cpp)

message(STATUS "cache_layout_test_SRCS: ${cache_layout_test_SRCS}")
cpp_test(cache_layout_test SRCS ${cache_layout_test_SRCS} DEPS cache_manager runtime)

# batch_shared_manager_test
file(GLOB_RECURSE batch_shared_manager_test_SRCS
  ${PROJECT_SOURCE_DIR}/csrc/cache_manager/batch_shared/*test.cpp)

message(STATUS "batch_shared_manager_test_SRCS: ${batch_shared_manager_test_SRCS}")
cpp_test(batch_shared_manager_test SRCS ${batch_shared_manager_test_SRCS} DEPS cache_manager runtime)
