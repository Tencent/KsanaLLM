# Copyright 2025 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

file(GLOB_RECURSE configure_SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/*.cpp)
list(FILTER configure_SRCS EXCLUDE REGEX ".*test.cpp")
message(STATUS "configure_SRCS: ${configure_SRCS}")

add_library(configure STATIC ${configure_SRCS})
add_dependencies(configure fmt gflags)
target_link_libraries(configure PUBLIC
  -lpthread -ldl gflags loguru yaml-cpp profiler absl::base absl::strings re2 Boost::dll xgrammar
)

# for test
if(WITH_STANDALONE_TEST)
  file(GLOB_RECURSE configure_test_SRCS
    ${PROJECT_SOURCE_DIR}/csrc/configure/*test.cpp
    ${PROJECT_SOURCE_DIR}/tests/test.cpp)
  list(FILTER configure_test_SRCS EXCLUDE REGEX ".*environment_test.cpp")
  message(STATUS "configure_test_SRCS: ${configure_test_SRCS}")
  # cpp_test(environment_test SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/environment_test.cpp DEPS configure)
endif()
