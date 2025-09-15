# Copyright 2025 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

file(GLOB_RECURSE executor_SRCS
	${PROJECT_SOURCE_DIR}/csrc/executor/*.cpp)
list(FILTER executor_SRCS EXCLUDE REGEX ".*test.cpp")
message(STATUS "executor_SRCS: ${executor_SRCS}")

add_library(executor STATIC ${executor_SRCS})

# for test
# file(GLOB_RECURSE executor_test_SRCS
#   ${PROJECT_SOURCE_DIR}/csrc/executor/*test.cpp)
# 
# message(STATUS "runtime_test_SRCS: ${runtime_test_SRCS}")
# cpp_test(executor_test SRCS ${executor_test_SRCS} DEPS executor)
