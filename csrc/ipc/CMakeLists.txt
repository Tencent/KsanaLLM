# Copyright 2025 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

file(GLOB_RECURSE ipc_SRCS
	${PROJECT_SOURCE_DIR}/csrc/ipc/*.cpp
	${PROJECT_SOURCE_DIR}/csrc/ipc/core/*.cpp
	${PROJECT_SOURCE_DIR}/csrc/ipc/functions/*.cpp)
list(FILTER ipc_SRCS EXCLUDE REGEX ".*test.cpp")
message(STATUS "ipc_SRCS: ${ipc_SRCS}")

add_library(ipc STATIC ${ipc_SRCS})

# for test
# file(GLOB_RECURSE ipc_func_test_SRCS
#   ${PROJECT_SOURCE_DIR}/csrc/ipc/core/ipc_func_proxy_test.cpp)
# message(STATUS "ipc_func_test_SRCS: ${ipc_func_test_SRCS}")
# cpp_test(ipc_func_test SRCS ${ipc_func_test_SRCS} DEPS ipc)
# 
# file(GLOB_RECURSE ipc_watchdog_test_SRCS
#   ${PROJECT_SOURCE_DIR}/csrc/ipc/core/ipc_process_watchdog_test.cpp)
# message(STATUS "ipc_watchdog_test_SRCS: ${ipc_watchdog_test_SRCS}")
# cpp_test(ipc_watchdog_test SRCS ${ipc_watchdog_test_SRCS} DEPS ipc)
