# Copyright 2025 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

# Top-level configure cpp (exclude platform subdirs and tests).
# Platform-specific env_setup.cpp files live in nvidia/, kunlun/, ascend/,
# zixiao/ subdirs and are compiled conditionally below (same pattern as
# csrc/device/CMakeLists.txt).
file(GLOB_RECURSE configure_SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/*.cpp)
list(FILTER configure_SRCS EXCLUDE REGEX ".*test.cpp")
list(FILTER configure_SRCS EXCLUDE REGEX ".*/nvidia/.*")
list(FILTER configure_SRCS EXCLUDE REGEX ".*/ascend/.*")
list(FILTER configure_SRCS EXCLUDE REGEX ".*/kunlun/.*")
list(FILTER configure_SRCS EXCLUDE REGEX ".*/zixiao/.*")
list(FILTER configure_SRCS EXCLUDE REGEX ".*/hygon/.*")
message(STATUS "configure_SRCS: ${configure_SRCS}")

# Platform-specific env_setup sources.
# Only one platform is active at a time (WITH_CUDA / WITH_KUNLUN / WITH_ACL / WITH_TOPS).
set(configure_nvidia_SRCS "")
if(WITH_CUDA)
  file(GLOB configure_nvidia_SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/nvidia/*.cpp)
  list(FILTER configure_nvidia_SRCS EXCLUDE REGEX ".*test.cpp")
endif()
set(configure_hygon_SRCS "")
if(WITH_DCU)
  file(GLOB configure_hygon_SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/hygon/*.cpp)
  list(FILTER configure_hygon_SRCS EXCLUDE REGEX ".*test.cpp")
endif()

set(configure_ascend_SRCS "")
if(WITH_ACL)
  file(GLOB configure_ascend_SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/ascend/*.cpp)
  list(FILTER configure_ascend_SRCS EXCLUDE REGEX ".*test.cpp")
endif()

set(configure_kunlun_SRCS "")
if(WITH_KUNLUN)
  file(GLOB configure_kunlun_SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/kunlun/*.cpp)
  list(FILTER configure_kunlun_SRCS EXCLUDE REGEX ".*test.cpp")
endif()

set(configure_zixiao_SRCS "")
if(WITH_TOPS)
  file(GLOB configure_zixiao_SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/zixiao/*.cpp)
  list(FILTER configure_zixiao_SRCS EXCLUDE REGEX ".*test.cpp")
endif()

add_library(configure STATIC ${configure_SRCS} ${configure_nvidia_SRCS} ${configure_hygon_SRCS} ${configure_ascend_SRCS} ${configure_kunlun_SRCS} ${configure_zixiao_SRCS})
add_dependencies(configure fmt gflags)
# NOTE(fangtang, kunlun-adapt): Boost::dll is gated by WITH_BOOST so that
# configure-only runs (without boost downloaded) can still complete.
set(_configure_boost_libs "")
if(WITH_BOOST)
  set(_configure_boost_libs Boost::dll)
endif()
target_link_libraries(configure PUBLIC
  -lpthread -ldl gflags loguru yaml-cpp profiler absl::base absl::strings re2 ${_configure_boost_libs} xgrammar
)

# for test
if(WITH_STANDALONE_TEST)
  # Only include schedule_config_parser_test for now
  # Other configure tests may have additional dependencies
  set(configure_test_SRCS
    ${PROJECT_SOURCE_DIR}/csrc/configure/schedule_config_parser_test.cpp
    ${PROJECT_SOURCE_DIR}/tests/test.cpp)
  message(STATUS "configure_test_SRCS: ${configure_test_SRCS}")

  cpp_test(schedule_config_parser_test SRCS ${configure_test_SRCS} DEPS configure LIBS yaml-cpp)
  cpp_test(env_setup_test SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/env_setup_test.cpp DEPS configure)
  cpp_test(quant_config_parser_test SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/quant_config_parser_test.cpp DEPS configure models runtime executor LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})

  cpp_test(environment_test SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/environment_test.cpp DEPS configure models runtime executor LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
  cpp_test(global_context_test SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/global_context_test.cpp DEPS configure)
  cpp_test(grpc_endpoint_config_test
    SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/grpc_endpoint_config_test.cpp ${PROJECT_SOURCE_DIR}/tests/test.cpp
    DEPS configure LIBS yaml-cpp)
  # Other tests can be added here with their specific dependencies
endif()
