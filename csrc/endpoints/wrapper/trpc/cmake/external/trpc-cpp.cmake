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

# trpc 自带的 gflags 若与 KsanaLLM 的 gflags 同时链入，进程启动会报
# "flag 'flagfile' was defined more than once"。这里统一复用 KsanaLLM 的 gflags，
# 并配合 trpc-cpp-gflags.patch 去掉 trpc 自建的那一份（同 hygon 分支）。
# `gflags` 是项目统一入口（cmake/external/gflags.cmake 定义：系统包场景为 INTERFACE
# target，源码编译场景为指向 gflags_static 的 ALIAS），且 csrc/CMakeLists.txt 在
# add_subdirectory(endpoints) 之前就 include 了 external/gflags，因此在本文件执行时
# 一定存在，必须排在判断链最前。其余候选仅作兜底，正常构建不应命中。
# 用 INTERFACE 包装而不是 ALIAS：gflags 本身可能是 ALIAS（源码编译时指向 gflags_static），
# CMake 不允许 ALIAS 指向 ALIAS。
if(TARGET gflags)
  set(_trpc_gflags_real gflags)
elseif(TARGET gflags_shared)
  set(_trpc_gflags_real gflags_shared)
elseif(TARGET gflags_nothreads_static)
  set(_trpc_gflags_real gflags_nothreads_static)
elseif(TARGET gflags_nothreads_shared)
  set(_trpc_gflags_real gflags_nothreads_shared)
endif()
if(_trpc_gflags_real)
  add_library(trpc_gflags INTERFACE)
  target_link_libraries(trpc_gflags INTERFACE ${_trpc_gflags_real})
else()
  # trpc-cpp-gflags.patch removes trpc's own gflags, so the trpc_gflags target must exist
  # before add_subdirectory(trpc); otherwise configure fails deep inside trpc with an
  # obscure "non-existent target" error. Fail early with an actionable message instead.
  message(FATAL_ERROR
    "trpc-cpp.cmake: none of gflags/gflags_shared/gflags_nothreads_static/gflags_nothreads_shared "
    "exists, but trpc-cpp-gflags.patch removes trpc's own gflags. "
    "Include external/gflags (cmake/external/gflags.cmake) before including this file.")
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

FetchContent_GetProperties(trpc_cpp)

if(NOT trpc_cpp_POPULATED)
  FetchContent_Populate(trpc_cpp)

  set(TRPC_BUILD_WITH_CPP_20 OFF)
  set(TRPC_BUILD_WITH_NAME_POLARIS ON)
  set(TRPC_BUILD_WITH_METRICS_007 ON)
  execute_process(COMMAND
    sh -c "git diff --quiet && git apply ${CMAKE_CURRENT_SOURCE_DIR}/cmake/external/trpc-cpp.patch"
    WORKING_DIRECTORY ${trpc_cpp_SOURCE_DIR})
  execute_process(COMMAND
    sh -c "grep -rl 'add_definitions(-std=c++17)' ./ | xargs sed -i '/add_definitions(-std=c++17)/d'"
    WORKING_DIRECTORY ${trpc_cpp_SOURCE_DIR}/cmake)

  # NOTE(karlluo): trpc v0.19.5 has error in C++20, for close it under NPU environment.
  execute_process(COMMAND
    sh -c "grep -rl 'set(TRPC_BUILD_WITH_CPP20 ON)' ./ | xargs sed -i '/set(TRPC_BUILD_WITH_CPP20 ON)/d'"
    WORKING_DIRECTORY ${trpc_cpp_SOURCE_DIR})

  # 去掉 trpc 自建 gflags，改用上面的 trpc_gflags 包装 target。
  # 先用 reverse --check 静默探测是否已应用（已 populate 的源码树跳过）；
  # 未应用则直接 git apply，失败时保留 git 输出的不匹配 hunk 诊断并报错。
  # 注意：不使用 COMMAND_ERROR_IS_FATAL（需要 CMake >= 3.19，本项目最低声明 3.13）。
  set(TRPC_GFLAGS_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/cmake/external/trpc-cpp-gflags.patch)
  execute_process(
    COMMAND git apply --reverse --check ${TRPC_GFLAGS_PATCH}
    WORKING_DIRECTORY ${trpc_cpp_SOURCE_DIR}
    RESULT_VARIABLE _trpc_gflags_patch_state
    OUTPUT_QUIET ERROR_QUIET)
  if(NOT _trpc_gflags_patch_state EQUAL 0)
    # Not applied yet. Do not redirect the output: on failure git prints which hunks
    # mismatched, which is the key diagnostic when the trpc-cpp version is bumped.
    execute_process(
      COMMAND git apply ${TRPC_GFLAGS_PATCH}
      WORKING_DIRECTORY ${trpc_cpp_SOURCE_DIR}
      RESULT_VARIABLE _trpc_gflags_patch_ret)
    if(NOT _trpc_gflags_patch_ret EQUAL 0)
      message(FATAL_ERROR
        "Failed to apply ${TRPC_GFLAGS_PATCH} on the trpc-cpp source tree at "
        "${trpc_cpp_SOURCE_DIR} (exit code ${_trpc_gflags_patch_ret}); "
        "see the git output above for the mismatching hunks. "
        "The patch may need an update after a trpc-cpp version bump.")
    endif()
  endif()

  add_subdirectory(${trpc_cpp_SOURCE_DIR} ${trpc_cpp_BINARY_DIR})
endif()

# csrc/ 的 directory-scope include_directories(${PROJECT_SOURCE_DIR}/csrc) 会传给
# FetchContent 进来的 trpc。polaris 写的是 "utils/string_utils.h"，被
# csrc/utils/string_utils.h 挡住后 polaris_selector.cc 报 StringUtils undeclared。
if(TARGET trpc)
  target_include_directories(trpc BEFORE PRIVATE
    ${TRPC_CPP_INSTALL_DIR}/cmake_third_party/polaris_api/polaris)
endif()

message(STATUS "Trpc-cpp source directory: ${trpc_cpp_SOURCE_DIR}")
message(STATUS "Trpc-cpp binary directory: ${trpc_cpp_BINARY_DIR}")

include_directories(${trpc_cpp_SOURCE_DIR})
