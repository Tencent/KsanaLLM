# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
# libgrpc_endpoint.so: request plane (ksana.engine.KsanaEngine) on gRPC.
#
#   grpc_endpoint_core     gRPC/protobuf facing code. Compiled with
#                          ONLY the private gRPC include dir (no KsanaLLM/torch
#                          include paths, so no protobuf 3.15 / torch headers).
#   grpc_endpoint_adapter  KsanaLLM facing code (LocalEndpoint, Request, config);
#                          never includes gRPC/protobuf headers.
#   grpc_endpoint          the dlopen'd plugin: both + static gRPC archives,
#                          -fvisibility=hidden, --exclude-libs,ALL and a version
#                          script exporting the factory and ABI version.
cmake_minimum_required(VERSION 3.13)

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(grpc)

set(_grpc_ep_gen_dir ${CMAKE_CURRENT_BINARY_DIR}/gen)
file(MAKE_DIRECTORY ${_grpc_ep_gen_dir})
set(_grpc_ep_proto ${CMAKE_CURRENT_SOURCE_DIR}/proto/ksana_engine.proto)
set(_grpc_ep_proto_srcs
  ${_grpc_ep_gen_dir}/ksana_engine.pb.cc
  ${_grpc_ep_gen_dir}/ksana_engine.pb.h
  ${_grpc_ep_gen_dir}/ksana_engine.grpc.pb.cc
  ${_grpc_ep_gen_dir}/ksana_engine.grpc.pb.h)
add_custom_command(
  OUTPUT ${_grpc_ep_proto_srcs}
  COMMAND ${KSANA_GRPC_PROTOC}
    --proto_path=${CMAKE_CURRENT_SOURCE_DIR}/proto
    --cpp_out=${_grpc_ep_gen_dir}
    --grpc_out=${_grpc_ep_gen_dir}
    --plugin=protoc-gen-grpc=${KSANA_GRPC_CPP_PLUGIN}
    ${_grpc_ep_proto}
  DEPENDS ${_grpc_ep_proto}
  COMMENT "Generating ksana.engine gRPC sources from ksana_engine.proto")

# Explicit include list (replaces the directory-level KsanaLLM include paths).
set(_grpc_ep_core_includes ${KSANA_GRPC_INCLUDE_DIR} ${_grpc_ep_gen_dir} ${PROJECT_SOURCE_DIR}/csrc)

add_library(grpc_endpoint_core STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/grpc_server.cpp
  ${_grpc_ep_gen_dir}/ksana_engine.pb.cc
  ${_grpc_ep_gen_dir}/ksana_engine.grpc.pb.cc)
set_target_properties(grpc_endpoint_core PROPERTIES
  INCLUDE_DIRECTORIES "${_grpc_ep_core_includes}"
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
target_compile_options(grpc_endpoint_core PRIVATE -Wno-unused-parameter)

add_library(grpc_endpoint_adapter OBJECT
  ${CMAKE_CURRENT_SOURCE_DIR}/ksana_engine_port.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/grpc_endpoint.cpp)
set_target_properties(grpc_endpoint_adapter PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
# Header-only usage of KsanaLLM dependencies; their libraries are NOT linked
# into the plugin (all KsanaLLM symbols resolve against libtorch_serving.so).
foreach(_dep endpoints utils loguru)
  if(TARGET ${_dep})
    target_include_directories(grpc_endpoint_adapter PRIVATE $<TARGET_PROPERTY:${_dep},INTERFACE_INCLUDE_DIRECTORIES>)
    target_compile_definitions(grpc_endpoint_adapter PRIVATE $<TARGET_PROPERTY:${_dep},INTERFACE_COMPILE_DEFINITIONS>)
  endif()
endforeach()
add_dependencies(grpc_endpoint_adapter endpoints)

add_library(grpc_endpoint SHARED $<TARGET_OBJECTS:grpc_endpoint_adapter>)
target_link_libraries(grpc_endpoint PRIVATE grpc_endpoint_core ${KSANA_GRPC_LINK_LIBS})
set_target_properties(grpc_endpoint PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/exports.map)
target_link_options(grpc_endpoint PRIVATE
  -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map
  -Wl,--exclude-libs,ALL
  -Wl,--as-needed)

# Tests link the core directly (never libtorch_serving.so, whose protobuf must
# not meet the bundled one in one executable), which is why the repository's
# cpp_test() helper (it links torch_serving) is not used. add_test is collected
# because the top-level CMakeLists.txt calls enable_testing() under WITH_TESTING.
if(WITH_TESTING)
  add_executable(grpc_server_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/grpc_server_test.cpp)
  set_target_properties(grpc_server_test PROPERTIES
    INCLUDE_DIRECTORIES "${_grpc_ep_core_includes};$<TARGET_PROPERTY:gtest,INTERFACE_INCLUDE_DIRECTORIES>")
  target_link_libraries(grpc_server_test PRIVATE grpc_endpoint_core ${KSANA_GRPC_LINK_LIBS} gtest_main gtest)
  add_test(NAME grpc_server_test COMMAND grpc_server_test)
endif()
