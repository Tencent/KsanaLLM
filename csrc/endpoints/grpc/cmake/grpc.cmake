# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
# Builds gRPC (with its bundled protobuf / abseil / re2 / c-ares) as static,
# position-independent, hidden-visibility archives in a private install prefix.
# The archives are linked only into libgrpc_endpoint.so, so this gRPC/protobuf
# never meets the protobuf 3.15 used by KsanaLLM (opentelemetry / trpc) or the
# one bundled with torch: no global include directories, no imported targets,
# and only the factory and ABI version exported from the plugin.
#
# The build runs once at configure time (stamp-guarded) because the archive
# list must be known when the plugin target is generated.
#
# Source selection (the GPU build hosts usually have no github access):
#   -DKSANA_GRPC_SOURCE_DIR=/path/grpc-1.68.2   local tree incl. submodules
#       third_party/{abseil-cpp,protobuf,re2,cares/cares}; e.g. extracted from a
#       tarball made on a machine with internet access:
#         git clone -b v1.68.2 --depth 1 https://github.com/grpc/grpc grpc-1.68.2
#         cd grpc-1.68.2 && git submodule update --init --depth 1 third_party/abseil-cpp \
#             third_party/protobuf third_party/re2 third_party/cares/cares
#         cd .. && tar --exclude=.git -czf grpc-1.68.2-src.tar.gz grpc-1.68.2
#   -DFETCHCONTENT_SOURCE_DIR_KSANA_GRPC=/path/grpc-1.68.2   same, FetchContent style
#   (neither)  clone KSANA_GRPC_GIT_REPOSITORY @ KSANA_GRPC_GIT_TAG with submodules.

include(FetchContent)

set(KSANA_GRPC_SOURCE_DIR "" CACHE PATH "Local gRPC source tree (with submodules) for the KRTP gRPC endpoint")
set(KSANA_GRPC_GIT_REPOSITORY "https://github.com/grpc/grpc.git" CACHE STRING "gRPC repository")
set(KSANA_GRPC_GIT_TAG "v1.68.2" CACHE STRING "gRPC tag")
set(KSANA_GRPC_INSTALL_DIR "${CMAKE_BINARY_DIR}/third_party/grpc_install" CACHE PATH "Private gRPC install prefix")
# Default: the host's logical cores, capped at 32 (gRPC/protobuf/abseil TUs are
# memory hungry); override with -DKSANA_GRPC_BUILD_JOBS=N.
cmake_host_system_information(RESULT _ksana_grpc_cores QUERY NUMBER_OF_LOGICAL_CORES)
if(NOT _ksana_grpc_cores OR _ksana_grpc_cores LESS 1)
  set(_ksana_grpc_cores 4)
elseif(_ksana_grpc_cores GREATER 32)
  set(_ksana_grpc_cores 32)
endif()
set(KSANA_GRPC_BUILD_JOBS "${_ksana_grpc_cores}" CACHE STRING "Parallel jobs for the configure-time gRPC build")

if(NOT KSANA_GRPC_SOURCE_DIR AND FETCHCONTENT_SOURCE_DIR_KSANA_GRPC)
  set(KSANA_GRPC_SOURCE_DIR "${FETCHCONTENT_SOURCE_DIR_KSANA_GRPC}")
endif()
if(NOT KSANA_GRPC_SOURCE_DIR)
  FetchContent_Declare(ksana_grpc
    GIT_REPOSITORY ${KSANA_GRPC_GIT_REPOSITORY}
    GIT_TAG        ${KSANA_GRPC_GIT_TAG}
    GIT_SHALLOW    TRUE
    GIT_SUBMODULES third_party/abseil-cpp third_party/protobuf third_party/re2 third_party/cares/cares
    SOURCE_DIR     ${THIRD_PARTY_PATH}/grpc-src)
  FetchContent_GetProperties(ksana_grpc)
  if(NOT ksana_grpc_POPULATED)
    FetchContent_Populate(ksana_grpc)
  endif()
  set(KSANA_GRPC_SOURCE_DIR "${ksana_grpc_SOURCE_DIR}")
endif()
if(NOT EXISTS "${KSANA_GRPC_SOURCE_DIR}/CMakeLists.txt" OR
   NOT EXISTS "${KSANA_GRPC_SOURCE_DIR}/third_party/protobuf/CMakeLists.txt" OR
   NOT EXISTS "${KSANA_GRPC_SOURCE_DIR}/third_party/abseil-cpp/CMakeLists.txt")
  message(FATAL_ERROR "KSANA_GRPC_SOURCE_DIR=${KSANA_GRPC_SOURCE_DIR} is not a gRPC tree with submodules")
endif()

if("${USE_CXX11_ABI}" STREQUAL "True")
  set(_ksana_grpc_abi 1)
else()
  set(_ksana_grpc_abi 0)
endif()
set(_ksana_grpc_cxx_flags "-fvisibility=hidden -fvisibility-inlines-hidden -D_GLIBCXX_USE_CXX11_ABI=${_ksana_grpc_abi} -w")
set(_ksana_grpc_c_flags "-fvisibility=hidden -w")
set(_ksana_grpc_args
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_INSTALL_PREFIX=${KSANA_GRPC_INSTALL_DIR}
  -DCMAKE_INSTALL_LIBDIR=lib
  -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
  -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
  -DCMAKE_CXX_STANDARD=17
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  -DBUILD_SHARED_LIBS=OFF
  "-DCMAKE_C_FLAGS=${_ksana_grpc_c_flags}"
  "-DCMAKE_CXX_FLAGS=${_ksana_grpc_cxx_flags}"
  -DgRPC_INSTALL=ON
  -DgRPC_BUILD_TESTS=OFF
  -DgRPC_BUILD_CODEGEN=ON
  -DgRPC_BUILD_GRPC_CPP_PLUGIN=ON
  -DgRPC_BUILD_GRPC_CSHARP_PLUGIN=OFF
  -DgRPC_BUILD_GRPC_NODE_PLUGIN=OFF
  -DgRPC_BUILD_GRPC_OBJECTIVE_C_PLUGIN=OFF
  -DgRPC_BUILD_GRPC_PHP_PLUGIN=OFF
  -DgRPC_BUILD_GRPC_PYTHON_PLUGIN=OFF
  -DgRPC_BUILD_GRPC_RUBY_PLUGIN=OFF
  -DgRPC_BUILD_GRPCPP_OTEL_PLUGIN=OFF
  -DgRPC_DOWNLOAD_ARCHIVES=OFF
  -DgRPC_USE_SYSTEMD=OFF
  -DgRPC_ABSL_PROVIDER=module
  -DgRPC_PROTOBUF_PROVIDER=module
  -DgRPC_RE2_PROVIDER=module
  -DgRPC_CARES_PROVIDER=module
  -DgRPC_ZLIB_PROVIDER=package
  -DgRPC_SSL_PROVIDER=package
  -Dprotobuf_BUILD_TESTS=OFF
  -Dprotobuf_INSTALL=ON
  -Dprotobuf_WITH_ZLIB=OFF
  -Dutf8_range_ENABLE_INSTALL=ON
  -DABSL_PROPAGATE_CXX_STD=ON
  -DABSL_ENABLE_INSTALL=ON
  -DRE2_BUILD_TESTING=OFF
  -DCARES_STATIC=ON
  -DCARES_SHARED=OFF
  -DCARES_BUILD_TOOLS=OFF)

# Same toolchain as the main build (cross / DCU toolchains, custom make program).
if(CMAKE_TOOLCHAIN_FILE)
  list(APPEND _ksana_grpc_args "-DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}")
endif()
if(CMAKE_MAKE_PROGRAM)
  list(APPEND _ksana_grpc_args "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}")
endif()
if(CMAKE_SYSROOT)
  list(APPEND _ksana_grpc_args "-DCMAKE_SYSROOT=${CMAKE_SYSROOT}")
endif()

string(MD5 _ksana_grpc_key "${KSANA_GRPC_SOURCE_DIR};${KSANA_GRPC_GIT_TAG};${_ksana_grpc_args}")
set(_ksana_grpc_stamp "${KSANA_GRPC_INSTALL_DIR}/.ksana_grpc_${_ksana_grpc_key}")
if(NOT EXISTS "${_ksana_grpc_stamp}")
  set(_ksana_grpc_build "${CMAKE_BINARY_DIR}/third_party/grpc_build")
  message(STATUS "Building gRPC from ${KSANA_GRPC_SOURCE_DIR} into ${KSANA_GRPC_INSTALL_DIR} (one-off, several minutes)")
  file(REMOVE_RECURSE "${_ksana_grpc_build}" "${KSANA_GRPC_INSTALL_DIR}")
  execute_process(
    COMMAND ${CMAKE_COMMAND} -S ${KSANA_GRPC_SOURCE_DIR} -B ${_ksana_grpc_build} -G ${CMAKE_GENERATOR} ${_ksana_grpc_args}
    OUTPUT_FILE "${CMAKE_BINARY_DIR}/third_party/grpc_configure.log"
    ERROR_FILE "${CMAKE_BINARY_DIR}/third_party/grpc_configure.log"
    RESULT_VARIABLE _ksana_grpc_result)
  if(NOT _ksana_grpc_result EQUAL 0)
    message(FATAL_ERROR "gRPC configure failed, see ${CMAKE_BINARY_DIR}/third_party/grpc_configure.log")
  endif()
  execute_process(
    COMMAND ${CMAKE_COMMAND} --build ${_ksana_grpc_build} --config Release --target install -j ${KSANA_GRPC_BUILD_JOBS}
    OUTPUT_FILE "${CMAKE_BINARY_DIR}/third_party/grpc_build.log"
    ERROR_FILE "${CMAKE_BINARY_DIR}/third_party/grpc_build.log"
    RESULT_VARIABLE _ksana_grpc_result)
  if(NOT _ksana_grpc_result EQUAL 0)
    message(FATAL_ERROR "gRPC build failed, see ${CMAKE_BINARY_DIR}/third_party/grpc_build.log")
  endif()
  file(WRITE "${_ksana_grpc_stamp}" "${KSANA_GRPC_SOURCE_DIR}\n")
endif()

set(KSANA_GRPC_INCLUDE_DIR "${KSANA_GRPC_INSTALL_DIR}/include")
set(KSANA_GRPC_PROTOC "${KSANA_GRPC_INSTALL_DIR}/bin/protoc")
set(KSANA_GRPC_CPP_PLUGIN "${KSANA_GRPC_INSTALL_DIR}/bin/grpc_cpp_plugin")
# The insecure gRPC flavour: no OpenSSL dependency in the plugin. Linked as one
# group so archive order does not matter; only referenced objects are pulled in.
file(GLOB _ksana_grpc_absl "${KSANA_GRPC_INSTALL_DIR}/lib/libabsl_*.a")
file(GLOB _ksana_grpc_upb "${KSANA_GRPC_INSTALL_DIR}/lib/libupb*.a")
file(GLOB _ksana_grpc_utf8 "${KSANA_GRPC_INSTALL_DIR}/lib/libutf8_*.a")
set(KSANA_GRPC_STATIC_LIBS
  ${KSANA_GRPC_INSTALL_DIR}/lib/libgrpc++_unsecure.a
  ${KSANA_GRPC_INSTALL_DIR}/lib/libgrpc_unsecure.a
  ${KSANA_GRPC_INSTALL_DIR}/lib/libgpr.a
  ${KSANA_GRPC_INSTALL_DIR}/lib/libaddress_sorting.a
  ${KSANA_GRPC_INSTALL_DIR}/lib/libcares.a
  ${KSANA_GRPC_INSTALL_DIR}/lib/libre2.a
  ${KSANA_GRPC_INSTALL_DIR}/lib/libprotobuf.a
  ${_ksana_grpc_upb}
  ${_ksana_grpc_utf8}
  ${_ksana_grpc_absl})
foreach(_lib ${KSANA_GRPC_STATIC_LIBS})
  if(NOT EXISTS "${_lib}")
    message(FATAL_ERROR "gRPC archive ${_lib} is missing; remove ${KSANA_GRPC_INSTALL_DIR} and reconfigure")
  endif()
endforeach()
set(KSANA_GRPC_LINK_LIBS -Wl,--start-group ${KSANA_GRPC_STATIC_LIBS} -Wl,--end-group z pthread dl rt)
message(STATUS "KRTP gRPC endpoint uses gRPC ${KSANA_GRPC_GIT_TAG} from ${KSANA_GRPC_INSTALL_DIR}")
