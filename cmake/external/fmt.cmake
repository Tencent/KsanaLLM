# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================

include(FetchContent)

set(FMT_INSTALL_DIR ${THIRD_PARTY_PATH}/install/fmt)

if(NOT DEFINED FMT_GIT_TAG)
    set(FMT_GIT_TAG 9.1.0)
endif()
set(FMT_GIT_URL  https://github.com/fmtlib/fmt/archive/${FMT_GIT_TAG}.tar.gz)

FetchContent_Declare(
    fmt
    URL        ${FMT_GIT_URL}
    SOURCE_DIR ${FMT_INSTALL_DIR}
)

FetchContent_GetProperties(fmt)
if(NOT fmt_POPULATED)
    FetchContent_Populate(fmt)

    add_subdirectory(${fmt_SOURCE_DIR} ${fmt_BINARY_DIR})
endif()

message(STATUS "Fmt source directory: ${fmt_SOURCE_DIR}")
message(STATUS "Fmt binary directory: ${fmt_BINARY_DIR}")

# Use BEFORE to ensure the project's own fmt (9.1.0) takes priority over the fmt
# headers bundled inside torch/include.
include_directories(BEFORE ${fmt_SOURCE_DIR}/include)
