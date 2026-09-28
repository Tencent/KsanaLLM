# Copyright 2025 Tencent Inc.  All rights reserved.
#
# ==============================================================================

include(FetchContent)

# Fetch xgrammar
set(XGRAMMAR_SOURCE_DIR ${THIRD_PARTY_PATH}/xgrammar)
FetchContent_Declare(xgrammar
    GIT_REPOSITORY https://github.com/mlc-ai/xgrammar.git
    # TODO(winminkong): v0.2.5 ships no structural-tag template for DeepSeek-V4.1's
    # spaced DSML names, so `deepseek_v41` runs unconstrained generation plus post-hoc
    # parsing. Upstream now registers "deepseek_v4_1", which shares the "deepseek_v4"
    # builder behind a `v4_1` flag and emits exactly those spaced tags. Bump this tag,
    # then set DeepSeekV41ToolParser.structural_tag_model to "deepseek_v4_1" (see
    # python/openaiapi/tool_parsers/deepseekv41_tool_parser.py) to restore constrained
    # tool calls. Check that openaiapi/_xgrammar still finds the three upstream modules
    # it loads by path.
    GIT_TAG v0.2.5
    GIT_SHALLOW TRUE
    SOURCE_DIR ${XGRAMMAR_SOURCE_DIR}
)
FetchContent_Populate(xgrammar)

# Fetch dlpack
set(DLPACK_INCLUDE_DIR ${THIRD_PARTY_PATH}/install/dlpack)
FetchContent_Populate(dlpack
    GIT_REPOSITORY https://github.com/dmlc/dlpack.git
    GIT_TAG v1.1
    GIT_SHALLOW TRUE
    SOURCE_DIR ${DLPACK_INCLUDE_DIR}
)

# Use picojson from xgrammar's 3rdparty directory
set(PICOJSON_INCLUDE_DIR ${XGRAMMAR_SOURCE_DIR}/3rdparty/picojson)

# Collect core source files from xgrammar
file(GLOB XGRAMMAR_SOURCES 
    "${XGRAMMAR_SOURCE_DIR}/cpp/*.cc"
    "${XGRAMMAR_SOURCE_DIR}/cpp/support/*.cc"
)

# Create static library
add_library(xgrammar STATIC ${XGRAMMAR_SOURCES})

# Set include directories
target_include_directories(xgrammar PUBLIC
    ${XGRAMMAR_SOURCE_DIR}/include
    ${DLPACK_INCLUDE_DIR}/include
)

# Private include directories for internal headers
target_include_directories(xgrammar PRIVATE
    ${XGRAMMAR_SOURCE_DIR}/cpp
    ${PICOJSON_INCLUDE_DIR}
)

target_compile_definitions(xgrammar PUBLIC XGRAMMAR_ENABLE_CPPTRACE=0)

if(DEFINED PYBIND11_INCLUDE_DIR OR TARGET pybind11::module)
    target_compile_definitions(xgrammar PUBLIC PYBIND11_NO_ASSERT_GIL_HELD_INCREF_DECREF)
endif()

# Create alias for easier consumption
add_library(xgrammar::xgrammar ALIAS xgrammar)

# Add include directories globally (following the pattern of other libraries like fmt and nlohmann_json)
include_directories(${XGRAMMAR_SOURCE_DIR}/include)
include_directories(${DLPACK_INCLUDE_DIR}/include)
