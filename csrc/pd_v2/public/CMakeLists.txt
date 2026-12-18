# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================

# Header-only ABI: PdV2ConnectorInterface / PdV2ConnectorConfig / pd_v2_types.
add_library(pd_v2_public INTERFACE)
target_include_directories(pd_v2_public INTERFACE
    ${PROJECT_SOURCE_DIR}/csrc
)
target_link_libraries(pd_v2_public INTERFACE utils)

if(WITH_STANDALONE_TEST AND (WITH_CUDA OR WITH_KUNLUN))
  # The real device checksum uses cudart; Kunlun exercises the fallback contract.
  set(_pd_v2_checksum_libs "")
  if(WITH_CUDA)
    set(_pd_v2_checksum_libs cudart)
  endif()
  cpp_test(pd_v2_device_checksum_test
      SRCS ${CMAKE_CURRENT_SOURCE_DIR}/pd_v2_device_checksum_test.cpp
      DEPS pd_v2_public utils
      LIBS ${_pd_v2_checksum_libs})
endif()
