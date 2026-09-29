# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================

# Header-only ABI: PdV2ConnectorInterface / PdV2ConnectorConfig / pd_v2_types.
add_library(pd_v2_public INTERFACE)
target_include_directories(pd_v2_public INTERFACE
    ${PROJECT_SOURCE_DIR}/csrc
)
target_link_libraries(pd_v2_public INTERFACE utils)

if(WITH_STANDALONE_TEST)
  # The checksum probe body only exists under ENABLE_CUDA (the TU itself is
  # guarded), so register the test only where cudart is available.
  if(WITH_CUDA)
    cpp_test(pd_v2_device_checksum_test
        SRCS ${CMAKE_CURRENT_SOURCE_DIR}/pd_v2_device_checksum_test.cpp
        DEPS pd_v2_public utils
        LIBS cudart)
    if(TARGET pd_v2_device_checksum_test)
      target_include_directories(pd_v2_device_checksum_test PRIVATE ${PROJECT_SOURCE_DIR}/csrc)
    endif()
  endif()
endif()
