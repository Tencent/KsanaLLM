#Copyright 2024 Tencent Inc.All rights reserved.
#
#== == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==

#Source files for the connector library

set(CONNECTOR_SRCS, "")
#先收集所有的源文件，稍后再过滤
file(GLOB_RECURSE ALL_CONNECTOR_SRCS ${PROJECT_SOURCE_DIR}/src/ksana_llm/connector/*.cpp)
list(FILTER ALL_CONNECTOR_SRCS EXCLUDE REGEX ".*test.cpp")

# 将源文件分为 NCCL 相关和非 NCCL 相关两部分
set(NCCL_CONNECTOR_SRCS "")
set(CONNECTOR_SRCS "")
foreach(SRC ${ALL_CONNECTOR_SRCS})
  if(SRC MATCHES "nccl_communicator.cpp")
    list(APPEND NCCL_CONNECTOR_SRCS ${SRC})
  else()
    list(APPEND CONNECTOR_SRCS ${SRC})
  endif()
endforeach()

# 头文件处理
set(CONNECTOR_HDRS, "")
file(GLOB_RECURSE ALL_CONNECTOR_HDRS ${PROJECT_SOURCE_DIR}/src/ksana_llm/connector/*.h)
list(FILTER ALL_CONNECTOR_HDRS EXCLUDE REGEX ".*test.h")

# 将头文件分为 NCCL 相关和非 NCCL 相关两部分
set(NCCL_CONNECTOR_HDRS "")
set(CONNECTOR_HDRS "")
foreach(HDR ${ALL_CONNECTOR_HDRS})
  if(HDR MATCHES "nccl_communicator.h")
    list(APPEND NCCL_CONNECTOR_HDRS ${HDR})
  else()
    list(APPEND CONNECTOR_HDRS ${HDR})
  endif()
endforeach()

# 只有在 WITH_CUDA 开启时才包含 NCCL 相关文件
if(WITH_CUDA)
  message(STATUS "CUDA enabled, including NCCL communicator files")
  list(APPEND CONNECTOR_SRCS ${NCCL_CONNECTOR_SRCS})
  list(APPEND CONNECTOR_HDRS ${NCCL_CONNECTOR_HDRS})
else()
  message(STATUS "CUDA not enabled, excluding NCCL communicator files")
endif()

message(STATUS "CONNECTOR_SRCS: ${CONNECTOR_SRCS}")

# Create the connector library
add_library(connector STATIC ${CONNECTOR_SRCS})

# Set up include directories
target_include_directories(connector PUBLIC
    ${PROJECT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# Link dependencies - 只在 WITH_CUDA 开启时链接 NCCL 库
target_link_libraries(connector PUBLIC
    utils
    loguru
)

if(WITH_CUDA)
    target_link_libraries(connector PUBLIC ${NCCL_LIBRARIES})
endif()

target_link_libraries(connector PUBLIC ${CURL_LIBRARIES})

# Add testing if enabled
if(WITH_TESTING)
    # Test sources
    set(TEST_SRCS, "")
    file(GLOB_RECURSE TEST_SRCS ${PROJECT_SOURCE_DIR}/src/ksana_llm/connector/*test.cpp)

    # 过滤测试文件，只在 WITH_CUDA 开启的情况下包含 nccl 相关测试
    set(NCCL_TEST_SRCS "")
    set(NON_NCCL_TEST_SRCS "")
    foreach(TEST_FILE ${TEST_SRCS})
      if(TEST_FILE MATCHES "nccl_communicator_test.cpp")
        list(APPEND NCCL_TEST_SRCS ${TEST_FILE})
      else()
        list(APPEND NON_NCCL_TEST_SRCS ${TEST_FILE})
      endif()
    endforeach()

    # 只有在 WITH_CUDA 开启时才包含 NCCL 相关测试文件
    if(WITH_CUDA)
      list(APPEND NON_NCCL_TEST_SRCS ${NCCL_TEST_SRCS})
    endif()

    # Create connector_test executable
    add_executable(connector_test ${NON_NCCL_TEST_SRCS})

    # Set the output directory for the test executable
    set_target_properties(connector_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    # Link with connector library and test libraries
    target_link_libraries(connector_test
        connector
        gtest
        gtest_main
        gmock
        ${CURL_LIBRARIES}
    )

    # 只在 WITH_CUDA 开启时链接 NCCL 库
    if(WITH_CUDA)
        target_link_libraries(connector_test ${NCCL_LIBRARIES})
    endif()

    # Add connector_test to the list of tests
    add_test(NAME connector_test COMMAND connector_test)
endif()