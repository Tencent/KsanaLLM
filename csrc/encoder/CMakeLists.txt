# Copyright 2026 Tencent Inc. All rights reserved.
# 客户端核心保持 C++17，仅依赖 libzmq 和 loguru，不依赖 Torch、Python、CUDA 或 TENT SDK。
add_library(encoder_client STATIC encoder_client.cpp output_buffer_pool.cpp)
set_target_properties(encoder_client PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_include_directories(encoder_client PUBLIC "${PROJECT_SOURCE_DIR}/csrc" "${NLOHMANN_JSON_INCLUDE_DIR}/single_include")
target_link_libraries(encoder_client PUBLIC cppzmq PRIVATE loguru)
if(WITH_ENCODER_TENT)
  add_library(encoder_tent_wrapper STATIC encoder_tent_wrapper.cpp)
  set_target_properties(encoder_tent_wrapper PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  target_include_directories(encoder_tent_wrapper PRIVATE "${PROJECT_SOURCE_DIR}/csrc")
  target_link_libraries(encoder_tent_wrapper PRIVATE mooncake_tent_embedded)
  target_link_libraries(encoder_client PRIVATE encoder_tent_wrapper)
else()
  target_sources(encoder_client PRIVATE encoder_tent_wrapper_stub.cpp)
endif()

# 客户端测试替换 TENT 接收器，不链接生产 SDK；核心源码仍按 WITH_TESTING 采集覆盖率。
if(WITH_TESTING)
  add_executable(encoder_client_test encoder_client_test.cpp encoder_client.cpp output_buffer_pool.cpp)
  set_target_properties(encoder_client_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  target_include_directories(encoder_client_test PRIVATE
    "${PROJECT_SOURCE_DIR}/csrc" "${NLOHMANN_JSON_INCLUDE_DIR}/single_include")
  target_link_libraries(encoder_client_test PRIVATE cppzmq loguru gtest_main gtest)
  add_test(NAME encoder_client_test COMMAND encoder_client_test)
  set_tests_properties(encoder_client_test PROPERTIES TIMEOUT 120)
endif()
