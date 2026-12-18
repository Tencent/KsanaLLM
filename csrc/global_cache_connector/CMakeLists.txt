# Copyright 2026 Tencent Inc. All rights reserved.
#
# ==============================================================================

# ---------- 源文件收集 ----------
file(GLOB GLOBAL_CACHE_CONNECTOR_SRCS *.cpp)
list(FILTER GLOBAL_CACHE_CONNECTOR_SRCS EXCLUDE REGEX ".*test.cpp")
list(FILTER GLOBAL_CACHE_CONNECTOR_SRCS EXCLUDE REGEX ".*test_connector.cpp")
list(FILTER GLOBAL_CACHE_CONNECTOR_SRCS EXCLUDE REGEX ".*bench_connector.cpp")
list(FILTER GLOBAL_CACHE_CONNECTOR_SRCS EXCLUDE REGEX ".*budget_calib.cpp")
list(FILTER GLOBAL_CACHE_CONNECTOR_SRCS EXCLUDE REGEX ".*main.cpp")
# mooncake_connector.cpp 不再编入基础库，改为独立插件 .so
list(FILTER GLOBAL_CACHE_CONNECTOR_SRCS EXCLUDE REGEX ".*mooncake_connector.cpp")
# 熔断器由 utils 库统一编译（供 batch_scheduler/executor 共用），这里排除避免重复定义。
list(FILTER GLOBAL_CACHE_CONNECTOR_SRCS EXCLUDE REGEX ".*global_cache_circuit_breaker.cpp")

file(GLOB GLOBAL_CACHE_CONNECTOR_HDRS *.h)
list(FILTER GLOBAL_CACHE_CONNECTOR_HDRS EXCLUDE REGEX ".*test.h")

# 引入第三方 mooncake-mock-store（仅提供 mooncake_store 动态库）
add_subdirectory(${PROJECT_SOURCE_DIR}/3rdparty/mooncake-mock-store
                 ${CMAKE_BINARY_DIR}/3rdparty/mooncake-mock-store)

# ========== 基础库: libglobal_cache_connector.so ==========
# 包含 factory + mock connector，不依赖 Mooncake。
# MooncakeConnector 通过 dlopen 按需加载。
add_library(global_cache_connector SHARED
    ${GLOBAL_CACHE_CONNECTOR_SRCS}
    ${PROJECT_SOURCE_DIR}/csrc/utils/logger.cpp
    ${PROJECT_SOURCE_DIR}/csrc/utils/status.cpp
)

set_target_properties(global_cache_connector PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    SOVERSION 1
    BUILD_RPATH "\$ORIGIN;\$ORIGIN/../lib"
    INSTALL_RPATH "\$ORIGIN;\$ORIGIN/../lib"
    INSTALL_RPATH_USE_LINK_PATH OFF
)

target_include_directories(global_cache_connector
    PUBLIC
        ${PROJECT_SOURCE_DIR}/csrc
        ${PROJECT_SOURCE_DIR}/3rdparty/mooncake-mock-store/include
)

target_link_libraries(global_cache_connector
    PRIVATE loguru mooncake_store device dl
)

if(WITH_CUDA)
    target_link_libraries(global_cache_connector PRIVATE -lcudart)
endif()

# ========== Plugin: libmooncake_connector.so ==========
# Built only with USE_MOONCAKE_REAL_STORE=ON; holds the real Mooncake backend
# and is dlopen'd by the factory at runtime. mooncake_store_real and
# MOONCAKE_RUNTIME_SHARED_LIBS come from cmake/external/mooncake.cmake, which
# owns the include dirs, defines, archive list and --whole-archive fence.

if(USE_MOONCAKE_REAL_STORE)
    if(NOT TARGET mooncake_store_real)
        message(FATAL_ERROR
            "USE_MOONCAKE_REAL_STORE=ON but the mooncake_store_real target is "
            "missing. It is provided by cmake/external/mooncake.cmake, which "
            "csrc/CMakeLists.txt includes under the same option — if you are "
            "building this directory standalone, use CMakeLists.standalone.txt "
            "and pass -DMOONCAKE_SOURCE_ROOT / -DMOONCAKE_BUILD_ROOT explicitly.")
    endif()
    message(STATUS "Mooncake real store backend enabled — building libmooncake_connector.so")

    add_library(mooncake_connector SHARED
        ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_connector.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/crc32c.cpp
        ${PROJECT_SOURCE_DIR}/csrc/utils/logger.cpp
        ${PROJECT_SOURCE_DIR}/csrc/utils/status.cpp
    )

    # 仅 $ORIGIN：whl 把 libasio/libloguru 打进同目录，运行时无需 LD_LIBRARY_PATH
    set_target_properties(mooncake_connector PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_STANDARD 20
        BUILD_RPATH "\$ORIGIN;\$ORIGIN/../lib"
        INSTALL_RPATH "\$ORIGIN;\$ORIGIN/../lib"
        INSTALL_RPATH_USE_LINK_PATH OFF
        BUILD_WITH_INSTALL_RPATH TRUE
    )
    # libasio.so / libtent_metrics.so are DT_NEEDED but live in the Mooncake
    # sub-build tree, not $ORIGIN. Stage them next to the plugin (as setup.py
    # does for the whl) so the in-tree dlopen works without LD_LIBRARY_PATH and
    # the RUNPATH stays free of absolute build paths.
    add_custom_command(TARGET mooncake_connector POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${MOONCAKE_RUNTIME_SHARED_LIBS}
                $<TARGET_FILE_DIR:mooncake_connector>
        COMMENT "Staging Mooncake runtime shared libraries next to libmooncake_connector.so")

    target_compile_definitions(mooncake_connector PRIVATE ENABLE_MOONCAKE_REAL_STORE)

    target_include_directories(mooncake_connector PRIVATE
        ${PROJECT_SOURCE_DIR}/csrc
        ${PROJECT_SOURCE_DIR}/3rdparty/mooncake-mock-store/include
    )

    # mooncake_store_real carries the Mooncake include dirs, defines, C++20 and
    # the whole static link line (see cmake/external/mooncake.cmake).
    target_link_libraries(mooncake_connector PRIVATE
        loguru
        device
        mooncake_store_real
    )

    if(WITH_CUDA)
        target_link_libraries(mooncake_connector PRIVATE -lcudart)
    endif()
else()
    message(STATUS "Mooncake real store backend disabled (default)")
endif()

# libcupti.so.11.8 is a versioned NEEDED entry in libtorch_cpu.so pulled in by
# KUNLUN_PYTHON_LIBS; resolve it at link time on Kunlun hosts without CUDA.
set(CUPTI_LIB_DIR "" CACHE PATH "Directory containing libcupti.so.11.8 (nvidia cuda_cupti conda package)")
if(WITH_KUNLUN AND NOT DEFINED _CUPTI_LIB_DIR)
  # libtorch_cpu.so requires libcupti.so.11.8 (versioned SONAME). The file at
  # /usr/local/cuda*/extras/CUPTI has SONAME 11.7 (mismatch). The nvidia conda
  # package has the correct SONAME. No .so symlink exists; search by filename.
  find_file(_CUPTI_LIB_FILE libcupti.so.11.8
    HINTS $ENV{CONDA_PREFIX}/lib/python3.10/site-packages/nvidia/cuda_cupti/lib
          ${CUPTI_LIB_DIR}
    NO_DEFAULT_PATH)
  if(_CUPTI_LIB_FILE)
    get_filename_component(_CUPTI_LIB_DIR "${_CUPTI_LIB_FILE}" DIRECTORY)
  else()
    message(WARNING "libcupti.so.11.8 not found; Kunlun global_cache_bench link may fail. "
                    "Set -DCUPTI_LIB_DIR=<path> or install nvidia-cuda-cupti-cu11 in conda.")
  endif()
endif()

# ---------- Bench 可执行文件 ----------
# The benchmark uses CUDA runtime APIs and is not available on DCU.
if(NOT WITH_DCU)
add_executable(global_cache_bench
    ${CMAKE_CURRENT_SOURCE_DIR}/global_cache_bench_test.cpp
)

target_link_libraries(global_cache_bench PRIVATE
    global_cache_connector
    yaml-cpp
    -lcudart
)
if(WITH_KUNLUN)
    # Kunlun Python 后端符号（xtorch_ops）在 embed 情况下由 executable 链
    target_link_libraries(global_cache_bench PRIVATE ${KUNLUN_PYTHON_LIBS})
    target_link_directories(global_cache_bench PRIVATE ${_CUPTI_LIB_DIR})
endif()

target_include_directories(global_cache_bench PRIVATE
    ${PROJECT_SOURCE_DIR}/csrc
)

if(USE_MOONCAKE_REAL_STORE)
    target_compile_definitions(global_cache_bench PRIVATE
        ENABLE_MOONCAKE_REAL_STORE
    )
endif()

# ---------- 超时预算标定工具 ----------
# 只用于给 budget = fixed + keys*per_key + bytes/bandwidth 提供实测参数，
# 不参与线上部署；用法见 global_cache_budget_calib.cpp 头部注释。
add_executable(global_cache_budget_calib
    ${CMAKE_CURRENT_SOURCE_DIR}/global_cache_budget_calib.cpp
)
target_link_libraries(global_cache_budget_calib PRIVATE
    global_cache_connector
    -lcudart
)
target_include_directories(global_cache_budget_calib PRIVATE
    ${PROJECT_SOURCE_DIR}/csrc
)

endif()

# ---------- 测试 ----------
if(WITH_DCU)
    # The connector suite uses device abstractions; only calibration-tool tests
    # require the CUDA SDK and remain in the original non-DCU target below.
    cpp_test(global_cache_connector_test
        SRCS ${CMAKE_CURRENT_SOURCE_DIR}/global_cache_connector_test.cpp
        DEPS global_cache_connector)
endif()

if(WITH_TESTING AND NOT WITH_DCU)
    file(GLOB GCC_TEST_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/*_test.cpp)
    list(FILTER GCC_TEST_SRCS EXCLUDE REGEX ".*bench_test\\.cpp")
    list(FILTER GCC_TEST_SRCS EXCLUDE REGEX ".*global_cache_circuit_breaker_test\\.cpp")
    add_executable(global_cache_connector_test ${GCC_TEST_SRCS})
    target_compile_options(global_cache_connector_test PRIVATE -fno-access-control -g -O0)
    # mooncake_store 必须显式列出：测试用例用 -fno-access-control 直连
    # MooncakeMockConnector::store_ 往 mock store 里塞「伪造/篡改头部」的 value
    # （value 头部校验的用例），于是测试 TU 直接引用 mooncake::MockStore 的符号。
    # 而 global_cache_connector 是以 PRIVATE 方式链 mooncake_store 的，不会传递给
    # 下游，漏掉这一项时链接会报 “DSO missing from command line”。
    # mooncake_store 由文件开头的 add_subdirectory(3rdparty/mooncake-mock-store)
    # 无条件创建，CUDA / KUNLUN 两个分支都适用，所以放在公共这段。
    target_link_libraries(global_cache_connector_test
        global_cache_connector loguru gtest_main gtest -pthread mooncake_store)
    if(WITH_CUDA)
        target_link_libraries(global_cache_connector_test -lcudart device configure ${TORCH_LIBRARIES})
    elseif(WITH_KUNLUN)
        # 测试 TU 现在经 device_utils.h 直接用设备抽象 (Malloc/Memcpy/Memset)，
        # 需显式链 device 库及 torch(device_types.h 内联引用 c10)。
        # configure: 提供 SetupDefaultRuntimeEnv/SetupRuntimeEnv —— 本测试经全局
        # Environment 注入 CUDART_DUMMY_REGISTER，让 compat Runtime-API memset 容忍 801。
        target_link_libraries(global_cache_connector_test
            device configure ${TORCH_LIBRARIES}
            -L${XMLIR_DIR}/xre/so -lcudart
            ${KUNLUN_PYTHON_LIBS})
        target_link_directories(global_cache_connector_test PRIVATE ${_CUPTI_LIB_DIR})
    endif()
    # 预算标定工具的入口测试：直接编译 calib.cpp（去掉它的 main）以驱动
    # RunBudgetCalib 的参数解析与 mock backend 全流程。
    target_sources(global_cache_connector_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/global_cache_budget_calib.cpp)
    target_compile_definitions(global_cache_connector_test PRIVATE KSANA_GC_BUDGET_CALIB_NO_MAIN)

    add_test(NAME global_cache_connector_test
        COMMAND global_cache_connector_test
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
endif()
