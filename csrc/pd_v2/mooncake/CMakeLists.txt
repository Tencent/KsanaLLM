# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================

# pd_v2 real Mooncake backend: libpd_v2_connector_mooncake.so.
#
# Layout:
#   engine_tent_wrapper.{h,cpp}       wraps mooncake::TransferEngine engine-side
#   executor_tent_wrapper.{h,cpp}     wraps mooncake::TransferEngine executor-side
#   host_stage_pool.{h,cpp}           Prefill-side host stage buffer for the
#                                     control-plane prefill_req path (see
#                                     docs/technology/design/pd_v2_control_stage.md)
#   mooncake_engine_connector.{h,cpp} PdV2ConnectorInterface engine-side impl
#   mooncake_executor_connector.{h,cpp} PdV2ConnectorInterface executor-side impl
#   factory.cpp                       extern "C" ksana_pd_v2_create_connector
#
# The wrappers call the real Mooncake API (TransferEngine::init,
# installTransport, registerLocalMemory, openSegment, submitTransfer,
# sendNotifyByName, getNotifies). The .so is dlopen'd at runtime by
# ksana_engine / ksana_executor — engine/ and executor/ only link
# pd_v2_public + libdl, not Mooncake itself.

# Shared library: dlopen'd at runtime by ksana_engine / ksana_executor
# bootstrap.
add_library(pd_v2_connector_mooncake SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/engine_tent_wrapper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/executor_tent_wrapper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/host_stage_pool.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/peer_credits.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_engine_connector.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_engine_connector_decode.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_engine_connector_prefill.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_engine_connector_discovery.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_executor_connector.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/redis_alive_store.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/factory.cpp
)
target_include_directories(pd_v2_connector_mooncake PUBLIC ${PROJECT_SOURCE_DIR}/csrc)
target_link_libraries(pd_v2_connector_mooncake
    PUBLIC pd_v2_public pd_v2_wire pd_v2_decode utils)
# mooncake_tent carries the Mooncake include dirs (incl. the vendored hiredis
# headers redis_alive_store.cpp uses), the GLOG_USE_GLOG_EXPORT / USE_TENT
# defines, C++20, the static archive link line and --exclude-libs,ALL. See
# cmake/external/mooncake.cmake.
target_link_libraries(pd_v2_connector_mooncake PRIVATE pthread mooncake_tent)
# libasio.so / libtent_metrics.so are DT_NEEDED but live in the Mooncake
# sub-build tree. In-tree runs find them via BUILD_RPATH; the whl gets them
# staged next to the plugin by setup.py.
set_property(TARGET pd_v2_connector_mooncake APPEND PROPERTY
    BUILD_RPATH ${MOONCAKE_RUNTIME_LIB_DIRS})

if(WITH_STANDALONE_TEST)
    # ===== Fake-tent test setup =====
    # Shared include order for every fake-tent test below. fake_tent goes FIRST
    # so its transfer_engine.h / transport/transport.h / transfer_metadata.h /
    # common/base/status.h shadow the real Mooncake headers (deliberately NOT on
    # the path); MOONCAKE_DEPS_PREFIX/include supplies the hiredis headers
    # redis_alive_store.cpp includes directly. Extra dirs go right after
    # fake_tent. No-op for a missing target: cpp_test() skips targets whose deps
    # are unavailable.
    function(pd_v2_fake_test_setup target)
        if(NOT TARGET ${target})
            return()
        endif()
        target_include_directories(${target} BEFORE PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/fake_tent
            ${ARGN}
            ${PROJECT_SOURCE_DIR}/csrc
            ${PROJECT_BINARY_DIR}/third_party/install/base64/include
            ${PROJECT_BINARY_DIR}/third_party/install/nlohmann_json/single_include
            ${PROJECT_BINARY_DIR}/third_party/download/fmt/include
            ${MOONCAKE_DEPS_PREFIX}/include)
        target_compile_definitions(${target} PRIVATE USE_TENT)
    endfunction()

    # PdV2ConnectorInterface default-implementation contract test. Header-only
    # (pd_v2_public), no fake tent needed: pins every defaulted method's
    # behavior so non-Mooncake backends / non-DeepSeek-V4 deployments stay
    # binary-compatible with the interface.
    cpp_test(pd_v2_connector_interface_test
        SRCS
            ${CMAKE_CURRENT_SOURCE_DIR}/pd_v2_connector_interface_test.cpp
        DEPS pd_v2_public utils)

    # Cross-device copy contract test. Pins down the CUDA-runtime premises the
    # vendored Mooncake patch depends on. Skips at runtime if fewer than 2 GPUs
    # are visible. Doesn't link Mooncake; it's a pure cuda_runtime contract test.
    #
    # CUDA-only: it includes <cuda_runtime.h> and links cudart, and its premises
    # (cudaPointerGetAttributes / cross-device cudaMemcpy) are meaningless on
    # non-CUDA backends. On Kunlun (WITH_CUDA=OFF) the CUDA shim reports >= 2
    # devices for cudaGetDeviceCount but rejects cudaSetDevice(1) with 801
    # (cudaErrorNotSupported), so the test would build and then hard-fail. Gate
    # it on WITH_CUDA so it is only registered on real CUDA builds (matches the
    # ENABLE_CUDA guard in k8a_cross_device_copy_test.cpp).
    if(WITH_CUDA)
        cpp_test(pd_v2_cross_device_copy_contract_test
            SRCS
                ${CMAKE_CURRENT_SOURCE_DIR}/k8a_cross_device_copy_test.cpp
            DEPS utils
            LIBS cudart)
    elseif(WITH_KUNLUN)
        # Kunlun stages device buffers through host memory and binds each TCP worker to its executor's XPU.
        cpp_test(pd_v2_kunlun_staged_copy_contract_test
            SRCS
                ${CMAKE_CURRENT_SOURCE_DIR}/kunlun_staged_copy_contract_test.cpp
            DEPS utils
            LIBS xpurt cudart)
    endif()

    # HostStagePool unit test. Pure C++/STL + mmap; no Mooncake link, so
    # it compiles host_stage_pool.cpp directly rather than depending on
    # the connector .so. Small 16 MiB pool keeps the test under default
    # ulimit -l on dev hosts (mlock failure is logged but non-fatal).
    cpp_test(pd_v2_host_stage_pool_test
        SRCS
            ${CMAKE_CURRENT_SOURCE_DIR}/host_stage_pool_test.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/host_stage_pool.cpp
        DEPS utils
        LIBS numa)
    if(TARGET pd_v2_host_stage_pool_test)
        target_include_directories(pd_v2_host_stage_pool_test PRIVATE
            ${PROJECT_SOURCE_DIR}/csrc)
    endif()

    # PeerCredits unit test. Pure C++/STL; no Mooncake link, compiles
    # peer_credits.cpp standalone same as host_stage_pool_test.
    cpp_test(pd_v2_peer_credits_test
        SRCS
            ${CMAKE_CURRENT_SOURCE_DIR}/peer_credits_test.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/peer_credits.cpp
        DEPS utils)
    if(TARGET pd_v2_peer_credits_test)
        target_include_directories(pd_v2_peer_credits_test PRIVATE
            ${PROJECT_SOURCE_DIR}/csrc)
    endif()

    # ===== Fake-tent coverage tests =====
    # Compile the REAL mooncake tent wrappers (and, in the connector test,
    # the real connectors) against a FAKE in-process mooncake::TransferEngine
    # (fake_tent/) instead of the real Mooncake static archives. This
    # exercises the connector/wrapper .cpp for coverage without RDMA, a
    # metadata server, or a second process. See pd_v2_fake_test_setup above
    # for the shared include/define setup.
    cpp_test(pd_v2_tent_wrapper_fake_test
        SRCS
            ${CMAKE_CURRENT_SOURCE_DIR}/pd_v2_tent_wrapper_fake_test.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/engine_tent_wrapper.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/executor_tent_wrapper.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/fake_tent/fake_tent_engine.cpp
        DEPS pd_v2_public pd_v2_wire utils)
    pd_v2_fake_test_setup(pd_v2_tent_wrapper_fake_test)

    # MooncakeExecutorConnector against the fake tent + fake IpcFuncWrapper.
    # Compiles the real connector + executor wrapper + redis_alive_store
    # (linked only — epoch poll uses P2PHANDSHAKE metadata so it never runs).
    cpp_test(pd_v2_executor_connector_fake_test
        SRCS
            ${CMAKE_CURRENT_SOURCE_DIR}/pd_v2_executor_connector_fake_test.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_executor_connector.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/executor_tent_wrapper.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/redis_alive_store.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/fake_tent/fake_tent_engine.cpp
        DEPS pd_v2_public pd_v2_wire utils device
        LIBS ${MOONCAKE_HIREDIS_LIB})
    pd_v2_fake_test_setup(pd_v2_executor_connector_fake_test)

    # MooncakeEngineConnector against the fake tent + fake IpcFuncWrapper.
    # Pulls peer_selector / linucb (pd_v2_decode), host_stage_pool, peer_credits,
    # redis_alive_store. The Redis discovery case skips at runtime when Redis
    # is unreachable; the rest run over P2PHANDSHAKE with no external deps.
    cpp_test(pd_v2_engine_connector_fake_test
        SRCS
            ${CMAKE_CURRENT_SOURCE_DIR}/pd_v2_engine_connector_fake_test.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_engine_connector.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_engine_connector_decode.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_engine_connector_prefill.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_engine_connector_discovery.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/engine_tent_wrapper.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/host_stage_pool.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/peer_credits.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/redis_alive_store.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/fake_tent/fake_tent_engine.cpp
        DEPS pd_v2_public pd_v2_wire pd_v2_decode utils device
        LIBS ${MOONCAKE_HIREDIS_LIB} numa)
    pd_v2_fake_test_setup(pd_v2_engine_connector_fake_test)

    # Split-fuse KV-write trigger test: drives the REAL PdV2KvDispatcher against
    # the fake tent + real MooncakeExecutorConnector, with a fake host-pointer
    # BlockAllocatorManager. Verifies the is_last_prefill_step gate — non-final
    # chunk defers (no write/track), final chunk transfers all blocks. Build
    # condition is identical to the two fake tests above (same guard, same
    # libhiredis.a via redis_alive_store.cpp, same USE_TENT), so no extra
    # condition is needed.
    cpp_test(pd_v2_split_fuse_transfer_fake_test
        SRCS
            ${CMAKE_CURRENT_SOURCE_DIR}/../prefill/pd_v2_kv_dispatcher_split_fuse_fake_test.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../prefill/pd_v2_kv_dispatcher.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../prefill/pd_v2_kv_barrier.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_executor_connector.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/executor_tent_wrapper.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/redis_alive_store.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/fake_tent/fake_tent_engine.cpp
            ${PROJECT_SOURCE_DIR}/csrc/executor/executor_request_manager.cpp
            ${PROJECT_SOURCE_DIR}/csrc/executor/inflight_resource.cpp
            ${PROJECT_SOURCE_DIR}/csrc/runtime/executor_infer_request.cpp
            ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.cpp
        DEPS pd_v2_public pd_v2_wire utils device cache_manager
        LIBS ${MOONCAKE_HIREDIS_LIB})
    # The extra dir is this directory itself: the test's sources live in
    # ../prefill/ but include the mooncake headers unqualified.
    pd_v2_fake_test_setup(pd_v2_split_fuse_transfer_fake_test
        ${CMAKE_CURRENT_SOURCE_DIR})

    # Phase B: end-to-end Decode→Prefill KV pipeline. Drives the REAL Decode
    # topology production chain (engine connector pool query → topology sync →
    # BuildPrefillRequest merge → msgpack) into the REAL PdV2KvDispatcher +
    # MooncakeExecutorConnector over the fake tent, and verifies the Decode KV
    # pool at byte level. Links both the engine-side and executor-side
    # connectors, so its SRCS is the union of the two targets above.
    cpp_test(pd_v2_pd_kv_pipeline_fake_test
        SRCS
            ${CMAKE_CURRENT_SOURCE_DIR}/pd_v2_pd_kv_pipeline_fake_test.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_engine_connector.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_engine_connector_decode.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_engine_connector_prefill.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_engine_connector_discovery.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/mooncake_executor_connector.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/engine_tent_wrapper.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/executor_tent_wrapper.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/host_stage_pool.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/peer_credits.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/redis_alive_store.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/fake_tent/fake_tent_engine.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../prefill/pd_v2_kv_dispatcher.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../prefill/pd_v2_kv_barrier.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../decode/pd_v2_decode_topology_sync.cpp
            ${PROJECT_SOURCE_DIR}/csrc/executor/executor_request_manager.cpp
            ${PROJECT_SOURCE_DIR}/csrc/executor/inflight_resource.cpp
            ${PROJECT_SOURCE_DIR}/csrc/runtime/executor_infer_request.cpp
            ${PROJECT_SOURCE_DIR}/csrc/models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.cpp
        DEPS pd_v2_public pd_v2_wire pd_v2_layer_event_tracker utils device cache_manager
        LIBS ${MOONCAKE_HIREDIS_LIB} numa)
    pd_v2_fake_test_setup(pd_v2_pd_kv_pipeline_fake_test)
endif()
