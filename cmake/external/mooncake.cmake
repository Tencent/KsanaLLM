# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
#
# Vendored Mooncake for both consumers:
#   csrc/pd_v2/mooncake         libpd_v2_connector_mooncake.so  (TE + TENT)
#   csrc/global_cache_connector libmooncake_connector.so        (+ mooncake-store)
#
# One source tree, one deps prefix, ONE sub-build: the whole monorepo when the
# store consumer is on (mooncake-store has no standalone-build branch, and that
# build already produces everything pd_v2 needs), else only the much cheaper
# mooncake-transfer-engine subtree.
#
# Exports MOONCAKE_SOURCE_ROOT / MOONCAKE_BUILD_ROOT / MOONCAKE_DEPS_PREFIX,
# MOONCAKE_RUNTIME_SHARED_LIBS + MOONCAKE_RUNTIME_LIB_DIRS (.so's the plugins
# need next to them at runtime), MOONCAKE_HIREDIS_LIB (used directly by tests),
# and three INTERFACE targets: mooncake_headers (include dirs + defines + C++20),
# mooncake_tent (+ the TE/TENT link line), mooncake_store_real (+ the store).
# Consumers link one target and nothing else; the archive list, the
# --whole-archive fence and --exclude-libs,ALL live here only.
#
# To bump Mooncake for both consumers, edit PD_V2_MOONCAKE_REF and re-run smoke.

include_guard(GLOBAL)
include(FetchContent)
include(ProcessorCount)
include(vendor_dep)

# The store consumer needs the monorepo build; pd_v2 alone does not.
if(USE_MOONCAKE_REAL_STORE)
  set(_mc_with_store ON)
else()
  set(_mc_with_store OFF)
endif()

# ---------------------------------------------------------------------------
# 1. Source tree
# ---------------------------------------------------------------------------
# Pinned for reproducible builds, and shared by both consumers since
# v0.3.14-rc1 (global_cache_connector was on v0.3.9), so a bump moves both —
# check the mooncake-store Client API as well. Pin history:
#   368b41f1     main HEAD at the K8a CudaPlatform::copy patch
#   v0.3.11      #2102 single-direction TENT endpoint lifecycle; drops the stale
#                resetUnlocked() notify_qp_ handling that made SendNotification
#                deliver an empty payload after a large (~194 KB) stage WRITE
#   6957e760     upstream strict_local_numa + TENT fixes for H20
#   v0.3.14-rc1  current
if(NOT DEFINED PD_V2_MOONCAKE_REF)
  set(PD_V2_MOONCAKE_REF "v0.3.14-rc1")
endif()

set(MOONCAKE_DEPS_PREFIX ${THIRD_PARTY_PATH}/install/mooncake_pd_v2_deps)
set(_mc_vendored_source ${THIRD_PARTY_PATH}/install/mooncake_pd_v2)
if(WITH_KUNLUN)
  include(kunlun_mooncake_abi)
  kllm_kunlun_mooncake_layout("${USE_CXX11_ABI}" "${THIRD_PARTY_PATH}"
      _mc_kunlun_abi MOONCAKE_DEPS_PREFIX _mc_kunlun_deps_build _mc_kunlun_store_build _mc_kunlun_te_build)
  message(STATUS "Mooncake: Kunlun Torch C++ ABI=${_mc_kunlun_abi}, deps=${MOONCAKE_DEPS_PREFIX}")
endif()

# Clone on first bootstrap only. Never let ExternalProject touch an existing
# tree: UPDATE_DISCONNECTED does NOT skip the update for a FetchContent
# sub-build — the `*-populate-update_disconnected` step is still part of its
# default target, and it runs `git stash` + `git checkout ${GIT_TAG}` +
# `git stash pop`. While HEAD already equals the ref that is a no-op, so it
# looks harmless; the first time the ref is bumped the checkout rewrites the
# worktree and the pop conflicts, leaving the vendored source half-stashed and
# failing configure with a raw git conflict message. Every later configure then
# fails the same way, so the tree can only be recovered by deleting it — taking
# any local mooncake patches with it. Populate once, verify from here on.
if(NOT EXISTS "${_mc_vendored_source}/.git")
  FetchContent_Populate(download_mooncake_pd_v2
      GIT_REPOSITORY https://github.com/kvcache-ai/Mooncake.git
      GIT_TAG ${PD_V2_MOONCAKE_REF}
      GIT_SHALLOW TRUE
      UPDATE_DISCONNECTED TRUE
      SOURCE_DIR ${_mc_vendored_source})
endif()

execute_process(
  COMMAND git -C ${_mc_vendored_source} rev-parse HEAD
  RESULT_VARIABLE _mc_head_rc
  OUTPUT_VARIABLE _mc_head
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
execute_process(
  COMMAND git -C ${_mc_vendored_source} rev-parse ${PD_V2_MOONCAKE_REF}^{commit}
  RESULT_VARIABLE _mc_ref_rc
  OUTPUT_VARIABLE _mc_ref_commit
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
if(NOT _mc_head_rc EQUAL 0 OR NOT _mc_ref_rc EQUAL 0
   OR NOT _mc_head STREQUAL _mc_ref_commit)
  message(FATAL_ERROR
    "Mooncake source at ${_mc_vendored_source} is at '${_mc_head}', not "
    "PD_V2_MOONCAKE_REF=${PD_V2_MOONCAKE_REF} ('${_mc_ref_commit}').\n"
    "  * to move to the pinned ref, check it out in place (`git -C "
    "${_mc_vendored_source} fetch origin ${PD_V2_MOONCAKE_REF} && git -C "
    "${_mc_vendored_source} checkout FETCH_HEAD`), or delete the directory and "
    "reconfigure to re-clone -- both discard local modifications to that tree;\n"
    "  * to keep building against the current checkout, pass "
    "-DPD_V2_MOONCAKE_REF=${_mc_head}.")
endif()

# Upstream TENT adds its tests unconditionally; we need only the libraries, and
# gtest is absent on lean CI images. Guard on the BUILD_TENT_TESTS marker, not
# on "did REPLACE change anything": the replacement still contains the matched
# string, so re-patching would nest the guard and report the tree as freshly
# patched on every configure.
set(_mc_src_patched FALSE)

# Local patches from cmake/patches/ are applied to the vendored tree here, at
# configure time. A one-off `git apply` in somebody's build dir does not travel
# with the repo: a fresh clone would silently build without the fix, which is
# exactly what these patches exist to prevent. Idempotence is probed, not
# marker-file based: `git apply --reverse --check` succeeds only when every
# hunk is already in the tree, so a second configure skips the patch instead of
# failing on an already-applied hunk. When a patch is applied we set
# _mc_src_patched so the build stamp below is dropped and the sub-build
# recompiles; when it is skipped the stamp stays and the expensive Mooncake
# rebuild is skipped too.
set(_mc_local_patches
    # 心跳隔离 + RPC 埋点 + metadata RPC 的线程本地超时与连接重试预算。
    # 后两项与心跳改动落在同一个 master_client.cpp 的 invoke_rpc 上下文里，必须并入
    # 同一个 patch：拆成两个 patch 时，后一个的改动会破坏前一个的 --reverse --check，
    # 第二次 configure 就会判成「既不是干净树也不是已打全」，直接失败。
    "${CMAKE_CURRENT_LIST_DIR}/../patches/0003-mooncake-heartbeat-isolation-and-rpc-diag.patch"
    # get/put 数据面：让 transport 层的 MC_SLICE_TIMEOUT 真正结束 transfer，
    # 而不是继续轮询到 60s 硬超时。
    "${CMAKE_CURRENT_LIST_DIR}/../patches/0004-mooncake-transfer-timeout-fail.patch"
    # get/put 操作级超时：允许调用方按线程设置传输完成预算（替换硬编码 60s）。
    "${CMAKE_CURRENT_LIST_DIR}/../patches/0005-mooncake-transfer-op-timeout.patch"
    # KSAN-1285：仅修改 Mooncake Client，给原生 BatchPut 增加可选 ValueVerifySpec 参数分支，
    # 在 PutEnd 之前从远端 RDMA 回读 32B 摘要校验（失败即 Revoke），并在 PutEnd 之后用独立小超时
    # 调用既有 BatchGetReplicaList 核对副本元数据与本地一致（仅打 ERROR 告警、不改判成功结果）。
    "${CMAKE_CURRENT_LIST_DIR}/../patches/0007-mooncake-batch-put-value-verify.patch"
    # 独立 client 的 segment 改为匿名 mmap 分配并 MADV_NOHUGEPAGE：
    # 避免 256GB 级堆分配的碎片/慢路径，也避免 THP 折叠后缺页退化为 direct
    # compaction（会拖住整个进程，含心跳线程）。顺序必须排在 0005 之后。
    "${CMAKE_CURRENT_LIST_DIR}/../patches/0006-mooncake-segment-mmap-nohugepage.patch")
list(APPEND _mc_local_patches
    "${CMAKE_CURRENT_LIST_DIR}/../patches/0008-mooncake-kunlun-tent.patch")
foreach(_mc_patch IN LISTS _mc_local_patches)
  if(NOT EXISTS "${_mc_patch}")
    message(FATAL_ERROR "Mooncake patch not found: ${_mc_patch}")
  endif()
  # Files the patch creates show up as untracked after apply, so a plain
  # `git checkout -- .` in the recovery hint below would leave them behind and
  # the next run would fail on "already exists". Read them from the patch
  # instead of hardcoding this one's contents, so the hint stays right when the
  # patch changes.
  execute_process(
    COMMAND git -C ${_mc_vendored_source} apply --summary "${_mc_patch}"
    RESULT_VARIABLE _mc_patch_summary_rc
    OUTPUT_VARIABLE _mc_patch_summary
    ERROR_QUIET)
  set(_mc_patch_created "")
  if(_mc_patch_summary_rc EQUAL 0)
    string(REPLACE "\n" ";" _mc_patch_summary "${_mc_patch_summary}")
    foreach(_mc_summary_line IN LISTS _mc_patch_summary)
      if(_mc_summary_line MATCHES "^ ?create mode [0-9]+ (.+)$")
        list(APPEND _mc_patch_created "${CMAKE_MATCH_1}")
      endif()
    endforeach()
  endif()
  if(_mc_patch_created)
    string(REPLACE ";" " " _mc_patch_clean_args "${_mc_patch_created}")
    set(_mc_patch_restore_hint
        "  git -C ${_mc_vendored_source} checkout -- .\n  git -C ${_mc_vendored_source} clean -fdq -- ${_mc_patch_clean_args}\n")
  else()
    set(_mc_patch_restore_hint
        "  git -C ${_mc_vendored_source} checkout -- .\n")
  endif()
  # --whitespace=nowarn everywhere: a global apply.whitespace=error must not
  # turn an otherwise clean patch into a bogus "does not apply" failure.
  set(_mc_reverse_context)
  if(_mc_patch MATCHES "/0003-mooncake-heartbeat-isolation-and-rpc-diag[.]patch$")
    # Patch 0007 changes context around 0003 in client_service.cpp.
    # 0003's unique RPC diagnostics identify its applied hunks. Forward check/apply still use full context.
    set(_mc_reverse_context -C0)
  endif()
  execute_process(
    COMMAND git -C ${_mc_vendored_source} apply --reverse --check ${_mc_reverse_context}
            --whitespace=nowarn "${_mc_patch}"
    RESULT_VARIABLE _mc_patch_applied_rc
    OUTPUT_QUIET ERROR_QUIET)
  if(_mc_patch_applied_rc EQUAL 0)
    message(STATUS "Mooncake patch already applied: ${_mc_patch}")
    continue()
  endif()
  # Check before applying so a broken patch stops configure with one clear
  # message instead of leaving the tree half-patched for the next run.
  execute_process(
    COMMAND git -C ${_mc_vendored_source} apply --check
            --whitespace=nowarn "${_mc_patch}"
    RESULT_VARIABLE _mc_patch_check_rc
    OUTPUT_QUIET
    ERROR_VARIABLE _mc_patch_check_err)
  if(NOT _mc_patch_check_rc EQUAL 0)
    string(STRIP "${_mc_patch_check_err}" _mc_patch_check_err)
    message(FATAL_ERROR
      "Mooncake patch does not apply: ${_mc_patch}\n"
      "git apply --check exited ${_mc_patch_check_rc}:\n${_mc_patch_check_err}\n"
      "The vendored tree at ${_mc_vendored_source} is neither clean nor fully\n"
      "patched. Restore it and reconfigure:\n"
      "${_mc_patch_restore_hint}"
      "If the tree is already clean and this still fails, the patch no longer\n"
      "matches PD_V2_MOONCAKE_REF=${PD_V2_MOONCAKE_REF}: rebase the patch, do not\n"
      "keep reverting the tree.\n"
      "Or delete that directory and reconfigure to re-clone.")
  endif()
  execute_process(
    COMMAND git -C ${_mc_vendored_source} apply --whitespace=nowarn "${_mc_patch}"
    RESULT_VARIABLE _mc_patch_apply_rc
    OUTPUT_QUIET
    ERROR_VARIABLE _mc_patch_apply_err)
  if(NOT _mc_patch_apply_rc EQUAL 0)
    string(STRIP "${_mc_patch_apply_err}" _mc_patch_apply_err)
    message(FATAL_ERROR
      "Failed to apply Mooncake patch: ${_mc_patch}\n"
      "git apply exited ${_mc_patch_apply_rc}:\n${_mc_patch_apply_err}")
  endif()
  message(STATUS "Applied Mooncake patch: ${_mc_patch}")
  set(_mc_src_patched TRUE)
endforeach()

set(_mc_tent_cmake "${_mc_vendored_source}/mooncake-transfer-engine/tent/CMakeLists.txt")
file(READ "${_mc_tent_cmake}" _mc_tent_cmake_content)
if(NOT _mc_tent_cmake_content MATCHES "BUILD_TENT_TESTS")
  string(REPLACE
         "add_subdirectory(tests)"
         "if(BUILD_TENT_TESTS)\n  add_subdirectory(tests)\nendif()"
         _mc_tent_cmake_patched
         "${_mc_tent_cmake_content}")
  if(NOT _mc_tent_cmake_patched STREQUAL _mc_tent_cmake_content)
    message(STATUS "Patching Mooncake TENT tests behind BUILD_TENT_TESTS")
    file(WRITE "${_mc_tent_cmake}" "${_mc_tent_cmake_patched}")
    set(_mc_src_patched TRUE)
  endif()
endif()

# v0.3.14-rc1 直接 #include <bits/stdint-uintn.h>（glibc 内部头，不在标准搜索路径）。
# 父工程虽有 CMAKE_NO_SYSTEM_FROM_IMPORTED，但 Mooncake 是独立 cmake 进程；CI
# 镜像上 imported 目标的 -isystem /usr/include 会打乱 GCC multiarch，导致该头
# 找不到。这些文件本身已有 <cstdint>/<stdint.h>，换成标准头即可。
file(GLOB_RECURSE _mc_bits_files
     "${_mc_vendored_source}/mooncake-transfer-engine/*.h"
     "${_mc_vendored_source}/mooncake-transfer-engine/*.cpp")
set(_mc_bits_rewritten FALSE)
foreach(_mc_bits_file IN LISTS _mc_bits_files)
  file(READ "${_mc_bits_file}" _mc_bits_content)
  if(_mc_bits_content MATCHES "#include <bits/stdint-uintn.h>")
    string(REPLACE "#include <bits/stdint-uintn.h>" "#include <cstdint>"
           _mc_bits_patched "${_mc_bits_content}")
    file(WRITE "${_mc_bits_file}" "${_mc_bits_patched}")
    set(_mc_src_patched TRUE)
    set(_mc_bits_rewritten TRUE)
  endif()
endforeach()
if(_mc_bits_rewritten)
  message(STATUS
    "Rewrote Mooncake #include <bits/stdint-uintn.h> to <cstdint>")
endif()

# 外层 TU（csrc/global_cache_connector/mooncake_connector.h）无条件 include 真 store 的
# client_service.h，该头要 <ylt/...>；而 ylt 是子构建 FetchContent 下来的，父工程不该去猜
# FetchContent 的内部目录布局。所以给子构建的 mooncake-common/FindYLT.cmake 追加一段：
# 把 ylt 实际的头目录落成清单，父工程在第 5 节读它（见 mooncake_headers 定义处）。
set(_mc_ylt_cmake "${_mc_vendored_source}/mooncake-common/FindYLT.cmake")
file(READ "${_mc_ylt_cmake}" _mc_ylt_cmake_content)
if(NOT _mc_ylt_cmake_content MATCHES "KLLM_YLT_MANIFEST")
  file(APPEND "${_mc_ylt_cmake}"
    "\n# KLLM_YLT_MANIFEST: 把 ylt 构建树里的头目录写成清单给父工程（ksana_llm 的\n"
    "# cmake/external/mooncake.cmake），避免父工程硬编码 FetchContent 的内部布局。\n"
    "# 父工程 configure 期先用 _kllm_vendor_run 跑完本子构建，之后才定义\n"
    "# mooncake_headers，所以父工程读这份清单时它一定已经写好了。\n"
    "file(WRITE \"\${CMAKE_BINARY_DIR}/ylt_include_dirs.txt\" \"\")\n"
    "foreach(_kllm_ylt_sub \"\" \"/ylt/thirdparty\" \"/ylt/standalone\")\n"
    "  set(_kllm_ylt_dir \"\${yalantinglibs_SOURCE_DIR}/include\${_kllm_ylt_sub}\")\n"
    "  if(IS_DIRECTORY \"\${_kllm_ylt_dir}\")\n"
    "    file(APPEND \"\${CMAKE_BINARY_DIR}/ylt_include_dirs.txt\" \"\${_kllm_ylt_dir}\\n\")\n"
    "  endif()\n"
    "endforeach()\n")
  message(STATUS "Patching Mooncake FindYLT to record ylt include dirs")
  set(_mc_src_patched TRUE)
endif()

# ---------------------------------------------------------------------------
# 2. Dependencies, into one private prefix
# ---------------------------------------------------------------------------
# Mooncake resolves these with find_package / bare find_path+find_library, and
# the sub-build is a separate cmake process that cannot see KsanaLLM's targets;
# several CI/dev images also ship only runtime .so.N packages. So build each
# from source into MOONCAKE_DEPS_PREFIX and hand that to the sub-build via
# CMAKE_PREFIX_PATH (additive, host-provided deps still resolve).
#
# The connectors then link the *static* archives from this prefix rather than
# the host's libglog.so / libgflags.so: both plugins are dlopen'd RTLD_GLOBAL
# into one process and each vendors glog+gflags, and a shared gflags registry
# aborts on the second glog flag registration. --exclude-libs,ALL (section 5)
# keeps each plugin's registry private.
set(_mc_deps_build ${THIRD_PARTY_PATH}/build/mooncake_deps)
set(_mc_kunlun_cxx_abi_args "")
if(WITH_KUNLUN)
  set(_mc_deps_build "${_mc_kunlun_deps_build}")
  set(_mc_kunlun_cxx_abi_args "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=${_mc_kunlun_abi}")
endif()

# yaml-cpp and gflags reuse the sources external/{yaml-cpp,gflags}.cmake already
# fetched: those FetchContent names may be populated elsewhere first (e.g.
# 3rdparty/LLM_kernels), so they can't be re-fetched here.
kllm_vendor_dep(NAME yaml-cpp
    PREFIX ${MOONCAKE_DEPS_PREFIX} CONFIG_PKG yaml-cpp/yaml-cpp-config.cmake
    SOURCE_DIR ${KSANA_YAML_CPP_SOURCE_DIR}
    BUILD_DIR ${_mc_deps_build}/yaml-cpp
    ARGS -DYAML_CPP_BUILD_TESTS=OFF -DYAML_CPP_BUILD_TOOLS=OFF
         -DYAML_CPP_BUILD_CONTRIB=OFF ${_mc_kunlun_cxx_abi_args})

set(_mc_gflags_source "${KSANA_GFLAGS_SOURCE_DIR}")
if(NOT EXISTS "${_mc_gflags_source}/CMakeLists.txt")
  set(_mc_gflags_source ${THIRD_PARTY_PATH}/install/gflags_pd_v2)
endif()
kllm_vendor_dep(NAME gflags
    PREFIX ${MOONCAKE_DEPS_PREFIX} CONFIG_PKG gflags/gflags-config.cmake
    SOURCE_DIR ${_mc_gflags_source}
    BUILD_DIR ${_mc_deps_build}/gflags
    REPO https://github.com/gflags/gflags.git TAG v2.2.2
    # REGISTER_*=OFF: gflags defaults REGISTER_INSTALL_PREFIX=ON and that
    # registry (~/.cmake/packages/gflags/) is user-global — later unrelated
    # builds' find_package(gflags) would silently resolve to this often-stale
    # workspace prefix.
    ARGS -DBUILD_STATIC_LIBS=ON -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF
         -DGFLAGS_NAMESPACE=google
         -DREGISTER_INSTALL_PREFIX=OFF -DREGISTER_BUILD_DIR=OFF
         ${_mc_kunlun_cxx_abi_args})

# glog. Mooncake links glog::glog; keep WITH_GFLAGS=ON since upstream expects a
# normal glog build and gflags is already in the same prefix.
set(_mc_glog_cxx_flags "-I${MOONCAKE_DEPS_PREFIX}/include")
if(WITH_KUNLUN)
  string(APPEND _mc_glog_cxx_flags " -D_GLIBCXX_USE_CXX11_ABI=${_mc_kunlun_abi}")
endif()
kllm_vendor_dep(NAME glog
    PREFIX ${MOONCAKE_DEPS_PREFIX} CONFIG_PKG glog/glog-config.cmake
    SOURCE_DIR ${THIRD_PARTY_PATH}/install/glog_pd_v2
    BUILD_DIR ${_mc_deps_build}/glog
    REPO https://github.com/google/glog.git TAG v0.6.0
    ARGS -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF
         -DWITH_GFLAGS=ON -DWITH_GTEST=OFF -DWITH_UNWIND=OFF
         -DCMAKE_PREFIX_PATH=${MOONCAKE_DEPS_PREFIX}
         "-DCMAKE_CXX_FLAGS=${_mc_glog_cxx_flags}")

# jsoncpp. Mooncake's FindJsonCpp.cmake tries config mode first and expects
# JsonCpp::JsonCpp, which official 1.9.5 provides via
# jsoncpp-namespaced-targets.cmake.
kllm_vendor_dep(NAME jsoncpp
    PREFIX ${MOONCAKE_DEPS_PREFIX} CONFIG_PKG jsoncpp/jsoncppConfig.cmake
    SOURCE_DIR ${THIRD_PARTY_PATH}/install/jsoncpp_pd_v2
    BUILD_DIR ${_mc_deps_build}/jsoncpp
    REPO https://github.com/open-source-parsers/jsoncpp.git TAG 1.9.5
    ARGS -DBUILD_SHARED_LIBS=OFF -DBUILD_STATIC_LIBS=ON -DBUILD_OBJECT_LIBS=OFF
         -DJSONCPP_WITH_TESTS=OFF -DJSONCPP_WITH_POST_BUILD_UNITTEST=OFF
         -DJSONCPP_WITH_EXAMPLE=OFF -DJSONCPP_WITH_WARNING_AS_ERROR=OFF
         -DJSONCPP_WITH_STRICT_ISO=OFF -DJSONCPP_WITH_CMAKE_PACKAGE=ON
         -DJSONCPP_WITH_PKGCONFIG_SUPPORT=OFF ${_mc_kunlun_cxx_abi_args})
# Mooncake's find_package(JsonCpp) is case-sensitive in config mode.
if(EXISTS "${MOONCAKE_DEPS_PREFIX}/lib/cmake/jsoncpp/jsoncppConfig.cmake"
   AND NOT EXISTS "${MOONCAKE_DEPS_PREFIX}/lib/cmake/jsoncpp/JsonCppConfig.cmake")
  file(WRITE "${MOONCAKE_DEPS_PREFIX}/lib/cmake/jsoncpp/JsonCppConfig.cmake"
       "include(\"\${CMAKE_CURRENT_LIST_DIR}/jsoncppConfig.cmake\")\n")
endif()

# hiredis. TENT's Redis metastore does find_library(hiredis) and includes
# <hiredis/hiredis.h>; csrc/pd_v2/mooncake/redis_alive_store.cpp uses the raw
# sync API directly. Neither should need a host hiredis-devel.
kllm_vendor_dep(NAME hiredis
    PREFIX ${MOONCAKE_DEPS_PREFIX} MARKER lib/libhiredis.a
    SOURCE_DIR ${THIRD_PARTY_PATH}/install/hiredis_pd_v2
    BUILD_DIR ${_mc_deps_build}/hiredis
    REPO https://github.com/redis/hiredis.git TAG v1.2.0
    ARGS -DBUILD_SHARED_LIBS=OFF -DDISABLE_TESTS=ON -DENABLE_EXAMPLES=OFF
         -DENABLE_SSL=OFF)
set(MOONCAKE_HIREDIS_LIB ${MOONCAKE_DEPS_PREFIX}/lib/libhiredis.a)

# Store-only: mooncake-store's Dependencies.cmake resolves zstd and xxhash with
# bare find_path/find_library and fails hard when they are missing; liburing is
# optional there and only costs io_uring support.
if(_mc_with_store)
  kllm_vendor_dep(NAME zstd
      PREFIX ${MOONCAKE_DEPS_PREFIX} MARKER include/zstd.h
      SOURCE_DIR ${THIRD_PARTY_PATH}/install/zstd_mooncake SUBDIR build/cmake
      BUILD_DIR ${_mc_deps_build}/zstd
      REPO https://github.com/facebook/zstd.git TAG v1.5.6
      ARGS -DZSTD_BUILD_STATIC=ON -DZSTD_BUILD_SHARED=OFF
           -DZSTD_BUILD_PROGRAMS=OFF -DZSTD_BUILD_TESTS=OFF
           -DZSTD_BUILD_CONTRIB=OFF)

  kllm_vendor_dep(NAME xxhash
      PREFIX ${MOONCAKE_DEPS_PREFIX} MARKER include/xxhash.h
      SOURCE_DIR ${THIRD_PARTY_PATH}/install/xxhash_mooncake SUBDIR cmake_unofficial
      BUILD_DIR ${_mc_deps_build}/xxhash
      REPO https://github.com/Cyan4973/xxHash.git TAG v0.8.2
      ARGS -DBUILD_SHARED_LIBS=OFF -DXXHASH_BUILD_XXHSUM=OFF)

  kllm_vendor_dep(NAME liburing AUTOTOOLS OPTIONAL
      PREFIX ${MOONCAKE_DEPS_PREFIX} MARKER include/liburing.h
      SOURCE_DIR ${THIRD_PARTY_PATH}/install/liburing_mooncake
      REPO https://github.com/axboe/liburing.git TAG liburing-2.5)
endif()

# yalantinglibs (ylt, header-only) is deliberately NOT pre-installed: Mooncake's
# common.cmake FetchContent's the exact ylt commit it pins and nothing calls
# find_package(yalantinglibs), so a prefix install would only shadow those
# headers with a stale version and break the build.

# ---------------------------------------------------------------------------
# 3. Sub-build settings
# ---------------------------------------------------------------------------
# Prepend our prefix so the sub-build finds our deps first while still
# inheriting host locations. Escape the list separator so the multi-entry path
# reaches the child cmake as one -D argument instead of being split into
# separate execute_process args.
set(_mc_prefix_path "${MOONCAKE_DEPS_PREFIX}")
if(CMAKE_PREFIX_PATH)
  list(APPEND _mc_prefix_path ${CMAKE_PREFIX_PATH})
endif()
string(REPLACE ";" "\\;" _mc_prefix_path_arg "${_mc_prefix_path}")

# -Wno-error=maybe-uninitialized: GCC 12 false positive on ylt coro_rpc's
# `async_rpc_raw_result{ec}` temporary (libstdc++ basic_string SSO heuristic),
# promoted to an error by Mooncake's own warning flags. Demoting it keeps the
# sub-build portable across GCC 12 / ylt minor versions without patching
# upstream sources.
#
# glog/logging.h includes <gflags/gflags.h>, but Mooncake's `base` target
# (status.cpp) uses glog without linking gflags, so it never inherits gflags'
# include dir. Resolve it explicitly: our prefix -> already covered by the -I
# below; host gflags -> find_package / find_path; none -> WARNING (the user must
# install libgflags-dev).
set(_mc_extra_inc "")
if(NOT EXISTS "${MOONCAKE_DEPS_PREFIX}/include/gflags/gflags.h")
  # NO_CMAKE_PACKAGE_REGISTRY: as in external/gflags.cmake — never resolve via
  # the polluting ~/.cmake/packages/gflags/ registry.
  find_package(gflags QUIET NO_CMAKE_PACKAGE_REGISTRY)
  if(GFLAGS_INCLUDE_DIR AND EXISTS "${GFLAGS_INCLUDE_DIR}/gflags/gflags.h")
    set(_mc_extra_inc " -I${GFLAGS_INCLUDE_DIR}")
  else()
    find_path(_mc_gflags_inc NAMES gflags/gflags.h)
    if(_mc_gflags_inc)
      set(_mc_extra_inc " -I${_mc_gflags_inc}")
    endif()
  endif()
  if(_mc_extra_inc)
    message(STATUS "Mooncake: adding gflags include dir${_mc_extra_inc}")
  else()
    message(WARNING
      "Mooncake: could not locate gflags/gflags.h anywhere. If the build fails "
      "with 'gflags/gflags.h: No such file or directory', install "
      "libgflags-dev (Debian/Ubuntu) or gflags-devel (RHEL/CentOS).")
  endif()
endif()
set(_mc_cxx_flags
    "-I${MOONCAKE_DEPS_PREFIX}/include${_mc_extra_inc} -Wno-error=maybe-uninitialized -Wno-maybe-uninitialized")
if(WITH_KUNLUN)
  # Mooncake is a separate CMake build; its C++ ABI must match the parent Torch.
  string(APPEND _mc_cxx_flags " -D_GLIBCXX_USE_CXX11_ABI=${_mc_kunlun_abi}")
endif()
# 本仓库 gflags 编成 google 命名空间；mooncake_client 源码写 gflags::。
# master/client 全平台都编，所以兼容头不能只挂在昆仑上。
if(_mc_with_store)
  file(WRITE "${MOONCAKE_DEPS_PREFIX}/include/gflags_ns_compat.h"
       "#pragma once\nnamespace google {}\nnamespace gflags = ::google;\n")
  string(APPEND _mc_cxx_flags " -include gflags_ns_compat.h")
endif()

# Respect the project-level CUDA toggle; Mooncake has a non-CUDA build path too.
if(WITH_CUDA)
  set(_mc_use_cuda ON)
else()
  set(_mc_use_cuda OFF)
endif()

# Probe rdma-core instead of forcing RDMA off everywhere: Mooncake's RDMA
# transport needs IBV_ACCESS_RELAXED_ORDERING (rdma-core >= 25) and
# ibv_query_gid_ex() / struct ibv_gid_entry (>= 28), and without them it won't
# compile (e.g. CentOS 7), so fall back to the TCP tent transport there. An
# explicit -DUSE_RDMA from the caller wins.
if(DEFINED USE_RDMA)
  set(_mc_use_rdma ${USE_RDMA})
  message(STATUS "Mooncake: USE_RDMA=${_mc_use_rdma} (explicitly set by caller)")
else()
  include(CheckCXXSourceCompiles)
  set(_mc_save_req_quiet "${CMAKE_REQUIRED_QUIET}")
  set(_mc_save_req_libs "${CMAKE_REQUIRED_LIBRARIES}")
  set(CMAKE_REQUIRED_QUIET ON)
  set(CMAKE_REQUIRED_LIBRARIES ibverbs)
  check_cxx_source_compiles(
    "#include <infiniband/verbs.h>\nint main() {\n  struct ibv_gid_entry e;\n  (void)e;\n  unsigned a = IBV_ACCESS_RELAXED_ORDERING;\n  (void)a;\n  (void)&ibv_query_gid_ex;\n  return 0;\n}"
    _MC_RDMA_OK)
  set(CMAKE_REQUIRED_QUIET "${_mc_save_req_quiet}")
  set(CMAKE_REQUIRED_LIBRARIES "${_mc_save_req_libs}")
  if(_MC_RDMA_OK)
    set(_mc_use_rdma ON)
    message(STATUS "Mooncake: rdma-core is new enough -> USE_RDMA=ON")
  else()
    set(_mc_use_rdma OFF)
    message(STATUS
      "Mooncake: rdma-core too old or absent (missing ibv_query_gid_ex / "
      "IBV_ACCESS_RELAXED_ORDERING) -> USE_RDMA=OFF, falling back to TCP tent transport")
  endif()
endif()

# ---------------------------------------------------------------------------
# 4. Sub-build
# ---------------------------------------------------------------------------
# 源码只走 FetchContent 钉死的 PD_V2_MOONCAKE_REF，忽略 -DMOONCAKE_SOURCE_ROOT。
set(MOONCAKE_SOURCE_ROOT ${_mc_vendored_source})
set(_mc_monorepo_layout ${_mc_with_store})

  # Build dir and stamp are per-mode so flipping USE_MOONCAKE_REAL_STORE can
  # never consume the other mode's artifacts. The names are historical; keeping
  # them lets existing workspaces reuse their caches.
  if(_mc_with_store)
    if(WITH_KUNLUN)
      # Separate build and dependency trees prevent stale artifacts across Torch ABIs.
      set(MOONCAKE_BUILD_ROOT "${_mc_kunlun_store_build}")
      # v3 含 STORE_USE_ETCD=ON（HA 选举经 etcd，需 Go 构建的 libetcd_wrapper.so）。
      set(_mc_stamp "${MOONCAKE_BUILD_ROOT}/.mooncake_store_stamp_kunlun_v3")
    else()
      set(MOONCAKE_BUILD_ROOT ${THIRD_PARTY_PATH}/build/mooncake_store)
      set(_mc_stamp "${MOONCAKE_BUILD_ROOT}/.mooncake_store_stamp_v3")
    endif()
    set(_mc_probe_lib "${MOONCAKE_BUILD_ROOT}/mooncake-store/src/libmooncake_store.a")
    set(_mc_source_arg ${MOONCAKE_SOURCE_ROOT})
    # mooncake-store/include/serialize/serializer.h does a bare
    # `#include <msgpack.hpp>` that Mooncake's CMake never provisions. Reuse the
    # msgpack-c fetched by external/msgpack.cmake; MSGPACK_NO_BOOST keeps
    # msgpack-c 6.x from pulling in Boost headers.
    if(NOT MSGPACK_INCLUDE_DIR)
      message(FATAL_ERROR
        "MSGPACK_INCLUDE_DIR is unset. cmake/external/msgpack.cmake must be "
        "included before external/mooncake (see csrc/CMakeLists.txt).")
    endif()
    string(APPEND _mc_cxx_flags
           " -I${MSGPACK_INCLUDE_DIR}/include -DMSGPACK_NO_BOOST -DMSGPACK_CXX17")
    # local_ssd/manager.h 需要 <boost/functional/hash.hpp>。子构建看不到
    # Boost::* 目标；昆仑 CI 也没有系统 Boost。把本工程已解析的头路径写进去。
    set(_mc_boost_incs)
    if(Boost_INCLUDE_DIRS)
      list(APPEND _mc_boost_incs ${Boost_INCLUDE_DIRS})
    elseif(Boost_INCLUDE_DIR)
      list(APPEND _mc_boost_incs ${Boost_INCLUDE_DIR})
    endif()
    if(DEFINED BOOST_INSTALL_DIR AND IS_DIRECTORY "${BOOST_INSTALL_DIR}/libs")
      file(GLOB _mc_boost_lib_incs "${BOOST_INSTALL_DIR}/libs/*/include")
      list(APPEND _mc_boost_incs ${_mc_boost_lib_incs})
    endif()
    list(REMOVE_DUPLICATES _mc_boost_incs)
    set(_mc_boost_hash_ok FALSE)
    foreach(_inc IN LISTS _mc_boost_incs)
      if(EXISTS "${_inc}/boost/functional/hash.hpp")
        set(_mc_boost_hash_ok TRUE)
      endif()
      string(APPEND _mc_cxx_flags " -I${_inc}")
    endforeach()
    if(NOT _mc_boost_hash_ok)
      message(FATAL_ERROR
        "Mooncake store needs <boost/functional/hash.hpp>, but no Boost include "
        "dir was found. System Boost or FetchContent boost "
        "(cmake/external/boost.cmake) must be available before "
        "external/mooncake.cmake.")
    endif()
    # mooncake_store declares no library type and we link its archive, so pin
    # BUILD_SHARED_LIBS OFF. The rest turn off bindings, side projects and HA
    # backends the connector never consumes (WITH_STORE_RUST defaults ON
    # upstream and needs cargo).
    set(_mc_extra_args
        -DBUILD_SHARED_LIBS=OFF -DWITH_TE=ON -DWITH_STORE=ON
        -DWITH_STORE_RUST=OFF -DWITH_STORE_GO=OFF -DWITH_STORE_C_SHARED=OFF
        -DWITH_P2P_STORE=OFF -DWITH_CONDUCTOR=OFF -DWITH_EP=OFF
        -DWITH_RUST_EXAMPLE=OFF
        -DSTORE_USE_ETCD=ON -DSTORE_USE_REDIS=OFF -DSTORE_USE_K8S_LEASE=OFF
        -DUSE_ETCD=OFF -DENABLE_KV_EVENTS=OFF -DUSE_NOF=OFF
        -DSTORE_USE_JEMALLOC=OFF)
  else()
    if(WITH_KUNLUN)
      set(MOONCAKE_BUILD_ROOT "${_mc_kunlun_te_build}")
    else()
      set(MOONCAKE_BUILD_ROOT ${THIRD_PARTY_PATH}/build/mooncake_pd_v2)
    endif()
    set(_mc_stamp "${MOONCAKE_BUILD_ROOT}/.pd_v2_stamp_v5")
    set(_mc_probe_lib "${MOONCAKE_BUILD_ROOT}/src/libtransfer_engine.a")
    # mooncake-transfer-engine/CMakeLists.txt has a standalone branch
    # (`if (NOT GLOBAL_CONFIG)`) much cheaper than the monorepo build.
    set(_mc_source_arg ${MOONCAKE_SOURCE_ROOT}/mooncake-transfer-engine)
    set(_mc_extra_args "")
  endif()

  set(_mc_kunlun_xre "")
  if(WITH_KUNLUN AND ENABLE_PD_V2_MOONCAKE)
    set(_mc_kunlun_xre "${XMLIR_DIR}/xre")
  endif()

  set(_mc_binding "")
  set(_mc_python_stamp "${MOONCAKE_BUILD_ROOT}/.encoder_python_stamp")
  set(_mc_python_identity "")
  if(WITH_ENCODER_TENT)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    execute_process(COMMAND "${Python3_EXECUTABLE}" -c
                    "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
                    OUTPUT_VARIABLE _mc_python_suffix OUTPUT_STRIP_TRAILING_WHITESPACE
                    COMMAND_ERROR_IS_FATAL ANY)
    if(_mc_with_store)
      set(_mc_binding_dir "${MOONCAKE_BUILD_ROOT}/mooncake-transfer-engine/tent/src/python")
    else()
      set(_mc_binding_dir "${MOONCAKE_BUILD_ROOT}/tent/src/python")
    endif()
    set(_mc_binding "${_mc_binding_dir}/tent${_mc_python_suffix}")
    set(_mc_python_identity "${Python3_EXECUTABLE}\n${_mc_python_suffix}\nUSE_CUDA=${_mc_use_cuda}\n")
    set(_mc_old_python_identity "")
    if(EXISTS "${_mc_python_stamp}")
      file(READ "${_mc_python_stamp}" _mc_old_python_identity)
    endif()
    if(NOT EXISTS "${_mc_binding}" OR NOT _mc_old_python_identity STREQUAL _mc_python_identity)
      file(REMOVE "${_mc_stamp}")
    endif()
  endif()

  # The source tree was patched this run, so the previous output is stale.
  set(_mc_identity "kunlun_xre=${_mc_kunlun_xre}")
  set(_mc_old_identity "")
  if(EXISTS "${_mc_stamp}")
    file(READ "${_mc_stamp}" _mc_old_identity)
  endif()
  if(_mc_src_patched OR NOT _mc_old_identity STREQUAL _mc_identity)
    file(REMOVE "${_mc_stamp}")
  endif()

  if(NOT EXISTS "${_mc_stamp}" OR NOT EXISTS "${_mc_probe_lib}")
    message(STATUS "Building vendored Mooncake at ${MOONCAKE_BUILD_ROOT}")
    file(MAKE_DIRECTORY ${MOONCAKE_BUILD_ROOT})
    if(DEFINED ENV{CMAKE_BUILD_PARALLEL_LEVEL})
      set(_mc_nproc "$ENV{CMAKE_BUILD_PARALLEL_LEVEL}")
    else()
      ProcessorCount(_mc_nproc)
    endif()
    if(_mc_nproc EQUAL 0)
      set(_mc_nproc 8)
    endif()

    _kllm_vendor_run("Mooncake configure" FALSE
      COMMAND ${CMAKE_COMMAND}
              -DCMAKE_BUILD_TYPE=Release
              -DCMAKE_POSITION_INDEPENDENT_CODE=ON
              -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
              -DUSE_TENT=ON
              "-DKLLM_KUNLUN_XRE=${_mc_kunlun_xre}"
              -DUSE_CUDA=${_mc_use_cuda}
              -DUSE_RDMA=${_mc_use_rdma}
              -DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}
              -DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}
              -DCMAKE_PREFIX_PATH=${_mc_prefix_path_arg}
              -DBUILD_UNIT_TESTS=OFF
              -DBUILD_EXAMPLES=OFF
              -DBUILD_BENCHMARK=OFF
              -DBUILD_TENT_TESTS=OFF
              # 与父工程 CMakeLists.txt 对齐：禁止 imported 目标把 /usr/include
              # 做成 -isystem，避免 GCC 找不到 glibc/libstdc++ 的 #include_next。
              -DCMAKE_NO_SYSTEM_FROM_IMPORTED=TRUE
              # whl 是 setup.py 用 copy_file 把 master/client 直接搬进 ksana_llm/bin 的，
              # 不走 cmake --install；而子构建链接 libetcd_wrapper.so 用的是构建树绝对路径，
              # CMake 默认会把它写进 build RPATH → 包里留下 /data1/.../build/... 这种死路径，
              # 换机器后这两个入口二进制就找不到 libetcd_wrapper.so（只能靠 LD_LIBRARY_PATH 兜）。
              # 包内布局是 二进制在 ksana_llm/bin、库在 ksana_llm/lib，所以安装 rpath 取
              # $ORIGIN:$ORIGIN/../lib；再用 BUILD_WITH_INSTALL_RPATH 让构建期目标也用同一份，
              # 彻底不写绝对 build 路径。
              "-DCMAKE_INSTALL_RPATH=$ORIGIN:$ORIGIN/../lib"
              -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
              ${_mc_extra_args}
              "-DCMAKE_CXX_FLAGS=${_mc_cxx_flags}"
              # tent builds libtent_shared.so / libtent_metrics.so as SHARED
              # with glog+gflags linked in statically. Localize archive-sourced
              # symbols so each keeps a private flag registry; tent's own API
              # symbols come from .o files and stay exported.
              "-DCMAKE_SHARED_LINKER_FLAGS=-L${MOONCAKE_DEPS_PREFIX}/lib -Wl,--exclude-libs,ALL"
              "-DCMAKE_MODULE_LINKER_FLAGS=-L${MOONCAKE_DEPS_PREFIX}/lib -Wl,--exclude-libs,ALL"
              -DCMAKE_EXE_LINKER_FLAGS=-L${MOONCAKE_DEPS_PREFIX}/lib
              -S ${_mc_source_arg}
              -B ${MOONCAKE_BUILD_ROOT})

    # transfer_engine carries tent_link_group's configured transports; no
    # directory/all target, benchmarks, or unused Store Python bindings.
    set(_mc_build_targets transfer_engine)
    if(_mc_with_store)
      list(APPEND _mc_build_targets mooncake_store mooncake_master mooncake_client)
    endif()
    if(WITH_ENCODER_TENT)
      list(APPEND _mc_build_targets tentpy)
    endif()
    _kllm_vendor_run("Mooncake libraries build" FALSE
      COMMAND ${CMAKE_COMMAND} --build ${MOONCAKE_BUILD_ROOT}
              --parallel ${_mc_nproc} --target ${_mc_build_targets})
    if(WITH_ENCODER_TENT)
      if(NOT EXISTS "${_mc_binding}")
        message(FATAL_ERROR "Mooncake tentpy did not produce the selected Python binding: ${_mc_binding}")
      endif()
      file(WRITE "${_mc_python_stamp}" "${_mc_python_identity}")
    endif()

    file(WRITE "${_mc_stamp}" "${_mc_identity}")
  endif()

# 把本次 cmake 树里 master/client 路径写给 setup.py，打进 whl 的 ksana_llm/bin/。
if(_mc_with_store)
  set(_mc_bin_dir "${MOONCAKE_BUILD_ROOT}/mooncake-store/src")
  file(WRITE "${CMAKE_BINARY_DIR}/mooncake_bin_paths.txt"
       "${_mc_bin_dir}/mooncake_master\n${_mc_bin_dir}/mooncake_client\n")
else()
  file(REMOVE "${CMAKE_BINARY_DIR}/mooncake_bin_paths.txt")
endif()

# ---------------------------------------------------------------------------
# 5. Build-tree layout and link targets
# ---------------------------------------------------------------------------
# The monorepo build nests the transfer-engine one level deeper than the
# standalone one; everything below goes through these two roots so the consumers
# never see the difference.
if(_mc_monorepo_layout)
  set(_mc_te ${MOONCAKE_BUILD_ROOT}/mooncake-transfer-engine)
  set(_mc_common_lib ${MOONCAKE_BUILD_ROOT}/mooncake-common/src/libmooncake_common.a)
else()
  set(_mc_te ${MOONCAKE_BUILD_ROOT})
  set(_mc_common_lib ${MOONCAKE_BUILD_ROOT}/mooncake-common-src/libmooncake_common.a)
endif()
set(_mc_tent ${_mc_te}/tent)

if(NOT EXISTS "${_mc_te}/src/libtransfer_engine.a")
  message(FATAL_ERROR
    "Mooncake artifacts not found at ${MOONCAKE_BUILD_ROOT}.\n"
    "Expected: ${_mc_te}/src/libtransfer_engine.a")
endif()

# libasio.so / libtent_metrics.so are DT_NEEDED but live in the sub-build tree,
# not next to the plugins. Consumers either stage them alongside the plugin (as
# setup.py does for the whl) or add these dirs to BUILD_RPATH.
set(MOONCAKE_RUNTIME_SHARED_LIBS
    ${MOONCAKE_BUILD_ROOT}/mooncake-common/libasio.so
    ${_mc_tent}/src/metrics/libtent_metrics.so
    # etcd HA backend: Go c-shared wrapper, DT_NEEDED by libmooncake_store (and
    # the master binary). Ship it so consumers find it via $ORIGIN / LD_LIBRARY_PATH.
    ${MOONCAKE_BUILD_ROOT}/mooncake-common/etcd/libetcd_wrapper.so)
set(MOONCAKE_RUNTIME_LIB_DIRS
    ${MOONCAKE_BUILD_ROOT}/mooncake-common
    ${_mc_tent}/src/metrics)

# Stage the exact SDK artifacts beside the source-build extension. The wheel
# consumes this manifest instead of guessing a Store/TE build tree or Python ABI.
set(_mc_required_runtime
    "${MOONCAKE_BUILD_ROOT}/mooncake-common/libasio.so"
    "${_mc_tent}/src/metrics/libtent_metrics.so")
set(_mc_package_files ${MOONCAKE_RUNTIME_SHARED_LIBS})
if(WITH_ENCODER_TENT)
  list(APPEND _mc_package_files "${_mc_binding}")
endif()
file(MAKE_DIRECTORY "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
file(WRITE "${CMAKE_BINARY_DIR}/mooncake_runtime_paths.txt" "")
foreach(_mc_file IN LISTS _mc_package_files)
  if(NOT EXISTS "${_mc_file}")
    if("${_mc_file}" IN_LIST _mc_required_runtime)
      message(FATAL_ERROR "Required Mooncake runtime is missing: ${_mc_file}")
    endif()
    continue()
  endif()
  get_filename_component(_mc_filename "${_mc_file}" NAME)
  configure_file("${_mc_file}" "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/${_mc_filename}" COPYONLY)
  file(APPEND "${CMAKE_BINARY_DIR}/mooncake_runtime_paths.txt"
       "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/${_mc_filename}\n")
endforeach()

# ---- usage requirements shared by both plugins ----
add_library(mooncake_headers INTERFACE)
target_include_directories(mooncake_headers INTERFACE
    ${MOONCAKE_SOURCE_ROOT}/mooncake-transfer-engine/include
    ${MOONCAKE_SOURCE_ROOT}/mooncake-transfer-engine/tent/include
    ${MOONCAKE_SOURCE_ROOT}/mooncake-common/include
    # glog / gflags / jsoncpp / yaml-cpp / hiredis / zstd / xxhash headers,
    # vendored privately rather than taken from the host.
    ${MOONCAKE_DEPS_PREFIX}/include)
# Mooncake headers transitively pull in glog (GLOG_USE_GLOG_EXPORT selects the
# modern symbol export mode upstream uses) and need C++20 for
# std::string::starts_with.
# ci-patch: ylt 头目录优先取子构建写的清单（FindYLT.cmake 的 KLLM_YLT_MANIFEST），
# 不再硬编码 FetchContent 的 _deps 布局；只有清单缺失（旧树 / 源码目录已被别人改过）时
# 才退化为按约定布局探测。缺这些目录时，没有 host ylt 的干净镜像会编不过：
# mooncake_connector.h → client_service.h → <ylt/util/tl/expected.hpp>。
set(_kllm_ylt_dirs "")
set(_kllm_ylt_manifest "${MOONCAKE_BUILD_ROOT}/ylt_include_dirs.txt")
if(EXISTS "${_kllm_ylt_manifest}")
  file(STRINGS "${_kllm_ylt_manifest}" _kllm_ylt_dirs)
endif()
if(_kllm_ylt_dirs)
  message(STATUS "ylt include dirs from sub-build manifest: ${_kllm_ylt_dirs}")
else()
  set(_kllm_ylt_src "${MOONCAKE_BUILD_ROOT}/_deps/yalantinglibs-src/include")
  if(EXISTS "${_kllm_ylt_src}")
    set(_kllm_ylt_dirs
        "${_kllm_ylt_src}"
        "${_kllm_ylt_src}/ylt/thirdparty"
        "${_kllm_ylt_src}/ylt/standalone")
    message(STATUS "ylt include dirs from FetchContent layout probe: ${_kllm_ylt_dirs}")
  endif()
endif()
if(_kllm_ylt_dirs)
  target_include_directories(mooncake_headers INTERFACE ${_kllm_ylt_dirs})
endif()

target_compile_definitions(mooncake_headers INTERFACE GLOG_USE_GLOG_EXPORT USE_TENT)
# ha_types.h 的 ValidateHABackendAvailability 是按 STORE_USE_ETCD 编译期开关的 inline
# 函数；add_compile_definitions 是目录作用域，传不到下游消费者。若 store 侧开了 etcd，
# 消费方 TU（libmooncake_connector）也必须带同一宏，否则 etcd:// 入口会被判不可用。
if(_mc_with_store)
  target_compile_definitions(mooncake_headers INTERFACE STORE_USE_ETCD)
endif()
target_compile_features(mooncake_headers INTERFACE cxx_std_20)

# ---- the archives ----
# --whole-archive: the store/TE/tent engine objects register themselves through
# static initializers a plain archive link would drop.
kllm_keep_existing(_mc_whole_archives
    ${_mc_te}/src/libtransfer_engine.a
    ${_mc_te}/src/common/base/libbase.a
    ${_mc_common_lib}
    ${_mc_tent}/src/libtent.a)
if(WITH_CUDA)
  list(APPEND _mc_whole_archives ${_mc_tent}/src/platform/cuda/libplatform_cuda.a)
endif()

# Transports and metastores: which ones exist depends on the sub-build's own
# CUDA / RDMA / io_uring / CURL probes. Order is load-bearing (hp_tcp before
# hp_tcp_core, xport_uring before liburing), hence a filtered list, not a glob.
set(_mc_cuda_archives "")
if(WITH_CUDA)
  kllm_keep_existing(_mc_cuda_archives
      ${_mc_tent}/src/transport/nvlink/libtent_xport_nvlink.a
      ${_mc_tent}/src/transport/mnnvl/libtent_xport_mnnvl.a
      ${_mc_tent}/src/transport/gds/libtent_xport_gds.a)
endif()
kllm_keep_existing(_mc_plain_archives
    ${_mc_tent}/src/platform/libtent_platform_all.a
    ${_mc_tent}/src/transport/tcp/libtent_xport_tcp.a
    ${_mc_tent}/src/transport/hp_tcp/libtent_xport_hp_tcp.a
    ${_mc_tent}/src/transport/hp_tcp/libtent_xport_hp_tcp_core.a
    ${_mc_tent}/src/transport/bufio/libtent_xport_bufio.a
    ${_mc_tent}/src/transport/shm/libtent_xport_shm.a
    ${_mc_tent}/src/transport/rdma/libtent_xport_rdma.a
    ${_mc_tent}/src/transport/io_uring/libtent_xport_uring.a
    ${_mc_cuda_archives}
    ${_mc_tent}/src/metastore/libmetastore_redis.a
    ${_mc_tent}/src/metastore/libmetastore_http.a
    ${MOONCAKE_DEPS_PREFIX}/lib/libglog.a
    ${MOONCAKE_DEPS_PREFIX}/lib/libjsoncpp.a
    ${MOONCAKE_DEPS_PREFIX}/lib/libyaml-cpp.a
    ${MOONCAKE_DEPS_PREFIX}/lib/libhiredis.a
    ${MOONCAKE_DEPS_PREFIX}/lib/liburing.a
    ${MOONCAKE_DEPS_PREFIX}/lib/libgflags.a)

# Retain the plugin's private registry even when a transitive shared gflags
# dependency has already satisfied its symbols. Embedded consumers resolve
# flags against the project's gflags target instead, so keep the gflags-free
# list separate.
set(_mc_no_gflags_archives ${_mc_plain_archives})
list(REMOVE_ITEM _mc_no_gflags_archives ${MOONCAKE_DEPS_PREFIX}/lib/libgflags.a)
set(_mc_plugin_archives ${_mc_no_gflags_archives}
    "$<LINK_LIBRARY:WHOLE_ARCHIVE,${MOONCAKE_DEPS_PREFIX}/lib/libgflags.a>")

# mlx5: the CUDA IBGDA transport object references mlx5dv_devx_*; without
# libmlx5 dlopen fails on "undefined symbol: mlx5dv_devx_free_uar".
set(_mc_system_libs ibverbs rdmacm numa pthread)
if(WITH_CUDA)
  list(APPEND _mc_system_libs mlx5 cudart)
  if(EXISTS "${_mc_tent}/src/transport/gds/libtent_xport_gds.a")
    # GDS 静态库依赖 cuFile，使用子构建实际选中的库保持链接配置一致。
    load_cache(${MOONCAKE_BUILD_ROOT} READ_WITH_PREFIX _mc_ CUFILE_LIB)
    if(NOT EXISTS "${_mc_CUFILE_LIB}")
      message(FATAL_ERROR "Mooncake GDS transport requires its configured cuFile library: ${_mc_CUFILE_LIB}")
    endif()
    list(APPEND _mc_system_libs "${_mc_CUFILE_LIB}")
  endif()
endif()

if(WITH_KUNLUN AND ENABLE_PD_V2_MOONCAKE)
  list(APPEND _mc_system_libs
      "${_mc_kunlun_xre}/so/libxpurt.so"
      "${_mc_kunlun_xre}/so/libcudart.so")
endif()

# ---- pd_v2's backend: transfer-engine + TENT ----
add_library(mooncake_tent INTERFACE)
target_link_libraries(mooncake_tent INTERFACE
    mooncake_headers
    -Wl,--whole-archive ${_mc_whole_archives} -Wl,--no-whole-archive
    ${_mc_tent}/src/metrics/libtent_metrics.so
    ${_mc_plugin_archives}
    ${_mc_system_libs}
    ${MOONCAKE_BUILD_ROOT}/mooncake-common/libasio.so)
# Both plugins are dlopen'd RTLD_GLOBAL next to torch_serving.so, which also
# links gflags. Without this, gflags' global registry (FLAGS_flagfile, ...) is
# exported from several modules at once, gflags sees `flagfile` registered twice
# and the process aborts at startup ("flag 'flagfile' ... being linked both
# statically and dynamically"). --exclude-libs,ALL localizes every symbol coming
# from a static archive; the factory entry points live in object files, not
# archives, so they stay exported.
target_link_options(mooncake_tent INTERFACE -Wl,--exclude-libs,ALL)

# The native Encoder receiver links directly into torch_serving, whose process already
# owns the project's gflags registry. Reusing the plugin-oriented link line
# above would pull a second, private libgflags.a into the same ELF object; both
# copies run their static flag registrars and abort before main() with
# "flag 'flagfile' was defined more than once". Keep the isolated archive for
# the dlopen'd PDv2 plugin, but expose an embedded variant which resolves all
# Mooncake/glog flag references against the project's one gflags target.
add_library(mooncake_tent_embedded INTERFACE)
target_link_libraries(mooncake_tent_embedded INTERFACE
    mooncake_headers
    # This dependency is propagated through static Encoder targets. Raw
    # --whole-archive flags are de-duplicated and reordered by CMake while the
    # archive paths are propagated, leaving an empty flag pair in the final
    # torch_serving link line. Bind the feature to the archives so the final
    # consumer cannot separate them (and so TENT's registration objects and
    # mooncake_common definitions are retained in the in-process backend).
    "$<LINK_LIBRARY:WHOLE_ARCHIVE,${_mc_whole_archives}>"
    ${_mc_tent}/src/metrics/libtent_metrics.so
    ${_mc_no_gflags_archives}
    ${_mc_system_libs}
    ${MOONCAKE_BUILD_ROOT}/mooncake-common/libasio.so
    gflags)
target_link_options(mooncake_tent_embedded INTERFACE -Wl,--exclude-libs,ALL)

# ---- global_cache_connector's backend: the above plus mooncake-store ----
# Kept as its own flat link line rather than linking mooncake_tent: nesting two
# --whole-archive fences on one command line is fragile.
if(_mc_with_store)
  set(_mc_store_lib ${MOONCAKE_BUILD_ROOT}/mooncake-store/src/libmooncake_store.a)
  if(NOT EXISTS "${_mc_store_lib}")
    message(FATAL_ERROR "Mooncake store artifact not found: ${_mc_store_lib}")
  endif()

  # device can put the project's shared gflags earlier on the plugin link line.
  # A normal libgflags.a is then not extracted: glog's flag registrars resolve
  # against the host registry and register the embedded glog flags twice.
  # Reuse the private-registry archive list above; --exclude-libs,ALL below
  # binds its references locally while keeping the connector factory exported.
  add_library(mooncake_store_real INTERFACE)
  target_link_libraries(mooncake_store_real INTERFACE
      mooncake_headers
      -Wl,--whole-archive ${_mc_store_lib} ${_mc_whole_archives} -Wl,--no-whole-archive
      ${MOONCAKE_BUILD_ROOT}/mooncake-store/src/cachelib_memory_allocator/libcachelib_memory_allocator.a
      ${MOONCAKE_BUILD_ROOT}/mooncake-store/src/local_ssd/libmooncake_local_ssd.a
      ${_mc_tent}/src/metrics/libtent_metrics.so
      ${_mc_plugin_archives}
      ${MOONCAKE_DEPS_PREFIX}/lib/libzstd.a
      ${MOONCAKE_DEPS_PREFIX}/lib/libxxhash.a
      ${_mc_system_libs}
      curl
      ${MOONCAKE_BUILD_ROOT}/mooncake-common/libasio.so
      # etcd HA: archive 成员(etcd_helper.o)引用 wrapper 符号,归档不会传递
      # DT_NEEDED,必须在消费方链表里显式给出,否则 dlopen(RTLD_NOW) 报 undefined symbol。
      ${MOONCAKE_BUILD_ROOT}/mooncake-common/etcd/libetcd_wrapper.so)
  target_link_options(mooncake_store_real INTERFACE -Wl,--exclude-libs,ALL)
  target_include_directories(mooncake_store_real INTERFACE
      ${MOONCAKE_SOURCE_ROOT}/mooncake-store/include
      ${MOONCAKE_SOURCE_ROOT}/mooncake-store/include/cachelib_memory_allocator
      ${MOONCAKE_SOURCE_ROOT}/mooncake-store/include/cachelib_memory_allocator/include
      ${MOONCAKE_SOURCE_ROOT}/mooncake-store/include/cachelib_memory_allocator/fake_include)
  target_compile_definitions(mooncake_store_real INTERFACE
      YLT_ENABLE_IBV CONFIG_ERDMA USE_HTTP WITH_METRICS)
  # ylt's coro_rpc client, reached through the store headers.
  target_compile_options(mooncake_store_real INTERFACE -fcoroutines)
endif()

message(STATUS "Mooncake ref:    ${PD_V2_MOONCAKE_REF}")
message(STATUS "Mooncake source: ${MOONCAKE_SOURCE_ROOT}")
message(STATUS "Mooncake deps:   ${MOONCAKE_DEPS_PREFIX}")
message(STATUS "Mooncake build:  ${MOONCAKE_BUILD_ROOT} (store=${_mc_with_store})")
