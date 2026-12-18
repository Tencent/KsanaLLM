# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
#
# Configure-time helpers for vendoring third-party dependencies into a private
# install prefix.
#
# Sub-builds driven with execute_process() (Mooncake and friends) are separate
# cmake processes: they can't see KsanaLLM's add_subdirectory'd targets and must
# resolve deps through find_package/find_library. Rather than rely on host -dev
# packages (missing on some CI images), build the small ones from source into a
# prefix the sub-builds get via CMAKE_PREFIX_PATH.
#
# Each follows the same shape — skip if installed, fetch if absent, configure,
# build, install, fail loudly. kllm_vendor_dep() is that shape, once.

include_guard(GLOBAL)
include(FetchContent)
include(ProcessorCount)

# kllm_keep_existing(<out-var> <path>...)
#
# Copy the paths that exist on disk into <out-var>, preserving order. Used for
# link lines of full paths to sub-build artifacts whose presence depends on the
# sub-build's own CUDA/RDMA/CURL probes: that build already ran at configure
# time, so EXISTS is reliable here. Order matters for static archives, so this
# filters a hand-written list rather than globbing the build tree.
function(kllm_keep_existing out_var)
  set(_kept "")
  foreach(_path IN LISTS ARGN)
    if(EXISTS "${_path}")
      list(APPEND _kept "${_path}")
    endif()
  endforeach()
  set(${out_var} "${_kept}" PARENT_SCOPE)
endfunction()

# _kllm_vendor_run(<label> <optional> COMMAND ... [WORKING_DIRECTORY ...])
#
# execute_process() with the output captured and reported on failure. When
# <optional> is true a failure is a warning and _KLLM_VENDOR_FAILED is set in
# the caller's scope so it can skip the remaining steps.
function(_kllm_vendor_run label optional)
  execute_process(${ARGN}
    RESULT_VARIABLE _rc
    OUTPUT_VARIABLE _out
    ERROR_VARIABLE _err)
  if(NOT _rc EQUAL 0)
    set(_msg "${label} failed (exit ${_rc})\nOUTPUT:\n${_out}\nERROR:\n${_err}")
    if(optional)
      message(WARNING "${_msg}")
      set(_KLLM_VENDOR_FAILED TRUE PARENT_SCOPE)
    else()
      message(FATAL_ERROR "${_msg}")
    endif()
  endif()
endfunction()

# kllm_vendor_dep(NAME <name> PREFIX <install-prefix> SOURCE_DIR <dir>
#                 [BUILD_DIR <dir>] [REPO <git-url> TAG <ref>] [SUBDIR <rel>]
#                 [MARKER <rel-to-prefix>] [CONFIG_PKG <pkg>/<config>.cmake]
#                 [ARGS <cmake-cache-arg>...] [AUTOTOOLS] [OPTIONAL])
#
#   MARKER / CONFIG_PKG  "already installed" probes; at least one is required.
#                        CONFIG_PKG expands to lib/, lib64/ and share/ under
#                        <prefix>/<libdir>/cmake/. Any hit skips the whole dep.
#   SOURCE_DIR           reused as-is when it already holds the project; only
#                        fetched from REPO/TAG otherwise.
#   SUBDIR               the CMake project's subdirectory (zstd, xxHash).
#   AUTOTOOLS            ./configure && make install instead of CMake.
#   OPTIONAL             warn instead of failing (the consumer degrades).
function(kllm_vendor_dep)
  cmake_parse_arguments(V
      "AUTOTOOLS;OPTIONAL"
      "NAME;PREFIX;SOURCE_DIR;BUILD_DIR;REPO;TAG;SUBDIR;MARKER;CONFIG_PKG"
      "ARGS"
      ${ARGN})
  if(NOT V_NAME OR NOT V_PREFIX OR NOT V_SOURCE_DIR)
    message(FATAL_ERROR "kllm_vendor_dep: NAME, PREFIX and SOURCE_DIR are required")
  endif()

  # ---- already installed? ----
  set(_markers "")
  if(V_MARKER)
    list(APPEND _markers "${V_PREFIX}/${V_MARKER}")
  endif()
  if(V_CONFIG_PKG)
    foreach(_libdir lib lib64 share)
      list(APPEND _markers "${V_PREFIX}/${_libdir}/cmake/${V_CONFIG_PKG}")
    endforeach()
  endif()
  if(NOT _markers)
    message(FATAL_ERROR "kllm_vendor_dep(${V_NAME}): MARKER or CONFIG_PKG is required")
  endif()
  foreach(_marker IN LISTS _markers)
    if(EXISTS "${_marker}")
      return()
    endif()
  endforeach()

  # ---- source ----
  if(V_SUBDIR)
    set(_project_dir "${V_SOURCE_DIR}/${V_SUBDIR}")
  else()
    set(_project_dir "${V_SOURCE_DIR}")
  endif()
  if(V_AUTOTOOLS)
    set(_source_probe "${V_SOURCE_DIR}/configure")
  else()
    set(_source_probe "${_project_dir}/CMakeLists.txt")
  endif()
  if(NOT EXISTS "${_source_probe}")
    if(NOT V_REPO)
      message(FATAL_ERROR
        "kllm_vendor_dep(${V_NAME}): no source at ${_source_probe} and no REPO "
        "to fetch it from.")
    endif()
    message(STATUS "Fetching ${V_NAME} ${V_TAG}")
    FetchContent_Populate(kllm_vendor_${V_NAME}
        GIT_REPOSITORY ${V_REPO}
        GIT_TAG ${V_TAG}
        GIT_SHALLOW TRUE
        # Skip the per-configure git fetch: slow, and it fails behind proxies
        # the child process doesn't inherit. To refresh, bump TAG and delete
        # the source dir.
        UPDATE_DISCONNECTED TRUE
        SOURCE_DIR ${V_SOURCE_DIR})
  endif()

  # ---- build + install ----
  message(STATUS "Installing ${V_NAME} at ${V_PREFIX}")
  set(_KLLM_VENDOR_FAILED FALSE)
  ProcessorCount(_nproc)
  if(_nproc EQUAL 0)
    set(_nproc 8)
  endif()

  if(V_AUTOTOOLS)
    _kllm_vendor_run("${V_NAME} configure" ${V_OPTIONAL}
      COMMAND ./configure --prefix=${V_PREFIX} --libdir=${V_PREFIX}/lib
      WORKING_DIRECTORY ${V_SOURCE_DIR})
    if(NOT _KLLM_VENDOR_FAILED)
      _kllm_vendor_run("${V_NAME} build/install" ${V_OPTIONAL}
        COMMAND make -C ${V_SOURCE_DIR} ENABLE_SHARED=0 install)
    endif()
    return()
  endif()

  if(V_BUILD_DIR)
    set(_build_dir "${V_BUILD_DIR}")
  else()
    set(_build_dir "${V_PREFIX}-build/${V_NAME}")
  endif()
  file(MAKE_DIRECTORY ${_build_dir})
  _kllm_vendor_run("${V_NAME} configure" ${V_OPTIONAL}
    COMMAND ${CMAKE_COMMAND}
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_POSITION_INDEPENDENT_CODE=ON
            -DCMAKE_INSTALL_PREFIX=${V_PREFIX}
            -DCMAKE_INSTALL_LIBDIR=lib
            ${V_ARGS}
            -S ${_project_dir}
            -B ${_build_dir})
  if(NOT _KLLM_VENDOR_FAILED)
    _kllm_vendor_run("${V_NAME} build/install" ${V_OPTIONAL}
      COMMAND ${CMAKE_COMMAND} --build ${_build_dir} --target install --parallel ${_nproc})
  endif()
endfunction()
