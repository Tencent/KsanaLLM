# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
# sccache support.
#
# Why this file exists: sccache keys a compilation on the preprocessed output
# plus the command line, and both embed absolute paths. Two checkouts at
# different directories (e.g. <root>/KsanaLLM and <root>/KsanaLLM_copy)
# therefore never share objects, despite identical sources and flags.
#
# Three things are needed together — verified on sccache 0.20.0, gcc 12.2,
# nvcc 12.8, rebuilding the same file in two checkouts:
#
#   launcher + -ffile-prefix-map   this file. Removes the source root from the
#                                  command line, DWARF and __FILE__, for every
#                                  target including add_subdirectory()ed third
#                                  party trees.
#   basedirs                       sccache strips a base prefix from absolute
#                                  -I / -isystem paths and from the line markers
#                                  in the preprocessed output.
#   hash_working_directory = false sccache otherwise folds the absolute cwd
#                                  into the key, which defeats basedirs on its
#                                  own. (basedirs alone: 0% hits. Both: 100%.)
#
# Two mechanisms, because CMake can express only the first: a compiler launcher
# is a bare command, not an environment, so basedirs has to reach the sccache
# server through its config file or SCCACHE_BASEDIRS. This module generates
# both a config file and a sourcing script under the build dir.
#
# Do NOT set CMAKE_USE_RELATIVE_PATHS (the usual advice for this problem): it is
# a documented no-op since CMake 3.4 and never affected the Ninja generator.
# ==============================================================================

# Default from env KSANA_USE_SCCACHE when set, so CI can switch it off without
# touching the cmake command line; -DKSANA_USE_SCCACHE still wins.
if(DEFINED ENV{KSANA_USE_SCCACHE} AND NOT "$ENV{KSANA_USE_SCCACHE}" STREQUAL "")
  set(_ksana_use_sccache_default "$ENV{KSANA_USE_SCCACHE}")
else()
  set(_ksana_use_sccache_default ON)
endif()
option(KSANA_USE_SCCACHE "Use sccache as compiler launcher when it is installed"
  ${_ksana_use_sccache_default})
# Plain variables, deliberately not CACHE: a CMake cache entry stores
# "<value>;<type>;<docstring>" internally, and list()/foreach() expand that whole
# string, so a docstring containing ';' (or any future edit adding one) leaks
# into the value. Normal variables expand to their value only.
#
# Each one is taken from -D first, then from the same-named environment
# variable, then defaults. Env is there so per-host settings (a machine's own
# base dir) can live in a shell profile instead of every cmake command line.
# KSANA_SCCACHE_BASEDIR in env uses ':' as separator like PATH; -D uses ';'.
if(NOT DEFINED KSANA_SCCACHE_BASEDIR)
  if(DEFINED ENV{KSANA_SCCACHE_BASEDIR})
    string(REPLACE ":" ";" KSANA_SCCACHE_BASEDIR "$ENV{KSANA_SCCACHE_BASEDIR}")
  else()
    set(KSANA_SCCACHE_BASEDIR "")
  endif()
endif()
if(NOT DEFINED KSANA_SCCACHE_CONFIG_DIR)
  if(DEFINED ENV{KSANA_SCCACHE_CONFIG_DIR})
    set(KSANA_SCCACHE_CONFIG_DIR "$ENV{KSANA_SCCACHE_CONFIG_DIR}")
  else()
    set(KSANA_SCCACHE_CONFIG_DIR "")
  endif()
endif()
if(NOT DEFINED KSANA_SCCACHE_NO_AUTO_BASEDIR)
  if(DEFINED ENV{KSANA_SCCACHE_NO_AUTO_BASEDIR})
    set(KSANA_SCCACHE_NO_AUTO_BASEDIR "$ENV{KSANA_SCCACHE_NO_AUTO_BASEDIR}")
  else()
    set(KSANA_SCCACHE_NO_AUTO_BASEDIR OFF)
  endif()
endif()

# ---------------------------------------------------------------------------
# Longest common ancestor of two absolute directories, component by component.
# Prefix comparison alone is not enough: /a/bc and /a/b are not nested.
# ---------------------------------------------------------------------------
function(_ksana_common_ancestor out_var path_a path_b)
  string(REPLACE "\\" "/" _a "${path_a}")
  string(REPLACE "\\" "/" _b "${path_b}")
  string(REPLACE "/" ";" _a_parts "${_a}")
  string(REPLACE "/" ";" _b_parts "${_b}")

  set(_common "")
  set(_i 0)
  list(LENGTH _a_parts _a_len)
  list(LENGTH _b_parts _b_len)
  while(_i LESS _a_len AND _i LESS _b_len)
    list(GET _a_parts ${_i} _part)
    list(GET _b_parts ${_i} _other)
    if(NOT _part STREQUAL _other)
      break()
    endif()
    if(NOT _part STREQUAL "")
      string(APPEND _common "/${_part}")
    endif()
    math(EXPR _i "${_i} + 1")
  endwhile()

  if(_common STREQUAL "")
    set(_common "/")
  endif()
  set(${out_var} "${_common}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# Phase 1: must run BEFORE project() — the launcher applies to the first
# language check, and HIP reads CMAKE_HIP_COMPILER_LAUNCHER when it initializes.
# ---------------------------------------------------------------------------
function(ksana_sccache_enable_launcher)
  if(NOT KSANA_USE_SCCACHE)
    message(STATUS "sccache: disabled by KSANA_USE_SCCACHE=OFF")
    return()
  endif()

  # sccache >= 0.9 rejects the old SCCACHE_REDIS=redis://... with "`username`,
  # `password` and `db` has no effect when `url` is set". The server then fails
  # to start and EVERY compile through the launcher fails, so flag it early.
  if(DEFINED ENV{SCCACHE_REDIS})
    message(WARNING
      "sccache: SCCACHE_REDIS is obsolete and breaks the 0.20 server. Remove it "
      "from the environment and use:\n"
      "  SCCACHE_REDIS_ENDPOINT=<host:port or redis://host:port>")
  endif()
  find_program(SCCACHE_PROGRAM sccache)
  if(NOT SCCACHE_PROGRAM)
    message(STATUS "sccache: not found in PATH, compiling without compiler launcher")
    return()
  endif()

  # A broken launcher breaks every compile, so probe it here and fall back to
  # direct compilation rather than failing at ninja time. --show-stats is the
  # cheapest command that forces the background server to start.
  execute_process(
    COMMAND "${SCCACHE_PROGRAM}" --show-stats
    RESULT_VARIABLE _ksana_cc_rc
    OUTPUT_VARIABLE _ksana_cc_out
    ERROR_VARIABLE _ksana_cc_err
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_STRIP_TRAILING_WHITESPACE
  )
  if(NOT _ksana_cc_rc EQUAL 0)
    message(WARNING
      "sccache: 'sccache --show-stats' failed (${_ksana_cc_rc}): ${_ksana_cc_err}\n"
      "sccache: disabling compiler launcher for this build")
    return()
  endif()
  if(NOT DEFINED ENV{SCCACHE_CONF} AND NOT DEFINED ENV{SCCACHE_BASEDIRS})
    message(STATUS
      "sccache: no SCCACHE_CONF / SCCACHE_BASEDIRS in the environment yet, so the "
      "running server has no base directory and cache keys still carry absolute "
      "paths. Source the generated sccache_env.sh (path printed below) and re-run "
      "cmake from that shell.")
  endif()

  # The sccache server is a per-user singleton and reads its config ONCE, when it
  # starts. A later checkout that exports a different SCCACHE_CONF does not
  # reconfigure it: the client passes the env through, the already-running server
  # keeps its old basedirs and silently drops every path of the other root, so
  # that checkout gets 0% hits while its own stats look healthy. Verified the hard
  # way. Warn when the server's list does not cover this source root.
  # CMAKE_MATCH_N is overwritten by every later regex, so snapshot it here.
  string(REGEX MATCH "Base directories +([^\n]*)" _ksana_cc_basedir_line "${_ksana_cc_out}")
  set(_ksana_cc_basedir_raw "${CMAKE_MATCH_1}")
  if(_ksana_cc_basedir_raw MATCHES "\\(none\\)")
    set(_ksana_cc_servedirs "")
  else()
    string(REPLACE "," ";" _ksana_cc_servedirs "${_ksana_cc_basedir_raw}")
  endif()
  set(_ksana_cc_covered FALSE)
  foreach(_d IN LISTS _ksana_cc_servedirs)
    string(STRIP "${_d}" _d)
    if(_d STREQUAL "")
      continue()
    endif()
    string(FIND "${CMAKE_SOURCE_DIR}/" "${_d}" _ksana_pos)
    if(_ksana_pos EQUAL 0)
      set(_ksana_cc_covered TRUE)
      break()
    endif()
  endforeach()
  if(NOT _ksana_cc_covered)
    message(WARNING
      "sccache: the running server normalizes paths against "
      "'${_ksana_cc_basedir_raw}', which does not cover '${CMAKE_SOURCE_DIR}'. "
      "Every compile here will miss. The server is a singleton and only reads "
      "SCCACHE_CONF at startup, so restart it in a shell that has the right "
      "config:\n"
      "  sccache --stop-server && sccache --start-server")
  endif()

  # Per-compile base directory (sccache >= 0.21).
  #
  # The server is a per-user singleton and reads SCCACHE_CONF once, at startup,
  # so its basedirs can normalize only ONE checkout's paths. A second checkout
  # sharing that server then misses everything -- measured 0 hits on the second
  # tree while its own stats looked healthy. Relisting roots and restarting the
  # server per checkout does not scale to one directory per MR, and a restart
  # kills compiles running in other checkouts.
  #
  # sccache 0.21.0 added per-compile basedirs (mozilla/sccache#3065): the value
  # in the COMPILE's environment replaces the server's for that compile. The
  # launcher is the one place that can carry it into every compile without
  # touching the user's shell, so each checkout normalizes against its own root
  # and Redis stays shared. Verified on 0.21.0: server basedirs pointed at an
  # unrelated directory, two checkouts each exporting their own root, second
  # checkout hit the first one's entry with no server restart.
  #
  # On older versions the variable is still harmless: the client that starts the
  # server passes it, which is the ClickHouse launcher trick, but a checkout
  # joining an already-running server gets nothing. Warn so the version gap is
  # visible instead of turning into silent 0% hits.
  set(_ksana_sccache_ver "")
  execute_process(
    COMMAND "${SCCACHE_PROGRAM}" --version
    OUTPUT_VARIABLE _ksana_ver_out
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(_ksana_ver_out MATCHES "([0-9]+)\\.([0-9]+)\\.([0-9]+)")
    set(_ksana_sccache_ver "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}.${CMAKE_MATCH_3}")
    if(CMAKE_MATCH_1 LESS 1 AND CMAKE_MATCH_2 LESS 21)
      message(WARNING
        "sccache: ${_ksana_sccache_ver} does not support per-compile "
        "SCCACHE_BASEDIRS (needs >= 0.21.0). Each checkout will only hit the "
        "cache if the running server's basedirs already cover '${CMAKE_SOURCE_DIR}'. "
        "Install 0.21.0+ on every machine: tools/sccache_env.sh ensure")
    endif()
  endif()

  set(_ksana_per_compile_basedirs "${CMAKE_SOURCE_DIR}")
  string(REGEX REPLACE "/+$" "" _ksana_per_compile_basedirs "${_ksana_per_compile_basedirs}")

  # Keep the server alive across idle periods so its counters and the loaded
  # config survive between builds. SCCACHE_IDLE_TIMEOUT is an environment
  # variable only -- the `[server] idle_timeout` key makes the whole config file
  # fail to parse on 0.21 (verified: basedirs then come back empty).
  if(NOT DEFINED KSANA_SCCACHE_IDLE_TIMEOUT)
    set(KSANA_SCCACHE_IDLE_TIMEOUT "86400")
  endif()

  # Deliberately NOT SCCACHE_CONF. That variable REPLACES the server's config
  # file, and this repo's per-checkout file only carries basedirs + the
  # preprocessor-mode flag -- no cache backends. Shipping it made every compile
  # that restarted the server fall back to sccache's defaults: disk cache in
  # ~/.cache/sccache (missing everything already built) and no Redis. Verified:
  # `Cache location  Local disk: "~/.cache/sccache"`, 10 GiB default.
  # The backend settings live in the global config written once by
  # `tools/sccache_env.sh init`, which sccache reads when SCCACHE_CONF is unset;
  # per-compile SCCACHE_BASEDIRS then overrides just the base directories.
  set(_ksana_launcher_prefix
    env
    "SCCACHE_BASEDIRS=${_ksana_per_compile_basedirs}"
    "SCCACHE_IDLE_TIMEOUT=${KSANA_SCCACHE_IDLE_TIMEOUT}")

  set(CMAKE_C_COMPILER_LAUNCHER
    ${_ksana_launcher_prefix} "${SCCACHE_PROGRAM}" PARENT_SCOPE)
  set(CMAKE_CXX_COMPILER_LAUNCHER
    ${_ksana_launcher_prefix} "${SCCACHE_PROGRAM}" PARENT_SCOPE)
  set(CMAKE_CUDA_COMPILER_LAUNCHER
    env "SCCACHE_BASEDIRS=${_ksana_per_compile_basedirs}" "${SCCACHE_PROGRAM}" PARENT_SCOPE)
  set(CMAKE_HIP_COMPILER_LAUNCHER
    env "SCCACHE_BASEDIRS=${_ksana_per_compile_basedirs}" "${SCCACHE_PROGRAM}" PARENT_SCOPE)

  message(STATUS "sccache: launcher enabled (${SCCACHE_PROGRAM} ${_ksana_sccache_ver}), "
    "per-compile basedirs '${_ksana_per_compile_basedirs}'")
endfunction()

# ---------------------------------------------------------------------------
# Warn when a path shared between machines falls inside a base directory: it is
# normalized on this host but not on a host whose basedirs do not cover it, so
# the two sides hash different strings.
# ---------------------------------------------------------------------------
function(_ksana_report_shared_paths basedirs)
  if(NOT DEFINED TRITON_KERNEL_PATH AND NOT DEFINED THIRD_PARTY_PATH)
    return()
  endif()
  set(_ksana_shared_paths "")
  if(DEFINED TRITON_KERNEL_PATH AND NOT TRITON_KERNEL_PATH STREQUAL "")
    list(APPEND _ksana_shared_paths "${TRITON_KERNEL_PATH}")
  endif()
  if(DEFINED THIRD_PARTY_PATH AND NOT THIRD_PARTY_PATH STREQUAL "")
    list(APPEND _ksana_shared_paths "${THIRD_PARTY_PATH}")
  endif()
  foreach(_shared IN LISTS _ksana_shared_paths)
    foreach(_base IN LISTS ${basedirs})
      if(_base STREQUAL "")
        continue()
      endif()
      string(FIND "${_shared}/" "${_base}/" _pos)
      if(_pos EQUAL 0)
        message(WARNING
          "sccache: shared path '${_shared}' is inside base dir '${_base}'. It is "
          "normalized on this host but not on a host whose basedirs do not cover "
          "it, so C/C++ objects will not be shared. Put shared paths outside every "
          "basedir, or add that root to KSANA_SCCACHE_BASEDIR on every machine.")
      endif()
    endforeach()
  endforeach()
  message(STATUS
    "sccache: TRITON_KERNEL_PATH='${TRITON_KERNEL_PATH}' is baked into every "
    "compile command; another machine must use the identical absolute path AND "
    "cover it with basedirs the same way this host does.")
endfunction()

# ---------------------------------------------------------------------------
# Phase 2: after project() (roots known), before the first target is created.
# ---------------------------------------------------------------------------
function(ksana_sccache_enable_path_remap)
  if(NOT KSANA_USE_SCCACHE OR NOT SCCACHE_PROGRAM)
    return()
  endif()

  # Trailing slashes: either form must produce a valid TOML string and a flag
  # the compiler will actually see.
  string(REGEX REPLACE "/+$" "" _ksana_src "${CMAKE_SOURCE_DIR}")
  string(REGEX REPLACE "/+$" "" _ksana_bin "${CMAKE_BINARY_DIR}")

  # Build root first on purpose. An out-of-tree build dir usually sits inside
  # the source root, and the first matching map wins; mapping the nested prefix
  # first keeps the two distinguishable in DWARF and __FILE__. -ffile-prefix-map
  # already subsumes the -fdebug-/-fmacro- variants, do not add those as well.
  add_compile_options(
    "-ffile-prefix-map=${_ksana_bin}=./build"
    "-ffile-prefix-map=${_ksana_src}=."
  )
  # nvcc/hipcc are drivers: forward the host flag with -Xcompiler, one option
  # per flag so the comma-separated form cannot glue them together.
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler=-ffile-prefix-map=${_ksana_bin}=./build>"
    "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler=-ffile-prefix-map=${_ksana_src}=.>"
    "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-Xcompiler=-ffile-prefix-map=${_ksana_bin}=./build>"
    "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-Xcompiler=-ffile-prefix-map=${_ksana_src}=.>"
  )

  # --- base directories ---------------------------------------------------
  # This list is what sccache strips from -I / -isystem / line-marker paths
  # before hashing. A checkout only shares an entry with another checkout when
  # the path SUFFIX left after stripping is identical, so listing several roots
  # helps only if the trees below them are laid out the same way. Verified
  # matrix on sccache 0.20:
  #   basedirs=[/A,/B], both trees .../proj/src/x.cpp   -> hit
  #   basedirs=[/A] only, second tree under /B           -> miss
  #   basedirs=[/A,/B], different suffixes               -> miss
  set(_ksana_basedirs "")
  if(NOT KSANA_SCCACHE_NO_AUTO_BASEDIR)
    # Always include the root that the paths on THIS machine actually start
    # with, otherwise this machine's own keys keep absolute paths and miss.
    set(_ksana_local_base "")
    if("${KSANA_SCCACHE_BASEDIR}" STREQUAL "")
      _ksana_common_ancestor(_ksana_local_base "${_ksana_src}" "${_ksana_bin}")
      if(_ksana_local_base STREQUAL "/")
        # Source on one mount, build dir on another (-B /tmp/y), say. A base dir of / strips
        # every absolute path from every project, which lets unrelated trees
        # collide, so fall back to the source root and say so.
        message(WARNING
          "sccache: '${_ksana_src}' and '${_ksana_bin}' share no common ancestor "
          "below '/'. Using the source root instead; pass "
          "-DKSANA_SCCACHE_BASEDIR=<dir covering both> to keep build-tree paths "
          "relative too.")
        set(_ksana_local_base "${_ksana_src}")
      endif()
    else()
      # First entry of the user list is this machine's own root by convention
      # (the one containing this source tree); keep the rest as given.
      list(GET KSANA_SCCACHE_BASEDIR 0 _ksana_local_base)
    endif()
    list(APPEND _ksana_basedirs "${_ksana_local_base}")
  endif()
  # Extra roots for OTHER machines' checkouts. Always appended, even with
  # KSANA_SCCACHE_NO_AUTO_BASEDIR, because that switch only governs the guess.
  if(NOT "${KSANA_SCCACHE_BASEDIR}" STREQUAL "")
    foreach(_dir IN LISTS KSANA_SCCACHE_BASEDIR)
      list(APPEND _ksana_basedirs "${_dir}")
    endforeach()
  endif()
  if(NOT _ksana_basedirs)
    message(WARNING
      "sccache: no base directory. Cross-checkout cache hits will not happen.")
  endif()
  # TOML array literal: unique, no trailing slashes, drop the root that we
  # refuse as a single value (a bare "/" entry is as harmful as a bare "/").
  set(_ksana_basedir_toml "")
  set(_seen "")
  foreach(_dir IN LISTS _ksana_basedirs)
    string(REGEX REPLACE "/+$" "" _dir "${_dir}")
    if(_dir STREQUAL "" OR _dir STREQUAL "/" OR _dir IN_LIST _seen)
      continue()
    endif()
    list(APPEND _seen "${_dir}")
    if(_ksana_basedir_toml STREQUAL "")
      set(_ksana_basedir_toml "\"${_dir}\"")
    else()
      set(_ksana_basedir_toml "${_ksana_basedir_toml}, \"${_dir}\"")
    endif()
  endforeach()
  if(_ksana_basedir_toml STREQUAL "")
    message(FATAL_ERROR
      "sccache: every candidate base directory was '/'. Pass a real directory "
      "with -DKSANA_SCCACHE_BASEDIR=..., a base dir of '/' would let unrelated "
      "checkouts share cache entries.")
  endif()

  # --- generated sccache config -------------------------------------------
  # One config per checkout: parallel worktrees must not share one file, and
  # hashing the source root keeps them apart. SCCACHE_CONF is the documented way
  # to load it, and a file (not SCCACHE_BASEDIRS) is used because both keys have
  # to travel together — basedirs alone does not produce hits.
  string(MD5 _ksana_tag "${_ksana_src}")
  set(_ksana_conf_dir "${CMAKE_BINARY_DIR}")
  if(KSANA_SCCACHE_CONFIG_DIR)
    set(_ksana_conf_dir "${KSANA_SCCACHE_CONFIG_DIR}")
  endif()
  set(_ksana_conf "${_ksana_conf_dir}/sccache_${_ksana_tag}.conf")
  set(_ksana_env "${_ksana_conf_dir}/sccache_env_${_ksana_tag}.sh")

  # Cache backends, taken from the environment at configure time. This file is
  # not what the launcher uses (the launcher ships only per-compile basedirs, so
  # the global config written by tools/sccache_env.sh init supplies the backends);
  # it exists for anyone who sources sccache_env_<tag>.sh by hand, and an
  # SCCACHE_CONF that lacks the backends silently drops to sccache's defaults --
  # disk in ~/.cache/sccache and no Redis.
  set(_ksana_chain_toml "")
  if(DEFINED ENV{SCCACHE_MULTILEVEL_CHAIN} AND NOT "$ENV{SCCACHE_MULTILEVEL_CHAIN}" STREQUAL "")
    string(REPLACE "," ";" _ksana_chain_list "$ENV{SCCACHE_MULTILEVEL_CHAIN}")
  else()
    set(_ksana_chain_list "disk;redis")
  endif()
  foreach(_c IN LISTS _ksana_chain_list)
    string(STRIP "${_c}" _c)
    if(_c STREQUAL "")
      continue()
    endif()
    # A chain step with no configuration makes the server refuse to start.
    if(_c STREQUAL "redis" AND (NOT DEFINED ENV{SCCACHE_REDIS_ENDPOINT} OR "$ENV{SCCACHE_REDIS_ENDPOINT}" STREQUAL ""))
      continue()
    endif()
    if(_ksana_chain_toml STREQUAL "")
      set(_ksana_chain_toml "\"${_c}\"")
    else()
      set(_ksana_chain_toml "${_ksana_chain_toml}, \"${_c}\"")
    endif()
  endforeach()
  if(_ksana_chain_toml STREQUAL "")
    set(_ksana_chain_toml "\"disk\"")
  endif()

  set(_ksana_backend_toml "
[cache.multilevel]
chain = [${_ksana_chain_toml}]

[cache.disk]
dir = \"${_ksana_bin}/.sccache\"
")
  if(DEFINED ENV{SCCACHE_DIR} AND NOT "$ENV{SCCACHE_DIR}" STREQUAL "")
    set(_ksana_disk_dir "$ENV{SCCACHE_DIR}")
    set(_ksana_backend_toml "
[cache.multilevel]
chain = [${_ksana_chain_toml}]

[cache.disk]
dir = \"${_ksana_disk_dir}\"
")
  endif()
  if(DEFINED ENV{SCCACHE_CACHE_SIZE} AND NOT "$ENV{SCCACHE_CACHE_SIZE}" STREQUAL "")
    string(REGEX MATCH "^([0-9]+)([GgMmKk]?)$" _m "$ENV{SCCACHE_CACHE_SIZE}")
    if(_m)
      set(_bytes "${CMAKE_MATCH_1}")
      if(CMAKE_MATCH_2 STREQUAL "G" OR CMAKE_MATCH_2 STREQUAL "g")
        math(EXPR _bytes "${_bytes} * 1073741824")
      elseif(CMAKE_MATCH_2 STREQUAL "M" OR CMAKE_MATCH_2 STREQUAL "m")
        math(EXPR _bytes "${_bytes} * 1048576")
      elseif(CMAKE_MATCH_2 STREQUAL "K" OR CMAKE_MATCH_2 STREQUAL "k")
        math(EXPR _bytes "${_bytes} * 1024")
      endif()
      string(APPEND _ksana_backend_toml "size = ${_bytes}\n")
    endif()
  endif()
  if(DEFINED ENV{SCCACHE_REDIS_ENDPOINT} AND NOT "$ENV{SCCACHE_REDIS_ENDPOINT}" STREQUAL "")
    set(_ep "$ENV{SCCACHE_REDIS_ENDPOINT}")
    string(REGEX REPLACE "^redis(s)?://" "" _ep "${_ep}")
    string(REGEX REPLACE "/.*$" "" _ep "${_ep}")
    string(APPEND _ksana_backend_toml "\n[cache.redis]\nendpoint = \"${_ep}\"\n")
    if(DEFINED ENV{SCCACHE_REDIS_PASSWORD} AND NOT "$ENV{SCCACHE_REDIS_PASSWORD}" STREQUAL "")
      string(APPEND _ksana_backend_toml "password = \"$ENV{SCCACHE_REDIS_PASSWORD}\"\n")
    endif()
  endif()

  file(WRITE "${_ksana_conf}"
"# Generated by cmake/ccache.cmake for ${_ksana_src}
# A checkout shares an entry with another checkout only when the path suffix
# left after stripping a base directory is identical. Nothing below the base
# directory may differ between machines: same relative layout, same compiler
# path, same toolkit versions.
basedirs = [${_ksana_basedir_toml}]
${_ksana_backend_toml}
[cache.disk.preprocessor_cache_mode]
# Required: with this true the absolute working directory is part of the key,
# so basedirs cannot make two checkouts agree.
hash_working_directory = false
")

  file(WRITE "${_ksana_env}"
"# Generated by cmake/ccache.cmake. Source before configure/build:
#   . ${_ksana_env}
export SCCACHE_CONF='${_ksana_conf}'
")
  # Broken ssl in a conda interpreter breaks every pip call CMake makes (the
  # CUTLASS kernel generator does one per configure). Only hint it, never set it
  # here: LD_PRELOAD is process-global and would also hit git/ld, whose ldap
  # module then fails on symbols this libcrypto no longer exports.
  if(DEFINED ENV{KSANA_PYTHON_LD_PRELOAD})
    file(APPEND "${_ksana_env}"
"# Note: for configure, prepend a python wrapper that sets
#   LD_PRELOAD=$ENV{KSANA_PYTHON_LD_PRELOAD}
# Do not export LD_PRELOAD globally: git/ld break on it.
")
  endif()

  message(STATUS "sccache: prefix maps  '${_ksana_bin}=./build' '${_ksana_src}=.'")
  message(STATUS "sccache: base dirs    [${_ksana_basedir_toml}]")
  message(STATUS "sccache: config       '${_ksana_conf}'")
  message(STATUS "sccache: source this INSIDE the same shell as the build: . ${_ksana_env}")
  message(STATUS "sccache: then 'sccache --stop-server' once so the server reloads the config")

  # TRITON_KERNEL_PATH reaches the compiler as -DTRITON_KERNEL_PATH="<abs path>".
  # sccache does normalize paths inside arguments, but only those covered by a
  # base directory, and it picks ONE base per translation unit. Measured
  # (docs/sccache_validation_report.md): two checkouts that both pass the same
  # literal /data1/triton_kernel_files still get different cache keys when only
  # one of them lists /data1 as a base dir, because one side normalizes the path
  # to "triton_kernel_files" and the other keeps it absolute. Adding the shared
  # root to basedirs on both sides made the keys identical again.
  #
  # So a shared path must be EITHER outside every machine's basedirs (nothing is
  # normalized anywhere) OR listed in basedirs on every machine. Warn here so a
  # deployment that mixes the two cases is caught at configure time.
  # TRITON_KERNEL_PATH is resolved later (it depends on SM, which CMake only
  # knows after the platform block), so the check runs again from
  # ksana_sccache_check_shared_paths() once it exists.
  if(DEFINED TRITON_KERNEL_PATH AND NOT TRITON_KERNEL_PATH STREQUAL "")
    _ksana_report_shared_paths("${_ksana_basedirs}")
  endif()
endfunction()

# Called after TRITON_KERNEL_PATH is final. Separate function because that value
# is computed after project()/platform selection, i.e. after this module ran.
function(ksana_sccache_check_shared_paths)
  if(NOT KSANA_USE_SCCACHE OR NOT SCCACHE_PROGRAM)
    return()
  endif()
  set(_ksana_basedirs "${KSANA_SCCACHE_BASEDIR}")
  _ksana_report_shared_paths("${_ksana_basedirs}")
endfunction()
