# Copyright 2026 Tencent Inc.  All rights reserved.
#
# Keep Mooncake's C++ dependencies and both sub-build modes separate by Torch ABI.
function(kllm_kunlun_mooncake_layout torch_abi third_party out_abi out_prefix out_deps_build out_store_build out_te_build)
  if("${torch_abi}" STREQUAL "True")
    set(_abi 1)
  elseif("${torch_abi}" STREQUAL "False")
    set(_abi 0)
  else()
    message(FATAL_ERROR "Unknown Kunlun Torch C++ ABI '${torch_abi}'; expected True or False.")
  endif()

  set(${out_abi} "${_abi}" PARENT_SCOPE)
  set(${out_prefix} "${third_party}/install/mooncake_pd_v2_deps_kunlun_abi${_abi}" PARENT_SCOPE)
  set(${out_deps_build} "${third_party}/build/mooncake_deps_kunlun_abi${_abi}" PARENT_SCOPE)
  set(${out_store_build} "${third_party}/build/mooncake_store_kunlun_abi${_abi}" PARENT_SCOPE)
  set(${out_te_build} "${third_party}/build/mooncake_pd_v2_kunlun_abi${_abi}" PARENT_SCOPE)
endfunction()
