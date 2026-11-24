# Copyright 2026 Tencent Inc.  All rights reserved.
# Run with: cmake -P cmake/tests/kunlun_mooncake_abi_test.cmake
include("${CMAKE_CURRENT_LIST_DIR}/../kunlun_mooncake_abi.cmake")

if(TEST_INVALID_ABI)
  kllm_kunlun_mooncake_layout("unknown" "/third_party" abi prefix deps store te)
  message(FATAL_ERROR "Invalid ABI was accepted")
endif()

kllm_kunlun_mooncake_layout("False" "/third_party" abi0 prefix0 deps0 store0 te0)
kllm_kunlun_mooncake_layout("True" "/third_party" abi1 prefix1 deps1 store1 te1)
if(NOT abi0 STREQUAL "0" OR NOT abi1 STREQUAL "1")
  message(FATAL_ERROR "Torch ABI was not mapped to the expected C++ ABI")
endif()
foreach(_name prefix deps store te)
  if("${${_name}0}" STREQUAL "${${_name}1}")
    message(FATAL_ERROR "ABI 0 and ABI 1 unexpectedly share ${_name}")
  endif()
  if(NOT "${${_name}0}" MATCHES "_abi0$" OR NOT "${${_name}1}" MATCHES "_abi1$")
    message(FATAL_ERROR "${_name} is not ABI-specific")
  endif()
endforeach()
if(NOT prefix0 STREQUAL "/third_party/install/mooncake_pd_v2_deps_kunlun_abi0"
   OR NOT store1 STREQUAL "/third_party/build/mooncake_store_kunlun_abi1"
   OR NOT te0 STREQUAL "/third_party/build/mooncake_pd_v2_kunlun_abi0")
  message(FATAL_ERROR "Unexpected Kunlun Mooncake layout")
endif()

execute_process(COMMAND "${CMAKE_COMMAND}" -DTEST_INVALID_ABI=ON -P "${CMAKE_CURRENT_LIST_FILE}"
                RESULT_VARIABLE _invalid_rc OUTPUT_QUIET ERROR_QUIET)
if(_invalid_rc EQUAL 0)
  message(FATAL_ERROR "Unknown Torch ABI must fail configuration")
endif()
message(STATUS "Kunlun Mooncake ABI layout tests passed")
