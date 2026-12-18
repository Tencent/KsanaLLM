# Copyright 2026 Tencent Inc. All rights reserved.

function(ksana_require_existing_submodule source_root relative_path)
  set(submodule_dir "${source_root}/${relative_path}")
  if(NOT EXISTS "${submodule_dir}/.git")
    message(FATAL_ERROR "Required local submodule is missing: ${relative_path}")
  endif()
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" ls-tree HEAD -- "${relative_path}"
    WORKING_DIRECTORY "${source_root}"
    RESULT_VARIABLE entry_result OUTPUT_VARIABLE entry ERROR_VARIABLE entry_error
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT entry_result EQUAL 0 OR NOT entry MATCHES "^160000 commit ([0-9a-f]+)[\t ]")
    message(FATAL_ERROR "Cannot read recorded submodule revision for ${relative_path}: ${entry_error}")
  endif()
  set(expected_head "${CMAKE_MATCH_1}")
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" rev-parse --verify HEAD
    WORKING_DIRECTORY "${submodule_dir}"
    RESULT_VARIABLE head_result OUTPUT_VARIABLE actual_head ERROR_VARIABLE head_error
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT head_result EQUAL 0)
    message(FATAL_ERROR "Cannot read local submodule revision for ${relative_path}: ${head_error}")
  endif()
  if(NOT actual_head STREQUAL expected_head)
    message(FATAL_ERROR
      "Local submodule ${relative_path} is at ${actual_head}, expected ${expected_head}. "
      "Use the recorded revision; offline mode will not update it.")
  endif()
  # Working-tree changes are allowed: project patches are applied after this check.
  message(STATUS "Using recorded local submodule ${relative_path}: ${actual_head}")
endfunction()
