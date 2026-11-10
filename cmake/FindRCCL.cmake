# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
#
# Find the RCCL libraries (ROCm Communication Collectives Library)
# RCCL provides NCCL-compatible API for AMD/Hygon GPUs.
#
# The following variables are optionally searched for defaults:
#   RCCL_ROOT: Base directory where RCCL is installed
#   RCCL_INCLUDE_DIR: Directory where RCCL header is found
#   RCCL_LIB_DIR: Directory where RCCL library is found
#
# The following are set after configuration is done:
#   RCCL_FOUND
#   RCCL_INCLUDE_DIRS
#   RCCL_LIBRARIES
#
# RCCL uses NCCL-compatible API, so the header is rccl/rccl.h but defines
# nccl types (ncclComm_t, ncclUniqueId, etc.)

set(RCCL_INCLUDE_DIR $ENV{RCCL_INCLUDE_DIR} CACHE PATH "Folder contains RCCL headers")
set(RCCL_LIB_DIR $ENV{RCCL_LIB_DIR} CACHE PATH "Folder contains RCCL libraries")

# Keep package hints local: an RCCL override must not change unrelated dependency lookup.
set(_RCCL_ROOT_HINTS ${RCCL_ROOT} $ENV{RCCL_ROOT} ${DTK_ROOT} $ENV{DTK_ROOT}
    ${HIP_PATH} $ENV{ROCM_PATH} /opt/dtk /opt/rocm)

# RCCL header: rccl/rccl.h provides NCCL-compatible API
find_path(RCCL_INCLUDE_DIRS
  NAMES rccl/rccl.h
  HINTS ${RCCL_INCLUDE_DIR} ${_RCCL_ROOT_HINTS}
  PATH_SUFFIXES include rccl/include)

SET(RCCL_LIBNAME "rccl")

find_library(RCCL_LIBRARIES
  NAMES ${RCCL_LIBNAME}
  HINTS ${RCCL_LIB_DIR} ${_RCCL_ROOT_HINTS}
  PATH_SUFFIXES lib lib64 rccl/lib)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(RCCL DEFAULT_MSG RCCL_INCLUDE_DIRS RCCL_LIBRARIES)

if(RCCL_FOUND)
  message(STATUS "Found RCCL (include: ${RCCL_INCLUDE_DIRS}, library: ${RCCL_LIBRARIES})")
  mark_as_advanced(RCCL_INCLUDE_DIRS RCCL_LIBRARIES)

  # Also set NCCL variables for compatibility with code that uses NCCL naming
  set(NCCL_INCLUDE_DIRS ${RCCL_INCLUDE_DIRS} CACHE PATH "NCCL-compatible include dirs (RCCL)")
  set(NCCL_LIBRARIES ${RCCL_LIBRARIES} CACHE FILEPATH "NCCL-compatible library (RCCL)")
  set(NCCL_FOUND TRUE)
endif()
