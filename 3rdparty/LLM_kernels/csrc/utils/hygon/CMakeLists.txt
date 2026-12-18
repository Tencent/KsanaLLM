# Copyright 2026 Tencent Inc.  All rights reserved.

# DCU/HIP utils library — provides the shared utilities (ParseNpyIntro / ParseNpyHeader, etc.)
# defined in ../common.cc. Mirrors the nvidia/zixiao/ascend pattern.
add_library(llm_kernels_hygon_utils STATIC ../common.cc)
set_property(TARGET llm_kernels_hygon_utils PROPERTY POSITION_INDEPENDENT_CODE ON)
