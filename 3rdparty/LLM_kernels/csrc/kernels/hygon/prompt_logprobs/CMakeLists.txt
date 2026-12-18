# Copyright 2026 Tencent Inc.  All rights reserved.

file(GLOB_RECURSE PROMPT_LOGPROBS_SRCS *.hip)
list(FILTER PROMPT_LOGPROBS_SRCS EXCLUDE REGEX ".*test\\.hip")
add_library(llm_kernels_hygon_kernel_prompt_logprobs STATIC ${PROMPT_LOGPROBS_SRCS})
set_property(TARGET llm_kernels_hygon_kernel_prompt_logprobs PROPERTY POSITION_INDEPENDENT_CODE ON)
