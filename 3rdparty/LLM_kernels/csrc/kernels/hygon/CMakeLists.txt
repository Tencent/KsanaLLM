# Copyright 2026 Tencent Inc.  All rights reserved.

include(${CMAKE_CURRENT_LIST_DIR}/../../../cmake/triton_gen_parallel.cmake)
ksana_triton_gen_init()

add_subdirectory(embedding)
add_subdirectory(layernorm)
add_subdirectory(activation)
add_subdirectory(gemm_wrapper)
add_subdirectory(add)
add_subdirectory(assemble)
add_subdirectory(rotary_embedding)
add_subdirectory(attention)
add_subdirectory(argmax)
add_subdirectory(arithmetic)
add_subdirectory(permute)
add_subdirectory(prompt_logprobs)
add_subdirectory(gdn_decode)
add_subdirectory(gdn_verify)
add_subdirectory(gdn_prefill)

ksana_triton_gen_run()
