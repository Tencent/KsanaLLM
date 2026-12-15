# Copyright 2026 Tencent Inc.  All rights reserved.

add_library(llm_kernels_nvidia_kernel_humming_wfp4afp8_decode_moe STATIC
  humming_wfp4afp8_decode_moe.cu humming_moe_finalize.cu)
set_target_properties(llm_kernels_nvidia_kernel_humming_wfp4afp8_decode_moe PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_STANDARD 17
  CUDA_RESOLVE_DEVICE_SYMBOLS ON)

# Compile sm_90a (wgmma) on Hopper when HAS_SM90A is enabled; avoid redundant sm_90
# fallback alongside 90a or extra sm_80/86 codegen on 89/90/120 multi-arch builds.
# When only <sm_89 archs are built, leave CUDA_ARCHITECTURES inherited so link symbols exist.
set(_decode_moe_archs "")
if(HAS_SM89)
  list(APPEND _decode_moe_archs 89)
endif()
if(HAS_SM90A)
  list(APPEND _decode_moe_archs 90a)
elseif(HAS_SM90)
  list(APPEND _decode_moe_archs 90)
endif()
if(HAS_SM120)
  list(APPEND _decode_moe_archs 120)
endif()
if(HAS_SM120A)
  list(APPEND _decode_moe_archs 120a)
endif()
if(_decode_moe_archs)
  set_target_properties(llm_kernels_nvidia_kernel_humming_wfp4afp8_decode_moe PROPERTIES
    CUDA_ARCHITECTURES "${_decode_moe_archs}")
endif()

target_link_libraries(llm_kernels_nvidia_kernel_humming_wfp4afp8_decode_moe PUBLIC -lcudart)

cc_test(llm_kernels_nvidia_kernel_humming_wfp4afp8_decode_moe_test
  SRCS humming_moe_finalize_test.cu
  DEPS llm_kernels_nvidia_kernel_humming_wfp4afp8_decode_moe)
