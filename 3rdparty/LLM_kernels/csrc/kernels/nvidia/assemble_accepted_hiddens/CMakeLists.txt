# Copyright 2025 Tencent Inc.  All rights reserved.

# set kernels target
file(GLOB_RECURSE ASSEMBLE_ACCEPTED_HIDDENS_SRCS *.cu)
list(FILTER ASSEMBLE_ACCEPTED_HIDDENS_SRCS EXCLUDE REGEX ".*test.cu")
add_library(llm_kernels_nvidia_kernel_assemble_accepted_hiddens STATIC ${ASSEMBLE_ACCEPTED_HIDDENS_SRCS})
set_property(TARGET llm_kernels_nvidia_kernel_assemble_accepted_hiddens PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET llm_kernels_nvidia_kernel_assemble_accepted_hiddens PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_link_libraries(llm_kernels_nvidia_kernel_assemble_accepted_hiddens PUBLIC -lcublas -lcudart -lcublasLt)

# for test
file(GLOB_RECURSE ASSEMBLE_ACCEPTED_HIDDENS_TEST_SRCS *test.cu)
cc_test(llm_kernels_nvidia_kernel_assemble_accepted_hiddens_test SRCS ${ASSEMBLE_ACCEPTED_HIDDENS_TEST_SRCS} DEPS 
    llm_kernels_nvidia_utils
    llm_kernels_nvidia_kernel_assemble_accepted_hiddens)
    