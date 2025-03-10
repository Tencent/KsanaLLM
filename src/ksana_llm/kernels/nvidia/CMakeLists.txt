
file(GLOB_RECURSE TRITON_SRCS *.cpp)
list(FILTER TRITON_SRCS EXCLUDE REGEX ".*test.cpp")

find_package(CUDA REQUIRED)

add_library(llm_kernels_nvidia_kernel_triton STATIC ${TRITON_SRCS})
target_link_libraries(llm_kernels_nvidia_kernel_triton PUBLIC utils "${TORCH_LIBRARIES}"  -lcuda -lcudart ksana_llm_libs 
                      llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_moe
                      ${CUDA_LIBRARIES})

# for test
file(GLOB_RECURSE TRITON_TEST_SRCS *test.cpp)
cc_test(llm_kernels_nvidia_kernel_triton_test SRCS ${TRITON_TEST_SRCS} DEPS
    llm_kernels_nvidia_utils llm_kernels_nvidia_kernel_triton)

