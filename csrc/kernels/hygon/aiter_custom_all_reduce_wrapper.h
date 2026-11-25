/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <string>

namespace ksana_llm {

size_t GetAiterCustomAllReduceMetaSize();

// AITER's DTK IPC kernels poll peer signal/input memory directly. These
// buffers must be uncached so writes become visible across HCUs.
bool AllocateAiterCustomAllReduceBuffer(void** ptr, size_t bytes, std::string* error);
void FreeAiterCustomAllReduceBuffer(void* ptr);

// Thin C++ facade around AITER's IPC custom-allreduce implementation. Keeping
// the AITER class out of public headers prevents HIP device definitions from
// leaking into normal C++ translation units.
bool CreateAiterCustomAllReduce(void** handle, void* meta, void* rank_data, size_t rank_data_bytes,
                                void* registered_input, const hipIpcMemHandle_t* meta_ipc_handles,
                                const hipIpcMemHandle_t* input_ipc_handles, int rank, int world_size,
                                std::string* error);

bool InvokeAiterCustomAllReduceBf16(void* handle, const void* input, void* output, size_t element_count,
                                    void* registered_input, size_t registered_input_bytes, hipStream_t stream,
                                    std::string* error);

// Gather a BF16 tensor along its last dimension directly into the final
// contiguous layout. The local input is staged in the registered IPC buffer,
// making the launch safe for both eager execution and graph replay.
bool InvokeAiterCustomAllGatherLastDimBf16(void* handle, const void* input, void* output, size_t element_count,
                                           size_t last_dim_elements, void* registered_input,
                                           size_t registered_input_bytes, hipStream_t stream, std::string* error);

void DestroyAiterCustomAllReduce(void* handle);

}  // namespace ksana_llm
