/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/hygon/aiter_custom_all_reduce_wrapper.h"

#include <hsa/hsa_ext_amd.h>

#include <string>

#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <vector>

// The installed AITER headers are also used with newer ROCm clang versions,
// where __amdgpu_buffer_rsrc_t and __builtin_amdgcn_make_buffer_rsrc are
// compiler builtins. DTK clang 17 does not expose them. OPUS parses its buffer
// helpers unconditionally even though custom-allreduce does not instantiate
// those helpers, so provide the standard four-dword AMD resource descriptor
// locally for this translation unit.
#if defined(DTK_ENV) && defined(__clang__) && __clang_major__ <= 17
using __amdgpu_buffer_rsrc_t = int __attribute__((ext_vector_type(4)));
__device__ inline __amdgpu_buffer_rsrc_t KsanaMakeAmdBufferResource(void* ptr, uint16_t stride, unsigned int size,
                                                                    unsigned int flags) {
  const auto address = reinterpret_cast<uint64_t>(ptr);
  return {static_cast<int>(address),
          static_cast<int>(static_cast<unsigned int>(address >> 32) | (static_cast<unsigned int>(stride) << 16)),
          static_cast<int>(size), static_cast<int>(flags)};
}
__device__ signed char KsanaRawBufferLoadI8(__amdgpu_buffer_rsrc_t resource, int voffset, int soffset,
                                            int auxiliary) __asm("llvm.amdgcn.raw.buffer.load.i8");
__device__ void KsanaRawBufferStoreI8(signed char value, __amdgpu_buffer_rsrc_t resource, int voffset, int soffset,
                                      int auxiliary) __asm("llvm.amdgcn.raw.buffer.store.i8");
#  define __builtin_amdgcn_make_buffer_rsrc(ptr, stride, size, flags) \
    KsanaMakeAmdBufferResource((ptr), (stride), (size), (flags))
#  define __builtin_amdgcn_raw_buffer_load_b8(resource, voffset, soffset, auxiliary) \
    KsanaRawBufferLoadI8((resource), (voffset), (soffset), (auxiliary))
#  define __builtin_amdgcn_raw_buffer_store_b8(value, resource, voffset, soffset, auxiliary) \
    KsanaRawBufferStoreI8((value), (resource), (voffset), (soffset), (auxiliary))
#endif

// Match RCCL's BF16 sum conversion when the same request switches between
// large prefill and custom-allreduce-sized decode or prefix-hit batches.
#pragma push_macro("OPUS_FP32_to_BF16_DEFAULT")
#undef OPUS_FP32_to_BF16_DEFAULT
#define OPUS_FP32_to_BF16_DEFAULT 0  // Round to nearest, ties to even.
#include "custom_all_reduce.cuh"
#pragma pop_macro("OPUS_FP32_to_BF16_DEFAULT")

namespace ksana_llm {

namespace {

// The registered input is reused by every collective. AITER synchronizes
// matching blocks, but a subsequent staging copy may overwrite data while a
// different block on the peer is still reading it. A separate stream-ordered
// barrier makes completion of all preceding blocks visible before either
// rank overwrites the shared input; it is also safe during graph replay.
__global__ void WaitForPeerReaders(aiter::RankSignals signals, aiter::Signal* local, int rank) {
  aiter::start_sync<2>(signals, local, rank);
  aiter::end_sync<2>(signals, local, rank);
}

void StageRegisteredInput(aiter::CustomAllreduce* collective, void* registered_input, const void* input, size_t bytes,
                          hipStream_t stream) {
  WaitForPeerReaders<<<1, 32, 0, stream>>>(collective->sg_, collective->self_sg_, collective->rank_);
  HIP_CALL(hipGetLastError());
  HIP_CALL(hipMemcpyAsync(registered_input, input, bytes, hipMemcpyDeviceToDevice, stream));
}

bool IsEmptyIpcHandle(const hipIpcMemHandle_t& handle) {
  const hipIpcMemHandle_t empty{};
  return std::memcmp(&handle, &empty, sizeof(handle)) == 0;
}

}  // namespace

size_t GetAiterCustomAllReduceMetaSize() { return sizeof(aiter::Signal); }

bool AllocateAiterCustomAllReduceBuffer(void** ptr, size_t bytes, std::string* error) {
  if (ptr == nullptr || bytes == 0) {
    if (error != nullptr) *error = "invalid AITER custom-allreduce buffer allocation arguments";
    return false;
  }
  *ptr = nullptr;
  const hipError_t status = hipExtMallocWithFlags(ptr, bytes, hipDeviceMallocUncached);
  if (status != hipSuccess) {
    if (error != nullptr) {
      *error = "hipDeviceMallocUncached allocation failed: " + std::string(hipGetErrorString(status));
    }
    *ptr = nullptr;
    return false;
  }
  return true;
}

void FreeAiterCustomAllReduceBuffer(void* ptr) {
  if (ptr != nullptr) HIP_CALL(hipFree(ptr));
}

bool CreateAiterCustomAllReduce(void** handle, void* meta, void* rank_data, size_t rank_data_bytes,
                                void* registered_input, const hipIpcMemHandle_t* meta_ipc_handles,
                                const hipIpcMemHandle_t* input_ipc_handles, int rank, int world_size,
                                std::string* error) {
  try {
    if (handle == nullptr || meta == nullptr || rank_data == nullptr || registered_input == nullptr ||
        meta_ipc_handles == nullptr || input_ipc_handles == nullptr || world_size != 2 || rank < 0 ||
        rank >= world_size) {
      if (error != nullptr) *error = "invalid AITER custom-allreduce initialization arguments";
      return false;
    }

    // Peer access alone also admits PCIe transports on which the IPC polling
    // kernels are not coherent. Admit only the verified direct HSL/XGMI path.
    int device = -1;
    HIP_CALL(hipGetDevice(&device));
    if (device != rank) {
      if (error != nullptr) *error = "AITER rank must match the current visible HIP device";
      return false;
    }
    for (int peer = 0; peer < world_size; ++peer) {
      if (peer == device) continue;
      for (bool reverse : {false, true}) {
        const int from = reverse ? peer : device;
        const int to = reverse ? device : peer;
        int access = 0;
        uint32_t link_type = 0;
        uint32_t hops = 0;
        HIP_CALL(hipDeviceCanAccessPeer(&access, from, to));
        HIP_CALL(hipExtGetLinkTypeAndHopCount(from, to, &link_type, &hops));
        if (!access || link_type != HSA_AMD_LINK_INFO_TYPE_XGMI || hops != 1) {
          if (error != nullptr) {
            *error = "AITER IPC collectives require direct HSL/XGMI peers: visible devices " + std::to_string(from) +
                     "->" + std::to_string(to) + ", HIP link_type=" + std::to_string(link_type) +
                     ", hops=" + std::to_string(hops);
          }
          return false;
        }
      }
    }

    // The engine must complete the two-phase IPC handle exchange before the
    // first decode launch. Reject missing handles here instead of passing an
    // all-zero handle to hipIpcOpenMemHandle, whose error lacks rank/buffer
    // context and may leave peer ranks waiting in a collective.
    for (int peer = 0; peer < world_size; ++peer) {
      if (IsEmptyIpcHandle(meta_ipc_handles[peer]) || IsEmptyIpcHandle(input_ipc_handles[peer])) {
        if (error != nullptr) {
          *error = "missing AITER custom-allreduce IPC handle for rank " + std::to_string(peer);
        }
        return false;
      }
    }

    std::vector<const void*> meta_handles(world_size);
    std::vector<const void*> input_handles(world_size);
    std::vector<int64_t> offsets(world_size, 0);
    for (int peer = 0; peer < world_size; ++peer) {
      meta_handles[peer] = &meta_ipc_handles[peer];
      input_handles[peer] = &input_ipc_handles[peer];
    }

    auto custom_ar = std::make_unique<aiter::CustomAllreduce>(reinterpret_cast<aiter::Signal*>(meta), rank_data,
                                                              rank_data_bytes, meta_handles.data(), offsets, rank,
                                                              /*fully_connected=*/true, aiter::ARTransport::IPC);
    custom_ar->register_input_buffer(input_handles.data(), offsets.data(), registered_input);
    *handle = custom_ar.release();
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr) *error = e.what();
    return false;
  }
}

bool InvokeAiterCustomAllReduceBf16(void* handle, const void* input, void* output, size_t element_count,
                                    void* registered_input, size_t registered_input_bytes, hipStream_t stream,
                                    std::string* error) {
  try {
    const size_t input_bytes = element_count * sizeof(opus::bf16_t);
    if (handle == nullptr || input == nullptr || output == nullptr || registered_input == nullptr ||
        input_bytes > registered_input_bytes || input_bytes % 16 != 0) {
      if (error != nullptr) *error = "invalid AITER custom-allreduce BF16 launch arguments";
      return false;
    }

    auto* custom_ar = static_cast<aiter::CustomAllreduce*>(handle);
    StageRegisteredInput(custom_ar, registered_input, input, input_bytes, stream);
    custom_ar->allreduce<opus::bf16_t>(stream, static_cast<opus::bf16_t*>(registered_input),
                                       static_cast<opus::bf16_t*>(output), static_cast<int>(element_count),
                                       /*use_new=*/true, /*is_broadcast_reg_outptr=*/false);
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr) *error = e.what();
    return false;
  }
}

bool InvokeAiterCustomAllGatherLastDimBf16(void* handle, const void* input, void* output, size_t element_count,
                                           size_t last_dim_elements, void* registered_input,
                                           size_t registered_input_bytes, hipStream_t stream, std::string* error) {
  try {
    const size_t input_bytes = element_count * sizeof(opus::bf16_t);
    if (handle == nullptr || input == nullptr || output == nullptr || registered_input == nullptr ||
        element_count == 0 || last_dim_elements == 0 || element_count % last_dim_elements != 0 ||
        input_bytes > registered_input_bytes || input_bytes % 16 != 0) {
      if (error != nullptr) *error = "invalid AITER custom-allgather BF16 launch arguments";
      return false;
    }

    auto* custom_ar = static_cast<aiter::CustomAllreduce*>(handle);
    StageRegisteredInput(custom_ar, registered_input, input, input_bytes, stream);
    custom_ar->dispatchAllGather<opus::bf16_t>(stream, static_cast<opus::bf16_t*>(registered_input),
                                               static_cast<opus::bf16_t*>(output), static_cast<int>(element_count),
                                               static_cast<int>(last_dim_elements), /*gather_dim=*/1);
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr) *error = e.what();
    return false;
  }
}

void DestroyAiterCustomAllReduce(void* handle) { delete static_cast<aiter::CustomAllreduce*>(handle); }

}  // namespace ksana_llm
