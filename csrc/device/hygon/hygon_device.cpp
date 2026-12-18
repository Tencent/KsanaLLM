/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <iostream>

#include "device/device_types.h"
#include "device/hygon/hip_utils.h"
#include "device/hygon/hygon_device.h"

namespace ksana_llm {

StreamT<DEVICE_TYPE_HYGON>::StreamT() { HIP_CHECK(hipStreamCreate(&hip_stream_)); }

void StreamT<DEVICE_TYPE_HYGON>::Destroy() { HIP_CHECK(hipStreamDestroy(hip_stream_)); }

hipStream_t& StreamT<DEVICE_TYPE_HYGON>::Get() { return hip_stream_; }

hipEvent_t& EventT<DEVICE_TYPE_HYGON>::Get() { return hip_event_; }

template <>
void EventCreateT<DEVICE_TYPE_HYGON>(EventT<DEVICE_TYPE_HYGON>* event) {
  HIP_CHECK(hipEventCreate(&(event->Get())));
}

template <>
void EventCreateWithFlagsT(EventT<DEVICE_TYPE_HYGON>* event, unsigned int flags) {
  HIP_CHECK(hipEventCreateWithFlags(&(event->Get()), flags));
}

template <>
void EventDestroyT<DEVICE_TYPE_HYGON>(EventT<DEVICE_TYPE_HYGON> event) {
  HIP_CHECK(hipEventDestroy(event.Get()));
}

template <>
void StreamSynchronizeT<DEVICE_TYPE_HYGON>(StreamT<DEVICE_TYPE_HYGON> stream) {
  HIP_CHECK(hipStreamSynchronize(stream.Get()));
}

template <>
void DeviceSynchronizeT<DEVICE_TYPE_HYGON>() {
  HIP_CHECK(hipDeviceSynchronize());
}

template <>
void SetDeviceT<DEVICE_TYPE_HYGON>(int device_id) {
  KLLM_LOG_INFO << "SetDeviceT invoked, device_id " << device_id;
  HIP_CHECK(hipSetDevice(device_id));
}

template <>
void GetDeviceT<DEVICE_TYPE_HYGON>(int* device_id) {
  HIP_CHECK(hipGetDevice(device_id));
}

template <>
void GetDeviceCountT<DEVICE_TYPE_HYGON>(int* count) {
  HIP_CHECK(hipGetDeviceCount(count));
}

template <>
void EventRecordT<DEVICE_TYPE_HYGON>(EventT<DEVICE_TYPE_HYGON> event, StreamT<DEVICE_TYPE_HYGON> stream) {
  HIP_CHECK(hipEventRecord(event.Get(), stream.Get()));
}

template <>
bool EventQueryT<DEVICE_TYPE_HYGON>(EventT<DEVICE_TYPE_HYGON> event) {
  hipError_t status = hipEventQuery(event.Get());
  return (status == hipSuccess);
}

template <>
void StreamWaitEventT<DEVICE_TYPE_HYGON>(StreamT<DEVICE_TYPE_HYGON> stream, EventT<DEVICE_TYPE_HYGON> event) {
  HIP_CHECK(hipStreamWaitEvent(stream.Get(), event.Get(), 0));
}

template <>
void EventSynchronizeT<DEVICE_TYPE_HYGON>(EventT<DEVICE_TYPE_HYGON> event) {
  HIP_CHECK(hipEventSynchronize(event.Get()));
}

template <>
void EventElapsedTimeT<DEVICE_TYPE_HYGON>(float* ms, EventT<DEVICE_TYPE_HYGON> start, EventT<DEVICE_TYPE_HYGON> end) {
  HIP_CHECK(hipEventElapsedTime(ms, start.Get(), end.Get()));
}

template <>
void MemGetInfoT<DEVICE_TYPE_HYGON>(size_t* free, size_t* total) {
  HIP_CHECK(hipMemGetInfo(free, total));
  int device_id;
  HIP_CHECK(hipGetDevice(&device_id));
  KLLM_LOG_DEBUG << "device_id " << device_id << " free " << *free;
}

template <>
void MallocT<DEVICE_TYPE_HYGON>(void** dev_ptr, size_t size) {
  HIP_CHECK(hipMalloc(dev_ptr, size));
}

template <>
void FreeT<DEVICE_TYPE_HYGON>(void* dev_ptr) {
  HIP_CHECK(hipFree(dev_ptr));
}

template <>
void HostAllocT<DEVICE_TYPE_HYGON>(void** host_ptr, size_t size) {
  HIP_CHECK(hipHostMalloc(host_ptr, size, hipHostMallocDefault));
}

template <>
void FreeHostT<DEVICE_TYPE_HYGON>(void* host_ptr) {
  HIP_CHECK(hipHostFree(host_ptr));
}

template <>
void HostAllocMappedT<DEVICE_TYPE_HYGON>(void** host_ptr, void** device_ptr, size_t size) {
  HIP_CHECK(hipHostMalloc(host_ptr, size, hipHostMallocMapped));
  HIP_CHECK(hipHostGetDevicePointer(device_ptr, *host_ptr, 0));
}

template <>
void FreeHostMappedT<DEVICE_TYPE_HYGON>(void* host_ptr, void* device_ptr) {
  if (host_ptr) {
    HIP_CHECK(hipHostFree(host_ptr));
    host_ptr = nullptr;
    device_ptr = nullptr;
  }
}

template <>
void MallocAsyncT<DEVICE_TYPE_HYGON>(void** dev_ptr, size_t size, StreamT<DEVICE_TYPE_HYGON> stream) {
  HIP_CHECK(hipMallocAsync(dev_ptr, size, stream.Get()));
}

template <>
void FreeAsyncT<DEVICE_TYPE_HYGON>(void* dev_ptr, StreamT<DEVICE_TYPE_HYGON> stream) {
  HIP_CHECK(hipFreeAsync(dev_ptr, stream.Get()));
}

template <>
void MemsetAsyncT<DEVICE_TYPE_HYGON>(void* dev_ptr, int value, size_t count, StreamT<DEVICE_TYPE_HYGON> stream) {
  if (count > 0) {
    HIP_CHECK(hipMemsetAsync(dev_ptr, value, count, stream.Get()));
  }
}

template <>
void MemsetT<DEVICE_TYPE_HYGON>(void* dev_ptr, int value, size_t count) {
  if (count > 0) {
    HIP_CHECK(hipMemset(dev_ptr, value, count));
  }
}

hipMemcpyKind GetHipMemcpyKind(enum MemcpyKind kind) {
  switch (kind) {
    case MEMCPY_HOST_TO_HOST:
      return hipMemcpyHostToHost;
    case MEMCPY_HOST_TO_DEVICE:
      return hipMemcpyHostToDevice;
    case MEMCPY_DEVICE_TO_HOST:
      return hipMemcpyDeviceToHost;
    case MEMCPY_DEVICE_TO_DEVICE:
      return hipMemcpyDeviceToDevice;
  }
  return hipMemcpyHostToHost;
}

template <>
void MemcpyAsyncT<DEVICE_TYPE_HYGON>(void* dst, const void* src, size_t count, enum MemcpyKind kind,
                                     StreamT<DEVICE_TYPE_HYGON> stream) {
  if (count > 0) {
    HIP_CHECK(hipMemcpyAsync(dst, src, count, GetHipMemcpyKind(kind), stream.Get()));
  }
}

template <>
void Memcpy2DT<DEVICE_TYPE_HYGON>(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                                  enum MemcpyKind kind) {
  HIP_CHECK(hipMemcpy2D(dst, dpitch, src, spitch, width, height, GetHipMemcpyKind(kind)));
}

template <>
void Memcpy2DAsyncT<DEVICE_TYPE_HYGON>(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                                       size_t height, enum MemcpyKind kind, StreamT<DEVICE_TYPE_HYGON> stream) {
  HIP_CHECK(hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, GetHipMemcpyKind(kind), stream.Get()));
}

template <>
void MemcpyT<DEVICE_TYPE_HYGON>(void* dst, const void* src, size_t count, enum MemcpyKind kind) {
  if (count > 0) {
    HIP_CHECK(hipMemcpy(dst, src, count, GetHipMemcpyKind(kind)));
  }
}

template <class U>
DataType GetDataTypeT<DEVICE_TYPE_HYGON>::GetFloatType() {
  if (std::is_same<U, float>::value || std::is_same<U, const float>::value) {
    return TYPE_FP32;
  } else if (std::is_same<U, uint16_t>::value || std::is_same<U, const uint16_t>::value) {
    // float16 on DCU is storage-only (uint16_t).
    return TYPE_FP16;
  } else if (std::is_same<U, hip_bfloat16>::value || std::is_same<U, const hip_bfloat16>::value) {
    return TYPE_BF16;
  } else {
    return TYPE_INVALID;
  }
}

template <class U>
DataType GetDataTypeT<DEVICE_TYPE_HYGON>::GetIntType() {
  if (std::is_same<U, int>::value || std::is_same<U, const int>::value) {
    return TYPE_INT32;
  } else if (std::is_same<U, int8_t>::value || std::is_same<U, const int8_t>::value) {
    return TYPE_INT8;
  } else if (std::is_same<U, uint8_t>::value || std::is_same<U, const uint8_t>::value) {
    return TYPE_UINT8;
  } else if (std::is_same<U, unsigned int>::value || std::is_same<U, const unsigned int>::value) {
    return TYPE_UINT32;
  } else if (std::is_same<U, uint64_t>::value || std::is_same<U, const uint64_t>::value) {
    return TYPE_UINT64;
  } else {
    return TYPE_INVALID;
  }
}

template <class U>
DataType GetDataTypeT<DEVICE_TYPE_HYGON>::impl() {
  DataType dtype = GetFloatType<U>();
  if (dtype != TYPE_INVALID) {
    return dtype;
  }

  dtype = GetIntType<U>();
  if (dtype != TYPE_INVALID) {
    return dtype;
  }

  if (std::is_same<U, bool>::value || std::is_same<U, const bool>::value) {
    return TYPE_BOOL;
  } else if (std::is_same<U, char>::value || std::is_same<U, const char>::value) {
    return TYPE_BYTES;
  } else if (std::is_pointer<U>::value) {
    return TYPE_POINTER;
  } else {
    return TYPE_INVALID;
  }
}

template DataType GetDataTypeT<DEVICE_TYPE_HYGON>::impl<float>();
template DataType GetDataTypeT<DEVICE_TYPE_HYGON>::impl<uint16_t>();
template DataType GetDataTypeT<DEVICE_TYPE_HYGON>::impl<int>();
template DataType GetDataTypeT<DEVICE_TYPE_HYGON>::impl<int8_t>();
template DataType GetDataTypeT<DEVICE_TYPE_HYGON>::impl<uint8_t>();
template DataType GetDataTypeT<DEVICE_TYPE_HYGON>::impl<unsigned int>();
template DataType GetDataTypeT<DEVICE_TYPE_HYGON>::impl<uint64_t>();
template DataType GetDataTypeT<DEVICE_TYPE_HYGON>::impl<bool>();
template DataType GetDataTypeT<DEVICE_TYPE_HYGON>::impl<char>();
template DataType GetDataTypeT<DEVICE_TYPE_HYGON>::impl<hip_bfloat16>();

template <>
void* GetRuntimeContextT<DEVICE_TYPE_HYGON>() {
  return nullptr;
}

}  // namespace ksana_llm
