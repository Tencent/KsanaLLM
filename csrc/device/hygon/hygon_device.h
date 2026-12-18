/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "device/common_device.h"

namespace ksana_llm {

template <>
struct StreamTypeTraits<DEVICE_TYPE_HYGON> {
  typedef hipStream_t value_type;
};

template <>
class StreamT<DEVICE_TYPE_HYGON> {
 public:
  StreamT();

  // Get the hip stream by reference.
  hipStream_t& Get();

  // Destroy the stream.
  void Destroy();

 private:
  // The hip stream.
  hipStream_t hip_stream_;
};

template <>
struct EventTypeTraits<DEVICE_TYPE_HYGON> {
  typedef hipEvent_t value_type;
};

template <>
class EventT<DEVICE_TYPE_HYGON> {
 public:
  // Get the hip event by reference.
  hipEvent_t& Get();

 private:
  // The hip event.
  hipEvent_t hip_event_;
};

template <>
void EventCreateT<DEVICE_TYPE_HYGON>(EventT<DEVICE_TYPE_HYGON>* event);

template <>
void EventCreateWithFlagsT(EventT<DEVICE_TYPE_HYGON>* event, unsigned int flags);

template <>
void EventDestroyT<DEVICE_TYPE_HYGON>(EventT<DEVICE_TYPE_HYGON> event);

template <>
void StreamSynchronizeT<DEVICE_TYPE_HYGON>(StreamT<DEVICE_TYPE_HYGON> stream);

template <>
void DeviceSynchronizeT<DEVICE_TYPE_HYGON>();

template <>
void SetDeviceT<DEVICE_TYPE_HYGON>(int device_id);

template <>
void GetDeviceT<DEVICE_TYPE_HYGON>(int* device_id);

template <>
void GetDeviceCountT<DEVICE_TYPE_HYGON>(int* count);

template <>
void EventRecordT<DEVICE_TYPE_HYGON>(EventT<DEVICE_TYPE_HYGON> event, StreamT<DEVICE_TYPE_HYGON> stream);

template <>
bool EventQueryT<DEVICE_TYPE_HYGON>(EventT<DEVICE_TYPE_HYGON> event);

template <>
void StreamWaitEventT<DEVICE_TYPE_HYGON>(StreamT<DEVICE_TYPE_HYGON> stream, EventT<DEVICE_TYPE_HYGON> event);

template <>
void EventSynchronizeT<DEVICE_TYPE_HYGON>(EventT<DEVICE_TYPE_HYGON> event);

template <>
void EventElapsedTimeT<DEVICE_TYPE_HYGON>(float* ms, EventT<DEVICE_TYPE_HYGON> start, EventT<DEVICE_TYPE_HYGON> end);

template <>
void MemGetInfoT<DEVICE_TYPE_HYGON>(size_t* free, size_t* total);

template <>
void MallocT<DEVICE_TYPE_HYGON>(void** dev_ptr, size_t size);

template <>
void FreeT<DEVICE_TYPE_HYGON>(void* dev_ptr);

template <>
void HostAllocT<DEVICE_TYPE_HYGON>(void** host_ptr, size_t size);

template <>
void FreeHostT<DEVICE_TYPE_HYGON>(void* host_ptr);

template <>
void HostAllocMappedT<DEVICE_TYPE_HYGON>(void** host_ptr, void** device_ptr, size_t size);

template <>
void FreeHostMappedT<DEVICE_TYPE_HYGON>(void* host_ptr, void* device_ptr);

template <>
void MallocAsyncT<DEVICE_TYPE_HYGON>(void** dev_ptr, size_t size, StreamT<DEVICE_TYPE_HYGON> stream);

template <>
void FreeAsyncT<DEVICE_TYPE_HYGON>(void* dev_ptr, StreamT<DEVICE_TYPE_HYGON> stream);

template <>
void MemsetAsyncT<DEVICE_TYPE_HYGON>(void* dev_ptr, int value, size_t count, StreamT<DEVICE_TYPE_HYGON> stream);

template <>
void MemsetT<DEVICE_TYPE_HYGON>(void* dev_ptr, int value, size_t count);

template <>
void MemcpyAsyncT<DEVICE_TYPE_HYGON>(void* dst, const void* src, size_t count, enum MemcpyKind kind,
                                     StreamT<DEVICE_TYPE_HYGON> stream);

template <>
void Memcpy2DT<DEVICE_TYPE_HYGON>(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                                  enum MemcpyKind kind);

template <>
void Memcpy2DAsyncT<DEVICE_TYPE_HYGON>(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                                       size_t height, enum MemcpyKind kind, StreamT<DEVICE_TYPE_HYGON> stream);

template <>
void MemcpyT<DEVICE_TYPE_HYGON>(void* dst, const void* src, size_t count, enum MemcpyKind kind);

template <>
class GetDataTypeT<DEVICE_TYPE_HYGON> {
 public:
  template <class U>
  static DataType impl();

 private:
  template <class U>
  static DataType GetFloatType();

  template <class U>
  static DataType GetIntType();
};

template <>
void* GetRuntimeContextT<DEVICE_TYPE_HYGON>();

}  // namespace ksana_llm
