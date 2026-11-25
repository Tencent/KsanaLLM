/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "device/device_context_impl.h"

#include "device/device_utils.h"
#include "fmt/format.h"
#include "utils/logger.h"

namespace ksana_llm {

template <int T>
DeviceContextT<T>::DeviceContextT(int node_device_num_) : node_device_num_(node_device_num_) {
  GetDevice(&device_id_);
  InitStreams();

  // Initialize the device extension.
  InitializeExtension();
}

template <int T>
DeviceContextT<T>::~DeviceContextT() {
  EventDestroy(compute_sync_event_);
  DestroyExtension();
}

template <int T>
void DeviceContextT<T>::InitStreams() {
  memory_manage_stream_ = std::make_shared<Stream>();
  primary_compute_stream_ = std::make_shared<Stream>();
  secondary_compute_stream_ = std::make_shared<Stream>();

  comm_stream_ = std::make_shared<Stream>();
  dist_send_comm_stream_ = std::make_shared<Stream>();
  dist_recv_comm_stream_ = std::make_shared<Stream>();

  h2d_stream_ = std::make_shared<Stream>();
  h2d_stream_slots_[0] = std::make_shared<Stream>();
  h2d_stream_slots_[1] = std::make_shared<Stream>();
  d2h_stream_ = std::make_shared<Stream>();
  d2d_stream_ = std::make_shared<Stream>();

  // Create event for multi-stream parallel synchronization.
  EventCreateWithFlags(&compute_sync_event_, EVENT_DISABLE_TIMING);
}

template <int T>
Stream& DeviceContextT<T>::GetH2DStreamForSlot(size_t slot) {
  if (dual_h2d_streams_enabled_) {
    return *h2d_stream_slots_[slot % h2d_stream_slots_.size()];
  }
  return *h2d_stream_;
}

template <int T>
Stream& DeviceContextT<T>::GetSpeculativeMetadataStream() {
  // Hygon draft graph metadata must follow its consumers on the compute stream.
  if constexpr (T == DEVICE_TYPE_HYGON) return *primary_compute_stream_;
  return *h2d_stream_;
}

template <int T>
bool DeviceContextT<T>::RequiresInputConsumptionFence() const {
  return T == DEVICE_TYPE_HYGON;
}

template <int T>
void DeviceContextT<T>::ClearStreams() {
  memory_manage_stream_.reset();
  primary_compute_stream_.reset();
  secondary_compute_stream_.reset();

  comm_stream_.reset();
  dist_send_comm_stream_.reset();
  dist_recv_comm_stream_.reset();

  h2d_stream_.reset();
  h2d_stream_slots_[0].reset();
  h2d_stream_slots_[1].reset();
  d2h_stream_.reset();
  d2d_stream_.reset();
}

template <int T>
bool DeviceContextT<T>::SupportsSharedExpertFusion() const {
  // The DCU MoE backend consumes an appended, separately gated shared expert.
  return T == DEVICE_TYPE_HYGON;
}

template <int T>
bool DeviceContextT<T>::PrefersFusedResidualNorm() const {
  return T == DEVICE_TYPE_HYGON;
}

template class DeviceContextT<ACTIVE_DEVICE_TYPE>;

}  // namespace ksana_llm
