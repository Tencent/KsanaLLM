/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "runtime/device_context.h"

#include "fmt/format.h"
#include "utils/device_utils.h"
#include "utils/logger.h"

namespace ksana_llm {

template <int T>
DeviceContextT<T>::DeviceContextT(int world_size, int device_id) : world_size_(world_size), device_id_(device_id) {
  InitStreams();

  // Initialize the device extension.
  InitializeExtension();
}

template <int T>
DeviceContextT<T>::~DeviceContextT() {
  DestroyExtension();
}

template <int T>
void DeviceContextT<T>::InitStreams() {
  memory_manage_stream_ = std::make_shared<Stream>(device_id_);
  primary_compute_stream_ = std::make_shared<Stream>(device_id_);
  secondary_compute_stream_ = std::make_shared<Stream>(device_id_);

  comm_stream_ = std::make_shared<Stream>(device_id_);
  comm_nodes_stream_ = std::make_shared<Stream>(device_id_);

  h2d_stream_ = std::make_shared<Stream>(device_id_);
  d2h_stream_ = std::make_shared<Stream>(device_id_);
  d2d_stream_ = std::make_shared<Stream>(device_id_);
}

template <int T>
void DeviceContextT<T>::ClearStreams() {
  memory_manage_stream_.reset();
  primary_compute_stream_.reset();
  secondary_compute_stream_.reset();

  comm_stream_.reset();
  comm_nodes_stream_.reset();

  h2d_stream_.reset();
  d2h_stream_.reset();
  d2d_stream_.reset();
}

template class DeviceContextT<ACTIVE_DEVICE_TYPE>;

}  // namespace ksana_llm
