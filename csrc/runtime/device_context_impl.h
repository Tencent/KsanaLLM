/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "utils/device_utils.h"

namespace ksana_llm {

// The extension type define.
template <int T>
struct DeviceExtensionTypeTraits {
  typedef DummyClass value_type;
};

// Manage device streams and communicators.
template <int T>
class DeviceContextT {
 public:
  DeviceContextT(int world_size, int device_id);
  ~DeviceContextT();

  // Get current device id.
  int GetDeviceId() { return device_id_; }

  // Get device stream.
  Stream& GetMemoryManageStream() { return *memory_manage_stream_; }

  Stream& GetPrimaryComputeStream() { return *primary_compute_stream_; }
  Stream& GetSecondaryComputeStream() { return *secondary_compute_stream_; }

  Stream& GetH2DStream() { return *h2d_stream_; }
  Stream& GetD2HStream() { return *d2h_stream_; }
  Stream& GetD2DStream() { return *d2d_stream_; }

  Stream& GetCommStream() { return *comm_stream_; }
  Stream& GetCommNodesStream() { return *comm_nodes_stream_; }

  inline bool IsRunContextDecodeAndDecodeSerially() { return is_contextdecode_and_decode_run_serially_; }
  inline bool IsGemmFp8Supported() { return is_gemm_fp8_supported_; }

 private:
  // Initialize all necessary streams.
  void InitStreams();
  void ClearStreams();

 public:
  friend class DeviceExtensionTypeTraits<T>::value_type;
  typename DeviceExtensionTypeTraits<T>::value_type* ext = nullptr;

  // Initialize and destroy extension, implemented by device.
  void InitializeExtension();
  void DestroyExtension();

 private:
  // memory operation.
  std::shared_ptr<Stream> memory_manage_stream_ = nullptr;

  // compute.
  std::shared_ptr<Stream> primary_compute_stream_ = nullptr;
  std::shared_ptr<Stream> secondary_compute_stream_ = nullptr;

  // communication.
  std::shared_ptr<Stream> comm_stream_ = nullptr;

  // communication between distributed nodes.
  std::shared_ptr<Stream> comm_nodes_stream_ = nullptr;

  // memcpy
  std::shared_ptr<Stream> h2d_stream_ = nullptr;
  std::shared_ptr<Stream> d2h_stream_ = nullptr;
  std::shared_ptr<Stream> d2d_stream_ = nullptr;

  bool is_contextdecode_and_decode_run_serially_{true};
  bool is_gemm_fp8_supported_{false};
  int driver_version_;

  int world_size_ = -1;
  int device_id_ = -1;
};

}  // namespace ksana_llm
