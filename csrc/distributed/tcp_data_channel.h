/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "data_hub/hidden_unit_buffer.h"
#include "distributed/raw_socket.h"
#include "utils/context.h"
#include "utils/environment.h"
#include "utils/status.h"

namespace ksana_llm {

// Used to send & recv data message.
class TcpDataChannel {
 public:
  TcpDataChannel(PacketCreationFunc packet_creation_fn, HiddenUnitBufferPool* hidden_unit_buffer_pool);

  ~TcpDataChannel();

  // Listen and return the tcp host and port.
  Status Listen(std::string& node_host, uint16_t& node_port);

  // Close open port.
  Status Close();

  // For normal node only.
  Status Connect(const std::string& downstream_host, uint16_t downstream_port);

  // disconnect from master.
  Status Disconnect();

  // Stop to accept any new connection.
  Status Frozen();

 public:
  // Invoked when data arrives.
  Status HandleServerPacket(NodeInfo* node_info, Packet* packet);
  Status HandleClientPacket(NodeInfo* node_info, Packet* packet);

  // Process hidden units.
  Status ProcessHiddenUnitRequest(NodeInfo* node_info, Packet* req_packet);
  Status ProcessHiddenUnitResponse(NodeInfo* node_info, Packet* rsp_packet);

  // Send data to downstream node.
  Status ProcessSendPacketLoop();

  // Copy received packet to device if device buffer is free.
  Status ProcessHostToDeviceLoop();

 private:
  std::shared_ptr<RawSocket> server_raw_socket_ = nullptr;
  std::shared_ptr<RawSocket> client_raw_socket_ = nullptr;

  // The buffer pool.
  HiddenUnitBufferPool* hidden_unit_buffer_pool_ = nullptr;

  // Used to copy host memory to device buffer, and vice versa
  std::shared_ptr<std::thread> host_to_device_thread_ = nullptr;

  // Send data buffers to remote.
  std::shared_ptr<std::thread> send_packet_thread_ = nullptr;

  // data ip and port.
  std::string data_host_;
  uint16_t data_port_;

  // downstream data ip and port.
  std::string downstream_host_;
  uint16_t downstream_port_;

  // Whether channel is terminated.
  bool terminated_ = false;
};

}  // namespace ksana_llm
