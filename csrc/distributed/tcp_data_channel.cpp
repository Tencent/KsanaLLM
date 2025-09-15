/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "distributed/tcp_data_channel.h"

#include <stdexcept>
#include "fmt/core.h"

#include "data_hub/data_hub.h"
#include "data_hub/hidden_unit_buffer.h"
#include "distributed/raw_packet.h"
#include "utils/environment.h"
#include "utils/logger.h"
#include "utils/singleton.h"
#include "utils/socket_util.h"
#include "utils/status.h"
#include "utils/string_utils.h"

namespace ksana_llm {

TcpDataChannel::TcpDataChannel(PacketCreationFunc packet_creation_fn, HiddenUnitBufferPool* hidden_unit_buffer_pool) {
  server_raw_socket_ = std::make_shared<RawSocket>(packet_creation_fn);
  client_raw_socket_ = std::make_shared<RawSocket>(packet_creation_fn);

  hidden_unit_buffer_pool_ = hidden_unit_buffer_pool ? hidden_unit_buffer_pool : GetHiddenUnitBufferPool();

  // Start fetch batch input thread.
  host_to_device_thread_ =
      std::unique_ptr<std::thread>(new std::thread(&TcpDataChannel::ProcessHostToDeviceLoop, this));

  // Start packet send thread.
  send_packet_thread_ = std::unique_ptr<std::thread>(new std::thread(&TcpDataChannel::ProcessSendPacketLoop, this));
}

TcpDataChannel::~TcpDataChannel() {
  terminated_ = true;
  hidden_unit_buffer_pool_->Stop();

  if (host_to_device_thread_) {
    host_to_device_thread_->join();
  }

  if (send_packet_thread_) {
    send_packet_thread_->join();
  }
}

Status TcpDataChannel::Listen(std::string& node_host, uint16_t& node_port) {
  std::string interface;
  Status status = GetAvailableInterfaceAndIP(interface, data_host_);
  if (!status.OK()) {
    throw std::runtime_error(fmt::format("Get data ip error: {}", status.GetMessage()));
  }

  status = GetAvailablePort(data_port_);
  if (!status.OK()) {
    throw std::runtime_error(fmt::format("Get data port error: {}", status.GetMessage()));
  }

  // Listen data port.
  KLLM_LOG_INFO << "TcpDataChannel Listen on " << data_host_ << ":" << data_port_;
  auto listen_fn = [this](NodeInfo* node_info, Packet* packet) -> Status {
    return HandleServerPacket(node_info, packet);
  };

  status = server_raw_socket_->Listen(data_host_, data_port_, listen_fn);
  if (!status.OK()) {
    KLLM_LOG_ERROR << "Listen data channel error:" << status.GetMessage();
  }

  node_host = data_host_;
  node_port = data_port_;

  return status;
}

Status TcpDataChannel::Close() {
  terminated_ = true;
  return server_raw_socket_->Close();
}

Status TcpDataChannel::Connect(const std::string& downstream_host, uint16_t downstream_port) {
  auto connect_fn = [this](NodeInfo* node_info, Packet* packet) -> Status {
    return HandleClientPacket(node_info, packet);
  };

  downstream_host_ = downstream_host;
  downstream_port_ = downstream_port;

  KLLM_LOG_INFO << "TcpDataChannel connect to " << downstream_host << ":" << downstream_port;
  Status status = client_raw_socket_->Connect(downstream_host, downstream_port, connect_fn);
  if (!status.OK()) {
    KLLM_LOG_ERROR << "TcpDataChannel connect error:" << status.GetMessage();
  }

  return status;
}

Status TcpDataChannel::Disconnect() { return client_raw_socket_->Disconnect(); }

Status TcpDataChannel::Frozen() {
  server_raw_socket_->Frozen();
  client_raw_socket_->Frozen();
  return Status();
}

Status TcpDataChannel::ProcessHiddenUnitRequest(NodeInfo* node_info, Packet* req_packet) {
  // Add to recv queue.
  return hidden_unit_buffer_pool_->PutToHostRecvQueue(req_packet);
}

Status TcpDataChannel::ProcessHiddenUnitResponse(NodeInfo* node_info, Packet* rsp_packet) {
  // skip now
  return Status();
}

Status TcpDataChannel::HandleServerPacket(NodeInfo* node_info, Packet* packet) {
  switch (packet->type) {
    case PacketType::DATA_REQ_HIDDEN_UNIT: {
      return ProcessHiddenUnitRequest(node_info, packet);
    }
    default: {
      KLLM_LOG_ERROR << "Not supported packet type:" << packet->type;
      return Status(RET_RUNTIME_FAILED, FormatStr("Not supported packet type %d", packet->type));
    }
  }

  return Status();
}

Status TcpDataChannel::HandleClientPacket(NodeInfo* node_info, Packet* packet) {
  switch (packet->type) {
    case PacketType::DATA_RSP_HIDDEN_UNIT: {
      return ProcessHiddenUnitResponse(node_info, packet);
    }
    default: {
      KLLM_LOG_ERROR << "Not supported packet type:" << packet->type;
      return Status(RET_RUNTIME_FAILED, FormatStr("Not supported packet type %d", packet->type));
    }
  }

  return Status();
}

Status TcpDataChannel::ProcessHostToDeviceLoop() {
  while (!terminated_) {
    // Waiting host buffer.
    Packet* packet = hidden_unit_buffer_pool_->GetFromHostRecvQueue();
    if (!packet) {
      KLLM_LOG_WARNING << "ProcessHostToDeviceLoop empty packet from host send queue, break..";
      break;
    }

    // Waiting usable device buffer
    HiddenUnitDeviceBuffer* hidden_unit_dev = hidden_unit_buffer_pool_->GetFromPendingRecvQueue();
    if (!hidden_unit_dev) {
      KLLM_LOG_WARNING << "ProcessHostToDeviceLoop empty packet from host send queue, break..";
      break;
    }

    HiddenUnitHostBuffer* hidden_unit_host = reinterpret_cast<HiddenUnitHostBuffer*>(packet->body);

    hidden_unit_buffer_pool_->ConvertHostBufferToDevice(hidden_unit_dev, hidden_unit_host);

    hidden_unit_dev->NotifyFinished();
    hidden_unit_buffer_pool_->PutToDeviceRecvedQueue(hidden_unit_dev);

    // Free host packet.
    hidden_unit_buffer_pool_->FreeHostBuffer(packet);
  }

  return Status();
}

Status TcpDataChannel::ProcessSendPacketLoop() {
  while (!terminated_) {
    // Blocked, waiting util packet is ready.
    HiddenUnitDeviceBuffer* hidden_unit = hidden_unit_buffer_pool_->GetFromPendingSendQueue();
    if (!hidden_unit) {
      KLLM_LOG_WARNING << "ProcessSendPacketLoop empty hidden_unit from device send queue, break..";
      break;
    }

    // Pick a host buffer.
    Packet* packet = hidden_unit_buffer_pool_->GetHostBuffer();

    // Convert device buffer to host.
    HiddenUnitHostBuffer* hidden_unit_host = reinterpret_cast<HiddenUnitHostBuffer*>(packet->body);
    hidden_unit_buffer_pool_->ConvertDeviceBufferToHost(hidden_unit_host, hidden_unit);

    // Reset packet size.
    packet->size = hidden_unit_buffer_pool_->GetHostPacketSize(packet);

    // Note: Should get config after its value is updated.
    {
      time_t start_time_ms = ProfileTimer::GetCurrentTimeInMs();
      PROFILE_EVENT_SCOPE(Send_buffer_id_,
                          fmt::format("Send_buffer_id_{}_shape_{}_{}", hidden_unit->multi_batch_id,
                                      hidden_unit_host->shape_dims[0], hidden_unit_host->shape_dims[1]));
      Status status = client_raw_socket_->Send({downstream_host_, downstream_port_}, packet);
      time_t end_time_ms = ProfileTimer::GetCurrentTimeInMs();
      KLLM_LOG_DEBUG << "TcpDataChannel::ProcessSendPacketLoop send packet multi_batch_id:"
                     << hidden_unit->multi_batch_id << " cost time: " << end_time_ms - start_time_ms
                     << " ms, shape:" << hidden_unit_host->shape_dims[0] << ", " << hidden_unit_host->shape_dims[1];
      if (!status.OK()) {
        KLLM_LOG_ERROR << "TcpDataChannel process send packet loop error, send packet failed. multi_batch_id="
                       << hidden_unit->multi_batch_id << ", info:" << status.GetMessage();
      }
    }
    KLLM_LOG_DEBUG << "TcpDataChannel::ProcessSendPacketLoop send success. multi_batch_id="
                   << hidden_unit->multi_batch_id;

    // Resue the packet buffer
    hidden_unit_buffer_pool_->FreeHostBuffer(packet);

    // Notify that send operation finished.
    hidden_unit->NotifyFinished();
  }

  return Status();
}

}  // namespace ksana_llm
