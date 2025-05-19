/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/connector/coordinator/coordinator.h"

namespace ksana_llm {

Coordinator::Coordinator(std::unique_ptr<ksana_llm::RouterClient> router_client, ConnectorConfig& config, int node_rank,
                         int world_size, int device_count)
    : router_client_(std::move(router_client)),
      config_(config),
      node_rank_(node_rank),
      world_size_(world_size),
      device_count_(device_count) {
  if (!router_client_) {
    throw std::invalid_argument("client cannot be nullptr");
  }

  Status status = RegisterNode();
  status = StartHeartbeat();
  if (!status.OK()) {
    KLLM_LOG_ERROR << "Failed to start heartbeat: " << status.GetMessage();
    throw std::runtime_error("Failed to start heartbeat: " + status.GetMessage());
  }
  KLLM_LOG_INFO << "Coordinator initialized successfully (singleton)";
}

int Coordinator::GetPortFromEnvOrDefault(const std::string& env_var_name, int default_port) {
  const char* env_port = std::getenv(env_var_name.c_str());
  if (env_port != nullptr) {
    try {
      int port = std::stoi(env_port);
      KLLM_LOG_INFO << "Using " << env_var_name << " environment variable for port: " << port;
      return port;
    } catch (const std::exception& e) {
      KLLM_LOG_WARNING << "Failed to parse " << env_var_name << " environment variable: " << e.what()
                       << ". Using default port: " << default_port;
    }
  }
  return default_port;
}

Status Coordinator::RegisterNode() {
  // CollectNodeInfo collect_node_info;
  node_info_.group_name = config_.group_name;
  node_info_.group_role = GroupRoleToString(config_.group_role);  // 修正类型转换
  node_info_.node_rank = node_rank_;
  node_info_.world_size = world_size_;
  node_info_.coordinator_port = GetPortFromEnvOrDefault("KSANA_COORDINATOR_PORT", config_.coordinator_port);
  auto inference_port = GetPortFromEnvOrDefault("KSANA_HTTP_PORT", config_.inference_port);

  std::string host_ip;
  std::string interface;
  auto status = GetAvailableInterfaceAndIP(interface, host_ip);
  if (!status.OK()) {
    host_ip = "127.0.0.1";
  }

  if (config_.inference_addr.empty()) {
    node_info_.inference_addr = host_ip + ":" + std::to_string(inference_port);
  } else {
    node_info_.inference_addr = config_.inference_addr;
  }
  node_info_.devices = DeviceCollector::CollectDeviceInformation(device_count_, host_ip);

  // Send registration request to router
  status = router_client_->RegisterNode(node_info_);
  if (status.OK()) {
    node_info_.node_id = router_client_->GetNodeInfo().node_id;
    KLLM_LOG_INFO << "Node successfully registered with ID: " << node_info_.node_id;
  }
  return status;
}

Status Coordinator::StartHeartbeat() {
  if (heartbeat_) {
    return Status();  // Already running
  }

  KLLM_LOG_INFO << "Starting heartbeat_thread_ thread";
  heartbeat_ = true;
  heartbeat_thread_ = std::make_unique<std::thread>(&Coordinator::HeartbeatThread, this);
  KLLM_LOG_INFO << "Heartbeat thread started";
  return Status();
}

void Coordinator::HeartbeatThread() {
  while (heartbeat_) {
    KVHeartbeatResponse heartbeat_response;
    Status status = router_client_->SendHeartbeat(node_info_.node_id, heartbeat_response);
    if (status.OK()) {
      if (heartbeat_response.comm_group_to_id.size() > 0 && heartbeat_response.comm_group_to_address.size() > 0) {
        if (comm_setup_callback_) {
          comm_setup_callback_(heartbeat_response.comm_group_to_id, heartbeat_response.comm_group_to_address);
        }
      }
      KLLM_LOG_DEBUG << "Heartbeat sent to router and Status is: " << status.GetMessage();
    } else {
      KLLM_LOG_ERROR << "Failed to send heartbeat: " << status.GetMessage();
    }

    // Always sleep between heartbeat attempts, regardless of success or failure
    std::this_thread::sleep_for(std::chrono::milliseconds(config_.heartbeat_interval_ms));
  }
}

void Coordinator::StopHeartbeat() {
  heartbeat_ = false;
  if (heartbeat_thread_ && heartbeat_thread_->joinable()) {
    heartbeat_thread_->join();
  }
  heartbeat_thread_.reset();
}

Coordinator::~Coordinator() { Shutdown(); }

void Coordinator::Shutdown() {
  // Stop heartbeat first to ensure the thread won't access coordinator anymore
  StopHeartbeat();

  // Reset coordinator only after other components are stopped
  if (router_client_) {
    router_client_.reset();  // 确保析构后为nullptr，便于测试断言
  }

  KLLM_LOG_INFO << "BaseCommunicator shutdown complete";
}

}  // namespace ksana_llm