/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <nlohmann/json.hpp>
#include "ksana_llm/connector/coordinator/node_info.h"
#include "ksana_llm/utils/logger.h"
#include "ksana_llm/utils/status.h"

namespace ksana_llm {

/**
 * @struct KVHeartbeatResponse
 * @brief Response data from a heartbeat request to the router
 *
 * Contains information about the node's status and available communication groups.
 */
struct KVHeartbeatResponse {
  /** @brief Unique identifier for this node */
  std::string node_id;

  /** @brief Name of this node */
  std::string node_name;

  /** @brief Flag indicating if the node is online */
  bool is_online;

  /** @brief Flag indicating if the group is ready for communication */
  bool group_ready;

  /** @brief Port for coordinator service */
  int coordinator_port = 13579;

  /** @brief Role of this node (prefill or decode) */
  std::string node_role;

  /** @brief Rank of this node within its group */
  int node_rank = 0;

  /** @brief Timestamp of the heartbeat response */
  std::string timestamp;

  /**
   * @brief Map of communication addresses for each communication group
   *
   * Maps "prefill_group__decode_group" -> node_rank, device_id, ip:port
   */
  std::unordered_map<std::string, std::vector<std::tuple<int, int, std::string>>> comm_group_to_address;

  /**
   * @brief Map of communication group IDs
   *
   * Maps "prefill_group__decode_group" -> "comm_id"
   */
  std::unordered_map<std::string, std::string> comm_group_to_id;
};

/**
 * @class RouterClient
 * @brief RouterClient class for managing node registration and communication with simple_router service
 *
 * This class handles node registration, heartbeat management, and retrieval of communication groups
 * from the router service.
 */
class RouterClient {
 public:
  /**
   * @brief Construct a new RouterClient object
   * @param endpoint The URL endpoint of the router service
   */
  explicit RouterClient(const std::string& endpoint);

  /**
   * @brief Register node information with the router service
   * @param node_info The node information to register
   * @return Status Registration status
   */
  virtual Status RegisterNode(const NodeInfo& node_info);

  /**
   * @brief Send heartbeat to the router service and get communication groups
   * @param response Reference to store the heartbeat response
   * @return Status Heartbeat status
   *
   * Sends a heartbeat to the router service and updates the response with
   * current communication group information.
   */
  virtual Status SendHeartbeat(std::string& node_id, KVHeartbeatResponse& response);

  /**
   * @brief Register NCCL ID for a specific communication group
   * @param node_id The ID of the node registering the NCCL ID
   * @param comm_key The communication group key (format: "prefill_group_decode_group")
   * @param comm_id The NCCL ID to register
   * @return Status Registration status and returned NCCL ID
   *
   * Registers a communication ID for a specific group with the router service.
   */
  virtual Status SendCommId(const std::string& node_id, const std::string& comm_key, const std::string& comm_id);

  /**
   * @brief Helper method to make HTTP request to the router service
   * @param path The API path
   * @param method HTTP method (GET, POST, etc.)
   * @param json_data The JSON data to send
   * @return std::string The response from the service
   *
   * Makes an HTTP request to the router service with the specified path, method, and data.
   */
  virtual std::string MakeHttpRequest(const std::string& path, const std::string& method,
                                      const nlohmann::json& json_data);

  /**
   * @brief Get the registered node info
   * @return const NodeInfo& The registered node information
   */
  virtual const NodeInfo& GetNodeInfo() const { return node_info_; }

  virtual std::string GetIPAddress();

  // Add accessor method for the endpoint
  virtual const std::string& GetEndpoint() const { return endpoint_; }

 private:
  /** @brief Endpoint URL for the router service */
  std::string endpoint_;

  /** @brief Store the registered node info */
  NodeInfo node_info_;
};

}  // namespace ksana_llm
