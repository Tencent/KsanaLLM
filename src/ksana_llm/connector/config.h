/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <string>

namespace ksana_llm {
/**
 * @enum CommunicationType
 * @brief Defines the available communication protocols for the connector
 */
enum class CommunicationType {
  NCCL, /**< NVIDIA Collective Communications Library for GPU communication */
  TCP,  /**< Transmission Control Protocol for general network communication */
  MPI,  /**< Message Passing Interface for distributed computing */
  SHM,  /**< Shared Memory for inter-process communication on the same machine */
  RPC   /**< Remote Procedure Call for service-oriented communication */
};

/**
 * @enum GroupRole
 * @brief Defines the role of a node in the prefill-decode pipeline
 */
enum class GroupRole {
  PREFILL, /**< Node responsible for prefill operations */
  DECODE,  /**< Node responsible for decode operations */
  BOTH,    /**< Node performs both prefill and decode operations */
  NONE     /**< No specific role assigned */
};

/**
 * @struct ConnectorConfig
 * @brief Configuration parameters for connector initialization
 *
 * Contains all the necessary parameters to set up a communication connector
 * between prefill and decode components in the KsanaLLM framework.
 */
struct ConnectorConfig {
  /** @brief Router endpoint URL (e.g., "http://localhost:8000") */
  std::string router_endpoint;

  /**
   * @brief Group name for this connector
   *
   * When pipeline parallelism (pp) ≥ 2, all pp nodes form one group;
   * when pp = 1, each node forms an individual group.
   */
  std::string group_name;

  /** @brief Connector role (prefill, decode, or both) */
  GroupRole group_role = GroupRole::NONE;

  /** @brief Node name (a single node corresponds to one container) */
  std::string node_name;

  /** @brief Type of communication protocol to use */
  CommunicationType communication_type = CommunicationType::NCCL;

  /** @brief Heartbeat interval in milliseconds */
  int heartbeat_interval_ms = 5000;

  int coordinator_port = 13579; /**< @brief Port for coordinator service */

  int inference_port = 8080; /**< @brief Port for inference service */

  std::string inference_addr = ""; /**< @brief Inference address (IP:port format) */
};

/**
 * @brief Convert GroupRole enum to string representation
 * @param role The GroupRole enum value to convert
 * @return String representation of the role
 */
inline std::string GroupRoleToString(GroupRole role) {
  switch (role) {
    case GroupRole::NONE:
      return "none";
    case GroupRole::PREFILL:
      return "prefill";
    case GroupRole::DECODE:
      return "decode";
    default:
      return "unknown";
  }
}
}  // namespace ksana_llm