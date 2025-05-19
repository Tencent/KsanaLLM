/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <thread>

#include "ksana_llm/utils/logger.h"
#include "ksana_llm/utils/singleton.h"
#include "ksana_llm/utils/status.h"

#include "ksana_llm/connector/config.h"
#include "ksana_llm/connector/coordinator/device_collector.h"
#include "ksana_llm/connector/coordinator/node_info.h"
#include "ksana_llm/connector/coordinator/router_client.h"

namespace ksana_llm {
/**
 * @class Coordinator
 * @brief Coordinator class for managing node registration and communication with simple_router service
 *
 * This class handles node registration, heartbeat management, and retrieval of communication groups
 * from the router service.
 */
class Coordinator {
 public:
  // 单例获取接口，首次调用时完成初始化
  static Coordinator& GetInstance(std::unique_ptr<ksana_llm::RouterClient> router_client, ConnectorConfig& config,
                                  int node_rank, int world_size, int device_count) {
    static Coordinator instance(std::move(router_client), config, node_rank, world_size, device_count);
    return instance;
  }
  // 禁止拷贝和赋值
  Coordinator(const Coordinator&) = delete;
  Coordinator& operator=(const Coordinator&) = delete;

  /**
   * @brief Virtual destructor
   */
  virtual ~Coordinator();

  /**
   * @brief Shuts down the communicator
   *
   * Stops heartbeat thread and cleans up resources.
   */
  virtual void Shutdown();

  /**
   * @brief Starts the heartbeat thread
   * @return Status indicating success or failure
   */
  Status StartHeartbeat();

  /**
   * @brief Stops the heartbeat thread
   */
  void StopHeartbeat();

  /**
   * @brief Thread function for sending heartbeats
   * @return Status indicating success or failure
   */
  using HeartbeatResponseCallback =
      std::function<Status(const std::unordered_map<std::string, std::string>&,
                           const std::unordered_map<std::string, std::vector<std::tuple<int, int, std::string>>>&)>;
  void OnHeartbeatResponseCallback(HeartbeatResponseCallback cb) { comm_setup_callback_ = std::move(cb); }

  int GetPortFromEnvOrDefault(const std::string& env_var_name, int default_port);

 protected:
  // 构造时自动完成初始化
  Coordinator(std::unique_ptr<ksana_llm::RouterClient> router_client, ConnectorConfig& config, int node_rank,
              int world_size, int device_count);

  Status RegisterNode();
  void HeartbeatThread();

  // 允许测试类访问私有构造和私有方法
  friend class TestCoordinator;

  /** @brief Rank of this node in the distributed system */
  int node_rank_ = 0;

  // TODO(shawnding): Currently unused. Will remove this along with SimpleRouter.
  /** @brief Number of devices used for all group parallelism */
  int world_size_ = 1;

  /** @brief Number of devices used for tensor parallelism */
  int device_count_ = 1;

  /**  @brief Callback function for heartbeat response */
  HeartbeatResponseCallback comm_setup_callback_;

  /** @brief Coordinator for node registration and discovery */
  std::unique_ptr<ksana_llm::RouterClient> router_client_;

  /** @brief Configuration for this communicator */
  ksana_llm::ConnectorConfig config_;

  /** @brief Node assigned by the router service */
  NodeInfo node_info_;

  /** @brief Flag indicating if heartbeat is active */
  bool heartbeat_ = false;

  /** @brief Thread for sending heartbeats */
  std::unique_ptr<std::thread> heartbeat_thread_;
};

}  // namespace ksana_llm