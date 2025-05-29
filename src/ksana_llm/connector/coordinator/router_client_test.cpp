/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/connector/coordinator/router_client.h"
#include <gtest/gtest.h>

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "ksana_llm/connector/coordinator/node_info.h"
#include "ksana_llm/utils/socket_util.h"
#include "ksana_llm/utils/status.h"
#include "test.h"

using namespace ksana_llm;

#define COMM_ID "rsEQZCIrKFcCALITC4eAvwAAAAAAAAAAAAAAAAAAAAAA=="

// Global flag to control test mode
bool g_use_mock_router_client = true;

// Helper function to check if we should run tests with a real server
bool ShouldUseRealServer() {
  const char* env_var = std::getenv("KSANA_TEST_WITH_SERVER");
  if (env_var && (std::string(env_var) == "1" || std::string(env_var) == "true")) {
    return true;
  }
  return false;
}

// Mock router_client to test without actual HTTP requests
class MockRouterClient : public RouterClient {
 public:
  explicit MockRouterClient(const std::string& endpoint) : RouterClient(endpoint) {}

  // Override the HTTP request method to return mock responses
  std::string MakeHttpRequest(const std::string& path, const std::string& method,
                              const nlohmann::json& json_data) override {
    last_path_ = path;
    last_method_ = method;
    last_json_data_ = json_data;

    // For node registration, return a mock response
    if (path == "/api/v1/nodes/" && method == "POST") {
      nlohmann::json response = {{"node_id", "e39920b3-46a1-43d5-8fef-f458823dc3de"},
                                 {"inference_addr", json_data.value("inference_addr", "127.0.0.1:8080")},
                                 {"group_name", json_data.value("group_name", "")},
                                 {"group_role", json_data.value("group_role", "")},
                                 {"node_rank", json_data.value("node_rank", 0)},
                                 {"is_online", true},
                                 {"job_id", "1744710649509039_885470"},
                                 {"start_time", "2025-04-06 14:58:58"},
                                 {"last_heartbeat", "2025-04-06T15:16:47.369453"},
                                 {"devices", json_data.value("devices", nlohmann::json::array())},
                                 {"world_size", json_data.value("world_size", 1)},
                                 {"coordinator_port", json_data.value("coordinator_port", 0)}};
      return response.dump();
    }

    return "{}";
  }

  // Getters to inspect the last request
  std::string GetLastPath() const { return last_path_; }
  std::string GetLastMethod() const { return last_method_; }
  nlohmann::json GetLastJsonData() const { return last_json_data_; }

 public:
  std::string last_path_;
  std::string last_method_;
  nlohmann::json last_json_data_;
};

// Initialize the flag in SetUp based on environment variable
class RouterClientTest : public testing::Test {
 protected:
  void SetUp() override {
    // Check for environment variable to determine test mode
    g_use_mock_router_client = !ShouldUseRealServer();
  }
  void TearDown() override {}

  // Helper to create the appropriate router_client type based on test mode
  std::unique_ptr<RouterClient> CreateRouterClient(const std::string& endpoint) {
    if (g_use_mock_router_client) {
      return std::make_unique<MockRouterClient>(endpoint);
    } else {
      return std::make_unique<RouterClient>(endpoint);
    }
  }
};

TEST_F(RouterClientTest, TestRegisterNode) {
  if (!g_use_mock_router_client) {
    GTEST_SKIP() << "Skipping mock test when using real server";
    return;
  }

  class RegisterNodeMockRouterClient : public MockRouterClient {
   public:
    explicit RegisterNodeMockRouterClient(const std::string& endpoint) : MockRouterClient(endpoint) {}
    std::string MakeHttpRequest(const std::string& path, const std::string& method,
                                const nlohmann::json& json_data) override {
      last_path_ = path;
      last_method_ = method;
      last_json_data_ = json_data;
      if (path == "/api/v1/nodes/" && method == "POST") {
        nlohmann::json response = {{"node_id", "e39920b3-46a1-43d5-8fef-f458823dc3de"},
                                   {"inference_addr", json_data.value("inference_addr", "11.135.128.191:8088")},
                                   {"group_name", json_data.value("group_name", "prefill_group_0")},
                                   {"group_role", json_data.value("group_role", "prefill")},
                                   {"node_rank", json_data.value("node_rank", 0)},
                                   {"is_online", true},
                                   {"job_id", json_data.value("job_id", "daddecc0-a028-41dd-b0a1-7302b28a9c3b")},
                                   {"start_time", json_data.value("start_time", "2025-04-06 14:58:58")},
                                   {"last_heartbeat", "2025-04-06T15:16:47.369453"},
                                   {"devices", json_data.value("devices", nlohmann::json::array())},
                                   {"world_size", json_data.value("world_size", 1)},
                                   {"coordinator_port", json_data.value("coordinator_port", 0)}};
        return response.dump();
      }
      return "{}";
    }
  };

  RegisterNodeMockRouterClient router_client("http://127.0.0.1:9080");

  NodeInfo node_info;
  node_info.inference_addr = "11.135.128.191:8088";
  node_info.coordinator_port = 13579;
  node_info.group_name = "prefill_group_0";
  node_info.group_role = "prefill";
  node_info.node_rank = 0;
  node_info.world_size = 2;
  node_info.devices.emplace_back(0, "NVIDIA L20", "1.1.1.1");
  node_info.devices.emplace_back(1, "NVIDIA L20", "");
  node_info.start_time = "2025-04-06 14:58:58";
  node_info.job_id = "daddecc0-a028-41dd-b0a1-7302b28a9c3b";

  Status status = router_client.RegisterNode(node_info);
  EXPECT_TRUE(status.OK());
  EXPECT_EQ(router_client.GetLastPath(), "/api/v1/nodes/");
  EXPECT_EQ(router_client.GetLastMethod(), "POST");
  auto json_data = router_client.GetLastJsonData();
  EXPECT_EQ(json_data["inference_addr"], "11.135.128.191:8088");
  EXPECT_EQ(json_data["coordinator_port"], 13579);
  EXPECT_EQ(json_data["group_name"], "prefill_group_0");
  EXPECT_EQ(json_data["group_role"], "prefill");
  EXPECT_EQ(json_data["node_rank"], 0);
  EXPECT_EQ(json_data["world_size"], 2);
  ASSERT_EQ(json_data["devices"].size(), 2);
  EXPECT_EQ(json_data["devices"][0]["device_id"], 0);
  EXPECT_EQ(json_data["devices"][0]["device_type"], "NVIDIA L20");
  EXPECT_EQ(json_data["devices"][0]["device_ip"], "1.1.1.1");
  EXPECT_EQ(json_data["devices"][1]["device_id"], 1);
  EXPECT_EQ(json_data["devices"][1]["device_type"], "NVIDIA L20");
  std::string interface, ip;
  GetAvailableInterfaceAndIP(interface, ip);
  if (ip.empty()) {
    EXPECT_EQ(json_data["devices"][1]["device_ip"], "127.0.0.1");
  } else {
    EXPECT_EQ(json_data["devices"][1]["device_ip"], ip);
  }
  EXPECT_EQ(json_data["start_time"], "2025-04-06 14:58:58");
  EXPECT_EQ(json_data["job_id"], "daddecc0-a028-41dd-b0a1-7302b28a9c3b");
  EXPECT_EQ(router_client.GetNodeInfo().node_id, "e39920b3-46a1-43d5-8fef-f458823dc3de");
}

TEST_F(RouterClientTest, TestRegisterNodeError) {
  // Skip the test if we're using a real server
  if (!g_use_mock_router_client) {
    GTEST_SKIP() << "Skipping mock error test when using real server";
    return;
  }

  class ErrorMockRouterClient : public MockRouterClient {
   public:
    explicit ErrorMockRouterClient(const std::string& endpoint) : MockRouterClient(endpoint) {}

    std::string MakeHttpRequest(const std::string& path, const std::string& method,
                                const nlohmann::json& json_data) override {
      // Always return an error
      throw std::runtime_error("Connection failed");
    }
  };

  // Create a mock router_client that simulates errors
  ErrorMockRouterClient router_client("http://127.0.0.1:9080");

  // Create a simple node info
  NodeInfo node_info;
  node_info.group_name = "test-group";

  // Call RegisterNode
  Status status = router_client.RegisterNode(node_info);

  // Verify the status indicates an error
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RetCode::RET_INTERNAL_UNKNOWN_ERROR);
}

// Test case for prefill node heartbeat (Prefill节点)
TEST_F(RouterClientTest, TestSendHeartbeatPrefill) {
  // Create a mock router_client that simulates a producer node heartbeat response
  class PrefillHeartbeatMock : public MockRouterClient {
   public:
    explicit PrefillHeartbeatMock(const std::string& endpoint) : MockRouterClient(endpoint) {}

    std::string MakeHttpRequest(const std::string& path, const std::string& method,
                                const nlohmann::json& json_data) override {
      last_path_ = path;
      last_method_ = method;
      last_json_data_ = json_data;
      if (path == "/api/v1/nodes/heartbeat" && method == "POST") {
        nlohmann::json response = {
            {"node_id", "3b9aadf9-59bd-4f82-aa55-9a6f0ee62c67"},
            {"node_name", "prefill_group_0_node_rank_0"},
            {"is_online", true},
            {"group_ready", true},
            {"coordinator_port", 13579},
            {"node_role", "prefill"},
            {"timestamp", "2025-05-16T21:19:07.560885"},
            {"comm_group_to_address",
             {{"prefill_group_0__decode_group_0",
               nlohmann::json::array(
                   {nlohmann::json::array({0, 0, "1.1.1.1:13579"}), nlohmann::json::array({0, 1, "2.2.2.2:13579"}),
                    nlohmann::json::array({0, 0, "3.3.3.3:14579"}), nlohmann::json::array({0, 1, "4.4.4.4:14579"})})},
              {"prefill_group_0__decode_group_1",
               nlohmann::json::array(
                   {nlohmann::json::array({0, 0, "1.1.1.1:13579"}), nlohmann::json::array({0, 1, "2.2.2.2:13579"}),
                    nlohmann::json::array({0, 0, "7.7.7.7:14579"}), nlohmann::json::array({0, 1, "8.8.8.8:14579"})})}}},
            {"comm_group_to_id",
             {{"prefill_group_0__decode_group_0", "6666666-66666-666666-6666-6666666666"},
              {"prefill_group_0__decode_group_1", ""}}}};
        return response.dump();
      }
      return "{}";
    }
    std::string last_path_;
    std::string last_method_;
    nlohmann::json last_json_data_;
  };

  PrefillHeartbeatMock router_client("http://127.0.0.1:9080");
  KVHeartbeatResponse response;
  std::string node_id;
  Status status = router_client.SendHeartbeat(node_id, response);
  EXPECT_TRUE(status.OK());
  EXPECT_EQ(router_client.last_path_, "/api/v1/nodes/heartbeat");
  EXPECT_EQ(router_client.last_method_, "POST");
  EXPECT_EQ(response.node_id, "3b9aadf9-59bd-4f82-aa55-9a6f0ee62c67");
  EXPECT_EQ(response.node_name, "prefill_group_0_node_rank_0");
  EXPECT_TRUE(response.is_online);
  EXPECT_TRUE(response.group_ready);
  EXPECT_EQ(response.coordinator_port, 13579);
  EXPECT_EQ(response.node_role, "prefill");
  EXPECT_EQ(response.timestamp, "2025-05-16T21:19:07.560885");

  // Check comm_group_to_address for prefill_group_0__decode_group_0
  const auto& addr0 = response.comm_group_to_address["prefill_group_0__decode_group_0"];
  EXPECT_EQ(addr0.size(), 4);
  EXPECT_EQ(std::get<0>(addr0[0]), 0);
  EXPECT_EQ(std::get<1>(addr0[0]), 0);
  EXPECT_EQ(std::get<2>(addr0[0]), "1.1.1.1:13579");
  EXPECT_EQ(std::get<0>(addr0[1]), 0);
  EXPECT_EQ(std::get<1>(addr0[1]), 1);
  EXPECT_EQ(std::get<2>(addr0[1]), "2.2.2.2:13579");
  EXPECT_EQ(std::get<0>(addr0[2]), 0);
  EXPECT_EQ(std::get<1>(addr0[2]), 0);
  EXPECT_EQ(std::get<2>(addr0[2]), "3.3.3.3:14579");
  EXPECT_EQ(std::get<0>(addr0[3]), 0);
  EXPECT_EQ(std::get<1>(addr0[3]), 1);
  EXPECT_EQ(std::get<2>(addr0[3]), "4.4.4.4:14579");

  // Check comm_group_to_address for prefill_group_0__decode_group_1
  const auto& addr1 = response.comm_group_to_address["prefill_group_0__decode_group_1"];
  EXPECT_EQ(addr1.size(), 4);
  EXPECT_EQ(std::get<0>(addr1[0]), 0);
  EXPECT_EQ(std::get<1>(addr1[0]), 0);
  EXPECT_EQ(std::get<2>(addr1[0]), "1.1.1.1:13579");
  EXPECT_EQ(std::get<0>(addr1[1]), 0);
  EXPECT_EQ(std::get<1>(addr1[1]), 1);
  EXPECT_EQ(std::get<2>(addr1[1]), "2.2.2.2:13579");
  EXPECT_EQ(std::get<0>(addr1[2]), 0);
  EXPECT_EQ(std::get<1>(addr1[2]), 0);
  EXPECT_EQ(std::get<2>(addr1[2]), "7.7.7.7:14579");
  EXPECT_EQ(std::get<0>(addr1[3]), 0);
  EXPECT_EQ(std::get<1>(addr1[3]), 1);
  EXPECT_EQ(std::get<2>(addr1[3]), "8.8.8.8:14579");

  // Check comm_group_to_id
  EXPECT_EQ(response.comm_group_to_id.size(), 2);
  EXPECT_EQ(response.comm_group_to_id["prefill_group_0__decode_group_0"], "6666666-66666-666666-6666-6666666666");
  EXPECT_EQ(response.comm_group_to_id["prefill_group_0__decode_group_1"], "");
}

// Test case for decode node heartbeat (Decode节点)
TEST_F(RouterClientTest, TestSendHeartbeatDecode) {
  // Create a mock router_client that simulates a decode node heartbeat response
  class DecodeHeartbeatMock : public MockRouterClient {
   public:
    explicit DecodeHeartbeatMock(const std::string& endpoint) : MockRouterClient(endpoint) {}

    std::string MakeHttpRequest(const std::string& path, const std::string& method,
                                const nlohmann::json& json_data) override {
      last_path_ = path;
      last_method_ = method;
      last_json_data_ = json_data;
      if (path == "/api/v1/nodes/heartbeat" && method == "POST") {
        nlohmann::json response = {
            {"node_id", "d3c9aadf9-59bd-4f82-aa55-9a6f0ee62c68"},
            {"node_name", "decode_group_1_node_rank_0"},
            {"is_online", true},
            {"group_ready", true},
            {"coordinator_port", 13580},
            {"node_role", "decode"},
            {"timestamp", "2025-05-16T22:19:07.560885"},
            {"comm_group_to_address",
             {{"prefill_group_1__decode_group_1",
               nlohmann::json::array(
                   {nlohmann::json::array({0, 0, "10.0.0.1:12306"}), nlohmann::json::array({0, 1, "10.0.0.2:12306"}),
                    nlohmann::json::array({1, 0, "10.0.0.3:12306"}), nlohmann::json::array({1, 1, "10.0.0.3:12307"})})},
              {"prefill_group_2__decode_group_1",
               nlohmann::json::array({nlohmann::json::array({0, 0, "10.0.0.6:12306"}),
                                      nlohmann::json::array({0, 1, "10.0.0.7:12307"})})}}},
            {"comm_group_to_id",
             {{"prefill_group_1__decode_group_1", "comm_id_1"}, {"prefill_group_2__decode_group_1", "comm_id_3"}}}};
        return response.dump();
      }
      return "{}";
    }
    std::string last_path_;
    std::string last_method_;
    nlohmann::json last_json_data_;
  };

  DecodeHeartbeatMock router_client("http://127.0.0.1:9080");
  KVHeartbeatResponse response;
  std::string node_id;
  Status status = router_client.SendHeartbeat(node_id, response);
  EXPECT_TRUE(status.OK());
  EXPECT_EQ(router_client.last_path_, "/api/v1/nodes/heartbeat");
  EXPECT_EQ(router_client.last_method_, "POST");
  EXPECT_EQ(response.node_id, "d3c9aadf9-59bd-4f82-aa55-9a6f0ee62c68");
  EXPECT_EQ(response.node_name, "decode_group_1_node_rank_0");
  EXPECT_TRUE(response.is_online);
  EXPECT_TRUE(response.group_ready);
  EXPECT_EQ(response.coordinator_port, 13580);
  EXPECT_EQ(response.node_role, "decode");
  EXPECT_EQ(response.timestamp, "2025-05-16T22:19:07.560885");

  // Check comm_group_to_address for prefill_group_1__decode_group_1
  const auto& addr0 = response.comm_group_to_address["prefill_group_1__decode_group_1"];
  EXPECT_EQ(addr0.size(), 4);
  EXPECT_EQ(std::get<0>(addr0[0]), 0);
  EXPECT_EQ(std::get<1>(addr0[0]), 0);
  EXPECT_EQ(std::get<2>(addr0[0]), "10.0.0.1:12306");
  EXPECT_EQ(std::get<0>(addr0[1]), 0);
  EXPECT_EQ(std::get<1>(addr0[1]), 1);
  EXPECT_EQ(std::get<2>(addr0[1]), "10.0.0.2:12306");
  EXPECT_EQ(std::get<0>(addr0[2]), 1);
  EXPECT_EQ(std::get<1>(addr0[2]), 0);
  EXPECT_EQ(std::get<2>(addr0[2]), "10.0.0.3:12306");
  EXPECT_EQ(std::get<0>(addr0[3]), 1);
  EXPECT_EQ(std::get<1>(addr0[3]), 1);
  EXPECT_EQ(std::get<2>(addr0[3]), "10.0.0.3:12307");

  // Check comm_group_to_address for prefill_group_2__decode_group_1
  const auto& addr1 = response.comm_group_to_address["prefill_group_2__decode_group_1"];
  EXPECT_EQ(addr1.size(), 2);
  EXPECT_EQ(std::get<0>(addr1[0]), 0);
  EXPECT_EQ(std::get<1>(addr1[0]), 0);
  EXPECT_EQ(std::get<2>(addr1[0]), "10.0.0.6:12306");
  EXPECT_EQ(std::get<0>(addr1[1]), 0);
  EXPECT_EQ(std::get<1>(addr1[1]), 1);
  EXPECT_EQ(std::get<2>(addr1[1]), "10.0.0.7:12307");

  // Check comm_group_to_id
  EXPECT_EQ(response.comm_group_to_id.size(), 2);
  EXPECT_EQ(response.comm_group_to_id["prefill_group_1__decode_group_1"], "comm_id_1");
  EXPECT_EQ(response.comm_group_to_id["prefill_group_2__decode_group_1"], "comm_id_3");
}

// Test case for heartbeat error handling
TEST_F(RouterClientTest, TestSendHeartbeatError) {
  // Create a mock router_client that simulates errors during heartbeat
  class ErrorHeartbeatMock : public MockRouterClient {
   public:
    explicit ErrorHeartbeatMock(const std::string& endpoint) : MockRouterClient(endpoint) {}

    std::string MakeHttpRequest(const std::string& path, const std::string& method,
                                const nlohmann::json& json_data) override {
      // Always throw an exception to simulate network error
      throw std::runtime_error("Connection failed during heartbeat");
    }
  };

  // Create a mock router_client
  ErrorHeartbeatMock router_client("http://127.0.0.1:9080");

  // Create a heartbeat response object
  KVHeartbeatResponse response;
  std::string node_id;

  // Call SendHeartbeat
  Status status = router_client.SendHeartbeat(node_id, response);

  // Verify the status indicates an error
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RetCode::RET_INTERNAL_UNKNOWN_ERROR);
}

// Test case for SendCommId functionality
TEST_F(RouterClientTest, TestSendCommId) {
  // Skip the test if we're using a real server
  if (!g_use_mock_router_client) {
    GTEST_SKIP() << "Skipping mock test when using real server";
    return;
  }

  // Create a mock router_client that simulates the Comm ID registration response
  class CommIdMockRouterClient : public MockRouterClient {
   public:
    explicit CommIdMockRouterClient(const std::string& endpoint) : MockRouterClient(endpoint) {}

    std::string MakeHttpRequest(const std::string& path, const std::string& method,
                                const nlohmann::json& json_data) override {
      last_path_ = path;
      last_method_ = method;
      last_json_data_ = json_data;

      if (path == "/api/v1/nodes/registerCommId" && method == "POST") {
        // Validate the required fields exist in the request
        if (!json_data.contains("node_id") || !json_data.contains("comm_key") || !json_data.contains("comm_id")) {
          return R"({"detail": "Missing required fields in request"})";
        }

        // Return a successful response with the same comm ID that was sent
        nlohmann::json response = {{"status", "OK"}, {"comm_id", json_data["comm_id"]}};
        return response.dump();
      }

      return "{}";
    }

    // Expose last request data for verification
    std::string last_path_;
    std::string last_method_;
    nlohmann::json last_json_data_;
  };

  // Create a mock router_client
  CommIdMockRouterClient router_client("http://127.0.0.1:9080");

  // Test data
  std::string node_id = "node-123456";
  std::string comm_key = "prefill_group_0_decode_group_0";
  std::string comm_id = COMM_ID;

  // Call SendCommId
  Status status = router_client.SendCommId(node_id, comm_key, comm_id);

  // Verify the status
  EXPECT_TRUE(status.OK()) << "SendCommId failed with status: " << status.GetMessage();

  // Verify the HTTP request
  EXPECT_EQ(router_client.last_path_, "/api/v1/nodes/registerCommId");
  EXPECT_EQ(router_client.last_method_, "POST");

  // Verify the JSON request payload
  EXPECT_EQ(router_client.last_json_data_["node_id"], node_id);
  EXPECT_EQ(router_client.last_json_data_["comm_key"], comm_key);
  EXPECT_EQ(router_client.last_json_data_["comm_id"], comm_id);
}

// Test case for SendCommId error handling
TEST_F(RouterClientTest, TestSendCommIdError) {
  // Skip the test if we're using a real server
  if (!g_use_mock_router_client) {
    GTEST_SKIP() << "Skipping mock error test when using real server";
    return;
  }

  // Create a mock router_client that simulates errors during Comm ID registration
  class ErrorCommIdMockRouterClient : public MockRouterClient {
   public:
    explicit ErrorCommIdMockRouterClient(const std::string& endpoint) : MockRouterClient(endpoint) {}

    std::string MakeHttpRequest(const std::string& path, const std::string& method,
                                const nlohmann::json& json_data) override {
      if (path == "/api/v1/nodes/registerCommId") {
        // Simulate a server error response
        nlohmann::json error_response = {{"detail", "通信组 'invalid_key' 不存在"}};
        return error_response.dump();
      }
      return "{}";
    }
  };

  // Create a mock router_client that returns an error
  ErrorCommIdMockRouterClient router_client("http://127.0.0.1:9080");

  // Test data
  std::string node_id = "node-123456";
  std::string comm_key = "invalid_key";
  std::string comm_id = COMM_ID;

  // Call SendCommId
  Status status = router_client.SendCommId(node_id, comm_key, comm_id);

  // Verify the status indicates an error
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RetCode::RET_INTERNAL_UNKNOWN_ERROR);
  EXPECT_TRUE(status.GetMessage().find("Failed to register Comm ID") != std::string::npos);
}

// Test case for SendCommId with mismatched Comm ID in response
TEST_F(RouterClientTest, TestSendCommIdMismatch) {
  // Skip the test if we're using a real server
  if (!g_use_mock_router_client) {
    GTEST_SKIP() << "Skipping mock test when using real server";
    return;
  }

  // Create a mock router_client that returns a different Comm ID than what was sent
  class MismatchCommIdMockRouterClient : public MockRouterClient {
   public:
    explicit MismatchCommIdMockRouterClient(const std::string& endpoint) : MockRouterClient(endpoint) {}

    std::string MakeHttpRequest(const std::string& path, const std::string& method,
                                const nlohmann::json& json_data) override {
      if (path == "/api/v1/nodes/registerCommId") {
        // Return a response with a different Comm ID to trigger the mismatch check
        nlohmann::json response = {{"status", "OK"}, {"comm_id", "different-comm-id-should-cause-error"}};
        return response.dump();
      }
      return "{}";
    }
  };

  // Create a mock router_client that returns a mismatched Comm ID
  MismatchCommIdMockRouterClient router_client("http://127.0.0.1:9080");

  // Test data
  std::string node_id = "node-123456";
  std::string comm_key = "prefill_group_0_decode_group_0";
  std::string comm_id = COMM_ID;  // This is the expected Comm ID

  // Call SendCommId
  Status status = router_client.SendCommId(node_id, comm_key, comm_id);

  // Verify the status indicates an error due to comm ID mismatch
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RetCode::RET_INTERNAL_UNKNOWN_ERROR);
  EXPECT_TRUE(status.GetMessage().find("comm ID mismatch") != std::string::npos);
}
