/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "distributed/control_channel.h"
#include "runtime/sampling_output.h"
#include "runtime/schedule_output.h"

#include "test.h"

#include "batch_scheduler/global_cache_fetcher.h"
#include "batch_scheduler/global_cache_put_tracker.h"
#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "distributed/control_message.h"
#include "distributed/distributed_control_coordinator.h"
#include "distributed/packet_type.h"
#include "distributed/packet_util.h"
#include "distributed/socket_util.h"
#include "ipc/functions/global_cache_query.h"
#include "ipc/functions/global_cache_query_done.h"
#include "utils/memory_utils.h"
#include "utils/ret_code.h"
#include "utils/singleton.h"
#include "utils/status.h"

#include "helpers/block_cache_layout_helper.h"
#include "helpers/environment_test_helper.h"

using namespace ksana_llm;

class ControlChannelTest : public testing::Test {
 protected:
  void SetUp() override {
    master_env_ = std::make_shared<Environment>();
    worker_env_ = std::make_shared<Environment>();

    // Set model config.
    std::string config_file = GetTestConfigFile();
    Singleton<Environment>::GetInstance()->ParseConfig(config_file);

    master_env_->ParseConfig(config_file);
    worker_env_->ParseConfig(config_file);

    master_block_cache_layout_ = GetTestModelCacheLayout(master_env_);
    worker_block_cache_layout_ = GetTestModelCacheLayout(worker_env_);

    BlockManagerConfig master_block_manager_config;
    master_env_->InitializeBlockManagerConfig(master_block_cache_layout_);
    master_env_->GetBlockManagerConfig(master_block_manager_config);
    master_block_manager_config.device_allocator_config.blocks_num = 10;
    master_block_manager_config.host_allocator_config.blocks_num = 8;
    master_env_->SetBlockManagerConfig(master_block_manager_config);

    BlockManagerConfig worker_block_manager_config;
    worker_env_->InitializeBlockManagerConfig(worker_block_cache_layout_);
    worker_env_->GetBlockManagerConfig(worker_block_manager_config);
    worker_block_manager_config.device_allocator_config.blocks_num = 6;
    worker_block_manager_config.host_allocator_config.blocks_num = 4;
    worker_env_->SetBlockManagerConfig(worker_block_manager_config);

    master_schedule_output_pool_ = std::make_shared<ScheduleOutputPool>();
    worker_schedule_output_pool_ = std::make_shared<ScheduleOutputPool>();

    master_sampling_output_pool_ = std::make_shared<SamplingOutputPool>();
    worker_sampling_output_pool_ = std::make_shared<SamplingOutputPool>();

    std::string interface;
    GetAvailableInterfaceAndIP(interface, master_host_);
    GetAvailablePort(master_port_);

    // Set pipeline config for master (node_rank = 0)
    PipelineConfig master_pipeline_config;
    master_pipeline_config.master_host = master_host_;
    master_pipeline_config.master_port = master_port_;
    master_pipeline_config.world_size = world_size_;
    master_pipeline_config.node_rank = 0;
    master_env_->SetPipelineConfig(master_pipeline_config);

    // Set pipeline config for worker (node_rank = 1)
    PipelineConfig worker_pipeline_config;
    worker_pipeline_config.master_host = master_host_;
    worker_pipeline_config.master_port = master_port_;
    worker_pipeline_config.world_size = world_size_;
    worker_pipeline_config.node_rank = 1;
    worker_env_->SetPipelineConfig(worker_pipeline_config);

    // Create GlobalContext for master
    master_global_context_ = std::make_shared<GlobalContext>(1, 1, 1, master_env_);
    master_global_context_->InitDistributedConfig();

    // Create GlobalContext for worker
    worker_global_context_ = std::make_shared<GlobalContext>(1, 1, 1, worker_env_);
    worker_global_context_->InitDistributedConfig();

    // Create Context for master
    master_context_ = std::make_shared<Context>();
    master_context_->global = master_global_context_;

    // Create Context for worker
    worker_context_ = std::make_shared<Context>();
    worker_context_->global = worker_global_context_;

    ctrl_channel_master_ = std::make_shared<ControlChannel>(GetPacketObject, master_schedule_output_pool_,
                                                            master_sampling_output_pool_, master_context_);
    ctrl_channel_worker_ = std::make_shared<ControlChannel>(GetPacketObject, worker_schedule_output_pool_,
                                                            worker_sampling_output_pool_, worker_context_);
  }

  void TearDown() override {
    ctrl_channel_worker_.reset();
    ctrl_channel_master_.reset();
  }

 protected:
  std::shared_ptr<Environment> master_env_ = nullptr;
  std::shared_ptr<Environment> worker_env_ = nullptr;

  std::shared_ptr<BaseModelCacheLayout> master_block_cache_layout_ = nullptr;
  std::shared_ptr<BaseModelCacheLayout> worker_block_cache_layout_ = nullptr;

  std::shared_ptr<GlobalContext> master_global_context_ = nullptr;
  std::shared_ptr<GlobalContext> worker_global_context_ = nullptr;

  std::shared_ptr<Context> master_context_ = nullptr;
  std::shared_ptr<Context> worker_context_ = nullptr;

  // The schedule output pool.
  std::shared_ptr<ScheduleOutputPool> master_schedule_output_pool_ = nullptr;
  std::shared_ptr<ScheduleOutputPool> worker_schedule_output_pool_ = nullptr;

  // The sampling output pool.
  std::shared_ptr<SamplingOutputPool> master_sampling_output_pool_ = nullptr;
  std::shared_ptr<SamplingOutputPool> worker_sampling_output_pool_ = nullptr;

  std::shared_ptr<ControlChannel> ctrl_channel_master_ = nullptr;
  std::shared_ptr<ControlChannel> ctrl_channel_worker_ = nullptr;

  std::string master_host_;
  uint16_t master_port_;

  size_t world_size_ = 2;
};

TEST_F(ControlChannelTest, TestControlChannel) {
  size_t master_device_block_num;
  size_t master_host_block_num;
  size_t worker_device_block_num;
  size_t worker_host_block_num;

  size_t sampling_node_offload_layer_num = 1;

  int16_t master_lower_layer_idx, master_upper_layer_idx, master_nextn_lower_layer_idx, master_nextn_upper_layer_idx;
  int16_t worker_lower_layer_idx, worker_upper_layer_idx, worker_nextn_lower_layer_idx, worker_nextn_upper_layer_idx;

  // Get model config for layer info
  auto model_config = master_env_->GetBaseModelConfig();
  int16_t num_layer = model_config->num_layer;
  int16_t num_nextn_predict_layers = 0;  // No nextn predict layers in this test
  size_t mtp_step_num = 0;

  // master node.
  auto master_fn = [&]() {
    // Start master
    ctrl_channel_master_->Listen();

    // Wait all workers connected.
    ctrl_channel_master_->Barrier();

    // synchronize layers.
    std::vector<int16_t> layer_nums = {num_layer, num_nextn_predict_layers};
    std::vector<int16_t> master_layer_indexes;
    ctrl_channel_master_->SynchronizeNodeLayers(layer_nums, mtp_step_num, sampling_node_offload_layer_num,
                                                master_layer_indexes);

    // synchronize cache block num.
    BlockManagerConfig master_block_config;
    master_env_->GetBlockManagerConfig(master_block_config);
    std::vector<size_t> master_block_nums = {master_block_config.device_allocator_config.blocks_num,
                                             master_block_config.host_allocator_config.blocks_num};
    std::vector<size_t> master_node_block_nums;
    ctrl_channel_master_->SynchronizeCacheBlockNum(master_block_nums, master_node_block_nums);

    // Close master.
    ctrl_channel_master_->Close();

    master_device_block_num = master_node_block_nums[0];
    master_host_block_num = master_node_block_nums[1];

    master_lower_layer_idx = master_layer_indexes[0];
    master_upper_layer_idx = master_layer_indexes[1];
    master_nextn_lower_layer_idx = master_layer_indexes[2];
    master_nextn_upper_layer_idx = master_layer_indexes[3];
  };
  std::thread master_thread = std::thread(master_fn);

  // worker node.
  auto worker_fn = [&]() {
    // Start worker
    ctrl_channel_worker_->Connect();

    // Add worker to cluster.
    ctrl_channel_worker_->AddNode();

    // Wait all workers connected.
    ctrl_channel_worker_->Barrier();

    // Wait layer result.
    std::vector<int16_t> layer_nums = {num_layer, num_nextn_predict_layers};
    std::vector<int16_t> worker_layer_indexes;
    ctrl_channel_worker_->SynchronizeNodeLayers(layer_nums, mtp_step_num, sampling_node_offload_layer_num,
                                                worker_layer_indexes);

    // synchronize cache block num.
    BlockManagerConfig worker_block_config;
    worker_env_->GetBlockManagerConfig(worker_block_config);
    std::vector<size_t> worker_block_nums = {worker_block_config.device_allocator_config.blocks_num,
                                             worker_block_config.host_allocator_config.blocks_num};
    std::vector<size_t> worker_node_block_nums;
    ctrl_channel_worker_->SynchronizeCacheBlockNum(worker_block_nums, worker_node_block_nums);

    // Disconnect from master.
    ctrl_channel_worker_->Disconnect();

    worker_device_block_num = worker_node_block_nums[0];
    worker_host_block_num = worker_node_block_nums[1];

    worker_lower_layer_idx = worker_layer_indexes[0];
    worker_upper_layer_idx = worker_layer_indexes[1];
    worker_nextn_lower_layer_idx = worker_layer_indexes[2];
    worker_nextn_upper_layer_idx = worker_layer_indexes[3];
  };
  std::thread worker_thread = std::thread(worker_fn);

  master_thread.join();
  worker_thread.join();

  // Check layer range.
  // With sampling_node_offload_layer_num, the sampling node (worker, node_rank=1) has fewer layers
  // Master (node_rank=0) gets more layers: 0 to 16
  // Worker/sampling node (node_rank=1) gets fewer layers: 17 to 31 (15 layers instead of 16)
  EXPECT_EQ(master_lower_layer_idx, 0);
  EXPECT_EQ(master_upper_layer_idx, 16 + sampling_node_offload_layer_num - 1);
  EXPECT_EQ(master_nextn_lower_layer_idx, -1);
  EXPECT_EQ(master_nextn_upper_layer_idx, -1);
  EXPECT_EQ(worker_lower_layer_idx, 16 + sampling_node_offload_layer_num);
  EXPECT_EQ(worker_upper_layer_idx, 31);
  EXPECT_EQ(worker_nextn_lower_layer_idx, -1);
  EXPECT_EQ(worker_nextn_upper_layer_idx, -1);

  // Check block num result.
  EXPECT_EQ(master_device_block_num, 6);
  EXPECT_EQ(master_host_block_num, 4);
  EXPECT_EQ(worker_device_block_num, 6);
  EXPECT_EQ(worker_host_block_num, 4);
}

// 不 ParseConfig、不扫 model_dir，只搭 PP=2 的 ControlChannel。
class GlobalCachePpControlTest : public testing::Test {
 protected:
  void SetUp() override {
    master_env_ = std::make_shared<Environment>();
    worker_env_ = std::make_shared<Environment>();

    master_schedule_output_pool_ = std::make_shared<ScheduleOutputPool>();
    worker_schedule_output_pool_ = std::make_shared<ScheduleOutputPool>();
    master_sampling_output_pool_ = std::make_shared<SamplingOutputPool>();
    worker_sampling_output_pool_ = std::make_shared<SamplingOutputPool>();

    std::string interface;
    GetAvailableInterfaceAndIP(interface, master_host_);
    GetAvailablePort(master_port_);

    PipelineConfig master_pipeline_config;
    master_pipeline_config.master_host = master_host_;
    master_pipeline_config.master_port = master_port_;
    master_pipeline_config.world_size = world_size_;
    master_pipeline_config.node_rank = 0;
    master_env_->SetPipelineConfig(master_pipeline_config);

    PipelineConfig worker_pipeline_config;
    worker_pipeline_config.master_host = master_host_;
    worker_pipeline_config.master_port = master_port_;
    worker_pipeline_config.world_size = world_size_;
    worker_pipeline_config.node_rank = 1;
    worker_env_->SetPipelineConfig(worker_pipeline_config);

    master_global_context_ = std::make_shared<GlobalContext>(1, 1, 1, master_env_);
    master_global_context_->InitDistributedConfig();
    worker_global_context_ = std::make_shared<GlobalContext>(1, 1, 1, worker_env_);
    worker_global_context_->InitDistributedConfig();

    master_context_ = std::make_shared<Context>();
    master_context_->global = master_global_context_;
    worker_context_ = std::make_shared<Context>();
    worker_context_->global = worker_global_context_;

    ctrl_channel_master_ = std::make_shared<ControlChannel>(GetPacketObject, master_schedule_output_pool_,
                                                            master_sampling_output_pool_, master_context_);
    ctrl_channel_worker_ = std::make_shared<ControlChannel>(GetPacketObject, worker_schedule_output_pool_,
                                                            worker_sampling_output_pool_, worker_context_);
  }

  void TearDown() override {
    ctrl_channel_worker_.reset();
    ctrl_channel_master_.reset();
  }

  // Listen 成功后再让 worker Connect，避免两边同时起时 Connect 打到未监听端口。
  bool BringUpCluster() {
    Status master_st = ctrl_channel_master_->Listen();
    if (!master_st.OK()) {
      return false;
    }
    Status worker_st;
    std::thread master_thread([this, &master_st]() { master_st = ctrl_channel_master_->Barrier(); });
    std::thread worker_thread([this, &worker_st]() {
      worker_st = ctrl_channel_worker_->Connect();
      if (!worker_st.OK()) {
        return;
      }
      worker_st = ctrl_channel_worker_->AddNode();
      if (!worker_st.OK()) {
        return;
      }
      worker_st = ctrl_channel_worker_->Barrier();
    });
    master_thread.join();
    worker_thread.join();
    return master_st.OK() && worker_st.OK();
  }

  // 先停 Query 队列再拆连接，避免 worker Get 阻塞。
  void TearDownCluster() {
    ctrl_channel_worker_->StopGlobalCacheQueryRecv();
    ctrl_channel_master_->StopGlobalCacheQueryRecv();
    ctrl_channel_worker_->Disconnect();
    ctrl_channel_master_->Close();
  }

  std::shared_ptr<Environment> master_env_;
  std::shared_ptr<Environment> worker_env_;
  std::shared_ptr<GlobalContext> master_global_context_;
  std::shared_ptr<GlobalContext> worker_global_context_;
  std::shared_ptr<Context> master_context_;
  std::shared_ptr<Context> worker_context_;
  std::shared_ptr<ScheduleOutputPool> master_schedule_output_pool_;
  std::shared_ptr<ScheduleOutputPool> worker_schedule_output_pool_;
  std::shared_ptr<SamplingOutputPool> master_sampling_output_pool_;
  std::shared_ptr<SamplingOutputPool> worker_sampling_output_pool_;
  std::shared_ptr<ControlChannel> ctrl_channel_master_;
  std::shared_ptr<ControlChannel> ctrl_channel_worker_;
  std::string master_host_;
  uint16_t master_port_ = 0;
  size_t world_size_ = 2;
};

TEST_F(GlobalCachePpControlTest, BroadcastEmptyBodyFails) {
  std::vector<int> sent{9};
  EXPECT_FALSE(ctrl_channel_master_->BroadcastGlobalCacheQuery({}, &sent).OK());
}

TEST_F(GlobalCachePpControlTest, BroadcastNoWorkersFails) {
  std::vector<uint8_t> body(8, 1);
  std::vector<int> sent;
  EXPECT_FALSE(ctrl_channel_master_->BroadcastGlobalCacheQuery(body, &sent).OK());
}

TEST_F(GlobalCachePpControlTest, PdV2TopologySyncRejectsInvalidArguments) {
  std::string aggregated;
  EXPECT_EQ(ctrl_channel_master_->SynchronizeDecodeTopology(nullptr, 1, &aggregated).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(ctrl_channel_master_->SynchronizeDecodeTopology("x", 1, nullptr).GetCode(), RET_INVALID_ARGUMENT);

  std::string oversized(kMaxPdV2TopologyPayloadSize + 1, 'x');
  EXPECT_EQ(ctrl_channel_master_->SynchronizeDecodeTopology(oversized.data(), oversized.size(), &aggregated).GetCode(),
            RET_INVALID_ARGUMENT);
}

TEST_F(GlobalCachePpControlTest, PdV2TopologySyncSingleNodeEchoesLocalPayload) {
  ctrl_channel_master_->world_size_ = 1;
  const std::string local = "local-topology";
  std::string aggregated;
  ASSERT_TRUE(ctrl_channel_master_->SynchronizeDecodeTopology(local.data(), local.size(), &aggregated).OK());
  EXPECT_EQ(aggregated, local);
}

TEST_F(GlobalCachePpControlTest, PdV2ReportBeforeInitializationFails) {
  EXPECT_EQ(ctrl_channel_worker_->ReportPdV2KvDone(42, 1).GetCode(), RET_RUNTIME_FAILED);
}

TEST_F(GlobalCachePpControlTest, PdV2KvDoneRequestInvokesCallback) {
  uint64_t callback_req_id = 0;
  uint32_t callback_node_rank = 0;
  uint8_t callback_status = 0;
  ctrl_channel_master_->SetPdV2KvDoneCallback([&](uint64_t req_id, uint32_t node_rank, uint8_t status) {
    callback_req_id = req_id;
    callback_node_rank = node_rank;
    callback_status = status;
  });

  Packet* packet = GetPacketObject(PacketType::CONTROL_REQ_PD_V2_KV_DONE, 0);
  ASSERT_NE(packet, nullptr);
  auto* body = reinterpret_cast<PdV2KvDoneRequest*>(packet->body);
  body->req_id = 123;
  body->node_rank = 3;
  body->status = 7;

  // The handler owns and frees the packet (same contract as the raw-socket recv loop).
  EXPECT_TRUE(ctrl_channel_master_->HandlePacketFromWorker(nullptr, packet).OK());
  EXPECT_EQ(callback_req_id, 123u);
  EXPECT_EQ(callback_node_rank, 3u);
  EXPECT_EQ(callback_status, 7u);
}

TEST_F(GlobalCachePpControlTest, PdV2TopologyRequestValidatesAndStoresPayload) {
  Packet* oversized = GetPacketObject(PacketType::CONTROL_REQ_PD_V2_DECODE_TOPOLOGY, 0);
  ASSERT_NE(oversized, nullptr);
  auto* oversized_body = reinterpret_cast<PdV2DecodeTopologyRequest*>(oversized->body);
  oversized_body->node_rank = 1;
  oversized_body->data_size = kMaxPdV2TopologyPayloadSize + 1;
  EXPECT_EQ(ctrl_channel_master_->HandlePacketFromWorker(nullptr, oversized).GetCode(), RET_INVALID_ARGUMENT);

  Packet* valid = GetPacketObject(PacketType::CONTROL_REQ_PD_V2_DECODE_TOPOLOGY, 0);
  ASSERT_NE(valid, nullptr);
  auto* valid_body = reinterpret_cast<PdV2DecodeTopologyRequest*>(valid->body);
  valid_body->node_rank = 1;
  const std::string payload = "worker-stage";
  valid_body->data_size = payload.size();
  std::memcpy(valid_body->payload, payload.data(), payload.size());
  EXPECT_TRUE(ctrl_channel_master_->HandlePacketFromWorker(nullptr, valid).OK());
  EXPECT_EQ(ctrl_channel_master_->rank_pd_v2_decode_topology_.at(1), payload);
}

TEST_F(GlobalCachePpControlTest, PdV2TopologyResponseValidatesAndStoresPayload) {
  Packet* oversized = GetPacketObject(PacketType::CONTROL_RSP_PD_V2_DECODE_TOPOLOGY, 0);
  ASSERT_NE(oversized, nullptr);
  auto* oversized_body = reinterpret_cast<PdV2DecodeTopologyResponse*>(oversized->body);
  oversized_body->data_size = kMaxPdV2TopologyPayloadSize + 1;
  EXPECT_EQ(ctrl_channel_worker_->HandlePacketFromMaster(nullptr, oversized).GetCode(), RET_INVALID_ARGUMENT);

  Packet* valid = GetPacketObject(PacketType::CONTROL_RSP_PD_V2_DECODE_TOPOLOGY, 0);
  ASSERT_NE(valid, nullptr);
  auto* valid_body = reinterpret_cast<PdV2DecodeTopologyResponse*>(valid->body);
  const std::string payload = "all-stages";
  valid_body->data_size = payload.size();
  std::memcpy(valid_body->payload, payload.data(), payload.size());
  EXPECT_TRUE(ctrl_channel_worker_->HandlePacketFromMaster(nullptr, valid).OK());
  EXPECT_TRUE(ctrl_channel_worker_->pd_v2_decode_topology_synchronized_);
  EXPECT_EQ(ctrl_channel_worker_->aggregated_pd_v2_decode_topology_, payload);
}

// PP=2 决策面全量：worker 发自己那段 → master 收齐 world_size 段 → 按 rank 顺序拼
// [u32 len][payload] → 回播给每个 worker。两端最终必须拿到同一份聚合结果，否则各
// stage 看到的 decode 拓扑不一致，Prefill 会把 KV 写到别的 stage 的偏移上。
TEST_F(GlobalCachePpControlTest, PdV2TopologySyncTwoNodeAllGather) {
  ASSERT_TRUE(BringUpCluster());

  const std::string master_payload = "master-stage-0";
  const std::string worker_payload = "worker-stage-1";

  std::string master_aggregated;
  std::string worker_aggregated;
  Status master_st;
  Status worker_st;
  std::thread master_thread([&]() {
    master_st = ctrl_channel_master_->SynchronizeDecodeTopology(master_payload.data(), master_payload.size(),
                                                                &master_aggregated);
  });
  std::thread worker_thread([&]() {
    worker_st = ctrl_channel_worker_->SynchronizeDecodeTopology(worker_payload.data(), worker_payload.size(),
                                                                &worker_aggregated);
  });
  master_thread.join();
  worker_thread.join();

  ASSERT_TRUE(master_st.OK()) << master_st.GetMessage();
  ASSERT_TRUE(worker_st.OK()) << worker_st.GetMessage();

  std::string expected;
  for (const std::string& payload : {master_payload, worker_payload}) {
    const uint32_t n = static_cast<uint32_t>(payload.size());
    expected.append(reinterpret_cast<const char*>(&n), sizeof(n));
    expected.append(payload);
  }
  EXPECT_EQ(master_aggregated, expected);
  EXPECT_EQ(worker_aggregated, expected) << "worker must see the same aggregate the master built";

  TearDownCluster();
}

// master 收齐了 world_size 段，但某个 rank 的地址不在 rank_nodes_ 里（AddNode 没跑
// 完/连接已拆）：回播无处可发，必须报错，而不是自己拿着完整拓扑往下走 —— 那样 worker
// 会一直空拓扑等到超时。
TEST_F(GlobalCachePpControlTest, PdV2TopologySyncMasterMissingNodeAddressFails) {
  ASSERT_TRUE(ctrl_channel_master_->Listen().OK());

  // 直接塞进 rank 1 的那段（worker 从未 AddNode，所以 rank_nodes_ 里没有它）。
  Packet* worker_seg = GetPacketObject(PacketType::CONTROL_REQ_PD_V2_DECODE_TOPOLOGY, 0);
  ASSERT_NE(worker_seg, nullptr);
  auto* seg_body = reinterpret_cast<PdV2DecodeTopologyRequest*>(worker_seg->body);
  seg_body->node_rank = 1;
  const std::string worker_payload = "orphan-stage";
  seg_body->data_size = worker_payload.size();
  std::memcpy(seg_body->payload, worker_payload.data(), worker_payload.size());
  ASSERT_TRUE(ctrl_channel_master_->ProcessPdV2DecodeTopologyRequest(nullptr, worker_seg).OK());

  const std::string local = "master-stage";
  std::string aggregated;
  Status st = ctrl_channel_master_->SynchronizeDecodeTopology(local.data(), local.size(), &aggregated);
  EXPECT_EQ(st.GetCode(), RET_RUNTIME_FAILED);
  EXPECT_NE(st.GetMessage().find("missing node address"), std::string::npos) << st.GetMessage();

  ctrl_channel_master_->Close();
}

// Coordinator 上的三个 pd_v2 转发方法（ReportPdV2KvDone / SetPdV2KvDoneCallback /
// SynchronizeDecodeTopology）走真实 socket：worker 报 kv-done，master 回调收到同一
// 组 (req_id, status)；拓扑 all-gather 经 coordinator 也能拿到聚合结果。
TEST_F(GlobalCachePpControlTest, CoordinatorForwardsPdV2KvDoneAndTopology) {
  ASSERT_TRUE(BringUpCluster());

  DistributedControlCoordinator master_coord(GetPacketObject, master_schedule_output_pool_,
                                             master_sampling_output_pool_, master_context_);
  DistributedControlCoordinator worker_coord(GetPacketObject, worker_schedule_output_pool_,
                                             worker_sampling_output_pool_, worker_context_);
  master_coord.control_channel_ = ctrl_channel_master_;
  worker_coord.control_channel_ = ctrl_channel_worker_;

  std::mutex cb_mutex;
  std::condition_variable cb_cv;
  bool cb_fired = false;
  uint64_t cb_req_id = 0;
  uint32_t cb_node_rank = 0;
  uint8_t cb_status = 0;
  master_coord.SetPdV2KvDoneCallback([&](uint64_t req_id, uint32_t node_rank, uint8_t status) {
    std::lock_guard<std::mutex> lock(cb_mutex);
    cb_req_id = req_id;
    cb_node_rank = node_rank;
    cb_status = status;
    cb_fired = true;
    cb_cv.notify_all();
  });

  ASSERT_TRUE(worker_coord.ReportPdV2KvDone(/*req_id=*/2026, /*status=*/1).OK());
  {
    std::unique_lock<std::mutex> lock(cb_mutex);
    ASSERT_TRUE(cb_cv.wait_for(lock, std::chrono::seconds(10), [&]() { return cb_fired; }))
        << "master never received the worker's pd_v2 kv-done report";
  }
  EXPECT_EQ(cb_req_id, 2026u);
  EXPECT_EQ(cb_node_rank, static_cast<uint32_t>(ctrl_channel_worker_->node_rank_))
      << "the report must carry the sender's own node rank";
  EXPECT_EQ(cb_status, 1u);

  const std::string master_payload = "coord-master";
  const std::string worker_payload = "coord-worker";
  std::string master_aggregated;
  std::string worker_aggregated;
  Status master_st;
  Status worker_st;
  std::thread master_thread([&]() {
    master_st =
        master_coord.SynchronizeDecodeTopology(master_payload.data(), master_payload.size(), &master_aggregated);
  });
  std::thread worker_thread([&]() {
    worker_st =
        worker_coord.SynchronizeDecodeTopology(worker_payload.data(), worker_payload.size(), &worker_aggregated);
  });
  master_thread.join();
  worker_thread.join();
  ASSERT_TRUE(master_st.OK()) << master_st.GetMessage();
  ASSERT_TRUE(worker_st.OK()) << worker_st.GetMessage();
  EXPECT_EQ(master_aggregated, worker_aggregated);
  EXPECT_NE(master_aggregated.find(worker_payload), std::string::npos);

  worker_coord.control_channel_.reset();
  master_coord.control_channel_.reset();
  TearDownCluster();
}

TEST_F(GlobalCachePpControlTest, FrozenDoesNotStopQueryRecvQueue) {
  ASSERT_TRUE(ctrl_channel_worker_->Frozen().OK());
  Packet* pkt = GetPacketObject(PacketType::CONTROL_REQ_GLOBAL_CACHE_QUERY, 4);
  ASSERT_NE(pkt, nullptr);
  EXPECT_TRUE(ctrl_channel_worker_->ProcessGlobalCacheQueryRequest(nullptr, pkt).OK());
  Packet* got = ctrl_channel_worker_->GetRecvGlobalCacheQueryPacket();
  ASSERT_NE(got, nullptr);
  EXPECT_EQ(got, pkt);
  free(got);
}

TEST_F(GlobalCachePpControlTest, StoppedQueryQueueRejectsPut) {
  ctrl_channel_worker_->StopGlobalCacheQueryRecv();
  Packet* pkt = GetPacketObject(PacketType::CONTROL_REQ_GLOBAL_CACHE_QUERY, 4);
  ASSERT_NE(pkt, nullptr);
  EXPECT_FALSE(ctrl_channel_worker_->ProcessGlobalCacheQueryRequest(nullptr, pkt).OK());
  EXPECT_EQ(ctrl_channel_worker_->GetRecvGlobalCacheQueryPacket(), nullptr);
}

TEST_F(GlobalCachePpControlTest, StoppedQueryQueueDrainsPendingPackets) {
  Packet* pkt = GetPacketObject(PacketType::CONTROL_REQ_GLOBAL_CACHE_QUERY, 4);
  ASSERT_NE(pkt, nullptr);
  EXPECT_TRUE(ctrl_channel_worker_->ProcessGlobalCacheQueryRequest(nullptr, pkt).OK());
  ctrl_channel_worker_->StopGlobalCacheQueryRecv();
  EXPECT_EQ(ctrl_channel_worker_->GetRecvGlobalCacheQueryPacket(), nullptr);
}

TEST_F(GlobalCachePpControlTest, PutDoneOutOfRangeDeviceDropped) {
  auto tracker = std::make_shared<GlobalCachePutTracker>(/*device_count=*/2, /*cache_manager=*/nullptr);
  tracker->pending_counts_[7] = 2;
  ctrl_channel_master_->SetGlobalCachePutTracker(tracker);

  auto send_put = [this](int node_rank, int local_device_id) {
    Packet* put = GetPacketObject(PacketType::CONTROL_REQ_GLOBAL_CACHE_PUT_DONE, 0);
    EXPECT_NE(put, nullptr);
    if (put == nullptr) {
      return;
    }
    auto* put_body = reinterpret_cast<GlobalCachePutDoneControl*>(put->body);
    put_body->node_rank = node_rank;
    put_body->local_device_id = local_device_id;
    put_body->req_id = 7;
    NodeInfo node_info{master_host_, master_port_};
    EXPECT_TRUE(ctrl_channel_master_->ProcessGlobalCachePutDoneRequest(&node_info, put).OK());
  };
  send_put(/*node_rank=*/2, /*local_device_id=*/0);
  send_put(/*node_rank=*/0, /*local_device_id=*/1);
  EXPECT_TRUE(tracker->pending_done_devices_[7].empty());
  send_put(/*node_rank=*/0, /*local_device_id=*/0);
  EXPECT_EQ(tracker->pending_done_devices_[7].count(0), 1u);
}

TEST_F(GlobalCachePpControlTest, HandlePacketEnqueuesQueryAndAcksPutDone) {
  Packet* query = GetPacketObject(PacketType::CONTROL_REQ_GLOBAL_CACHE_QUERY, 8);
  ASSERT_NE(query, nullptr);
  std::memset(query->body, 0, 8);
  EXPECT_TRUE(ctrl_channel_worker_->HandlePacketFromMaster(nullptr, query).OK());
  Packet* queued = ctrl_channel_worker_->GetRecvGlobalCacheQueryPacket();
  ASSERT_NE(queued, nullptr);
  free(queued);

  Packet* ack = GetPacketObject(PacketType::CONTROL_RSP_GLOBAL_CACHE_PUT_DONE, 0);
  ASSERT_NE(ack, nullptr);
  EXPECT_TRUE(ctrl_channel_worker_->HandlePacketFromMaster(nullptr, ack).OK());
}

TEST_F(GlobalCachePpControlTest, HandlePacketFeedsFetcherAndRemapsPutDone) {
  auto fetcher = std::make_shared<GlobalCacheFetcher>(/*device_count=*/2, /*ipc_func_wrapper=*/nullptr);
  ctrl_channel_master_->SetGlobalCacheFetcher(fetcher);
  auto tracker = std::make_shared<GlobalCachePutTracker>(/*device_count=*/4, /*cache_manager=*/nullptr);
  tracker->pending_counts_[100] = 4;
  ctrl_channel_master_->SetGlobalCachePutTracker(tracker);

  GlobalCacheQueryResult result;
  result.req_id = 100;
  result.device_id = 2;
  result.success = true;
  result.matched_ranges = {0, 15};
  std::vector<uint8_t> body;
  ASSERT_TRUE(SerializeGlobalCacheQueryResults({result}, &body).OK());
  Packet* rsp = GetPacketObject(PacketType::CONTROL_RSP_GLOBAL_CACHE_QUERY, body.size());
  ASSERT_NE(rsp, nullptr);
  std::memcpy(rsp->body, body.data(), body.size());
  EXPECT_TRUE(ctrl_channel_master_->HandlePacketFromWorker(nullptr, rsp).OK());

  Packet* put = GetPacketObject(PacketType::CONTROL_REQ_GLOBAL_CACHE_PUT_DONE, 0);
  ASSERT_NE(put, nullptr);
  auto* put_body = reinterpret_cast<GlobalCachePutDoneControl*>(put->body);
  put_body->node_rank = 1;
  put_body->local_device_id = 0;
  put_body->req_id = 100;
  put_body->fa_put_blocks = 2;
  put_body->swa_put_blocks = 3;
  NodeInfo node_info{master_host_, master_port_};
  EXPECT_TRUE(ctrl_channel_master_->HandlePacketFromWorker(&node_info, put).OK());
  // tp=1 时全局卡号 = 1 * 1 + 0 = 1。
  EXPECT_EQ(tracker->pending_done_devices_[100].count(1), 1u);
}

TEST_F(GlobalCachePpControlTest, QueryResponseBadBodyAndMissingDeps) {
  Packet* tiny = GetPacketObject(PacketType::CONTROL_RSP_GLOBAL_CACHE_QUERY, sizeof(size_t));
  ASSERT_NE(tiny, nullptr);
  const size_t too_many = kMaxGlobalCacheQueryResults + 1;
  std::memcpy(tiny->body, &too_many, sizeof(too_many));
  EXPECT_FALSE(ctrl_channel_master_->ProcessGlobalCacheQueryResponse(nullptr, tiny).OK());

  Packet* put = GetPacketObject(PacketType::CONTROL_REQ_GLOBAL_CACHE_PUT_DONE, 0);
  ASSERT_NE(put, nullptr);
  auto* put_body = reinterpret_cast<GlobalCachePutDoneControl*>(put->body);
  put_body->node_rank = 0;
  put_body->local_device_id = 0;
  put_body->req_id = 7;
  NodeInfo node_info{master_host_, master_port_};
  EXPECT_TRUE(ctrl_channel_master_->ProcessGlobalCachePutDoneRequest(&node_info, put).OK());
}

TEST_F(GlobalCachePpControlTest, QueryAndPutDoneRoundTrip) {
  ASSERT_TRUE(BringUpCluster());

  auto fetcher = std::make_shared<GlobalCacheFetcher>(/*device_count=*/2, /*ipc_func_wrapper=*/nullptr);
  ctrl_channel_master_->SetGlobalCacheFetcher(fetcher);
  auto tracker = std::make_shared<GlobalCachePutTracker>(/*device_count=*/2, /*cache_manager=*/nullptr);
  tracker->pending_counts_[42] = 2;
  ctrl_channel_master_->SetGlobalCachePutTracker(tracker);

  GlobalCacheQueryRequest query;
  query.req_id = 42;
  query.token_ids = {1, 2, 3};
  query.block_size = 16;
  query.kv_cache_block_ids = {9};
  std::vector<uint8_t> query_body;
  ASSERT_TRUE(SerializeGlobalCachePpQuery(/*pp_rank=*/0, /*tp_size=*/1, query, &query_body).OK());

  Packet* recv_pkt = nullptr;
  Status worker_st;
  std::thread worker_thread([this, &recv_pkt, &worker_st]() {
    recv_pkt = ctrl_channel_worker_->GetRecvGlobalCacheQueryPacket();
    if (recv_pkt == nullptr) {
      worker_st = Status(RET_RUNTIME_FAILED, "recv query packet is null");
      return;
    }
    GlobalCacheQueryResult result;
    result.req_id = 42;
    result.device_id = 1;
    result.success = true;
    result.matched_ranges = {0, 15};
    std::vector<uint8_t> rsp_body;
    worker_st = SerializeGlobalCacheQueryResults({result}, &rsp_body);
    if (!worker_st.OK()) {
      return;
    }
    worker_st = ctrl_channel_worker_->SendGlobalCacheQueryResponse(rsp_body);
    if (!worker_st.OK()) {
      return;
    }
    worker_st = ctrl_channel_worker_->ReportGlobalCachePutDone(/*node_rank=*/1, /*local_device_id=*/0, /*req_id=*/42,
                                                               /*fa_put_blocks=*/1, /*swa_put_blocks=*/2);
  });

  std::vector<int> sent;
  Status broadcast_st = ctrl_channel_master_->BroadcastGlobalCacheQuery(query_body, &sent);
  if (!broadcast_st.OK()) {
    ctrl_channel_worker_->StopGlobalCacheQueryRecv();
  }
  worker_thread.join();
  ASSERT_TRUE(broadcast_st.OK()) << broadcast_st.GetMessage();
  ASSERT_EQ(sent, (std::vector<int>{1}));
  ASSERT_TRUE(worker_st.OK()) << worker_st.GetMessage();
  ASSERT_NE(recv_pkt, nullptr);
  int pkt_pp = -1;
  int pkt_tp = -1;
  GlobalCacheQueryRequest decoded;
  ASSERT_TRUE(DeserializeGlobalCachePpQuery(recv_pkt->body, &pkt_pp, &pkt_tp, &decoded).OK());
  EXPECT_EQ(decoded.req_id, 42);
  free(recv_pkt);

  EXPECT_TRUE(ctrl_channel_master_->Frozen().OK());
  Packet* after_frozen = GetPacketObject(PacketType::CONTROL_REQ_GLOBAL_CACHE_QUERY, 4);
  ASSERT_NE(after_frozen, nullptr);
  EXPECT_TRUE(ctrl_channel_worker_->ProcessGlobalCacheQueryRequest(nullptr, after_frozen).OK());
  Packet* still_recv = ctrl_channel_worker_->GetRecvGlobalCacheQueryPacket();
  ASSERT_NE(still_recv, nullptr);
  free(still_recv);

  TearDownCluster();
}

TEST_F(GlobalCachePpControlTest, CoordinatorForwardsQueryAndNullChannel) {
  DistributedControlCoordinator dead(GetPacketObject, master_schedule_output_pool_, master_sampling_output_pool_,
                                     master_context_);
  dead.control_channel_.reset();
  dead.SetGlobalCacheFetcher(nullptr);
  dead.SetGlobalCachePutTracker(nullptr);
  dead.Frozen();
  dead.StopGlobalCacheQueryRecv();
  EXPECT_EQ(dead.GetRecvGlobalCacheQueryPacket(), nullptr);
  std::vector<int> sent;
  EXPECT_FALSE(dead.BroadcastGlobalCacheQuery(1, {1}, 0, 16, {2}, {}, {}, 1, 8, &sent).OK());
  EXPECT_FALSE(dead.SendGlobalCacheQueryResponse({1}).OK());
  EXPECT_FALSE(dead.ReportGlobalCachePutDone(0, 0, 1, 0, 0).OK());

  ASSERT_TRUE(BringUpCluster());
  DistributedControlCoordinator master_coord(GetPacketObject, master_schedule_output_pool_,
                                             master_sampling_output_pool_, master_context_);
  DistributedControlCoordinator worker_coord(GetPacketObject, worker_schedule_output_pool_,
                                             worker_sampling_output_pool_, worker_context_);
  master_coord.control_channel_ = ctrl_channel_master_;
  worker_coord.control_channel_ = ctrl_channel_worker_;

  auto fetcher = std::make_shared<GlobalCacheFetcher>(/*device_count=*/2, /*ipc_func_wrapper=*/nullptr);
  master_coord.SetGlobalCacheFetcher(fetcher);
  auto tracker = std::make_shared<GlobalCachePutTracker>(/*device_count=*/2, /*cache_manager=*/nullptr);
  master_coord.SetGlobalCachePutTracker(tracker);

  Packet* recv_pkt = nullptr;
  std::thread worker_thread([&worker_coord, &recv_pkt]() {
    recv_pkt = worker_coord.GetRecvGlobalCacheQueryPacket();
    if (recv_pkt == nullptr) {
      return;
    }
    std::vector<uint8_t> rsp(8, 0);
    worker_coord.SendGlobalCacheQueryResponse(rsp);
    worker_coord.ReportGlobalCachePutDone(/*node_rank=*/1, /*local_device_id=*/0, /*req_id=*/7, 1, 1);
  });
  std::vector<int> live_sent;
  Status st = master_coord.BroadcastGlobalCacheQuery(7, {3, 4}, 0, 16, {5}, {6}, {0}, 1, 15, &live_sent);
  if (!st.OK()) {
    worker_coord.StopGlobalCacheQueryRecv();
  }
  worker_thread.join();
  EXPECT_TRUE(st.OK()) << st.GetMessage();
  EXPECT_EQ(live_sent, (std::vector<int>{1}));
  ASSERT_NE(recv_pkt, nullptr);
  free(recv_pkt);

  worker_coord.control_channel_.reset();
  master_coord.control_channel_.reset();
  TearDownCluster();

  DistributedControlCoordinator unused(GetPacketObject, worker_schedule_output_pool_, worker_sampling_output_pool_,
                                       worker_context_);
  unused.DestroyCluster();
}
