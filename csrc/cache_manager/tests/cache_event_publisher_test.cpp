/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "cache_manager/cache_event_publisher.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <zmq_addon.hpp>

#include "gtest/gtest.h"

namespace ksana_llm {
namespace {

using Json = nlohmann::json;
using std::chrono::milliseconds;
using std::chrono::seconds;

constexpr uint64_t kEpoch = 42;
constexpr size_t kBlockSize = 2;
constexpr char kOriginalBoot[] = "agent-a";
constexpr char kReplacementBoot[] = "agent-b";
constexpr char kRecoveryId[] = "recovery-1";
constexpr char kProtocol[] = "KSA1";

class IpcDirectory {
 public:
  IpcDirectory() {
    // Keep the path short enough for sockaddr_un regardless of the build directory.
    char pattern[] = "/tmp/ksana-cache-event-test.XXXXXX";
    const char* path = mkdtemp(pattern);
    if (!path) throw std::runtime_error("mkdtemp failed for cache event test");
    path_ = path;
  }

  ~IpcDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }

  const std::string& Path() const { return path_; }

 private:
  std::string path_;
};

Json Decode(const zmq::message_t& frame) {
  const auto* first = static_cast<const uint8_t*>(frame.data());
  return Json::from_msgpack(first, first + frame.size());
}

class AgentRank {
 public:
  struct Publication {
    uint64_t sequence;
    Json events;
  };

  AgentRank(zmq::context_t& context, const std::string& directory, size_t rank)
      : rank_(rank), control_(context, zmq::socket_type::req), subscriber_(context, zmq::socket_type::sub) {
    const auto address = "ipc://" + directory + "/kv-" + std::to_string(rank);
    control_.set(zmq::sockopt::linger, 0);
    control_.set(zmq::sockopt::sndtimeo, 5000);
    control_.set(zmq::sockopt::rcvtimeo, 5000);
    subscriber_.set(zmq::sockopt::linger, 0);
    subscriber_.set(zmq::sockopt::rcvtimeo, 5000);
    subscriber_.set(zmq::sockopt::subscribe, "");
    subscriber_.connect(address + ".pub");
    control_.connect(address + ".ctl");
  }

  Json Request(const std::string& command, const Json& body, const std::string& expected_reply) {
    const auto payload = Json::to_msgpack(body);
    const std::array<zmq::const_buffer, 3> request{zmq::str_buffer(kProtocol), zmq::buffer(command),
                                                   zmq::buffer(payload)};
    if (!zmq::send_multipart(control_, request)) throw std::runtime_error("failed to send " + command);
    const auto reply = Receive(control_, 3);
    EXPECT_EQ(reply[0].to_string_view(), kProtocol);
    EXPECT_EQ(reply[1].to_string_view(), expected_reply) << command << " on rank " << rank_;
    return Decode(reply[2]);
  }

  Publication ReceivePublication() {
    const auto frames = Receive(subscriber_, 3);
    EXPECT_TRUE(frames[0].empty());
    const auto* bytes = static_cast<const uint8_t*>(frames[1].data());
    if (frames[1].size() != sizeof(uint64_t)) throw std::runtime_error("invalid cache event sequence frame");
    uint64_t sequence = 0;
    for (size_t index = 0; index < sizeof(sequence); ++index) {
      sequence = (sequence << 8) | bytes[index];
    }
    const auto payload = Decode(frames[2]);
    EXPECT_EQ(payload.size(), 4u);
    EXPECT_TRUE(payload.at(0).is_number());
    EXPECT_EQ(payload.at(2), rank_);
    EXPECT_EQ(payload.at(3), kEpoch);
    return {sequence, payload.at(1)};
  }

  void Ready(const std::string& boot, bool recover) {
    const auto attached = Request("attach", {{"boot_id", boot}}, "cache_attached");
    EXPECT_EQ(attached.at("epoch"), kEpoch);
    EXPECT_EQ(attached.at("clear_recovery"), true);

    // A replacement Agent can receive ordinary publications before its sequence-zero probe.
    auto publication = ReceivePublication();
    while (publication.sequence != 0) {
      publication = ReceivePublication();
    }
    ASSERT_EQ(publication.events.size(), 1u);
    const auto& hello = publication.events.at(0);
    EXPECT_EQ(hello.at("type"), "Hello");
    EXPECT_EQ(hello.at("dp_rank"), rank_);
    const Json ready{{"boot_id", boot}, {"epoch", kEpoch}, {"probe", hello.at("probe")}};
    const auto ack = Request("ready", ready, "ready_ack");
    EXPECT_EQ(ack.at("epoch"), kEpoch);
    EXPECT_EQ(ack.at("recover"), recover);
  }

  Publication ReceiveIncrement() {
    auto publication = ReceivePublication();
    while (publication.sequence == 0) {
      publication = ReceivePublication();
    }
    return publication;
  }

 private:
  static std::vector<zmq::message_t> Receive(zmq::socket_t& socket, size_t expected_frames) {
    std::vector<zmq::message_t> frames;
    if (zmq::recv_multipart(socket, std::back_inserter(frames)) != expected_frames) {
      throw std::runtime_error("timed out or received an invalid cache event multipart message");
    }
    return frames;
  }

  const size_t rank_;
  zmq::socket_t control_;
  zmq::socket_t subscriber_;
};

TEST(CacheEventPublisherTest, PublishesRankEventsAndRecoversAfterAgentReconnects) {
  IpcDirectory directory;
  zmq::context_t context;
  std::atomic<bool> draining{false};
  CacheEventPublisher publisher(directory.Path(), kEpoch, {{"type", "Hello"}}, 2, kBlockSize,
                                [&](bool value) { draining.store(value); });
  AgentRank rank0(context, directory.Path(), 0);
  AgentRank rank1(context, directory.Path(), 1);
  ASSERT_EQ(publisher.Start(seconds(10)), "");
  rank0.Ready(kOriginalBoot, false);
  const auto pre_start = rank0.Request("ping", {{"boot_id", kOriginalBoot}}, "cache_pong");
  EXPECT_EQ(pre_start.at("serving"), false);
  EXPECT_EQ(pre_start.at("last_seq"), 0);

  rank1.Ready(kOriginalBoot, false);
  for (auto* agent : {&rank0, &rank1}) {
    const auto initial = agent->ReceiveIncrement();
    EXPECT_EQ(initial.sequence, 1u);
    ASSERT_EQ(initial.events.size(), 1u);
    EXPECT_EQ(initial.events.at(0).at("type"), "LoadRecord");
  }

  publisher.SetStarted();
  auto& ring = publisher.Ring();
  ring.SetLoad(0, {12, 7, 2, 3});
  const auto update = rank0.ReceiveIncrement();
  EXPECT_EQ(update.sequence, 2u);
  const Json load{{"type", "LoadRecord"}, {"running", 2},     {"waiting", 3},    {"block_tokens", kBlockSize},
                  {"total_blocks", 12},   {"used_blocks", 5}, {"free_blocks", 7}};
  EXPECT_EQ(update.events, Json::array({load}));
  const auto pong = rank0.Request("ping", {{"boot_id", kOriginalBoot}}, "cache_pong");
  EXPECT_EQ(pong.at("serving"), true);
  EXPECT_EQ(pong.at("last_seq"), update.sequence);
  EXPECT_EQ(pong.at("dropped"), 0);
  EXPECT_EQ(pong.at("load"), load);

  const auto root = ring.Store(0, 0, {10, 11});
  const auto first = rank0.ReceiveIncrement();
  EXPECT_EQ(first.sequence, 3u);
  const Json stored{{"type", "BlockStored"}, {"block_hashes", {root}},  {"event_seq", 1},
                    {"medium", "GPU"},       {"group_idx", 0},          {"parent_block_hash", nullptr},
                    {"token_ids", {10, 11}}, {"block_size", kBlockSize}};
  EXPECT_EQ(first.events, Json::array({stored}));

  const auto child = ring.Store(0, root, {12, 13});
  const auto second = rank0.ReceiveIncrement();
  EXPECT_EQ(second.sequence, first.sequence + 1);
  ASSERT_EQ(second.events.size(), 1u);
  EXPECT_EQ(second.events.at(0).at("parent_block_hash"), root);
  EXPECT_EQ(second.events.at(0).at("block_hashes"), Json::array({child}));
  ring.Remove(0, child);
  const auto removal = rank0.ReceiveIncrement();
  EXPECT_EQ(removal.sequence, second.sequence + 1);
  const Json removed{
      {"type", "BlockRemoved"}, {"block_hashes", {child}}, {"event_seq", 3}, {"medium", "GPU"}, {"group_idx", 0}};
  EXPECT_EQ(removal.events, Json::array({removed}));

  AgentRank replacement0(context, directory.Path(), 0);
  AgentRank replacement1(context, directory.Path(), 1);
  replacement0.Ready(kReplacementBoot, true);
  Json clear{{"boot_id", kReplacementBoot}, {"epoch", kEpoch}, {"recovery_id", kRecoveryId}, {"router_fenced", true}};
  EXPECT_EQ(replacement0.Request("clear", clear, "error").at("message"),
            "recovery requires the same ready Agent on every rank");
  replacement1.Ready(kReplacementBoot, true);
  EXPECT_EQ(replacement1.Request("clear", clear, "error").at("message"), "recovery commands must target rank zero");
  Json stale_clear = clear;
  stale_clear["epoch"] = kEpoch - 1;
  EXPECT_EQ(replacement0.Request("clear", stale_clear, "error").at("message"),
            "recovery requires the current Worker epoch");
  stale_clear = clear;
  stale_clear.erase("recovery_id");
  EXPECT_EQ(replacement0.Request("clear", stale_clear, "error").at("message"),
            "recovery requires a recovery_id of 1 to 128 bytes");
  clear["router_fenced"] = false;
  EXPECT_EQ(replacement0.Request("clear", clear, "error").at("message"),
            "clear requires the Router to fence the Worker");
  EXPECT_EQ(publisher.State(), CacheEventPublisher::Recovery::Serving);
  EXPECT_FALSE(draining.load());

  clear["router_fenced"] = true;
  replacement0.Request("clear", clear, "clear_accepted");
  EXPECT_EQ(publisher.State(), CacheEventPublisher::Recovery::Drain);
  EXPECT_TRUE(draining.load());
  replacement0.Request("clear", clear, "clear_accepted");
  EXPECT_EQ(replacement0.Request("resume", clear, "error").at("message"),
            "resume requires published clear markers for the matching recovery_id");
  ring.Remove(0, root);
  publisher.FinishClear(true);

  const auto cleared0 = replacement0.ReceiveIncrement();
  const auto cleared1 = replacement1.ReceiveIncrement();
  const Json marker{{"type", "AllBlocksCleared"}, {"recovery_id", kRecoveryId}};
  EXPECT_EQ(cleared0.sequence, removal.sequence + 1);
  EXPECT_EQ(cleared1.sequence, 2u);
  EXPECT_EQ(cleared0.events, Json::array({marker}));
  EXPECT_EQ(cleared1.events, Json::array({marker}));
  const auto cleared = replacement0.Request("ping", {{"boot_id", kReplacementBoot}}, "cache_pong");
  EXPECT_EQ(cleared.at("recovery_id"), kRecoveryId);
  EXPECT_EQ(cleared.at("cleared_seq"), cleared0.sequence);

  replacement0.Request("resume", clear, "resumed");
  EXPECT_EQ(publisher.State(), CacheEventPublisher::Recovery::Serving);
  EXPECT_FALSE(draining.load());
  const auto resumed = replacement0.ReceiveIncrement();
  EXPECT_EQ(resumed.sequence, cleared0.sequence + 1);
  EXPECT_EQ(resumed.events, Json::array({load}));
  const auto new_root = ring.Store(0, 0, {14, 15});
  const auto fresh = replacement0.ReceiveIncrement();
  EXPECT_EQ(fresh.sequence, resumed.sequence + 1);
  ASSERT_EQ(fresh.events.size(), 1u);
  EXPECT_EQ(fresh.events.at(0).at("type"), "BlockStored");
  EXPECT_EQ(fresh.events.at(0).at("block_hashes"), Json::array({new_root}));
  EXPECT_EQ(fresh.events.at(0).at("token_ids"), Json::array({14, 15}));
  EXPECT_EQ(fresh.events.at(0).at("event_seq"), 5);
}

TEST(CacheEventPublisherTest, StartsWithoutAgentAndSendsBufferedEventsOnLateAttach) {
  IpcDirectory directory;
  CacheEventPublisher publisher(directory.Path(), kEpoch, {{"type", "Hello"}}, 1, kBlockSize,
                                [](bool) { ADD_FAILURE() << "late attach must not drain a Worker"; });
  ASSERT_EQ(publisher.Start(milliseconds(1)), "");
  publisher.SetStarted();
  const auto id = publisher.Ring().Store(0, 0, {10, 11});
  std::this_thread::sleep_for(milliseconds(20));

  zmq::context_t context;
  AgentRank rank(context, directory.Path(), 0);
  rank.Ready(kOriginalBoot, false);
  const auto events = rank.ReceiveIncrement().events;
  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(events.at(1).at("type"), "BlockStored");
  EXPECT_EQ(events.at(1).at("block_hashes"), Json::array({id}));
  EXPECT_EQ(rank.Request("ping", {{"boot_id", kOriginalBoot}}, "cache_pong").at("serving"), true);
}

TEST(CacheEventPublisherTest, LateFirstAgentRecoversDroppedHistory) {
  IpcDirectory directory;
  CacheEventPublisher publisher(directory.Path(), kEpoch, {{"type", "Hello"}}, 1, kBlockSize, [](bool) {});
  ASSERT_EQ(publisher.Start(seconds(1)), "");
  publisher.SetStarted();
  for (size_t i = 0; i <= CacheEventRing::kDefaultCapacity; ++i) {
    publisher.Ring().Store(0, 0, {10, 11});
  }
  ASSERT_GT(publisher.Ring().Dropped(0), 0u);

  zmq::context_t context;
  AgentRank rank(context, directory.Path(), 0);
  rank.Ready(kOriginalBoot, true);
  const auto pong = rank.Request("ping", {{"boot_id", kOriginalBoot}}, "cache_pong");
  EXPECT_EQ(pong.at("serving"), true);
  EXPECT_GT(pong.at("dropped").get<uint64_t>(), 0u);
}

TEST(CacheEventPublisherTest, FailsStartupForInvalidIpcDirectory) {
  IpcDirectory directory;
  const auto path = directory.Path() + "/.publisher.lock";
  ASSERT_TRUE(std::filesystem::create_directory(path));
  CacheEventPublisher publisher(directory.Path(), kEpoch, {{"type", "Hello"}}, 1, kBlockSize,
                                [](bool) { ADD_FAILURE() << "startup must not drain a Worker"; });
  EXPECT_NE(publisher.Start(seconds(1)).find("open cache event directory lock"), std::string::npos);
}

TEST(CacheEventPublisherTest, IgnoresMalformedControlPayloadAndAcceptsNextAttach) {
  IpcDirectory directory;
  CacheEventPublisher publisher(directory.Path(), kEpoch, {{"type", "Hello"}}, 1, kBlockSize, [](bool) {});
  ASSERT_EQ(publisher.Start(seconds(1)), "");
  zmq::context_t context;
  zmq::socket_t control(context, zmq::socket_type::dealer);
  control.set(zmq::sockopt::linger, 0);
  control.set(zmq::sockopt::sndtimeo, 5000);
  control.set(zmq::sockopt::rcvtimeo, 5000);
  control.connect("ipc://" + directory.Path() + "/kv-0.ctl");

  const std::array<uint8_t, 1> malformed{0xc1};
  const auto valid = Json::to_msgpack(Json{{"boot_id", kOriginalBoot}});
  std::array<zmq::const_buffer, 4> request{zmq::const_buffer{}, zmq::str_buffer(kProtocol), zmq::str_buffer("attach"),
                                           zmq::buffer(malformed)};
  ASSERT_TRUE(zmq::send_multipart(control, request));
  request.back() = zmq::buffer(valid);
  ASSERT_TRUE(zmq::send_multipart(control, request));

  std::vector<zmq::message_t> reply;
  ASSERT_TRUE(zmq::recv_multipart(control, std::back_inserter(reply)));
  ASSERT_EQ(reply.size(), 4u);
  EXPECT_TRUE(reply[0].empty());
  EXPECT_EQ(reply[1].to_string_view(), kProtocol);
  EXPECT_EQ(reply[2].to_string_view(), "cache_attached");
  EXPECT_EQ(Decode(reply[3]).at("epoch"), kEpoch);
}

TEST(CacheEventPublisherDeathTest, CacheRecoveryTimeoutExitsWithItsReason) {
  IpcDirectory directory;
  ASSERT_EXIT(
      {
        zmq::context_t context;
        CacheEventPublisher publisher(
            directory.Path(), kEpoch, Json{{"type", "Hello"}}, 1, kBlockSize, [](bool) {}, milliseconds(100));
        if (!publisher.Start(seconds(3)).empty()) std::_Exit(EXIT_SUCCESS);
        AgentRank rank(context, directory.Path(), 0);
        rank.Ready(kOriginalBoot, false);
        publisher.SetStarted();
        rank.Request(
            "clear",
            Json{{"boot_id", kOriginalBoot}, {"epoch", kEpoch}, {"recovery_id", kRecoveryId}, {"router_fenced", true}},
            "clear_accepted");
        std::this_thread::sleep_for(seconds(3));
        std::_Exit(EXIT_SUCCESS);
      },
      testing::ExitedWithCode(EXIT_FAILURE), "timed out waiting for cache clear or Agent resume");
}

TEST(CacheEventPublisherDeathTest, FailedCacheClearExitsWithItsReason) {
  IpcDirectory directory;
  ASSERT_EXIT(
      {
        zmq::context_t context;
        CacheEventPublisher publisher(directory.Path(), kEpoch, Json{{"type", "Hello"}}, 1, kBlockSize, [](bool) {});
        AgentRank rank(context, directory.Path(), 0);
        if (!publisher.Start(seconds(3)).empty()) std::_Exit(EXIT_SUCCESS);
        rank.Ready(kOriginalBoot, false);
        publisher.SetStarted();
        rank.Request(
            "clear",
            Json{{"boot_id", kOriginalBoot}, {"epoch", kEpoch}, {"recovery_id", kRecoveryId}, {"router_fenced", true}},
            "clear_accepted");
        if (publisher.State() != CacheEventPublisher::Recovery::Drain) std::_Exit(EXIT_SUCCESS);
        publisher.FinishClear(false);
        std::this_thread::sleep_for(seconds(3));
        std::_Exit(EXIT_SUCCESS);
      },
      testing::ExitedWithCode(EXIT_FAILURE), "scheduler could not clear the prefix cache");
}

}  // namespace
}  // namespace ksana_llm
