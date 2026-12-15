/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "cache_manager/cache_event_publisher.h"

#include <fcntl.h>
#include <sys/eventfd.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <utility>

#include <zmq_addon.hpp>

#include "utils/logger.h"

namespace ksana_llm {
namespace {

using Json = nlohmann::json;
using namespace std::chrono_literals;

constexpr char kTopic[] = "";
constexpr char kControl[] = "KSA1";
constexpr auto kProbeInterval = 200ms;
constexpr size_t kEventsPerBatch = 128;
constexpr size_t kBatchesPerWake = 8;

class DirectoryLock {
 public:
  explicit DirectoryLock(const std::string& directory) {
    if (std::filesystem::create_directories(directory)) {
      std::filesystem::permissions(directory, std::filesystem::perms::owner_all);
    }
    fd_ = open((directory + "/.publisher.lock").c_str(), O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_WRONLY, 0600);
    if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "open cache event directory lock");
    if (flock(fd_, LOCK_EX | LOCK_NB) != 0) {
      const int error = errno;
      close(fd_);
      throw std::system_error(error, std::generic_category(), "lock cache event directory");
    }
  }
  ~DirectoryLock() { close(fd_); }
  DirectoryLock(const DirectoryLock&) = delete;
  DirectoryLock& operator=(const DirectoryLock&) = delete;

 private:
  int fd_;
};

struct RankPublisher {
  explicit RankPublisher(zmq::context_t& context)
      : pub(context, zmq::socket_type::pub), ctl(context, zmq::socket_type::router) {}
  zmq::socket_t pub;
  zmq::socket_t ctl;
  uint64_t sequence = 0;
  uint64_t dropped_at_clear = 0;
  std::optional<CacheEventRing::Load> last_load;
  uint64_t probe = 0;
  uint64_t cleared_sequence = 0;
  bool warned_invalid_block = false;
  std::string attached_boot;
  std::string ready_boot;
};

void Publish(RankPublisher& rank, size_t index, uint64_t epoch, uint64_t sequence, Json events) {
  std::array<uint8_t, 8> wire_seq{};
  for (size_t i = 0; i < wire_seq.size(); ++i) wire_seq[wire_seq.size() - i - 1] = (sequence >> (i * 8)) & 0xff;
  const double now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
  auto wire = Json::to_msgpack(Json::array({now, std::move(events), index, epoch}));
  const std::array<zmq::const_buffer, 3> frames{zmq::str_buffer(kTopic), zmq::buffer(wire_seq), zmq::buffer(wire)};
  zmq::send_multipart(rank.pub, frames);
}

void Reply(RankPublisher& rank, const zmq::message_t& identity, const char* response, const Json& body) {
  auto wire = Json::to_msgpack(body);
  const std::array<zmq::const_buffer, 5> frames{
      zmq::buffer(identity.data(), identity.size()), zmq::const_buffer{}, zmq::str_buffer(kControl),
      zmq::buffer(response, std::char_traits<char>::length(response)), zmq::buffer(wire)};
  zmq::send_multipart(rank.ctl, frames);
}

Json LoadEvent(const CacheEventRing::Load& load, size_t block_tokens) {
  const auto [total, usable, running, waiting] = load;
  return {{"type", "LoadRecord"},         {"running", running},    {"waiting", waiting},
          {"block_tokens", block_tokens}, {"total_blocks", total}, {"used_blocks", total - usable},
          {"free_blocks", usable}};
}

[[noreturn]] void RestartWorker(const char* reason) {
  KLLM_LOG_ERROR << "Cache event recovery requires a Worker restart: " << reason;
  // A failed Worker exits so its supervisor recreates the process and cache.
  loguru::flush();
  std::_Exit(EXIT_FAILURE);
}

}  // namespace

CacheEventPublisher::CacheEventPublisher(std::string directory, uint64_t epoch, Json hello, size_t ranks,
                                         size_t block_tokens, std::function<void(bool)> set_draining,
                                         std::chrono::milliseconds recovery_timeout)
    : directory_(std::filesystem::absolute(directory)),
      epoch_(epoch),
      hello_(std::move(hello)),
      set_draining_(std::move(set_draining)),
      recovery_timeout_(recovery_timeout),
      wake_fd_(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) {
  if (wake_fd_ < 0) throw std::system_error(errno, std::generic_category(), "create cache eventfd");
  try {
    ring_ = std::make_unique<CacheEventRing>(ranks, block_tokens, wake_fd_);
  } catch (...) {
    close(wake_fd_);
    throw;
  }
}

CacheEventPublisher::~CacheEventPublisher() {
  Stop();
  close(wake_fd_);
}

std::string CacheEventPublisher::Start(std::chrono::milliseconds ready_timeout) {
  std::promise<std::string> bound;
  auto result = bound.get_future();
  thread_ = std::thread(&CacheEventPublisher::Run, this, std::move(bound), ready_timeout);
  return result.get();
}

void CacheEventPublisher::Stop() {
  stop_.store(true, std::memory_order_release);
  ring_->Wake();
  if (thread_.joinable()) thread_.join();
}

void CacheEventPublisher::SetStarted() noexcept {
  started_.store(true, std::memory_order_release);
  ring_->Wake();
}

void CacheEventPublisher::FinishClear(bool empty) noexcept {
  recovery_.store(empty ? Recovery::Cleared : Recovery::Failed, std::memory_order_release);
  ring_->Wake();
}

void CacheEventPublisher::Run(std::promise<std::string> bound, std::chrono::milliseconds ready_timeout) {
  bool listening = false;
  bool handshake_complete = false;
  try {
    DirectoryLock lock(directory_);
    zmq::context_t context;
    std::vector<RankPublisher> ranks;
    ranks.reserve(ring_->RankCount());
    for (size_t index = 0; index < ring_->RankCount(); ++index) {
      auto& rank = ranks.emplace_back(context);
      rank.pub.set(zmq::sockopt::linger, 0);
      rank.pub.set(zmq::sockopt::sndhwm, 4096);
      rank.ctl.set(zmq::sockopt::linger, 0);
      rank.ctl.set(zmq::sockopt::maxmsgsize, int64_t{4096});
      rank.ctl.set(zmq::sockopt::sndtimeo, 10);
      const auto path = "ipc://" + directory_ + "/kv-" + std::to_string(index);
      rank.pub.bind(path + ".pub");
      rank.ctl.bind(path + ".ctl");
    }

    std::vector<zmq::pollitem_t> items{{nullptr, wake_fd_, ZMQ_POLLIN, 0}};
    for (auto& rank : ranks) items.push_back({rank.ctl.handle(), 0, ZMQ_POLLIN, 0});
    auto ready_deadline = Clock::now() + ready_timeout;
    auto next_probe = Clock::time_point::max();
    auto recovery_deadline = Clock::time_point::max();
    std::string active_boot;
    std::string recovery_id;
    uint64_t next_probe_id = 0;
    bool stop_for_restart = false;
    std::vector<int> tokens;
    tokens.reserve(ring_->BlockTokens());
    bound.set_value("");
    listening = true;

    while (!stop_.load(std::memory_order_acquire)) {
      const auto now = Clock::now();
      if (!handshake_complete && now >= ready_deadline) {
        KLLM_LOG_WARNING << "Cache event publisher is still waiting for Agent Ready";
        ready_deadline = Clock::time_point::max();
      }
      if (State() == Recovery::Failed) RestartWorker("scheduler could not clear the prefix cache");
      if (now >= recovery_deadline) RestartWorker("timed out waiting for cache clear or Agent resume");

      if (now >= next_probe) {
        for (size_t index = 0; index < ranks.size(); ++index) {
          auto& rank = ranks[index];
          if (rank.attached_boot.empty() || rank.ready_boot == rank.attached_boot) continue;
          Json probe = hello_;
          probe["dp_rank"] = index;
          probe["probe"] = rank.probe;
          // Sequence zero is a subscription probe, outside the incremental stream.
          Publish(rank, index, epoch_, 0, Json::array({std::move(probe)}));
        }
        const bool waiting = std::any_of(ranks.begin(), ranks.end(), [](const auto& rank) {
          return !rank.attached_boot.empty() && rank.ready_boot != rank.attached_boot;
        });
        next_probe = waiting ? now + kProbeInterval : Clock::time_point::max();
      }

      const auto deadline =
          std::min({next_probe, recovery_deadline, handshake_complete ? Clock::time_point::max() : ready_deadline});
      try {
        const auto timeout = deadline == Clock::time_point::max()
                                 ? -1ms
                                 : std::max(0ms, std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()));
        zmq::poll(items, timeout);
      } catch (const zmq::error_t& error) {
        if (error.num() == EINTR) continue;
        throw;
      }
      if (items[0].revents & ZMQ_POLLIN) {
        eventfd_t value;
        while (eventfd_read(wake_fd_, &value) < 0 && errno == EINTR) {
        }
        ring_->DisarmWake();
      }

      for (size_t index = 0; index < ranks.size(); ++index) {
        auto& rank = ranks[index];
        if (!rank.warned_invalid_block && ring_->InvalidBlocks(index) != 0) {
          KLLM_LOG_WARNING << "Cache event publisher dropped a block with a negative token ID on rank " << index;
          rank.warned_invalid_block = true;
        }
        if (!(items[index + 1].revents & ZMQ_POLLIN)) continue;
        std::vector<zmq::message_t> frames;
        if (!zmq::recv_multipart(rank.ctl, std::back_inserter(frames)) || frames.size() != 5 || !frames[1].empty() ||
            frames[2].to_string_view() != kControl)
          continue;

        const auto command = frames[3].to_string_view();
        const auto* first = static_cast<const uint8_t*>(frames[4].data());
        const auto body = Json::from_msgpack(first, first + frames[4].size(), true, false);
        if (!body.is_object()) continue;
        const auto string_field = [&](const char* key) {
          const auto found = body.find(key);
          return found != body.end() && found->is_string() ? found->get<std::string>() : std::string{};
        };
        const auto boot = string_field("boot_id");
        const auto id = string_field("recovery_id");
        const char* response = "error";
        Json result = {{"message", "unknown cache event control command"}};

        if (command == "attach") {
          if (boot.empty() || boot.size() > 128) {
            result["message"] = "attach requires a boot_id of 1 to 128 bytes";
          } else {
            rank.attached_boot = boot;
            rank.ready_boot.clear();
            rank.probe = ++next_probe_id;
            next_probe = Clock::now();
            response = "cache_attached";
            result = {{"epoch", epoch_}, {"clear_recovery", true}};
          }
        } else if (command == "ready" && !boot.empty() && boot == rank.attached_boot && body.contains("epoch") &&
                   body["epoch"] == epoch_ && body.contains("probe") && body["probe"] == rank.probe) {
          rank.ready_boot = boot;
          const bool all_ready = std::all_of(ranks.begin(), ranks.end(), [&](const auto& item) {
            return item.ready_boot == boot && item.attached_boot == boot;
          });
          if (all_ready && !handshake_complete) {
            active_boot = boot;
            handshake_complete = true;
            KLLM_LOG_INFO << "Cache event Agent Ready acknowledged for " << ranks.size() << " attention DP ranks";
          }
          response = "ready_ack";
          result = {{"epoch", epoch_},
                    {"recover", (handshake_complete && active_boot != boot) ||
                                    ring_->Dropped(index) > rank.dropped_at_clear}};
        } else if (command == "ping" && !boot.empty() && boot == rank.ready_boot) {
          response = "cache_pong";
          result = {{"epoch", epoch_},
                    {"last_seq", rank.sequence},
                    {"dropped", ring_->Dropped(index) - rank.dropped_at_clear},
                    {"serving", started_.load(std::memory_order_acquire)},
                    {"load", LoadEvent(ring_->ReadLoad(index), ring_->BlockTokens())}};
          if (State() == Recovery::Cleared && rank.cleared_sequence) {
            result["recovery_id"] = recovery_id;
            result["cleared_seq"] = rank.cleared_sequence;
          }
        } else if (command == "ready") {
          result["message"] = "ready requires the current attachment, epoch and probe";
        } else if (command == "ping") {
          result["message"] = "ping requires a ready Agent";
        } else if (command == "clear" || command == "resume" || command == "restart") {
          result = {{"epoch", epoch_}, {"recovery_id", id}};
          if (index != 0) {
            result["message"] = "recovery commands must target rank zero";
          } else if (!started_.load(std::memory_order_acquire)) {
            result["message"] = "recovery requires a started Worker";
          } else if (id.empty() || id.size() > 128) {
            result["message"] = "recovery requires a recovery_id of 1 to 128 bytes";
          } else if (!body.contains("epoch") || body["epoch"] != epoch_) {
            result["message"] = "recovery requires the current Worker epoch";
          } else if (boot.empty() || !std::all_of(ranks.begin(), ranks.end(), [&](const auto& item) {
                       return item.ready_boot == boot && item.attached_boot == boot;
                     })) {
            result["message"] = "recovery requires the same ready Agent on every rank";
          } else if (command == "clear" && id == recovery_id && State() != Recovery::Serving) {
            response = "clear_accepted";
          } else if (command == "clear" && (!body.contains("router_fenced") || body["router_fenced"] != true)) {
            result["message"] = "clear requires the Router to fence the Worker";
          } else if (command == "clear" && (State() != Recovery::Serving || id == recovery_id)) {
            result["message"] = "clear requires a serving Worker and a new recovery_id";
          } else if (command == "clear") {
            recovery_id = id;
            recovery_deadline = Clock::now() + recovery_timeout_;
            for (auto& item : ranks) item.cleared_sequence = 0;
            recovery_.store(Recovery::Drain, std::memory_order_release);
            set_draining_(true);
            response = "clear_accepted";
          } else if (command == "resume" && id == recovery_id && State() != Recovery::Drain &&
                     std::all_of(ranks.begin(), ranks.end(),
                                 [](const auto& item) { return item.cleared_sequence != 0; })) {
            active_boot = boot;
            recovery_deadline = Clock::time_point::max();
            set_draining_(false);
            recovery_.store(Recovery::Serving, std::memory_order_release);
            response = "resumed";
          } else if (command == "restart") {
            stop_for_restart = true;
            response = "restarting";
          } else {
            result["message"] = "resume requires published clear markers for the matching recovery_id";
          }
        }
        try {
          Reply(rank, frames[0], response, result);
        } catch (const zmq::error_t& error) {
          if (error.num() != EAGAIN && error.num() != EHOSTUNREACH) throw;
        }
        if (stop_for_restart) RestartWorker("Agent confirmed cache state is still out of sync");
      }

      if (!handshake_complete) continue;
      const auto phase = State();
      for (size_t index = 0; index < ranks.size(); ++index) {
        auto& rank = ranks[index];
        CacheEventRing::Event event{};
        if (phase == Recovery::Cleared && !rank.cleared_sequence) {
          while (ring_->Pop(index, event, tokens)) {
          }
          rank.dropped_at_clear = ring_->Dropped(index);
          rank.cleared_sequence = ++rank.sequence;
          rank.last_load.reset();
          Publish(rank, index, epoch_, rank.cleared_sequence,
                  Json::array({{{"type", "AllBlocksCleared"}, {"recovery_id", recovery_id}}}));
        }
        if (phase != Recovery::Serving) continue;

        for (size_t batch = 0; batch < kBatchesPerWake; ++batch) {
          Json events = Json::array();
          if (batch == 0) {
            const auto load = ring_->ReadLoad(index);
            if (!rank.last_load || load != *rank.last_load) {
              events.push_back(LoadEvent(load, ring_->BlockTokens()));
              rank.last_load = load;
            }
          }
          while (events.size() < kEventsPerBatch && ring_->Pop(index, event, tokens)) {
            Json message = {{"type", event.stored ? "BlockStored" : "BlockRemoved"},
                            {"block_hashes", {event.id}},
                            {"event_seq", event.sequence},
                            {"medium", "GPU"},
                            {"group_idx", 0}};
            if (event.stored) {
              message["parent_block_hash"] = event.parent ? Json(event.parent) : Json();
              message["token_ids"] = tokens;
              message["block_size"] = ring_->BlockTokens();
            }
            events.push_back(std::move(message));
          }
          if (events.empty()) break;
          Publish(rank, index, epoch_, ++rank.sequence, std::move(events));
          if (batch + 1 == kBatchesPerWake) ring_->Wake();
        }
      }
    }
  } catch (const std::exception& error) {
    if (!listening) {
      bound.set_value(error.what());
    } else if (!stop_.load(std::memory_order_acquire)) {
      set_draining_(true);
      RestartWorker(error.what());
    }
  }
}

}  // namespace ksana_llm
