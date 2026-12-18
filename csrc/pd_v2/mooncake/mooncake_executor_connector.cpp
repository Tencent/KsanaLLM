/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "pd_v2/mooncake/mooncake_executor_connector.h"

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <set>
#include <thread>

#include "device/device_utils.h"

#include "fmt/core.h"
#include "ipc/ipc_func_wrapper.h"
#include "transfer_engine.h"
#include "utils/logger.h"
#include "utils/ret_code.h"

namespace ksana_llm {
namespace pd_v2 {
namespace mooncake_backend {

namespace {
std::string KvPoolLocation(int rank) {
#ifdef ENABLE_KUNLUN
  return "kunlun:" + std::to_string(rank);
#else
  return "cuda:" + std::to_string(rank);
#endif
}

constexpr const char* kInvalidEngineSide = "method is engine-only; called on executor connector";

// Service-discovery key namespace, scoped by cluster_name so multiple
// independent pd_v2 clusters sharing one Redis don't discover each
// other's Decodes (and openSegment their .exec.r{N} cross-cluster).
// Must match MooncakeEngineConnector::AliveKeyPrefix exactly. Empty
// cluster_name falls back to "default" (matches python request_id.py).
std::string AliveKeyPrefix(const std::string& cluster_name) {
  return "pd_v2/decode_alive/" + (cluster_name.empty() ? std::string("default") : cluster_name) + "/";
}

// Poll interval for the executor-side epoch tracker. Engine polls at
// `snapshot_push_interval_ms` (default 1s); executor uses the same
// cadence by default — Decode restart latency to data-plane refresh is
// bounded by 2 * poll_interval (one cycle to notice + one to close+open).
constexpr uint32_t kExecutorEpochPollMs = 1000;

// Per Decode node we don't know its `attn_tp_decode` from the alive
// value (Decode's keepalive doesn't publish it). Probe up to this many
// `.exec.r{N}` segments per addr on epoch change; closeSegment on a
// segment we never opened is a cheap no-op in Mooncake.
constexpr uint32_t kMaxProbeRanksPerPeer = 16;

bool IsRedisMetadata(const std::string& addr) { return addr.rfind("redis://", 0) == 0; }

uint64_t ParseEpochFromJson(const std::string& v) {
  size_t k = v.find("\"epoch\"");
  if (k == std::string::npos) return 0;
  k = v.find(':', k);
  if (k == std::string::npos) return 0;
  ++k;
  while (k < v.size() && (v[k] == ' ' || v[k] == '\t' || v[k] == '"')) ++k;
  uint64_t epoch = 0;
  bool any = false;
  while (k < v.size() && v[k] >= '0' && v[k] <= '9') {
    epoch = epoch * 10 + static_cast<uint64_t>(v[k] - '0');
    ++k;
    any = true;
  }
  return any ? epoch : 0;
}
}  // namespace

MooncakeExecutorConnector::MooncakeExecutorConnector() = default;

MooncakeExecutorConnector::~MooncakeExecutorConnector() {
  Shutdown().GetMessage();  // best-effort
}

Status MooncakeExecutorConnector::Initialize(const PdV2ConnectorConfig& config) {
  KLLM_LOG_INFO << "MooncakeExecutorConnector::Initialize enter";
  if (config.deployment_role != DeploymentRole::kExecutor) {
    return Status(RET_INVALID_ARGUMENT, "MooncakeExecutorConnector requires deployment_role == kExecutor");
  }
  {
    KLLM_LOG_DEBUG << "MooncakeExecutorConnector config sizes:"
                   << " backend_type=" << config.backend_type.size() << " cluster_name=" << config.cluster_name.size()
                   << " inference_addr=" << config.inference_addr.size() << " router_addr=" << config.router_addr.size()
                   << " metadata_addr=" << config.metadata_addr.size()
                   << " protocol=" << config.executor.protocol.size()
                   << " nic_json=" << config.executor.rdma_nic_priority_matrix_json.size();
    struct rlimit rl{};
    if (getrlimit(RLIMIT_AS, &rl) == 0) {
      KLLM_LOG_DEBUG << "MooncakeExecutorConnector rlimit AS cur=" << static_cast<int64_t>(rl.rlim_cur)
                     << " max=" << static_cast<int64_t>(rl.rlim_max);
    }
    if (getrlimit(RLIMIT_DATA, &rl) == 0) {
      KLLM_LOG_DEBUG << "MooncakeExecutorConnector rlimit DATA cur=" << static_cast<int64_t>(rl.rlim_cur)
                     << " max=" << static_cast<int64_t>(rl.rlim_max);
    }
  }
  try {
    config_ = config;
  } catch (const std::exception& e) {
    KLLM_LOG_ERROR << "MooncakeExecutorConnector: config copy threw: " << e.what();
    return Status(RET_RUNTIME_FAILED, std::string("config copy threw: ") + e.what());
  }
  try {
    tent_ = std::make_unique<ExecutorTentWrapper>();
  } catch (const std::exception& e) {
    KLLM_LOG_ERROR << "MooncakeExecutorConnector: tent make_unique threw: " << e.what();
    return Status(RET_RUNTIME_FAILED, std::string("tent make_unique threw: ") + e.what());
  }
  // Engine and executor coexist on the same node and would otherwise
  // both try to register the same Mooncake server_name
  // (config.inference_addr), colliding in the Redis metadata store.
  // Suffix the executor's name so peers can address them independently:
  //  - engine:    <inference_addr>                  (control-plane notifies)
  //  - executor r: <inference_addr>.exec.r<rank>    (KV WRITE target,
  //                                                  per-TP-rank distinct)
  // The per-rank suffix is required under TP > 1 because every executor
  // process on this Decode node owns a different KV pool VA range. If
  // they all registered under the same name, only the last writer to
  // Redis would be visible, and peers resolving target_offset against
  // that stale base_va would miss findBuffer().
  const std::string executor_server_name =
      config.inference_addr + ".exec.r" + std::to_string(config.executor.executor_rank);
  STATUS_CHECK_RETURN(tent_->Initialize(config.metadata_addr, executor_server_name, config.executor.rpc_port,
                                          config.executor.executor_rank));
  KLLM_LOG_INFO << "MooncakeExecutorConnector initialized inference_addr=" << config.inference_addr
                << " segment_name=" << executor_server_name << " rpc_port=" << config.executor.rpc_port;

  // §3.3 executor-side epoch tracker. Independent of engine — each
  // executor process opens its own Redis connection and polls. The
  // engine TransferEngine's segment cache and the executor
  // TransferEngine's segment cache are in different processes; engine's
  // close+open does not invalidate executor's. We need our own loop.
  if (IsRedisMetadata(config.metadata_addr)) {
    redis_alive_ = std::make_unique<RedisAliveStore>();
    Status rs = redis_alive_->Connect(config.metadata_addr, /*password=*/"");
    if (!rs.OK()) {
      KLLM_LOG_WARNING << "MooncakeExecutorConnector: Redis connect failed (" << rs.GetMessage()
                       << ") — executor epoch tracker disabled. "
                       << "Decode restart will not auto-invalidate this executor's "
                       << "Mooncake segment cache; manual restart needed.";
      redis_alive_.reset();
    } else {
      epoch_poll_stop_.store(false);
      epoch_poll_ = std::thread(&MooncakeExecutorConnector::EpochPollLoop, this);
      KLLM_LOG_INFO << "MooncakeExecutorConnector: epoch poll thread started "
                    << "(rank=" << config.executor.executor_rank << ")";
    }
  }
  return Status();
}

Status MooncakeExecutorConnector::Shutdown() {
  if (tent_ == nullptr) return Status();
  epoch_poll_stop_.store(true);
  if (epoch_poll_.joinable()) epoch_poll_.join();
  if (redis_alive_ != nullptr) {
    redis_alive_->Disconnect();
    redis_alive_.reset();
  }
  decode_epoch_cache_.clear();

  Status s = tent_->Shutdown();
  tent_.reset();
  std::lock_guard<std::mutex> lk(kv_state_mu_);
  kv_pool_registered_ = false;
  return s;
}

void MooncakeExecutorConnector::SetIpcFuncWrapper(IpcFuncWrapper* ipc_func_wrapper) {
  if (ipc_func_wrapper == nullptr) return;
  // Bind a type-erased query fn so ipc/ doesn't depend on the mooncake
  // backend at link time. Capturing `this` is safe — the connector
  // outlives the IpcFuncWrapper (both owned by InferenceExecutor and
  // torn down LIFO in its destructor).
  ipc_func_wrapper->SetPdV2KvPoolQueryFn([this](uint32_t pool_type, uint64_t* base_va, uint64_t* total_bytes,
                                                uint64_t* block_size, uint64_t* num_blocks, uint64_t* num_layers,
                                                std::vector<uint64_t>* layer_offsets) -> bool {
    size_t a = 0, b = 0, c = 0;
    bool ok = false;
    switch (static_cast<PdV2PoolType>(pool_type)) {
      case PdV2PoolType::kSwa:
        // SWA: a=swa_block_size, b=num_blocks (num_layers unused).
        ok = this->GetLocalSwaPoolShape(base_va, total_bytes, &a, &b);
        break;
      case PdV2PoolType::kC128State:
        // c128: a=slot_stride_bytes, b=slot_num (num_layers unused).
        ok = this->GetLocalC128StateShape(base_va, total_bytes, &a, &b);
        break;
      case PdV2PoolType::kC4State:
        // c4: a=slot_stride_bytes, b=slot_num (num_layers unused).
        ok = this->GetLocalC4StateShape(base_va, total_bytes, &a, &b);
        break;
      case PdV2PoolType::kC4IndexerState:
        // c4-indexer: a=slot_stride_bytes, b=slot_num (num_layers unused).
        ok = this->GetLocalC4IndexerStateShape(base_va, total_bytes, &a, &b);
        break;
      case PdV2PoolType::kMainKv:
      default:
        ok = this->GetLocalKvPool(base_va, total_bytes, &a, &b, &c);
        // Non-uniform per-layer addressing table. Only the main KV pool has one;
        // absence is normal (uniform model) → leave the out vector empty.
        if (ok && layer_offsets != nullptr) {
          this->GetLocalKvLayerOffsets(layer_offsets);
        }
        break;
    }
    if (block_size) *block_size = a;
    if (num_blocks) *num_blocks = b;
    if (num_layers) *num_layers = c;
    return ok;
  });
}

Status MooncakeExecutorConnector::RegisterKvPool(void* kv_pool_base, size_t total_bytes, size_t block_size,
                                                 size_t num_blocks, size_t num_layers) {
  if (tent_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "RegisterKvPool before Initialize");
  }
  if (kv_pool_base == nullptr || total_bytes == 0) {
    return Status(RET_INVALID_ARGUMENT, "RegisterKvPool: invalid args");
  }
  // A zero shape would make peer Prefill write every block onto block 0; refuse it
  // so the pool stays unregistered and the engine-side query fails loudly.
  if (block_size == 0 || num_layers == 0) {
    return Status(RET_INVALID_ARGUMENT,
                  fmt::format("RegisterKvPool: invalid shape block_size={} num_layers={}", block_size, num_layers));
  }
  // The executor registers each pool on its logical device.
  const std::string location = KvPoolLocation(config_.executor.executor_rank);
  STATUS_CHECK_RETURN(tent_->RegisterKvPool(kv_pool_base, total_bytes, location));

  std::lock_guard<std::mutex> lk(kv_state_mu_);
  kv_pool_base_va_ = reinterpret_cast<uint64_t>(kv_pool_base);
  kv_pool_total_bytes_ = total_bytes;
  block_size_ = block_size;
  num_blocks_ = num_blocks;
  num_layers_ = num_layers;
  kv_pool_registered_ = true;
  KLLM_LOG_INFO << "MooncakeExecutorConnector::RegisterKvPool stored base_va=0x" << std::hex << kv_pool_base_va_
                << std::dec << " bytes=" << total_bytes << " block_size=" << block_size << " num_blocks=" << num_blocks
                << " num_layers=" << num_layers;
  return Status();
}

bool MooncakeExecutorConnector::GetLocalKvPool(uint64_t* out_kv_pool_base_va, uint64_t* out_total_bytes,
                                               size_t* out_block_size, size_t* out_num_blocks,
                                               size_t* out_num_layers) const {
  std::lock_guard<std::mutex> lk(kv_state_mu_);
  if (!kv_pool_registered_) return false;
  if (out_kv_pool_base_va) *out_kv_pool_base_va = kv_pool_base_va_;
  if (out_total_bytes) *out_total_bytes = kv_pool_total_bytes_;
  if (out_block_size) *out_block_size = block_size_;
  if (out_num_blocks) *out_num_blocks = num_blocks_;
  if (out_num_layers) *out_num_layers = num_layers_;
  return true;
}

bool MooncakeExecutorConnector::GetLocalKvPoolShape(uint64_t* out_kv_pool_base_va, uint64_t* out_total_bytes,
                                                    size_t* out_block_size, size_t* out_num_blocks,
                                                    size_t* out_num_layers) const {
  return GetLocalKvPool(out_kv_pool_base_va, out_total_bytes, out_block_size, out_num_blocks, out_num_layers);
}

Status MooncakeExecutorConnector::RegisterKvLayerOffsets(const std::vector<uint64_t>& layer_offsets) {
  std::lock_guard<std::mutex> lk(kv_state_mu_);
  if (!kv_pool_registered_) {
    return Status(RET_INVALID_ARGUMENT, "RegisterKvLayerOffsets before RegisterKvPool");
  }
  // Fail closed on a table that does not describe THIS pool. A table whose tail
  // disagrees with block_size_ would make peer Prefill address past the end of a
  // block (or leave a hole), and the corruption is silent — no transport error,
  // just wrong KV. Refusing keeps the uniform-stride fallback in place instead.
  if (layer_offsets.size() != num_layers_ + 1) {
    return Status(RET_INVALID_ARGUMENT, fmt::format("RegisterKvLayerOffsets: size {} != num_layers + 1 ({})",
                                                    layer_offsets.size(), num_layers_ + 1));
  }
  if (layer_offsets.front() != 0 || layer_offsets.back() != block_size_) {
    return Status(RET_INVALID_ARGUMENT,
                  fmt::format("RegisterKvLayerOffsets: table must span [0, block_size]; got [{}, {}] vs block_size {}",
                              layer_offsets.front(), layer_offsets.back(), block_size_));
  }
  for (size_t i = 1; i < layer_offsets.size(); ++i) {
    if (layer_offsets[i] < layer_offsets[i - 1]) {
      return Status(RET_INVALID_ARGUMENT, fmt::format("RegisterKvLayerOffsets: not monotonic at index {} ({} < {})", i,
                                                      layer_offsets[i], layer_offsets[i - 1]));
    }
  }
  kv_layer_offsets_ = layer_offsets;
  KLLM_LOG_INFO << "MooncakeExecutorConnector::RegisterKvLayerOffsets stored " << layer_offsets.size()
                << " entries for " << num_layers_ << " local layers, block_size=" << block_size_;
  return Status();
}

bool MooncakeExecutorConnector::GetLocalKvLayerOffsets(std::vector<uint64_t>* out) const {
  std::lock_guard<std::mutex> lk(kv_state_mu_);
  if (!kv_pool_registered_ || kv_layer_offsets_.empty()) return false;
  if (out) *out = kv_layer_offsets_;
  return true;
}

Status MooncakeExecutorConnector::RegisterSwaPool(void* swa_pool_base, size_t total_bytes, size_t swa_block_size,
                                                  size_t num_blocks) {
  if (tent_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "RegisterSwaPool before Initialize");
  }
  if (swa_pool_base == nullptr || total_bytes == 0) {
    return Status(RET_INVALID_ARGUMENT, "RegisterSwaPool: invalid args");
  }
  const std::string location = KvPoolLocation(config_.executor.executor_rank);
  STATUS_CHECK_RETURN(tent_->RegisterKvPool(swa_pool_base, total_bytes, location));

  std::lock_guard<std::mutex> lk(kv_state_mu_);
  swa_pool_base_va_ = reinterpret_cast<uint64_t>(swa_pool_base);
  swa_pool_total_bytes_ = total_bytes;
  swa_block_size_ = swa_block_size;
  swa_num_blocks_ = num_blocks;
  swa_pool_registered_ = true;
  KLLM_LOG_INFO << "MooncakeExecutorConnector::RegisterSwaPool stored base_va=0x" << std::hex << swa_pool_base_va_
                << std::dec << " bytes=" << total_bytes << " swa_block_size=" << swa_block_size
                << " num_blocks=" << num_blocks;
  return Status();
}

Status MooncakeExecutorConnector::RegisterC128StatePool(void* c128_state_base, size_t total_bytes,
                                                        size_t slot_stride_bytes, size_t slot_num) {
  if (tent_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "RegisterC128StatePool before Initialize");
  }
  if (c128_state_base == nullptr || total_bytes == 0) {
    return Status(RET_INVALID_ARGUMENT, "RegisterC128StatePool: invalid args");
  }
  const std::string location = KvPoolLocation(config_.executor.executor_rank);
  STATUS_CHECK_RETURN(tent_->RegisterKvPool(c128_state_base, total_bytes, location));

  std::lock_guard<std::mutex> lk(kv_state_mu_);
  c128_state_base_va_ = reinterpret_cast<uint64_t>(c128_state_base);
  c128_state_total_bytes_ = total_bytes;
  c128_slot_stride_bytes_ = slot_stride_bytes;
  c128_slot_num_ = slot_num;
  c128_state_registered_ = true;
  KLLM_LOG_INFO << "MooncakeExecutorConnector::RegisterC128StatePool stored base_va=0x" << std::hex
                << c128_state_base_va_ << std::dec << " bytes=" << total_bytes
                << " slot_stride_bytes=" << slot_stride_bytes << " slot_num=" << slot_num;
  return Status();
}

bool MooncakeExecutorConnector::GetLocalSwaPoolShape(uint64_t* out_swa_pool_base_va, uint64_t* out_total_bytes,
                                                     size_t* out_swa_block_size, size_t* out_num_blocks) const {
  std::lock_guard<std::mutex> lk(kv_state_mu_);
  if (!swa_pool_registered_) return false;
  if (out_swa_pool_base_va) *out_swa_pool_base_va = swa_pool_base_va_;
  if (out_total_bytes) *out_total_bytes = swa_pool_total_bytes_;
  if (out_swa_block_size) *out_swa_block_size = swa_block_size_;
  if (out_num_blocks) *out_num_blocks = swa_num_blocks_;
  return true;
}

bool MooncakeExecutorConnector::GetLocalC128StateShape(uint64_t* out_base_va, uint64_t* out_total_bytes,
                                                       size_t* out_slot_stride_bytes, size_t* out_slot_num) const {
  std::lock_guard<std::mutex> lk(kv_state_mu_);
  if (!c128_state_registered_) return false;
  if (out_base_va) *out_base_va = c128_state_base_va_;
  if (out_total_bytes) *out_total_bytes = c128_state_total_bytes_;
  if (out_slot_stride_bytes) *out_slot_stride_bytes = c128_slot_stride_bytes_;
  if (out_slot_num) *out_slot_num = c128_slot_num_;
  return true;
}

Status MooncakeExecutorConnector::RegisterC4StatePool(void* c4_state_base, size_t total_bytes,
                                                      size_t slot_stride_bytes, size_t slot_num) {
  if (tent_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "RegisterC4StatePool before Initialize");
  }
  if (c4_state_base == nullptr || total_bytes == 0) {
    return Status(RET_INVALID_ARGUMENT, "RegisterC4StatePool: invalid args");
  }
  const uint64_t new_base_va = reinterpret_cast<uint64_t>(c4_state_base);
  {
    // The connector exposes a single c4-state pool. A second, different registration used to
    // overwrite the first silently, which shipped the wrong (often never-written) ring to the
    // peer while every log line still looked healthy. Refuse the conflict loudly; an identical
    // re-registration is a no-op so callers may be idempotent.
    std::lock_guard<std::mutex> lk(kv_state_mu_);
    if (c4_state_registered_) {
      const bool same = new_base_va == c4_state_base_va_ && total_bytes == c4_state_total_bytes_ &&
                        slot_stride_bytes == c4_slot_stride_bytes_ && slot_num == c4_slot_num_;
      if (same) {
        return Status();
      }
      return Status(RET_INVALID_ARGUMENT,
                    fmt::format("RegisterC4StatePool: a different pool is already registered "
                                "(base=0x{:x} bytes={} stride={} slots={}); refusing to overwrite it with "
                                "base=0x{:x} bytes={} stride={} slots={}",
                                c4_state_base_va_, c4_state_total_bytes_, c4_slot_stride_bytes_, c4_slot_num_,
                                new_base_va, total_bytes, slot_stride_bytes, slot_num));
    }
  }
  const std::string location = KvPoolLocation(config_.executor.executor_rank);
  STATUS_CHECK_RETURN(tent_->RegisterKvPool(c4_state_base, total_bytes, location));

  std::lock_guard<std::mutex> lk(kv_state_mu_);
  c4_state_base_va_ = new_base_va;
  c4_state_total_bytes_ = total_bytes;
  c4_slot_stride_bytes_ = slot_stride_bytes;
  c4_slot_num_ = slot_num;
  c4_state_registered_ = true;
  KLLM_LOG_INFO << "MooncakeExecutorConnector::RegisterC4StatePool stored base_va=0x" << std::hex << c4_state_base_va_
                << std::dec << " bytes=" << total_bytes << " slot_stride_bytes=" << slot_stride_bytes
                << " slot_num=" << slot_num;
  return Status();
}

bool MooncakeExecutorConnector::GetLocalC4StateShape(uint64_t* out_base_va, uint64_t* out_total_bytes,
                                                     size_t* out_slot_stride_bytes, size_t* out_slot_num) const {
  std::lock_guard<std::mutex> lk(kv_state_mu_);
  if (!c4_state_registered_) return false;
  if (out_base_va) *out_base_va = c4_state_base_va_;
  if (out_total_bytes) *out_total_bytes = c4_state_total_bytes_;
  if (out_slot_stride_bytes) *out_slot_stride_bytes = c4_slot_stride_bytes_;
  if (out_slot_num) *out_slot_num = c4_slot_num_;
  return true;
}

Status MooncakeExecutorConnector::RegisterC4IndexerStatePool(void* c4_indexer_state_base, size_t total_bytes,
                                                             size_t slot_stride_bytes, size_t slot_num) {
  if (tent_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "RegisterC4IndexerStatePool before Initialize");
  }
  if (c4_indexer_state_base == nullptr || total_bytes == 0) {
    return Status(RET_INVALID_ARGUMENT, "RegisterC4IndexerStatePool: invalid args");
  }
  const std::string location = KvPoolLocation(config_.executor.executor_rank);
  STATUS_CHECK_RETURN(tent_->RegisterKvPool(c4_indexer_state_base, total_bytes, location));

  std::lock_guard<std::mutex> lk(kv_state_mu_);
  c4_indexer_state_base_va_ = reinterpret_cast<uint64_t>(c4_indexer_state_base);
  c4_indexer_state_total_bytes_ = total_bytes;
  c4_indexer_slot_stride_bytes_ = slot_stride_bytes;
  c4_indexer_slot_num_ = slot_num;
  c4_indexer_state_registered_ = true;
  KLLM_LOG_INFO << "MooncakeExecutorConnector::RegisterC4IndexerStatePool stored base_va=0x" << std::hex
                << c4_indexer_state_base_va_ << std::dec << " bytes=" << total_bytes
                << " slot_stride_bytes=" << slot_stride_bytes << " slot_num=" << slot_num;
  return Status();
}

bool MooncakeExecutorConnector::GetLocalC4IndexerStateShape(uint64_t* out_base_va, uint64_t* out_total_bytes,
                                                            size_t* out_slot_stride_bytes, size_t* out_slot_num) const {
  std::lock_guard<std::mutex> lk(kv_state_mu_);
  if (!c4_indexer_state_registered_) return false;
  if (out_base_va) *out_base_va = c4_indexer_state_base_va_;
  if (out_total_bytes) *out_total_bytes = c4_indexer_state_total_bytes_;
  if (out_slot_stride_bytes) *out_slot_stride_bytes = c4_indexer_slot_stride_bytes_;
  if (out_slot_num) *out_slot_num = c4_indexer_slot_num_;
  return true;
}

Status MooncakeExecutorConnector::GetKvBufferVa(int /*rank*/, uint64_t* /*out_kv_pool_base_va*/,
                                                uint64_t* /*out_total_bytes*/) {
  return Status(RET_INVALID_ARGUMENT, kInvalidEngineSide);
}

Status MooncakeExecutorConnector::SubmitPrefillRequest(uint64_t /*req_id*/, const std::vector<int>& /*input_tokens*/,
                                                       const std::vector<int>& /*kv_pool_block_ids*/,
                                                       const SamplingConfigWire& /*sampling_config*/,
                                                       const DecodeTopologyLite& /*decode_topology*/,
                                                       PdRequestCompleteCb /*on_complete*/, void* /*ctx*/) {
  return Status(RET_INVALID_ARGUMENT, kInvalidEngineSide);
}

Status MooncakeExecutorConnector::Release(uint64_t /*req_id*/) {
  return Status(RET_INVALID_ARGUMENT, kInvalidEngineSide);
}

Status MooncakeExecutorConnector::SendPrefillComplete(const std::string& /*decode_engine_inference_addr*/,
                                                      uint64_t /*req_id*/, PdCompleteStatus /*status*/,
                                                      const std::vector<int>& /*generated_tokens*/,
                                                      const PeerHealth& /*snapshot*/,
                                                      const PdPrefillMetrics& /*prefill_metrics*/) {
  return Status(RET_INVALID_ARGUMENT, kInvalidEngineSide);
}

void MooncakeExecutorConnector::TrackInflightBatch(uint64_t req_id, uint64_t batch_id) {
  std::lock_guard<std::mutex> lk(inflight_mu_);
  inflight_batches_[req_id].push_back(batch_id);
}

void MooncakeExecutorConnector::EraseInflightBatch(uint64_t req_id, uint64_t batch_id) {
  // Free Mooncake's per-batch resources. Each submitTransfer batch
  // backs a SubBatch object which (in tent's CUDA path) owns its own
  // CUDA stream allocated via cudaStreamCreateWithFlags. Without
  // freeing, every per-layer KV write leaks a stream; under the §6
  // routing where all attn_TP Prefill ranks send per request × N
  // layers × M warmup requests, the CUDA stream pool exhausts within
  // seconds and Mooncake reports
  //   "Failed to allocate SubBatch: cudaStreamCreateWithFlags ... out of memory"
  // which surfaces as PrefillRequestComplete{status=kFailed} on the
  // Decode side. Free here, before dropping the tracking entry, so
  // the barrier's COMPLETED → erase path always releases the stream.
  if (tent_ != nullptr) {
    Status fs = tent_->FreeBatchID(batch_id);
    if (!fs.OK()) {
      KLLM_LOG_WARNING << "MooncakeExecutorConnector::EraseInflightBatch FreeBatchID(" << batch_id
                       << ") failed: " << fs.GetMessage();
    }
  }
  std::lock_guard<std::mutex> lk(inflight_mu_);
  auto it = inflight_batches_.find(req_id);
  if (it == inflight_batches_.end()) return;
  auto& v = it->second;
  v.erase(std::remove(v.begin(), v.end(), batch_id), v.end());
  if (v.empty()) inflight_batches_.erase(it);
}

Status MooncakeExecutorConnector::SubmitWriteBatchAsyncForRequest(const std::string& target_server_name,
                                                                  const std::vector<KvWriteEntry>& entries,
                                                                  uint64_t req_id, uint64_t* out_batch_id) {
  if (out_batch_id) *out_batch_id = 0;
  if (tent_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "SubmitWriteBatchAsyncForRequest before Initialize");
  }
  if (entries.empty()) {
    // Nothing to write — caller treats this as "no batch tracked".
    return Status();
  }
  // target_server_name MUST already include the per-rank suffix
  // (".exec.r<N>") set by the Prefill-side dispatcher. The executor
  // connector registers its KV pool under that name in Initialize();
  // peers must address the same name back. Caller responsibility, no
  // re-suffixing here — see pd_v2_kv_dispatcher.cpp.
  std::vector<ExecutorTentWrapper::BatchWriteEntry> tent_entries;
  tent_entries.reserve(entries.size());
  for (const auto& e : entries) {
    tent_entries.push_back({e.target_va, e.source, e.length});
  }
  uint64_t batch_id = 0;
  Status s = tent_->SubmitWriteBatchAsync(target_server_name, tent_entries, &batch_id);
  if (!s.OK()) return s;
  TrackInflightBatch(req_id, batch_id);
  if (out_batch_id) *out_batch_id = batch_id;
  return Status();
}

std::vector<uint64_t> MooncakeExecutorConnector::GetInflightBatchIds(uint64_t req_id) const {
  std::lock_guard<std::mutex> lk(inflight_mu_);
  auto it = inflight_batches_.find(req_id);
  if (it == inflight_batches_.end()) return {};
  return it->second;
}

Status MooncakeExecutorConnector::PollBatchStatus(uint64_t batch_id, bool* out_completed, bool* out_failed) {
  if (tent_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "PollBatchStatus before Initialize");
  }
  return tent_->GetBatchStatus(batch_id, out_completed, out_failed);
}

void MooncakeExecutorConnector::EpochPollLoop() {
  if (redis_alive_ == nullptr) return;
  // 轮询线程需要切到 executor 的 logical device，确保从本 rank KV pool 做 cudaMemcpy 时设备上下文正确。
  SetDevice(config_.executor.executor_rank);
  while (!epoch_poll_stop_.load(std::memory_order_acquire)) {
    std::vector<std::string> alive_keys;
    const std::string alive_prefix = AliveKeyPrefix(config_.cluster_name);
    Status ks = redis_alive_->Keys(alive_prefix + "*", &alive_keys);
    if (ks.OK()) {
      std::set<std::string> current_addrs;
      const size_t kPrefixLen = alive_prefix.size();
      for (const auto& key : alive_keys) {
        if (key.size() <= kPrefixLen) continue;
        if (key.compare(0, kPrefixLen, alive_prefix) != 0) continue;
        std::string addr = key.substr(kPrefixLen);
        if (addr.empty()) continue;
        std::string value;
        if (!redis_alive_->Get(key, &value).OK() || value.empty()) continue;
        uint64_t new_epoch = ParseEpochFromJson(value);
        if (new_epoch == 0) continue;
        current_addrs.insert(addr);

        auto it = decode_epoch_cache_.find(addr);
        if (it == decode_epoch_cache_.end()) {
          // First time we see this Decode — record and move on. No
          // segments to invalidate yet (executor hasn't transferred to
          // it). If it had been alive earlier in this executor's life
          // we would have already cached it.
          decode_epoch_cache_[addr] = new_epoch;
          KLLM_LOG_INFO << "MooncakeExecutorConnector::EpochPollLoop discovered "
                        << "Decode=" << addr << " epoch=" << new_epoch << " (rank=" << config_.executor.executor_rank
                        << ")";
        } else if (it->second != new_epoch) {
          KLLM_LOG_INFO << "MooncakeExecutorConnector::EpochPollLoop epoch mismatch "
                        << "Decode=" << addr << " old=" << it->second << " new=" << new_epoch
                        << " — invalidating cached segments";
          InvalidatePeerSegments(addr);
          it->second = new_epoch;
        }
      }
      // Decode that disappeared from Redis: also invalidate so a stale
      // SubmitWriteBatchAsync doesn't reuse it (the in-flight batch already
      // submitted will complete or fail on its own; this prevents the
      // NEXT write).
      for (auto it = decode_epoch_cache_.begin(); it != decode_epoch_cache_.end();) {
        if (current_addrs.count(it->first) == 0) {
          KLLM_LOG_INFO << "MooncakeExecutorConnector::EpochPollLoop Decode " << it->first
                        << " disappeared, invalidating cached segments";
          InvalidatePeerSegments(it->first);
          it = decode_epoch_cache_.erase(it);
        } else {
          ++it;
        }
      }
    } else {
      KLLM_LOG_WARNING << "MooncakeExecutorConnector::EpochPollLoop: Redis KEYS failed: " << ks.GetMessage();
    }

    // Sleep in 100ms slices for prompt shutdown.
    for (uint32_t slept = 0; slept < kExecutorEpochPollMs && !epoch_poll_stop_.load(std::memory_order_acquire);
         slept += 100) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }
}

void MooncakeExecutorConnector::InvalidatePeerSegments(const std::string& decode_addr) {
  if (tent_ == nullptr || tent_->raw() == nullptr) return;
  // We don't know Decode's actual attn_tp, so probe up to a bounded N
  // (kMaxProbeRanksPerPeer). For each `<addr>.exec.r{N}` the dance
  // openSegment+closeSegment forces a refresh:
  //   - if Mooncake had it cached → closeSegment drops it; next
  //     SubmitWriteBatchAsync re-fetches fresh SegmentDesc from Redis
  //   - if Mooncake didn't (rank doesn't exist, or never written here
  //     yet) → openSegment may succeed (Mooncake fetches metadata
  //     anyway since Redis has it for live ranks) or fail (rank gone);
  //     either way closeSegment is harmless
  // Cost: 16 RPC pairs on an epoch change (rare). Bounded and amortized.
  uint32_t closed = 0;
  for (uint32_t r = 0; r < kMaxProbeRanksPerPeer; ++r) {
    const std::string seg_name = decode_addr + ".exec.r" + std::to_string(r);
    mooncake::SegmentHandle h = tent_->raw()->openSegment(seg_name);
    if (static_cast<int64_t>(h) < 0) {
      // No such rank registered in metadata — stop probing higher ranks.
      break;
    }
    tent_->raw()->closeSegment(h);
    ++closed;
  }
  KLLM_LOG_INFO << "MooncakeExecutorConnector::InvalidatePeerSegments addr=" << decode_addr
                << " probed_ranks=" << closed << " (executor_rank=" << config_.executor.executor_rank << ")";
}

}  // namespace mooncake_backend
}  // namespace pd_v2
}  // namespace ksana_llm
