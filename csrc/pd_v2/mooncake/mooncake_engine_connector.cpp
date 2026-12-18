/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// MooncakeEngineConnector: lifecycle (ctor/dtor/Initialize/Shutdown) and
// boot-time KV-buffer plumbing. The per-request Decode/Prefill paths and the
// notify poller / service-discovery threads live in the sibling
// mooncake_engine_connector_{decode,prefill,discovery}.cpp translation units.
#include "pd_v2/mooncake/mooncake_engine_connector.h"

#include <chrono>
#include <memory>
#include <thread>

#include "fmt/core.h"
#include "ipc/ipc_func_wrapper.h"
#include "pd_v2/mooncake/mooncake_engine_connector_internal.h"
#include "utils/logger.h"
#include "utils/ret_code.h"

namespace ksana_llm {
namespace pd_v2 {
namespace mooncake_backend {

namespace {

// Returns true if metadata_addr is a redis://... URL (the only scheme
// we plug hiredis into; etcd:// / http:// / P2PHANDSHAKE all skip Redis
// keepalive entirely).
bool IsRedisMetadata(const std::string& addr) { return addr.rfind("redis://", 0) == 0; }

}  // namespace

MooncakeEngineConnector::MooncakeEngineConnector() = default;

MooncakeEngineConnector::~MooncakeEngineConnector() {
  Shutdown().GetMessage();  // best-effort
}

Status MooncakeEngineConnector::Initialize(const PdV2ConnectorConfig& config) {
  if (config.deployment_role != DeploymentRole::kEngine) {
    return Status(RET_INVALID_ARGUMENT, "MooncakeEngineConnector requires deployment_role == kEngine");
  }
  config_ = config;

  tent_ = std::make_unique<EngineTentWrapper>();
  STATUS_CHECK_RETURN(tent_->Initialize(config.metadata_addr, config.inference_addr));

  peer_selector_ = std::make_unique<PeerSelector>(config.engine.selector_policy);

  // LinUCB LOCAL-vs-REMOTE router: only when opted in. PeerSelector keeps
  // serving kRoundRobin for the remote peer choice; the bandit only decides
  // whether to keep prefill local.
  if (config.engine.selector_policy == SelectorPolicy::kLinUCB) {
    LinUCBConfig lc;
    lc.alpha = config.engine.linucb_alpha;
    lc.tpot_target_us = config.engine.linucb_tpot_target_us;
    lc.tpot_safety_factor = config.engine.linucb_tpot_safety_factor;
    lc.ttft_threshold_us = config.engine.linucb_ttft_threshold_us;
    lc.running_ref = config.engine.linucb_running_ref;
    lc.remaining_ref_tokens = config.engine.linucb_remaining_ref_tokens;
    lc.remote_lat_ref_us = config.engine.linucb_remote_lat_ref_us;
    linucb_ = std::make_unique<LinUCBRouter>(lc);
    KLLM_LOG_DEBUG << "MooncakeEngineConnector: LinUCB router enabled (alpha=" << lc.alpha
                   << " tpot_target_us=" << lc.tpot_target_us << " tpot_safety_factor=" << lc.tpot_safety_factor
                   << " ttft_threshold_us=" << lc.ttft_threshold_us << " running_ref=" << lc.running_ref
                   << " remaining_ref_tokens=" << lc.remaining_ref_tokens << ")";
  }

  // Service discovery is Redis-backed (design §3.3): Decode self-registers
  // under `pd_v2/decode_alive/<cluster>/<addr>`, Prefill polls
  // `KEYS pd_v2/decode_alive/<cluster>/*`
  // every snapshot push period. Static prefill_peers seeding is gone — Decode
  // learns of Prefills via the first PrefillSnapshot push that arrives after
  // the Decode key shows up in Redis.

  poller_stop_.store(false);
  poller_ = std::thread(&MooncakeEngineConnector::NotifyPollerLoop, this);

  // §3.3 Redis-backed service discovery + keepalive. Connect a single
  // hiredis client per process when metadata_addr is redis://. Used by:
  //   - Decode: keepalive thread publishes pd_v2/decode_alive/<cluster>/<addr>
  //   - Prefill: heartbeat thread polls KEYS pd_v2/decode_alive/<cluster>/*
  // metadata schemes other than redis:// (P2PHANDSHAKE, etcd://, http://)
  // skip Redis. In that case Prefill heartbeat falls back to the S1
  // incoming_routes_ iteration and Decode never registers.
  if (IsRedisMetadata(config.metadata_addr)) {
    redis_alive_ = std::make_unique<RedisAliveStore>();
    // redis_password is forwarded into MC_REDIS_PASSWORD env at engine
    // bootstrap (see inference_engine.cpp). Pass empty string here and
    // let RedisAliveStore::Connect read the env, so we don't need a new
    // config touchpoint.
    Status rs = redis_alive_->Connect(config.metadata_addr, /*password=*/"");
    if (!rs.OK()) {
      KLLM_LOG_WARNING << "MooncakeEngineConnector: Redis connect failed (" << rs.GetMessage()
                       << ") — service discovery degraded "
                       << "(Decode won't register, Prefill heartbeat falls back "
                       << "to incoming_routes_ iteration)";
      redis_alive_.reset();
    }
  } else if (config.node_role == NodeRole::kPrefill || config.node_role == NodeRole::kDecode) {
    KLLM_LOG_DEBUG << "MooncakeEngineConnector: metadata_addr='" << config.metadata_addr
                   << "' is not redis://, S3 Redis service discovery disabled";
  }

  // Decode role: spawn the keepalive thread when Redis is connected.
  // boot_epoch_ms_ is captured here (system_clock now in ms) and reused
  // verbatim throughout this process's lifetime — Prefill compares it
  // against cached epoch to detect restart.
  if (config.node_role == NodeRole::kDecode && redis_alive_ != nullptr) {
    boot_epoch_ms_ = NowMs();
    keepalive_stop_.store(false);
    keepalive_ = std::thread(&MooncakeEngineConnector::RedisKeepaliveLoop, this);
    KLLM_LOG_DEBUG << "MooncakeEngineConnector: Decode keepalive started, epoch=" << boot_epoch_ms_;
  }

  // Decode role: allocate a registered host write-side scratch arena for serialized PrefillStagePayload writes.
  // Mooncake WRITE sources must live in registered memory, so heap buffers like std::vector are rejected.
  // This buffer is outgoing only; 1 GiB covers thousands of concurrent stage payloads with room for future growth.
  // max_peers=1 gives us one flat HostStagePool range managed by a single PeerCredits.
  if (config.node_role == NodeRole::kDecode) {
    constexpr size_t kTxPoolBytesDefault = 1ull << 30;  // 1 GiB
    tx_pool_ = std::make_unique<HostStagePool>();
    Status sp = tx_pool_->Init(kTxPoolBytesDefault, /*max_peers=*/1);
    if (!sp.OK()) {
      return Status(sp.GetCode(), fmt::format("HostStagePool::Init(write-side, {} bytes) failed: {}",
                                              kTxPoolBytesDefault, sp.GetMessage()));
    }
    Status rs = tent_->RegisterStageMemory(tx_pool_->base(), tx_pool_->total_bytes());
    if (!rs.OK()) {
      return Status(rs.GetCode(),
                    fmt::format("EngineTent::RegisterStageMemory(write-side) failed: {}", rs.GetMessage()));
    }
    tx_credits_ = std::make_unique<PeerCredits>();
    Status ts = tx_credits_->Init(/*partition_base_slot=*/0,
                                  /*partition_n_slots=*/static_cast<uint32_t>(tx_pool_->total_slots()));
    if (!ts.OK()) {
      return Status(ts.GetCode(), fmt::format("write-side PeerCredits::Init({} slots) failed: {}",
                                              tx_pool_->total_slots(), ts.GetMessage()));
    }
    KLLM_LOG_DEBUG << "MooncakeEngineConnector(Decode): write-side scratch ready base=" << tx_pool_->base()
                   << " bytes=" << tx_pool_->total_bytes() << " slots=" << tx_pool_->total_slots();

    // Async submit worker pool: the SubmitPrefillRequest stage handshake
    // (acquire slots + RDMA-WRITE drain) runs here, OFF the EDS scheduling
    // thread, so a stuck / full / slow peer never stalls Decode
    // scheduling. Each worker handles one request end-to-end.
    const uint32_t n_workers =
        config.engine.control_stage_async_workers == 0 ? 1u : config.engine.control_stage_async_workers;
    submit_stop_.store(false);
    submit_workers_.reserve(n_workers);
    for (uint32_t i = 0; i < n_workers; ++i) {
      submit_workers_.emplace_back(&MooncakeEngineConnector::SubmitWorkerLoop, this);
    }
    KLLM_LOG_DEBUG << "MooncakeEngineConnector(Decode): async submit worker pool started, threads=" << n_workers;
  }

  // Prefill role: spawn the heartbeat broadcaster. Decode side has
  // nothing to advertise (it's the consumer of PrefillSnapshot), so
  // skip on Decode.
  if (config.node_role == NodeRole::kPrefill) {
    // Allocate the control-plane HostStagePool that Decode peers
    // RDMA-WRITE the heavy prefill_req payload into. Sized from
    // EngineConfig.control_stage_*; defaults are baked into HostStagePool
    // when control_stage_pool_bytes == 0. Memory is registered with the
    // engine's tent so the RDMA transport advertises it as remote-
    // accessible. Failure here is fatal — without a stage pool, the
    // control path can't service 32K+ token prefills (its raison d'être).
    stage_pool_ = std::make_unique<HostStagePool>();
    const size_t pool_bytes = config.engine.control_stage_pool_bytes == 0
                                  ? HostStagePool::kDefaultPoolBytes
                                  : static_cast<size_t>(config.engine.control_stage_pool_bytes);
    const size_t max_peers = config.engine.control_stage_max_peers == 0 ? 128u : config.engine.control_stage_max_peers;
    Status sp = stage_pool_->Init(pool_bytes, max_peers);
    if (!sp.OK()) {
      return Status(sp.GetCode(), fmt::format("HostStagePool::Init({} bytes, {} peers) failed: {}", pool_bytes,
                                              max_peers, sp.GetMessage()));
    }
    Status rs = tent_->RegisterStageMemory(stage_pool_->base(), stage_pool_->total_bytes());
    if (!rs.OK()) {
      return Status(rs.GetCode(), fmt::format("EngineTent::RegisterStageMemory failed: {}", rs.GetMessage()));
    }
    KLLM_LOG_DEBUG << "MooncakeEngineConnector(Prefill): HostStagePool ready base=" << stage_pool_->base()
                   << " bytes=" << stage_pool_->total_bytes() << " slots=" << stage_pool_->total_slots()
                   << " slots_per_peer=" << stage_pool_->slots_per_peer();

    heartbeat_stop_.store(false);
    heartbeat_ = std::thread(&MooncakeEngineConnector::HeartbeatLoop, this);
  }

  KLLM_LOG_DEBUG << "MooncakeEngineConnector initialized inference_addr=" << config.inference_addr
                 << " role=" << static_cast<int>(config.node_role);
  return Status();
}

Status MooncakeEngineConnector::Shutdown() {
  if (tent_ == nullptr) return Status();

  // Stop the async submit workers first. notify_all wakes idle workers;
  // workers parked in a blocking AcquireSlots are woken further down by
  // PeerCredits::Shutdown (before the join) so this can't hang on a
  // stuck/full peer.
  {
    // Serialize the stop predicate with the workers' check-and-wait so an
    // idle worker cannot miss the shutdown notification and block join().
    std::lock_guard<std::mutex> lk(submit_mu_);
    submit_stop_.store(true);
  }
  submit_cv_.notify_all();

  poller_stop_.store(true);
  if (poller_.joinable()) poller_.join();
  heartbeat_stop_.store(true);
  if (heartbeat_.joinable()) heartbeat_.join();
  keepalive_stop_.store(true);
  if (keepalive_.joinable()) keepalive_.join();

  // Prefill side: BroadcastSnapshot never retains engine-side
  // SegmentHandles (it open+close immediately), so there is nothing to
  // close here — just drop the epoch tracking map.
  decode_epoch_cache_.clear();

  if (redis_alive_ != nullptr) {
    redis_alive_->Disconnect();
    redis_alive_.reset();
  }

  // Tear down stage pool (Prefill role) and PeerCredits rings (Decode
  // role). HostStagePool destructor unmlocks + munmaps; PeerCredits
  // shutdown unblocks any threads waiting on AcquireSlots.
  //
  // Order matters: Shutdown the credits rings FIRST (unblocks any submit
  // worker parked in a blocking AcquireSlots), THEN join the workers,
  // THEN drop the maps / pools. Workers hold shared_ptr copies of the
  // rings, so they stay alive until the worker's ProcessSubmit returns
  // even though we clear stage_peers_ below.
  {
    std::lock_guard<std::mutex> lk(stage_peers_mu_);
    for (auto& kv : stage_peers_) {
      if (kv.second.credits) kv.second.credits->Shutdown();
    }
  }
  // Decode-side write scratch: Shutdown unblocks any in-flight AcquireSlots
  // so a worker parked on the write-side credit ring doesn't wedge the join below.
  if (tx_credits_) tx_credits_->Shutdown();

  // Now that both credit rings fail fast, join the submit workers. Each
  // worker's ProcessSubmit either completes or fails (firing on_complete
  // with kFailed, erasing its in_flight_ entry) and then observes
  // submit_stop_ and exits.
  for (auto& t : submit_workers_) {
    if (t.joinable()) t.join();
  }
  submit_workers_.clear();
  {
    std::lock_guard<std::mutex> lk(submit_mu_);
    submit_queue_.clear();
  }

  {
    std::lock_guard<std::mutex> lk(stage_peers_mu_);
    stage_peers_.clear();
  }
  stage_pool_.reset();
  tx_credits_.reset();
  tx_pool_.reset();

  // Snapshot the still-pending on_complete callbacks before dropping in_flight_.
  // Each surviving entry has a Decode hook parked in kWaitAsyncResult waiting on
  // OnPrefillComplete; clearing the map without firing them would strand those
  // requests forever. Fire kCancelled so the hook can unwind (fail + end the
  // req). Invoked AFTER releasing state_mu_ — matches OnPrefillComplete's
  // snapshot-under-lock / invoke-outside pattern and keeps the hook's mutex from
  // nesting under state_mu_.
  struct PendingCancel {
    uint64_t req_id;
    PdRequestCompleteCb on_complete;
    void* on_complete_ctx;
  };
  std::vector<PendingCancel> to_cancel;
  {
    std::lock_guard<std::mutex> lk(state_mu_);
    to_cancel.reserve(in_flight_.size());
    for (auto& kv : in_flight_) {
      if (kv.second.on_complete != nullptr) {
        to_cancel.push_back({kv.first, kv.second.on_complete, kv.second.on_complete_ctx});
      }
    }
    in_flight_.clear();
    incoming_routes_.clear();
    on_incoming_ = nullptr;
    on_incoming_ctx_ = nullptr;
  }
  for (const auto& pc : to_cancel) {
    pc.on_complete(pc.req_id, PdCompleteStatus::kCancelled, /*generated_tokens=*/{}, /*prefill_metrics=*/{},
                   /*prefill_peer=*/"", pc.on_complete_ctx);
  }
  Status s = tent_->Shutdown();
  tent_.reset();
  peer_selector_.reset();
  return s;
}

// ===== Boot-time =====

Status MooncakeEngineConnector::RegisterKvPool(void* /*kv_pool_base*/, size_t /*total_bytes*/, size_t /*block_size*/,
                                               size_t /*num_blocks*/, size_t /*num_layers*/) {
  return Status(RET_INVALID_ARGUMENT, "RegisterKvPool is executor-side only; called on engine connector");
}

Status MooncakeEngineConnector::GetKvBufferVa(int rank, uint64_t* out_kv_pool_base_va, uint64_t* out_total_bytes) {
  if (out_kv_pool_base_va == nullptr || out_total_bytes == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "GetKvBufferVa: null out param");
  }
  // Cache hit fast path.
  {
    std::lock_guard<std::mutex> lk(kv_va_cache_mu_);
    auto it = rank_kv_va_cache_.find(rank);
    if (it != rank_kv_va_cache_.end()) {
      *out_kv_pool_base_va = it->second.kv_pool_base_va;
      *out_total_bytes = it->second.total_bytes;
      return Status();
    }
  }

  if (ipc_func_wrapper_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT,
                  "MooncakeEngineConnector::GetKvBufferVa: IpcFuncWrapper not bound — "
                  "call SetIpcFuncWrapper at boot");
  }
  uint64_t base_va = 0, total = 0, block_size = 0, num_blocks = 0, num_layers = 0;
  // Per-layer offset table (main KV only). Empty when the executor's cache layout
  // has no table to publish, i.e. a uniform-per-layer model — not an error here.
  std::vector<uint64_t> layer_offsets;
  // First-attempt may race with executor RegisterKvPool during boot
  // (engine handles its first decode request before the executor has
  // finished registering the contiguous KV pool). Retry once with a
  // short backoff before failing the request — under steady state both
  // calls hit the cache and never enter this path.
  Status s = ipc_func_wrapper_->PdV2GetKvPoolBaseVa(rank, /*pool_type=*/0, &base_va, &total, &block_size, &num_blocks,
                                                    &num_layers, &layer_offsets);
  if (!s.OK()) {
    KLLM_LOG_WARNING << "GetKvBufferVa first attempt failed for rank=" << rank << ": " << s.GetMessage()
                     << "; retrying in 50ms";
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    layer_offsets.clear();
    s = ipc_func_wrapper_->PdV2GetKvPoolBaseVa(rank, /*pool_type=*/0, &base_va, &total, &block_size, &num_blocks,
                                               &num_layers, &layer_offsets);
    if (!s.OK()) {
      return s;
    }
  }
  {
    std::lock_guard<std::mutex> lk(kv_va_cache_mu_);
    rank_kv_va_cache_[rank] = {base_va,    total,      /*slot_stride_bytes=*/0, block_size,
                               num_blocks, num_layers, std::move(layer_offsets)};
  }
  *out_kv_pool_base_va = base_va;
  *out_total_bytes = total;
  KLLM_LOG_DEBUG << "MooncakeEngineConnector::GetKvBufferVa rank=" << rank << " base_va=0x" << std::hex << base_va
                 << std::dec << " total=" << total << " block_size=" << block_size << " num_blocks=" << num_blocks
                 << " num_layers=" << num_layers;
  return Status();
}

bool MooncakeEngineConnector::GetLocalKvPoolShape(uint64_t* out_kv_pool_base_va, uint64_t* out_total_bytes,
                                                  size_t* out_block_size, size_t* out_num_blocks,
                                                  size_t* out_num_layers) const {
  // Served from the rank-0 entry of the same cache GetKvBufferVa fills. The
  // shape (block_size / num_blocks / num_layers) is identical across attn-TP
  // ranks of one node — they are all carved from the same block-manager
  // config — so rank 0 is representative.
  //
  // Callers on the Decode boot path always query every rank's base VA before
  // asking for the shape, so the cache is warm. If it isn't, or the cached shape
  // is unusable, drop the entry and re-run the IPC rather than reporting a zero
  // stride: see the header comment for why a zero block_size is worse than a
  // hard failure. The entry must be dropped first — GetKvBufferVa returns a
  // cache hit without re-querying.
  auto read_cached = [&](bool* found) -> KvVaCacheEntry {
    std::lock_guard<std::mutex> lk(kv_va_cache_mu_);
    auto it = rank_kv_va_cache_.find(0);
    *found = it != rank_kv_va_cache_.end();
    return *found ? it->second : KvVaCacheEntry{};
  };
  bool found = false;
  KvVaCacheEntry e = read_cached(&found);
  const char* source = "cache";
  if (!found || e.block_size == 0 || e.num_layers == 0) {
    auto* self = const_cast<MooncakeEngineConnector*>(this);
    if (found) {
      std::lock_guard<std::mutex> lk(kv_va_cache_mu_);
      self->rank_kv_va_cache_.erase(0);
    }
    source = "ipc";
    uint64_t base = 0, total = 0;
    Status s = self->GetKvBufferVa(/*rank=*/0, &base, &total);
    if (!s.OK()) {
      KLLM_LOG_ERROR << "MooncakeEngineConnector::GetLocalKvPoolShape: KV pool query via IPC failed for rank 0: "
                     << s.GetMessage();
      return false;
    }
    e = read_cached(&found);
    if (!found) return false;
  }
  if (e.block_size == 0 || e.num_layers == 0) {
    KLLM_LOG_ERROR << "MooncakeEngineConnector::GetLocalKvPoolShape: executor reported an unusable KV pool shape "
                      "(source="
                   << source << " base_va=0x" << std::hex << e.kv_pool_base_va << std::dec
                   << " block_size=" << e.block_size << " num_blocks=" << e.num_blocks << " num_layers=" << e.num_layers
                   << ") — Decode topology would advertise a zero per-block stride";
    return false;
  }
  if (out_kv_pool_base_va) *out_kv_pool_base_va = e.kv_pool_base_va;
  if (out_total_bytes) *out_total_bytes = e.total_bytes;
  if (out_block_size) *out_block_size = static_cast<size_t>(e.block_size);
  if (out_num_blocks) *out_num_blocks = static_cast<size_t>(e.num_blocks);
  if (out_num_layers) *out_num_layers = static_cast<size_t>(e.num_layers);
  return true;
}

bool MooncakeEngineConnector::GetLocalKvLayerOffsets(std::vector<uint64_t>* out) const {
  // Same rank-0 cache entry as GetLocalKvPoolShape: the block layout (and hence
  // the table) is identical across attn-TP ranks of one node. Callers reach here
  // right after GetLocalKvPoolShape on the Decode boot path, so the cache is warm;
  // an absent entry means the executor was never queried and there is nothing to
  // report — return false and let the caller fall back to the uniform stride.
  std::lock_guard<std::mutex> lk(kv_va_cache_mu_);
  auto it = rank_kv_va_cache_.find(0);
  if (it == rank_kv_va_cache_.end() || it->second.layer_offsets.empty()) return false;
  const auto& tbl = it->second.layer_offsets;
  // Fail closed rather than hand back a table that does not describe this pool:
  // a wrong table misaddresses every layer of every block, silently.
  if (tbl.size() != static_cast<size_t>(it->second.num_layers) + 1 || tbl.front() != 0 ||
      tbl.back() != it->second.block_size) {
    KLLM_LOG_ERROR << "MooncakeEngineConnector::GetLocalKvLayerOffsets: executor published a table inconsistent with "
                      "the pool shape (entries="
                   << tbl.size() << " num_layers=" << it->second.num_layers << " front=" << tbl.front()
                   << " back=" << tbl.back() << " block_size=" << it->second.block_size << ") — ignoring the table";
    return false;
  }
  if (out) *out = tbl;
  return true;
}

Status MooncakeEngineConnector::GetSwaBufferVa(int rank, uint64_t* out_swa_pool_base_va, uint64_t* out_total_bytes) {
  if (out_swa_pool_base_va == nullptr || out_total_bytes == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "GetSwaBufferVa: null out param");
  }
  {
    std::lock_guard<std::mutex> lk(kv_va_cache_mu_);
    auto it = rank_swa_va_cache_.find(rank);
    if (it != rank_swa_va_cache_.end()) {
      *out_swa_pool_base_va = it->second.kv_pool_base_va;
      *out_total_bytes = it->second.total_bytes;
      return Status();
    }
  }
  if (ipc_func_wrapper_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "GetSwaBufferVa: IpcFuncWrapper not bound");
  }
  uint64_t base_va = 0, total = 0, swa_block_size = 0, num_blocks = 0, unused = 0;
  Status s = ipc_func_wrapper_->PdV2GetKvPoolBaseVa(rank, static_cast<uint32_t>(PdV2PoolType::kSwa), &base_va, &total,
                                                    &swa_block_size, &num_blocks, &unused);
  if (!s.OK()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    s = ipc_func_wrapper_->PdV2GetKvPoolBaseVa(rank, static_cast<uint32_t>(PdV2PoolType::kSwa), &base_va, &total,
                                               &swa_block_size, &num_blocks, &unused);
    if (!s.OK()) return s;
  }
  {
    std::lock_guard<std::mutex> lk(kv_va_cache_mu_);
    rank_swa_va_cache_[rank] = {base_va, total};
  }
  *out_swa_pool_base_va = base_va;
  *out_total_bytes = total;
  KLLM_LOG_DEBUG << "MooncakeEngineConnector::GetSwaBufferVa rank=" << rank << " base_va=0x" << std::hex << base_va
                 << std::dec << " total=" << total << " swa_block_size=" << swa_block_size
                 << " num_blocks=" << num_blocks;
  return Status();
}

Status MooncakeEngineConnector::GetC128StateBufferVa(int rank, uint64_t* out_base_va, uint64_t* out_slot_stride_bytes) {
  if (out_base_va == nullptr || out_slot_stride_bytes == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "GetC128StateBufferVa: null out param");
  }
  {
    std::lock_guard<std::mutex> lk(kv_va_cache_mu_);
    auto it = rank_c128_va_cache_.find(rank);
    if (it != rank_c128_va_cache_.end()) {
      *out_base_va = it->second.kv_pool_base_va;
      *out_slot_stride_bytes = it->second.slot_stride_bytes;
      return *out_base_va != 0 && *out_slot_stride_bytes != 0
                 ? Status()
                 : Status(RET_RUNTIME_FAILED, "c128 state pool is not registered");
    }
  }
  if (ipc_func_wrapper_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "GetC128StateBufferVa: IpcFuncWrapper not bound");
  }
  uint64_t base_va = 0, total = 0, slot_stride = 0, slot_num = 0, unused = 0;
  Status s = ipc_func_wrapper_->PdV2GetKvPoolBaseVa(rank, static_cast<uint32_t>(PdV2PoolType::kC128State), &base_va,
                                                    &total, &slot_stride, &slot_num, &unused);
  if (!s.OK()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    s = ipc_func_wrapper_->PdV2GetKvPoolBaseVa(rank, static_cast<uint32_t>(PdV2PoolType::kC128State), &base_va, &total,
                                               &slot_stride, &slot_num, &unused);
    if (!s.OK()) {
      // 未注册与瞬时 IPC 失败当前共享 RET_RUNTIME_FAILED，无法安全区分；不要负缓存，
      // 让后续请求可以在 executor 完成注册或 IPC 恢复后重新探测。
      return s;
    }
  }
  {
    std::lock_guard<std::mutex> lk(kv_va_cache_mu_);
    rank_c128_va_cache_[rank] = {base_va, slot_stride};
  }
  *out_base_va = base_va;
  *out_slot_stride_bytes = slot_stride;
  KLLM_LOG_DEBUG << "MooncakeEngineConnector::GetC128StateBufferVa rank=" << rank << " base_va=0x" << std::hex
                 << base_va << std::dec << " slot_stride_bytes=" << slot_stride << " slot_num=" << slot_num;
  return base_va != 0 && slot_stride != 0 ? Status()
                                         : Status(RET_RUNTIME_FAILED, "c128 state pool is not registered");
}

Status MooncakeEngineConnector::GetC4StateBufferVa(int rank, uint64_t* out_base_va, uint64_t* out_slot_stride_bytes) {
  if (out_base_va == nullptr || out_slot_stride_bytes == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "GetC4StateBufferVa: null out param");
  }
  {
    std::lock_guard<std::mutex> lk(kv_va_cache_mu_);
    auto it = rank_c4_va_cache_.find(rank);
    if (it != rank_c4_va_cache_.end()) {
      *out_base_va = it->second.kv_pool_base_va;
      *out_slot_stride_bytes = it->second.slot_stride_bytes;
      return *out_base_va != 0 && *out_slot_stride_bytes != 0
                 ? Status()
                 : Status(RET_RUNTIME_FAILED, "c4 state pool is not registered");
    }
  }
  if (ipc_func_wrapper_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "GetC4StateBufferVa: IpcFuncWrapper not bound");
  }
  uint64_t base_va = 0, total = 0, slot_stride = 0, slot_num = 0, unused = 0;
  Status s = ipc_func_wrapper_->PdV2GetKvPoolBaseVa(rank, static_cast<uint32_t>(PdV2PoolType::kC4State), &base_va,
                                                    &total, &slot_stride, &slot_num, &unused);
  if (!s.OK()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    s = ipc_func_wrapper_->PdV2GetKvPoolBaseVa(rank, static_cast<uint32_t>(PdV2PoolType::kC4State), &base_va, &total,
                                               &slot_stride, &slot_num, &unused);
    if (!s.OK()) return s;
  }
  {
    std::lock_guard<std::mutex> lk(kv_va_cache_mu_);
    rank_c4_va_cache_[rank] = {base_va, slot_stride};
  }
  *out_base_va = base_va;
  *out_slot_stride_bytes = slot_stride;
  KLLM_LOG_DEBUG << "MooncakeEngineConnector::GetC4StateBufferVa rank=" << rank << " base_va=0x" << std::hex << base_va
                 << std::dec << " slot_stride_bytes=" << slot_stride << " slot_num=" << slot_num;
  return base_va != 0 && slot_stride != 0 ? Status()
                                         : Status(RET_RUNTIME_FAILED, "c4 state pool is not registered");
}

Status MooncakeEngineConnector::GetC4IndexerStateBufferVa(int rank, uint64_t* out_base_va,
                                                          uint64_t* out_slot_stride_bytes) {
  if (out_base_va == nullptr || out_slot_stride_bytes == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "GetC4IndexerStateBufferVa: null out param");
  }
  {
    std::lock_guard<std::mutex> lk(kv_va_cache_mu_);
    auto it = rank_c4_indexer_va_cache_.find(rank);
    if (it != rank_c4_indexer_va_cache_.end()) {
      *out_base_va = it->second.kv_pool_base_va;
      *out_slot_stride_bytes = it->second.slot_stride_bytes;
      return *out_base_va != 0 && *out_slot_stride_bytes != 0
                 ? Status()
                 : Status(RET_RUNTIME_FAILED, "c4-indexer state pool is not registered");
    }
  }
  if (ipc_func_wrapper_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "GetC4IndexerStateBufferVa: IpcFuncWrapper not bound");
  }
  uint64_t base_va = 0, total = 0, slot_stride = 0, slot_num = 0, unused = 0;
  Status s = ipc_func_wrapper_->PdV2GetKvPoolBaseVa(rank, static_cast<uint32_t>(PdV2PoolType::kC4IndexerState),
                                                    &base_va, &total, &slot_stride, &slot_num, &unused);
  if (!s.OK()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    s = ipc_func_wrapper_->PdV2GetKvPoolBaseVa(rank, static_cast<uint32_t>(PdV2PoolType::kC4IndexerState), &base_va,
                                               &total, &slot_stride, &slot_num, &unused);
    if (!s.OK()) return s;
  }
  {
    std::lock_guard<std::mutex> lk(kv_va_cache_mu_);
    rank_c4_indexer_va_cache_[rank] = {base_va, slot_stride};
  }
  *out_base_va = base_va;
  *out_slot_stride_bytes = slot_stride;
  KLLM_LOG_DEBUG << "MooncakeEngineConnector::GetC4IndexerStateBufferVa rank=" << rank << " base_va=0x" << std::hex
                 << base_va << std::dec << " slot_stride_bytes=" << slot_stride << " slot_num=" << slot_num;
  return base_va != 0 && slot_stride != 0
             ? Status()
             : Status(RET_RUNTIME_FAILED, "c4-indexer state pool is not registered");
}

void MooncakeEngineConnector::SetIpcFuncWrapper(IpcFuncWrapper* ipc_func_wrapper) {
  ipc_func_wrapper_ = ipc_func_wrapper;
}

Status MooncakeEngineConnector::ReserveCompressorSlot(int rank, uint64_t req_id, int* out_decode_slot_id) {
  if (out_decode_slot_id) *out_decode_slot_id = -1;
  if (ipc_func_wrapper_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "ReserveCompressorSlot: IpcFuncWrapper not bound");
  }

  // Bounded retry on reserve failure. Two different causes share this one error, and the
  // retry only helps with the first.
  //
  // 1. A transient disagreement between the scheduler's in-flight set and the executor's
  //    free-list. The two move at different times: the scheduler drops a request as soon as
  //    it stops it (kRequestExited, or InferRequest destruction), while the executor's
  //    CompressorSlotResource::Free only runs when the matching ScheduleOutput reaches the
  //    preprocess thread one dispatch round later. When several requests finish at once, a
  //    newly admitted request can win that race and find the pool still full. Retrying rides
  //    out that lag instead of failing the request outright.
  // 2. Genuine oversubscription. The scheduler's admission cap (GlobalCacheQueryHook's
  //    max_inflight_reqs_ = 2 * max_batch_size) is sized for the KV block pool and is NOT
  //    clamped to this pool's size, so with a slot pool of max_batch_size * max_pp_batch_num
  //    (CompressorSlotResource::Init) the in-flight set can legitimately exceed the slot
  //    pool when max_pp_batch_num == 1. Retrying cannot conjure a slot in that case; the
  //    spin below just delays the inevitable error. Aligning the two capacities is tracked
  //    as a separate, non-PP change against master — see 1-change-plan.md section G.
  //
  // Either way the failure is loud: after kReserveMaxAttempts the error is returned and the
  // request fails explicitly. Each attempt is a synchronous IPC round-trip and this runs on
  // the PD submit worker, which is allowed to block.
  //
  // Retrying unconditionally is safe: the sole caller reserves only under `any_compressor`
  // (BuildPrefillRequest, derived from the gathered stage topology), so the "no
  // compressor_slot resource registered" variant of the same error cannot normally reach
  // here. If it somehow does, the cost is the bounded spin below before the error surfaces.
  static constexpr int kReserveMaxAttempts = 8;
  static constexpr int kReserveRetryDelayMs = 20;

  Status s;
  for (int attempt = 1; attempt <= kReserveMaxAttempts; ++attempt) {
    int64_t slot = -1;
    s = ipc_func_wrapper_->PdV2ReserveCompressorSlot(rank, req_id, &slot);
    if (s.OK()) {
      if (attempt > 1) {
        KLLM_LOG_INFO << "ReserveCompressorSlot: req " << req_id << " rank " << rank << " succeeded on attempt "
                      << attempt << "/" << kReserveMaxAttempts << " after waiting out the executor-side free lag.";
      }
      if (out_decode_slot_id) *out_decode_slot_id = static_cast<int>(slot);
      return Status();
    }
    if (attempt < kReserveMaxAttempts) {
      KLLM_LOG_WARNING << "ReserveCompressorSlot: req " << req_id << " rank " << rank << " attempt " << attempt << "/"
                       << kReserveMaxAttempts << " failed (" << s.GetMessage()
                       << "); the executor has probably not freed the slots of just-finished requests yet, retrying in "
                       << kReserveRetryDelayMs << "ms";
      std::this_thread::sleep_for(std::chrono::milliseconds(kReserveRetryDelayMs));
    }
  }
  return s;
}

Status MooncakeEngineConnector::ReleaseCompressorSlot(int rank, uint64_t req_id) {
  if (ipc_func_wrapper_ == nullptr) {
    return Status();  // nothing was reserved (pd_v2 wiring absent) — no-op.
  }
  return ipc_func_wrapper_->PdV2ReleaseCompressorSlot(rank, req_id);
}

void MooncakeEngineConnector::SetSnapshotProvider(std::function<PeerHealth()> provider) {
  snapshot_provider_ = std::move(provider);
}

}  // namespace mooncake_backend
}  // namespace pd_v2
}  // namespace ksana_llm
