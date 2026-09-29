/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// L1 golden-coverage test for the PdV2KvDispatcher PP addressing formula.
//
// Everything else in the dispatcher test suite asserts STRUCTURE (how many
// writes, what target VA the first write carries, which failure branch fires).
// That cannot catch the failure mode that shows up as "the model output has a
// large diff but nothing errors": KV bytes that land at the wrong offset, or
// never land at all. Both leave the write count intact.
//
// So this test verifies CONTENT. Each decode PP stage gets a real host buffer
// standing in for its KV pool (base_va = that buffer's address), pre-filled with
// a canary. Each prefill PP node's source blocks are filled with a tag that
// encodes (prefill block index, GLOBAL layer index, byte). After running the
// real dispatcher(s), every byte of every decode pool must satisfy exactly one
// of:
//   * it belongs to a (block, layer) cell this prefill cluster owns → it holds
//     the tag for that cell's global layer, written exactly once, or
//   * it belongs to a prefix-cached block → it still holds the canary, written
//     zero times.
// A layer nobody wrote shows up as leftover canary; a layer written to the wrong
// stage-local offset shows up as a tag mismatch naming both layers; a double
// write shows up in the per-byte write count.
//
// The decode block ids are a PERMUTATION of the prefill block order, so a write
// that indexes the destination with the source's position (or vice versa) also
// fails instead of silently matching.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "cache_manager/block_allocator/block_allocator_manager.h"
#include "executor/executor_request_manager.h"
#include "pd_v2/prefill/pd_v2_kv_dispatcher.h"
#include "pd_v2/public/pd_v2_connector.h"
#include "pd_v2/public/pd_v2_topology_validate.h"
#include "runtime/executor_infer_request.h"
#include "runtime/infer_stage.h"

namespace ksana_llm {
namespace pd_v2 {
namespace {

// ---- Fake block allocator stack: hands out preset host pointers ------------

class FakeBlockAllocator : public BlockAllocatorInterface {
 public:
  explicit FakeBlockAllocator(std::vector<void*> ptrs) : ptrs_(std::move(ptrs)) {}
  Status GetBlockPtrs(const std::vector<int>& blocks, std::vector<void*>& addrs) override {
    addrs.resize(blocks.size(), nullptr);
    for (size_t i = 0; i < blocks.size(); ++i) {
      const int b = blocks[i];
      if (b >= 0 && static_cast<size_t>(b) < ptrs_.size()) addrs[i] = ptrs_[b];
    }
    return Status();
  }
  Status AppendBlockPtrs(const std::vector<int>& blocks, std::vector<void*>& addrs) override {
    return GetBlockPtrs(blocks, addrs);
  }
  void PreAllocateBlocks() override {}
  void Clear() override {}
  Status AllocateBlocks(size_t, std::vector<int>&) override { return Status(); }
  Status FreeBlocks(const std::vector<int>&) override { return Status(); }
  void* GetBlocksBasePtr() override { return nullptr; }
  int GetBlocksBaseId() override { return 0; }
  size_t GetFreeBlockNumber() override { return 0; }
  size_t GetUsedBlockNumber() override { return 0; }

 private:
  std::vector<void*> ptrs_;
};

class FakeBlockGroup : public BlockAllocatorGroupInterface {
 public:
  explicit FakeBlockGroup(std::shared_ptr<BlockAllocatorInterface> dev) : dev_(std::move(dev)) {}
  std::vector<int> GetBlockAllocatorDevices() const override { return {0}; }
  std::shared_ptr<BlockAllocatorInterface> GetHostBlockAllocator() const override { return nullptr; }
  std::shared_ptr<BlockAllocatorInterface> GetDeviceBlockAllocator(int) const override { return dev_; }
  const BlockAllocatorGroupConfig& GetBlockAllocatorGroupConfig() const override { return cfg_; }

 private:
  std::shared_ptr<BlockAllocatorInterface> dev_;
  BlockAllocatorGroupConfig cfg_{};
};

class FakeBlockManager : public BlockAllocatorManager {
 public:
  explicit FakeBlockManager(std::shared_ptr<BlockAllocatorGroupInterface> group)
      : BlockAllocatorManager(/*is_engine=*/false, /*memory_allocator=*/nullptr, /*context=*/nullptr),
        group_(std::move(group)) {}
  std::shared_ptr<BlockAllocatorGroupInterface> GetBlockAllocatorGroup(int) override { return group_; }

 private:
  std::shared_ptr<BlockAllocatorGroupInterface> group_;
};

// ---- Layout model ----------------------------------------------------------

constexpr uint64_t kElem = 16;      // bytes of one layer of one block (uniform mode)
constexpr uint32_t kNumBlocks = 4;  // per request
constexpr uint8_t kCanary = 0xFF;

// Uniform mode: every layer costs kElem bytes, so a scalar element_size describes
// the layout and no per-layer offset table is published (the pre-table wire shape).
// Non-uniform mode: per-layer bytes vary with the GLOBAL layer index, the way
// DeepSeek-V4's do via compress_ratios[global_layer] (0 / 4 / 128 → 0 / 41216 /
// 1024 bytes). No scalar stride exists then; both sides publish a prefix-sum table
// and element_size is 0. The same harness drives both so the addressing code is
// covered in either shape.
bool g_nonuniform_layers = false;

// RAII toggle: the layout functions below are shared by the fake decode cluster,
// the fake prefill node and the verifier, so the mode has to be process-global.
struct NonUniformLayersScope {
  NonUniformLayersScope() { g_nonuniform_layers = true; }
  ~NonUniformLayersScope() { g_nonuniform_layers = false; }
};

// Bytes one global layer occupies inside one block. The non-uniform pattern
// deliberately includes a ZERO-byte layer (compress_ratio == 0 has no KV at all)
// and is keyed on the GLOBAL index so prefill and decode agree layer-by-layer
// even though their local indices differ.
uint64_t LayerBytes(uint32_t global_layer) {
  if (!g_nonuniform_layers) return kElem;
  switch (global_layer % 3) {
    case 0:
      return 0;
    case 1:
      return 8;
    default:
      return 32;
  }
}

// Decode block id that holds prefill block i. A permutation on purpose: the
// dispatcher must index the source by position and the destination by block id.
const std::vector<int> kDecodeBlockIds = {3, 1, 2, 0};

// Never 0xFF, so a canary byte can never be mistaken for real payload.
uint8_t Tag(uint32_t p_block, uint32_t global_layer, uint32_t byte) {
  return static_cast<uint8_t>((p_block * 37u + global_layer * 11u + byte * 3u) % 251u);
}

// One node's owned layers. Local layout is main range first, then nextn —
// the convention both PdV2KvDispatcher::DispatchChunkEnd (source side) and
// decode_local_off (destination side) encode.
struct LayerRange {
  uint32_t lo = 0;
  uint32_t hi = 0;
  uint32_t nextn_lo = 1;  // lo > hi ⇒ no nextn
  uint32_t nextn_hi = 0;
};

uint32_t MainSpan(const LayerRange& r) { return r.hi >= r.lo ? r.hi - r.lo + 1 : 0; }
uint32_t NextnSpan(const LayerRange& r) { return r.nextn_hi >= r.nextn_lo ? r.nextn_hi - r.nextn_lo + 1 : 0; }
uint32_t NodeLayers(const LayerRange& r) { return MainSpan(r) + NextnSpan(r); }

uint32_t GlobalLayerOf(const LayerRange& r, uint32_t local_off) {
  const uint32_t main_n = MainSpan(r);
  return local_off < main_n ? r.lo + local_off : r.nextn_lo + (local_off - main_n);
}

// Prefix-sum byte offsets of one node's layers inside ONE block: size
// NodeLayers + 1, [0] == 0, back() == the node's per-block stride. Exactly the
// table shape DecodeStagePlacementLite::layer_offsets carries.
std::vector<uint64_t> PrefixTable(const LayerRange& r) {
  std::vector<uint64_t> tbl;
  tbl.reserve(NodeLayers(r) + 1);
  uint64_t acc = 0;
  tbl.push_back(0);
  for (uint32_t l = 0; l < NodeLayers(r); ++l) {
    acc += LayerBytes(GlobalLayerOf(r, l));
    tbl.push_back(acc);
  }
  return tbl;
}

struct StageSpec {
  uint32_t stage_idx = 0;
  LayerRange range;
  std::string addr;
};

// ---- Simulated decode cluster: one real buffer per PP stage ----------------

class DecodeCluster {
 public:
  explicit DecodeCluster(const std::vector<StageSpec>& specs) {
    for (const auto& sp : specs) {
      auto pool = std::make_unique<Pool>();
      pool->spec = sp;
      pool->node_layers = NodeLayers(sp.range);
      pool->table = PrefixTable(sp.range);
      pool->block_size = pool->table.back();
      pool->bytes.assign(kNumBlocks * pool->block_size, kCanary);
      pool->writes.assign(pool->bytes.size(), 0);
      pools_.push_back(std::move(pool));
    }
  }

  std::vector<DecodeStagePlacementLite> Stages() const {
    std::vector<DecodeStagePlacementLite> out;
    for (const auto& p : pools_) {
      DecodeStagePlacementLite st;
      st.stage_idx = p->spec.stage_idx;
      st.layer_lo = p->spec.range.lo;
      st.layer_hi = p->spec.range.hi;
      st.nextn_lo = p->spec.range.nextn_lo;
      st.nextn_hi = p->spec.range.nextn_hi;
      st.node_layer_num = p->node_layers;
      st.inference_addr = p->spec.addr;
      st.block_size = p->block_size;
      // Only a non-uniform decode node publishes a table; in uniform mode the
      // wire carries nothing new and the scalar element_size path runs.
      if (g_nonuniform_layers) st.layer_offsets = p->table;
      st.kv_pool_base_va = {reinterpret_cast<uint64_t>(p->bytes.data())};
      out.push_back(std::move(st));
    }
    return out;
  }

  // Performs the write the real transport would perform, and books it so a
  // double write or a write nobody owns is visible afterwards.
  void Apply(const std::string& server, uint64_t target_va, const void* source, size_t length) {
    ++applied_entries;
    for (auto& p : pools_) {
      const uint64_t base = reinterpret_cast<uint64_t>(p->bytes.data());
      if (target_va < base || target_va + length > base + p->bytes.size()) continue;
      const std::string expect_server = p->spec.addr + ".exec.r0";
      if (server != expect_server) {
        errors.push_back("write to stage " + std::to_string(p->spec.stage_idx) + " pool addressed to peer '" + server +
                         "' instead of '" + expect_server + "'");
      }
      const size_t off = static_cast<size_t>(target_va - base);
      std::memcpy(p->bytes.data() + off, source, length);
      for (size_t i = 0; i < length; ++i) ++p->writes[off + i];
      return;
    }
    errors.push_back("write of " + std::to_string(length) + " bytes to peer '" + server +
                     "' target_va=" + std::to_string(target_va) + " falls outside every decode KV pool");
  }

  // Which prefill block index lands in decode block slot `d_block`.
  static int PrefillIndexOfDecodeBlock(uint32_t d_block) {
    for (size_t i = 0; i < kDecodeBlockIds.size(); ++i) {
      if (static_cast<uint32_t>(kDecodeBlockIds[i]) == d_block) return static_cast<int>(i);
    }
    return -1;
  }

  // `cached` leading prefill blocks hit the decode prefix cache and must be left
  // exactly as they were. `owned_layers` is the set of global layers the prefill
  // cluster under test actually owns; a decode layer outside it is expected to
  // still hold the canary (asymmetric P/D splits).
  std::vector<std::string> Verify(uint32_t cached, const std::vector<bool>& owned_layers) const {
    std::vector<std::string> fails(errors);
    for (const auto& p : pools_) {
      for (uint32_t d_block = 0; d_block < kNumBlocks; ++d_block) {
        const int pi = PrefillIndexOfDecodeBlock(d_block);
        if (pi < 0) continue;
        const bool block_written = static_cast<uint32_t>(pi) >= cached;
        for (uint32_t l = 0; l < p->node_layers && fails.size() < 32; ++l) {
          const uint32_t global_l = GlobalLayerOf(p->spec.range, l);
          const bool layer_owned = global_l < owned_layers.size() && owned_layers[global_l];
          const bool expect_payload = block_written && layer_owned;
          const size_t off = static_cast<size_t>(d_block) * p->block_size + static_cast<size_t>(p->table[l]);
          const uint64_t layer_bytes = p->table[l + 1] - p->table[l];
          for (uint32_t j = 0; j < layer_bytes; ++j) {
            const uint8_t got = p->bytes[off + j];
            const uint8_t want = expect_payload ? Tag(static_cast<uint32_t>(pi), global_l, j) : kCanary;
            const uint8_t want_writes = expect_payload ? 1 : 0;
            if (got != want || p->writes[off + j] != want_writes) {
              fails.push_back(Describe(*p, d_block, pi, l, global_l, j, got, want, p->writes[off + j], want_writes));
              break;  // one diagnostic per (block, layer) cell is enough
            }
          }
        }
      }
    }
    return fails;
  }

  std::vector<std::string> errors;
  // RDMA entries the dispatcher submitted. Table addressing must not split a run
  // of consecutive layers into per-layer entries, so this is a regression guard on
  // transfer granularity, not just on correctness.
  size_t applied_entries = 0;

 private:
  struct Pool {
    StageSpec spec;
    uint32_t node_layers = 0;
    std::vector<uint64_t> table;  // per-layer prefix sum inside one block
    uint64_t block_size = 0;
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> writes;
  };

  static std::string Describe(const Pool& p, uint32_t d_block, int pi, uint32_t local_l, uint32_t global_l, uint32_t j,
                              uint8_t got, uint8_t want, uint8_t got_writes, uint8_t want_writes) {
    std::string msg = "stage " + std::to_string(p.spec.stage_idx) + " decode_block=" + std::to_string(d_block) +
                      " (prefill_block=" + std::to_string(pi) + ") stage_local_layer=" + std::to_string(local_l) +
                      " global_layer=" + std::to_string(global_l) + " byte=" + std::to_string(j) +
                      ": got=" + std::to_string(got) + " want=" + std::to_string(want) +
                      " writes=" + std::to_string(got_writes) + " want_writes=" + std::to_string(want_writes);
    if (got == kCanary && want != kCanary) {
      msg += " [layer never written — decode would attend over stale KV]";
    } else if (got != kCanary && want == kCanary) {
      msg += " [layer written that should not have been]";
    } else if (got_writes > want_writes) {
      msg += " [written more than once]";
    } else {
      // Which global layer's tag did we actually receive? Names the off-by-N.
      for (uint32_t cand = 0; cand < 64; ++cand) {
        if (Tag(static_cast<uint32_t>(pi), cand, j) == got) {
          msg += " [holds global_layer=" + std::to_string(cand) + "'s payload]";
          break;
        }
      }
    }
    return msg;
  }

  std::vector<std::unique_ptr<Pool>> pools_;
};

// ---- Connector that actually performs the write ----------------------------

class ApplyingConnector : public PdV2ConnectorInterface {
 public:
  ApplyingConnector(DecodeCluster* cluster, size_t local_block_size, size_t local_num_layers,
                    std::vector<uint64_t> local_table)
      : cluster_(cluster),
        local_block_size_(local_block_size),
        local_num_layers_(local_num_layers),
        local_table_(std::move(local_table)) {}

  Status Initialize(const PdV2ConnectorConfig&) override { return Status(); }
  Status Shutdown() override { return Status(); }
  Status RegisterKvPool(void*, size_t, size_t, size_t, size_t) override { return Status(); }
  Status GetKvBufferVa(int, uint64_t*, uint64_t*) override { return Status(); }
  bool CanAccept(uint64_t, uint32_t) override { return true; }
  Status SubmitPrefillRequest(uint64_t, const std::vector<int>&, const std::vector<int>&, const SamplingConfigWire&,
                              const DecodeTopologyLite&, PdRequestCompleteCb, void*) override {
    return Status();
  }
  Status Release(uint64_t) override { return Status(); }
  void RegisterIncomingHook(PdIncomingReqCb, void*) override {}
  Status SendPrefillComplete(const std::string&, uint64_t, PdCompleteStatus, const std::vector<int>&, const PeerHealth&,
                             const PdPrefillMetrics&) override {
    return Status();
  }

  // This prefill node's own pool shape — the dispatcher divides it to get
  // element_size, so it must describe the NODE's slice, not the whole model.
  bool GetLocalKvPoolShape(uint64_t* base, uint64_t* total, size_t* block_size, size_t* num_blocks,
                           size_t* num_layers) const override {
    if (base) *base = 0;
    if (total) *total = local_block_size_ * kNumBlocks;
    if (block_size) *block_size = local_block_size_;
    if (num_blocks) *num_blocks = kNumBlocks;
    if (num_layers) *num_layers = local_num_layers_;
    return true;
  }

  // This prefill node's own per-layer table. Absent in uniform mode, mirroring a
  // model whose cache layout publishes none.
  bool GetLocalKvLayerOffsets(std::vector<uint64_t>* out) const override {
    if (!g_nonuniform_layers || local_table_.empty()) return false;
    if (out) *out = local_table_;
    return true;
  }

  Status SubmitWriteBatchAsyncForRequest(const std::string& target_server_name,
                                         const std::vector<KvWriteEntry>& entries, uint64_t /*req_id*/,
                                         uint64_t* out_batch_id) override {
    for (const auto& e : entries) {
      cluster_->Apply(target_server_name, e.target_va, e.source, e.length);
    }
    if (out_batch_id) *out_batch_id = ++next_batch_;
    return Status();
  }

 private:
  DecodeCluster* cluster_ = nullptr;
  size_t local_block_size_ = 0;
  size_t local_num_layers_ = 0;
  std::vector<uint64_t> local_table_;
  uint64_t next_batch_ = 0;
};

// ---- One prefill PP node: source buffer + request -------------------------

struct PrefillNode {
  LayerRange range;
  uint32_t node_layers = 0;
  std::vector<uint64_t> table;  // per-layer prefix sum inside one block
  uint64_t block_size = 0;      // == table.back()
  std::vector<uint8_t> src;     // kNumBlocks * block_size
  std::vector<void*> block_ptrs;
};

std::unique_ptr<PrefillNode> MakePrefillNode(const LayerRange& range) {
  auto node = std::make_unique<PrefillNode>();
  node->range = range;
  node->node_layers = NodeLayers(range);
  node->table = PrefixTable(range);
  node->block_size = node->table.back();
  node->src.assign(kNumBlocks * node->block_size, 0);
  for (uint32_t b = 0; b < kNumBlocks; ++b) {
    const size_t block_off = static_cast<size_t>(b) * node->block_size;
    for (uint32_t l = 0; l < node->node_layers; ++l) {
      const uint32_t global_l = GlobalLayerOf(range, l);
      const size_t off = block_off + static_cast<size_t>(node->table[l]);
      const uint64_t layer_bytes = node->table[l + 1] - node->table[l];
      for (uint32_t j = 0; j < layer_bytes; ++j) {
        node->src[off + j] = Tag(b, global_l, j);
      }
    }
    node->block_ptrs.push_back(node->src.data() + block_off);
  }
  return node;
}

std::shared_ptr<ExecutorInferRequest> MakeReq(const PrefillNode& node, const std::vector<DecodeStagePlacementLite>& st,
                                              uint32_t cached) {
  auto dev = std::make_shared<FakeBlockAllocator>(node.block_ptrs);
  auto group = std::make_shared<FakeBlockGroup>(dev);
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = 11;
  req->infer_stage = InferStage::kContext;
  req->step = 0;
  req->is_last_prefill_step = true;
  req->attn_dp_group_id = 0;
  req->kv_cache_blocks.clear();
  for (uint32_t b = 0; b < kNumBlocks; ++b) req->kv_cache_blocks.push_back(static_cast<int>(b));
  req->block_allocator_manager = std::make_shared<FakeBlockManager>(group);

  DecodeTopologyLite topo;
  topo.attn_tp_decode = 1;
  topo.attn_dp_group_id = 0;
  // A table-carrying sender zeroes element_size (every element_size consumer is
  // `!= 0`-guarded, so this disables the legacy uniform-stride path wholesale).
  topo.element_size = g_nonuniform_layers ? 0 : kElem;
  topo.kv_block_ids = kDecodeBlockIds;
  topo.cached_block_count = cached;
  topo.stages = st;
  req->pd_v2_decode_topology = std::move(topo);
  return req;
}

// Runs the real dispatcher once per prefill PP node against one simulated
// decode cluster, then verifies every byte. Returns the (possibly empty) list of
// content violations.
//
// `mutate` may corrupt the advertised topology after the cluster built it (to
// exercise the dispatcher's fail-closed paths); `expect_unwritten` then lists
// the global layers that must consequently stay at the canary.
using StageMutator = std::function<void(std::vector<DecodeStagePlacementLite>*)>;

std::vector<std::string> RunAndVerify(const std::vector<LayerRange>& prefill_nodes,
                                      const std::vector<StageSpec>& decode_stages, uint32_t cached, uint32_t chunk_size,
                                      const StageMutator& mutate = nullptr,
                                      const std::vector<uint32_t>& expect_unwritten = {},
                                      size_t* out_entries = nullptr) {
  DecodeCluster cluster(decode_stages);
  std::vector<DecodeStagePlacementLite> stages = cluster.Stages();
  if (mutate) mutate(&stages);

  uint32_t max_layer = 0;
  for (const auto& r : prefill_nodes) {
    for (const auto& sp : decode_stages) {
      max_layer = std::max({max_layer, r.hi, NextnSpan(r) ? r.nextn_hi : r.hi, sp.range.hi,
                            NextnSpan(sp.range) ? sp.range.nextn_hi : sp.range.hi});
    }
  }
  std::vector<bool> owned(max_layer + 1, false);
  for (const auto& r : prefill_nodes) {
    for (uint32_t l = 0; l < NodeLayers(r); ++l) owned[GlobalLayerOf(r, l)] = true;
  }
  for (uint32_t l : expect_unwritten) {
    if (l < owned.size()) owned[l] = false;
  }

  std::vector<std::unique_ptr<PrefillNode>> nodes;
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs;
  std::vector<std::unique_ptr<ApplyingConnector>> conns;
  std::vector<std::unique_ptr<ExecutorRequestManager>> rms;
  std::vector<std::unique_ptr<PdV2KvDispatcher>> disps;

  for (size_t n = 0; n < prefill_nodes.size(); ++n) {
    const LayerRange& range = prefill_nodes[n];
    nodes.push_back(MakePrefillNode(range));
    const PrefillNode& node = *nodes.back();
    reqs.push_back(MakeReq(node, stages, cached));
    conns.push_back(std::make_unique<ApplyingConnector>(&cluster, node.block_size, node.node_layers, node.table));
    rms.push_back(std::make_unique<ExecutorRequestManager>());

    PdV2KvDispatcher::Deps d;
    d.connector = conns.back().get();
    d.request_manager = rms.back().get();
    d.transfer_layer_chunk_size = chunk_size;
    d.num_layers = node.node_layers;
    d.pf_lower_layer_idx = range.lo;
    d.pf_upper_layer_idx = range.hi;
    d.pf_nextn_lo = range.nextn_lo;
    d.pf_nextn_hi = range.nextn_hi;
    d.pf_pp_rank = static_cast<uint32_t>(n);
    d.pf_pp_world_size = static_cast<uint32_t>(prefill_nodes.size());
    d.prefill_tp = 1;
    d.prefill_attn_tp_per_dp = 1;
    disps.push_back(std::make_unique<PdV2KvDispatcher>(d));

    const uint64_t epoch = 100 + n;
    disps.back()->CaptureEpochReqs(epoch, {reqs.back()});
    // Real inference reports EVERY node-local layer; the dispatcher decides
    // which of them are chunk ends.
    for (uint32_t l = 0; l < node.node_layers; ++l) {
      disps.back()->OnLayerComplete(/*rank=*/0, epoch, static_cast<int>(l));
    }
    if (!disps.back()->WaitUntilIdleForTest()) {
      return {"dispatcher for prefill node " + std::to_string(n) + " did not drain"};
    }
  }
  if (out_entries) *out_entries = cluster.applied_entries;
  return cluster.Verify(cached, owned);
}

std::string Join(const std::vector<std::string>& v) {
  std::string out;
  for (const auto& s : v) out += "\n  " + s;
  return out;
}

// Decode split used by most cases: 9 layers over 3 PP stages.
std::vector<StageSpec> ThreeDecodeStages() {
  return {{0, LayerRange{0, 2}, "d0"}, {1, LayerRange{3, 5}, "d1"}, {2, LayerRange{6, 8}, "d2"}};
}

// The degenerate non-PP shape: one decode node owning the whole model. This is
// what production actually runs today, and what the PP refactor has to keep
// byte-identical to the pre-PP formula
//   target = base_va + block_id * local_block_size + chunk_start * element_size.
std::vector<StageSpec> OneDecodeStage() { return {{0, LayerRange{0, 8}, "d0"}}; }

constexpr uint32_t kChunkSizes[] = {0, 1, 2, 4};  // 0 = one transfer at the final layer

}  // namespace

// Single prefill node owning the whole model, decode split over 3 PP stages.
// The baseline the other cases vary from.
TEST(PdV2KvDispatcherPpLayout, SinglePrefillNodeToThreeDecodeStages) {
  for (uint32_t chunk : kChunkSizes) {
    const auto fails = RunAndVerify({LayerRange{0, 8}}, ThreeDecodeStages(), /*cached=*/0, chunk);
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

// Prefill PP=2 with boundaries that do NOT line up with the decode PP=3
// boundaries: prefill node 0 owns [0,3], so its local layer 3 is decode stage
// 1's local layer 0. Every chunk that straddles a decode boundary has to be cut
// and re-based per stage.
TEST(PdV2KvDispatcherPpLayout, MisalignedPrefillAndDecodeSplits) {
  for (uint32_t chunk : kChunkSizes) {
    const auto fails = RunAndVerify({LayerRange{0, 3}, LayerRange{4, 8}}, ThreeDecodeStages(), /*cached=*/0, chunk);
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

// Prefill PP=3 aligned 1:1 with decode PP=3: each prefill node writes to exactly
// one decode stage and must not touch the other two.
TEST(PdV2KvDispatcherPpLayout, AlignedThreeByThreeSplit) {
  for (uint32_t chunk : kChunkSizes) {
    const auto fails =
        RunAndVerify({LayerRange{0, 2}, LayerRange{3, 5}, LayerRange{6, 8}}, ThreeDecodeStages(), /*cached=*/0, chunk);
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

// Prefill PP=4 over 9 layers (uneven: 3/2/2/2) against decode PP=3.
TEST(PdV2KvDispatcherPpLayout, UnevenPrefillSplitOverThreeDecodeStages) {
  for (uint32_t chunk : kChunkSizes) {
    const auto fails = RunAndVerify({LayerRange{0, 2}, LayerRange{3, 4}, LayerRange{5, 6}, LayerRange{7, 8}},
                                    ThreeDecodeStages(), /*cached=*/0, chunk);
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

// Prefix cache: the leading `cached` prefill blocks are already valid on decode.
// They must keep their canary in EVERY stage — a stage that skips the wrong
// blocks overwrites KV another request is decoding from.
TEST(PdV2KvDispatcherPpLayout, PrefixCachedBlocksAreNeverTouched) {
  for (uint32_t cached = 1; cached < kNumBlocks; ++cached) {
    for (uint32_t chunk : kChunkSizes) {
      const auto fails = RunAndVerify({LayerRange{0, 3}, LayerRange{4, 8}}, ThreeDecodeStages(), cached, chunk);
      EXPECT_TRUE(fails.empty()) << "cached=" << cached << " chunk_size=" << chunk << Join(fails);
    }
  }
}

// Full prefix hit: nothing to write at all, and nothing may be written.
TEST(PdV2KvDispatcherPpLayout, FullPrefixHitWritesNothing) {
  const auto fails = RunAndVerify({LayerRange{0, 8}}, ThreeDecodeStages(), /*cached=*/kNumBlocks, /*chunk_size=*/1);
  EXPECT_TRUE(fails.empty()) << Join(fails);
}

// MTP/nextn: global layer 9 is a nextn layer living after the main layers in
// both the prefill node's and the last decode stage's block layout, so its
// stage-local offset is main_span + 0, not 9 - layer_lo.
TEST(PdV2KvDispatcherPpLayout, NextnLayerLandsAfterTheMainLayers) {
  std::vector<StageSpec> stages = ThreeDecodeStages();
  stages[2].range.nextn_lo = 9;
  stages[2].range.nextn_hi = 9;

  LayerRange p{0, 8};
  p.nextn_lo = 9;
  p.nextn_hi = 9;

  for (uint32_t chunk : kChunkSizes) {
    const auto fails = RunAndVerify({p}, stages, /*cached=*/0, chunk);
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

// Asymmetric cluster: prefill owns only [0,5], so decode stage 2 ([6,8]) must be
// left untouched rather than receiving prefill's layers at a shifted offset.
TEST(PdV2KvDispatcherPpLayout, LayersNoPrefillNodeOwnsStayUnwritten) {
  for (uint32_t chunk : kChunkSizes) {
    const auto fails = RunAndVerify({LayerRange{0, 2}, LayerRange{3, 5}}, ThreeDecodeStages(), /*cached=*/0, chunk);
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

// The simulated decode topology must itself satisfy the L0 structural
// invariants — otherwise a green L1 run would only prove the dispatcher agrees
// with an impossible topology.
TEST(PdV2KvDispatcherPpLayout, SimulatedTopologyPassesL0Validation) {
  std::vector<StageSpec> specs = ThreeDecodeStages();
  specs[2].range.nextn_lo = 9;
  specs[2].range.nextn_hi = 9;
  DecodeCluster cluster(specs);

  DecodeTopologyLite topo;
  topo.element_size = kElem;
  topo.stages = cluster.Stages();
  std::string err;
  EXPECT_TRUE(ValidateDecodeTopologyLayerPlacement(topo, &err)) << err;
}

// A stage whose advertised per-block stride is 0 (Decode's GetLocalKvPoolShape
// failed at topology-sync time) would make `block_id * block_size` vanish and
// stack every block's KV onto block 0 of that pool — silent, total corruption of
// that stage's layers for every request. The dispatcher must drop the stage
// instead, leaving its pool untouched.
TEST(PdV2KvDispatcherPpLayout, ZeroBlockSizeStageIsDroppedNotStackedOnBlockZero) {
  for (uint32_t chunk : kChunkSizes) {
    const auto fails = RunAndVerify({LayerRange{0, 8}}, ThreeDecodeStages(), /*cached=*/0, chunk,
                                    [](std::vector<DecodeStagePlacementLite>* s) { (*s)[1].block_size = 0; },
                                    /*expect_unwritten=*/{3, 4, 5});
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

// Same fail-closed requirement for a zero base VA (Decode advertised it after
// GetKvBufferVa exhausted its retries): writing there targets remote VA 0.
TEST(PdV2KvDispatcherPpLayout, ZeroBaseVaStageIsDropped) {
  for (uint32_t chunk : kChunkSizes) {
    const auto fails = RunAndVerify({LayerRange{0, 8}}, ThreeDecodeStages(), /*cached=*/0, chunk,
                                    [](std::vector<DecodeStagePlacementLite>* s) { (*s)[0].kv_pool_base_va = {0}; },
                                    /*expect_unwritten=*/{0, 1, 2});
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

// ---- The non-PP shape actually running in production -----------------------
// One prefill node, one decode node, both owning the whole model. Everything
// above varies the PP split; these two pin the degenerate case the PP refactor
// must not have disturbed.

TEST(PdV2KvDispatcherPpLayout, SingleDecodeStageWholeModel) {
  for (uint32_t chunk : kChunkSizes) {
    const auto fails = RunAndVerify({LayerRange{0, 8}}, OneDecodeStage(), /*cached=*/0, chunk);
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

TEST(PdV2KvDispatcherPpLayout, SingleDecodeStageWithPrefixCache) {
  for (uint32_t cached = 1; cached < kNumBlocks; ++cached) {
    for (uint32_t chunk : kChunkSizes) {
      const auto fails = RunAndVerify({LayerRange{0, 8}}, OneDecodeStage(), cached, chunk);
      EXPECT_TRUE(fails.empty()) << "cached=" << cached << " chunk_size=" << chunk << Join(fails);
    }
  }
}

// ---- Non-uniform per-layer KV size (the DeepSeek-V4 shape) -----------------
// Every case above runs with a uniform per-layer size, where a scalar
// element_size happens to describe the layout. DeepSeek-V4's per-layer KV size
// follows compress_ratios[global_layer] (0 / 4 / 128 → 0 / 41216 / 1024 bytes),
// so no scalar stride exists and the layers 0..N of one stage are NOT evenly
// spaced. These cases re-run the same scenarios with per-layer sizes keyed on the
// global layer index and both sides publishing a prefix-sum table; a dispatcher
// still multiplying a stride lands every layer but the first at the wrong offset,
// which the byte-level verifier reports naming both layers.

TEST(PdV2KvDispatcherPpLayout, NonUniformSinglePrefillNodeToThreeDecodeStages) {
  NonUniformLayersScope nonuniform;
  for (uint32_t chunk : kChunkSizes) {
    const auto fails = RunAndVerify({LayerRange{0, 8}}, ThreeDecodeStages(), /*cached=*/0, chunk);
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

// The case the uniform stride cannot express at all: prefill and decode split the
// layers differently, so their local index → byte offset maps differ per layer.
TEST(PdV2KvDispatcherPpLayout, NonUniformMisalignedPrefillAndDecodeSplits) {
  NonUniformLayersScope nonuniform;
  for (uint32_t chunk : kChunkSizes) {
    const auto fails = RunAndVerify({LayerRange{0, 3}, LayerRange{4, 8}}, ThreeDecodeStages(), /*cached=*/0, chunk);
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

TEST(PdV2KvDispatcherPpLayout, NonUniformNextnLayerLandsAfterTheMainLayers) {
  NonUniformLayersScope nonuniform;
  std::vector<StageSpec> stages = ThreeDecodeStages();
  stages[2].range.nextn_lo = 9;
  stages[2].range.nextn_hi = 9;

  LayerRange p{0, 8};
  p.nextn_lo = 9;
  p.nextn_hi = 9;

  for (uint32_t chunk : kChunkSizes) {
    const auto fails = RunAndVerify({p}, stages, /*cached=*/0, chunk);
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

TEST(PdV2KvDispatcherPpLayout, NonUniformSingleDecodeStageWithPrefixCache) {
  NonUniformLayersScope nonuniform;
  for (uint32_t cached = 1; cached < kNumBlocks; ++cached) {
    for (uint32_t chunk : kChunkSizes) {
      const auto fails = RunAndVerify({LayerRange{0, 8}}, OneDecodeStage(), cached, chunk);
      EXPECT_TRUE(fails.empty()) << "cached=" << cached << " chunk_size=" << chunk << Join(fails);
    }
  }
}

// Table addressing must not shrink the transfer granularity: layers sit
// contiguously inside a block on both sides, so a run of consecutive layers is
// still ONE byte range and costs ONE RDMA entry — the same count the uniform
// stride produced. Measured with chunk_size 0 (whole node per transfer), where
// every emitted range spans a full stage and no range is empty.
TEST(PdV2KvDispatcherPpLayout, NonUniformKeepsOneEntryPerContiguousLayerRun) {
  size_t uniform_entries = 0;
  {
    const auto fails = RunAndVerify({LayerRange{0, 8}}, ThreeDecodeStages(), /*cached=*/0, /*chunk_size=*/0, nullptr,
                                    {}, &uniform_entries);
    ASSERT_TRUE(fails.empty()) << Join(fails);
  }
  size_t table_entries = 0;
  {
    NonUniformLayersScope nonuniform;
    const auto fails = RunAndVerify({LayerRange{0, 8}}, ThreeDecodeStages(), /*cached=*/0, /*chunk_size=*/0, nullptr,
                                    {}, &table_entries);
    ASSERT_TRUE(fails.empty()) << Join(fails);
  }
  EXPECT_GT(uniform_entries, 0u);
  EXPECT_EQ(table_entries, uniform_entries);
}

// One side non-uniform, the other not: no single addressing scheme is valid for
// both, and using the uniform stride would misplace every layer of that stage.
// The dispatcher must drop the stage (leaving it at the canary) rather than write.
TEST(PdV2KvDispatcherPpLayout, StageWithoutATableIsDroppedWhenThisNodeHasOne) {
  NonUniformLayersScope nonuniform;
  for (uint32_t chunk : kChunkSizes) {
    const auto fails = RunAndVerify({LayerRange{0, 8}}, ThreeDecodeStages(), /*cached=*/0, chunk,
                                    [](std::vector<DecodeStagePlacementLite>* s) { (*s)[1].layer_offsets.clear(); },
                                    /*expect_unwritten=*/{3, 4, 5});
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

// A peer whose table disagrees with ours on how many bytes a global layer spans
// means the two nodes are running different model configs. Writing anyway would
// truncate or overrun the peer's layer, so the stage is dropped.
TEST(PdV2KvDispatcherPpLayout, StageWithMismatchedLayerLengthIsDropped) {
  NonUniformLayersScope nonuniform;
  for (uint32_t chunk : kChunkSizes) {
    const auto fails = RunAndVerify({LayerRange{0, 8}}, ThreeDecodeStages(), /*cached=*/0, chunk,
                                    [](std::vector<DecodeStagePlacementLite>* s) {
                                      // Double every offset: still monotonic and still starting at 0, but
                                      // every layer now claims twice the bytes this node has for it, so
                                      // every emitted range mismatches regardless of the chunk split.
                                      for (auto& v : (*s)[1].layer_offsets) v *= 2;
                                    },
                                    /*expect_unwritten=*/{3, 4, 5});
    EXPECT_TRUE(fails.empty()) << "chunk_size=" << chunk << Join(fails);
  }
}

// ---- L0 validation of the table itself -------------------------------------

TEST(PdV2DecodeTopologyValidate, NonUniformTableTopologyPasses) {
  NonUniformLayersScope nonuniform;
  DecodeCluster cluster(ThreeDecodeStages());
  DecodeTopologyLite topo;
  topo.element_size = 0;  // table-carrying sender
  topo.stages = cluster.Stages();
  std::string err;
  EXPECT_TRUE(ValidateDecodeTopologyLayerPlacement(topo, &err)) << err;
}

TEST(PdV2DecodeTopologyValidate, TableRejectedOnWrongEntryCount) {
  NonUniformLayersScope nonuniform;
  DecodeCluster cluster(ThreeDecodeStages());
  DecodeTopologyLite topo;
  topo.stages = cluster.Stages();
  topo.stages[0].layer_offsets.pop_back();
  std::string err;
  EXPECT_FALSE(ValidateDecodeTopologyLayerPlacement(topo, &err));
  EXPECT_NE(err.find("layer_offsets"), std::string::npos) << err;
}

TEST(PdV2DecodeTopologyValidate, TableRejectedWhenNotStartingAtZero) {
  NonUniformLayersScope nonuniform;
  DecodeCluster cluster(ThreeDecodeStages());
  DecodeTopologyLite topo;
  topo.stages = cluster.Stages();
  topo.stages[1].layer_offsets.front() = 8;
  std::string err;
  EXPECT_FALSE(ValidateDecodeTopologyLayerPlacement(topo, &err));
  EXPECT_NE(err.find("does not start at 0"), std::string::npos) << err;
}

TEST(PdV2DecodeTopologyValidate, TableRejectedWhenNotMonotonic) {
  NonUniformLayersScope nonuniform;
  DecodeCluster cluster(ThreeDecodeStages());
  DecodeTopologyLite topo;
  topo.stages = cluster.Stages();
  auto& t = topo.stages[2].layer_offsets;
  ASSERT_GE(t.size(), 3u);
  t[1] = t[2] + 1;  // goes backwards at index 2
  std::string err;
  EXPECT_FALSE(ValidateDecodeTopologyLayerPlacement(topo, &err));
  EXPECT_NE(err.find("not monotonic"), std::string::npos) << err;
}

TEST(PdV2DecodeTopologyValidate, TableRejectedWhenTotalDisagreesWithBlockSize) {
  NonUniformLayersScope nonuniform;
  DecodeCluster cluster(ThreeDecodeStages());
  DecodeTopologyLite topo;
  topo.stages = cluster.Stages();
  topo.stages[0].block_size += 8;  // stride no longer matches the table total
  std::string err;
  EXPECT_FALSE(ValidateDecodeTopologyLayerPlacement(topo, &err));
  EXPECT_NE(err.find("per-block stride"), std::string::npos) << err;
}

// An empty table must leave the legacy scalar path untouched, including its own
// block_size-vs-element_size checks (a pre-table peer keeps validating as before).
TEST(PdV2DecodeTopologyValidate, EmptyTableKeepsLegacyElementSizeChecks) {
  DecodeCluster cluster(ThreeDecodeStages());
  DecodeTopologyLite topo;
  topo.element_size = kElem;
  topo.stages = cluster.Stages();
  for (const auto& st : topo.stages) ASSERT_TRUE(st.layer_offsets.empty());
  std::string err;
  EXPECT_TRUE(ValidateDecodeTopologyLayerPlacement(topo, &err)) << err;

  topo.stages[0].block_size += 1;  // no longer a whole number of layers
  EXPECT_FALSE(ValidateDecodeTopologyLayerPlacement(topo, &err));
}

}  // namespace pd_v2
}  // namespace ksana_llm
