/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "pd_v2/decode/peer_selector.h"

#include <algorithm>
#include <unordered_map>
#include <vector>

namespace ksana_llm {
namespace pd_v2 {

PeerSelector::PeerSelector(SelectorPolicy policy) : policy_(policy) {}

void PeerSelector::RegisterPeer(uint64_t segment_id, std::string server_name) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = peers_.find(segment_id);
  if (it == peers_.end()) {
    PeerHealth h;
    h.segment_id = segment_id;
    h.server_name = std::move(server_name);
    h.healthy = false;  // not selectable until first snapshot arrives
    peers_.emplace(segment_id, std::move(h));
  } else {
    it->second.server_name = std::move(server_name);
  }
}

void PeerSelector::UnregisterPeer(uint64_t segment_id) {
  std::lock_guard<std::mutex> lk(mu_);
  peers_.erase(segment_id);
}

void PeerSelector::UpdateSnapshot(uint64_t segment_id, const PeerHealth& health) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = peers_.find(segment_id);
  if (it == peers_.end()) {
    // Fallback: maybe the local seg_id rotated under the same server_name
    // (S3 path: epoch change → closeSegment + openSegment → new seg_id).
    // Look up by server_name to update in place under the new key.
    if (!health.server_name.empty()) {
      for (auto sit = peers_.begin(); sit != peers_.end(); ++sit) {
        if (sit->second.server_name == health.server_name) {
          peers_.erase(sit);
          break;
        }
      }
    }
    PeerHealth h = health;
    h.segment_id = segment_id;
    peers_.emplace(segment_id, std::move(h));
    return;
  }
  // server_name is informational and may not be set on the snapshot
  // (e.g. periodic pushes are keyed by segment_id only); preserve the
  // existing name if the snapshot leaves it empty.
  std::string preserved_name = it->second.server_name;
  it->second = health;
  it->second.segment_id = segment_id;  // wire-supplied segment_id wins on collision
  if (it->second.server_name.empty()) {
    it->second.server_name = std::move(preserved_name);
  }
}

std::optional<uint64_t> PeerSelector::SegmentIdByName(const std::string& server_name) const {
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto& kv : peers_) {
    if (kv.second.server_name == server_name) return kv.first;
  }
  return std::nullopt;
}

std::optional<PeerHealth> PeerSelector::GetSnapshot(uint64_t segment_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = peers_.find(segment_id);
  if (it == peers_.end()) return std::nullopt;
  return it->second;
}

namespace {

uint64_t GroupKey(const PeerHealth& h) {
  if (h.pp_world_size <= 1) return h.segment_id;
  return h.pp_group_id;
}

bool GroupIsHealthy(const std::vector<const PeerHealth*>& members) {
  if (members.empty()) return false;
  const uint32_t expected = members[0]->pp_world_size;
  bool has_entry = false;
  for (const auto* m : members) {
    if (!m->healthy) return false;
    if (expected > 1 && m->pp_world_size != expected) return false;
    if (m->pp_stage_idx == 0) has_entry = true;
  }
  // A PP-prefill group is selectable once its entry (stage 0) is present and
  // healthy. Decode only ever receives the entry's snapshot — PP workers
  // (stage>0) run their connector heartbeat inside the chief-only engine block
  // and never broadcast to Decode, so requiring all pp_world_size stages to be
  // registered here would never be satisfiable and Decode would report "no
  // healthy peer". The entry represents the whole prefill PP group: Decode
  // routes KV to the entry's HostStagePool partition and Prefill fans out to
  // its own stages over NCCL internally. Requiring a stage-0 member (rather
  // than accepting any lone member) guards against routing to a stray
  // worker-only registration.
  if (expected > 1 && !has_entry) return false;
  return true;
}

const PeerHealth* GroupMaster(const std::vector<const PeerHealth*>& members) {
  const PeerHealth* master = members[0];
  for (const auto* m : members) {
    if (m->pp_stage_idx == 0) return m;
    if (m->pp_stage_idx < master->pp_stage_idx) master = m;
  }
  return master;
}

}  // namespace

size_t PeerSelector::HealthyPeerCount() const {
  std::lock_guard<std::mutex> lk(mu_);
  std::unordered_map<uint64_t, std::vector<const PeerHealth*>> groups;
  for (const auto& kv : peers_) {
    groups[GroupKey(kv.second)].push_back(&kv.second);
  }
  size_t n = 0;
  for (const auto& g : groups) {
    if (GroupIsHealthy(g.second)) ++n;
  }
  return n;
}

size_t PeerSelector::RegisteredPeerCount() const {
  std::lock_guard<std::mutex> lk(mu_);
  return peers_.size();
}

std::vector<uint64_t> PeerSelector::HealthyPeers() const {
  std::lock_guard<std::mutex> lk(mu_);
  std::unordered_map<uint64_t, std::vector<const PeerHealth*>> groups;
  for (const auto& kv : peers_) {
    groups[GroupKey(kv.second)].push_back(&kv.second);
  }
  std::vector<uint64_t> out;
  for (const auto& g : groups) {
    if (!GroupIsHealthy(g.second)) continue;
    out.push_back(GroupMaster(g.second)->segment_id);
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::optional<uint64_t> PeerSelector::Select() {
  std::lock_guard<std::mutex> lk(mu_);
  if (peers_.empty()) {
    return std::nullopt;
  }

  std::unordered_map<uint64_t, std::vector<const PeerHealth*>> groups;
  for (const auto& kv : peers_) {
    groups[GroupKey(kv.second)].push_back(&kv.second);
  }
  std::vector<const PeerHealth*> masters;
  for (const auto& g : groups) {
    if (!GroupIsHealthy(g.second)) continue;
    masters.push_back(GroupMaster(g.second));
  }
  if (masters.empty()) {
    return std::nullopt;
  }

  switch (policy_) {
    case SelectorPolicy::kLinUCB:
    case SelectorPolicy::kRoundRobin:
      break;
  }

  std::sort(masters.begin(), masters.end(),
            [](const PeerHealth* a, const PeerHealth* b) { return a->segment_id < b->segment_id; });
  uint64_t idx = rr_cursor_.fetch_add(1, std::memory_order_relaxed) % masters.size();
  return masters[idx]->segment_id;
}

}  // namespace pd_v2
}  // namespace ksana_llm
