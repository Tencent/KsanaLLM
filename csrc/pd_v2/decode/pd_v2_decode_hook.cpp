/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "pd_v2/decode/pd_v2_decode_hook.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "configure/environment.h"
#include "pd_v2/decode/local_load.h"
#include "pd_v2/public/pd_v2_model_traits.h"
#include "profiler/timer.h"
#include "runtime/infer_request.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace pd_v2 {

PdV2DecodeHook::PdV2DecodeHook(std::shared_ptr<PdV2ConnectorInterface> connector, int hook_idx,
                               int local_complete_threshold, SelectorPolicy selector_policy,
                               std::function<ScheduleLoadStat()> load_stat_fn)
    : connector_(std::move(connector)),
      hook_idx_(hook_idx),
      local_complete_threshold_(local_complete_threshold),
      selector_policy_(selector_policy),
      load_stat_fn_(std::move(load_stat_fn)) {
  KLLM_CHECK(connector_ != nullptr);
}

void PdV2DecodeHook::SetAsyncTaskFinishedCallback(AsyncTaskFinishedCallback callback) {
  async_callback_ = std::move(callback);
}

size_t PdV2DecodeHook::PendingCountForTest() const {
  std::lock_guard<std::mutex> lk(mu_);
  return completion_results_.size();
}

size_t PdV2DecodeHook::LocalDraftStepNum() const {
  // Draft tokens this node verifies per decode step. Only mtp_step_num counts: Prefill reads its
  // drafts from draft_tokens.mtp (InferRequest::UpdateAfterInflightTaskFinished) and the hook
  // writes them back into draft_tokens.mtp, which is the MTP / DSpark slot. EAGLE3 consumes
  // draft_tokens.spec instead, so counting eagle3_step_num here could only inflate
  // remaining.draft_token_num past what EAGLE3 actually verifies. Carrying EAGLE3 drafts across
  // the PD boundary needs the .spec slot on both sides and is not part of this feature.
  return SchedulerConfig().mtp_step_num;
}

const BatchSchedulerConfig& PdV2DecodeHook::SchedulerConfig() const {
  std::call_once(batch_scheduler_config_once_, [this] {
    // The engine reads this same config at startup (inference_engine.cpp) and the getter only
    // copies a parsed member, so a failure here is a broken process, not a recoverable state.
    // Fail instead of degrading: silently dropping max_token_len and the drafts would let the
    // hook keep serving with limits that no longer match the deployment.
    const Status status = Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_scheduler_config_);
    KLLM_CHECK_WITH_INFO(status.OK(), "PdV2DecodeHook: failed to read BatchSchedulerConfig: " + status.GetMessage());
  });
  return batch_scheduler_config_;
}

SamplingConfigWire PdV2DecodeHook::MakeWireSamplingConfig(const SamplingConfig& sc) {
  SamplingConfigWire wire;
  wire.topk = sc.topk;
  wire.topp = sc.topp;
  wire.temperature = sc.temperature;
  wire.repetition_penalty = sc.repetition_penalty;
  // Prefill produces exactly one sampled token. MTP / DSpark drafts are not
  // sampled tokens: they come back separately (PdPrefillMetrics::draft_tokens)
  // and Decode verifies them. ptp_token_num only sizes PTP placeholders, so it
  // must not raise max_new_tokens either: extra tokens sampled on Prefill would
  // be real output, and placeholders carry nothing Decode cannot regenerate.
  wire.max_new_tokens = 1;
  wire.stop_token_ids.assign(sc.stop_token_ids.begin(), sc.stop_token_ids.end());
  wire.stop_strings = sc.stop_strings;
  wire.ignore_eos = sc.ignore_eos;
  wire.json_schema = sc.json_schema;
  wire.regex = sc.regex;
  wire.grammar = sc.grammar;
  wire.structural_tag = sc.structural_tag;
  wire.enable_structured_output = sc.enable_structured_output;
  wire.enable_thinking = sc.enable_thinking;
  wire.ptp_token_num = sc.ptp_token_num;
  return wire;
}

ReqIdToNextStep PdV2DecodeHook::Process(const std::vector<InferRequestPtr>& requests, ScheduleContext& context) {
  ReqIdToNextStep result;
  for (const auto& req : requests) {
    // pd_v2 warmup bypass: Decode warmup requests carry req_id == -1
    // (set by inference_engine.cpp::DoWarmupRun for pd_v2 DECODE role,
    // same convention as the standalone (non-PD) prefill warmup). Skip
    // the SubmitPrefillRequest round-trip and run warmup locally so
    // Decode bring-up doesn't depend on a peer Prefill being alive at
    // warmup time, and so the partial PD state propagation issues
    // (kv_from_remote / kv_cached not flowing to executor) don't crash
    // warmup before any user request arrives.
    if (req->req_id < 0) {
      KLLM_LOG_DEBUG << "PdV2DecodeHook: req_id=" << req->req_id << " (warmup) → bypass Prefill, run locally";
      continue;
    }

    // Defensive: if the prefill sequence is empty, the request has no prompt
    // data to forward to Prefill. Let it fall through to the normal local path
    // rather than sending an empty stage payload that causes Prefill to
    // crash on empty forwarding_tokens (model_runner GetHiddenShape).
    // We key on prefilling_tokens_ (== input_tokens for fresh requests, ==
    // accumulated [prompt + generated] for a pd_v2 recompute restart) so the
    // restart path re-prefills the whole accumulated sequence and preserves
    // already-generated tokens.
    if (req->GetPrefillingTokens().empty()) {
      KLLM_LOG_WARNING << "PdV2DecodeHook: req_id=" << req->req_id
                       << " has empty prefilling tokens, bypassing PD dispatch";
      continue;
    }

    // global cache 全命中 (与非 PD 单机模式行为一致): GlobalCacheFetcher 已经
    //   - 把 KV 数据写入 kv_cache_blocks (executor QueryAndFetch 阶段)
    //   - 把 infer_stage flip 为 kDecode
    //   - 已 AppendCachedTokens (有 cached tokens 时) 或 HandleFullPrefixCacheHit
    // 此时 peer Prefill 没活可干, 调 SubmitPrefillRequest 反而会让 peer 重算并 RDMA
    // 覆盖已经填好的 KV (kv_from_remote 也会撞 AppendCachedTokens 的 first token).
    // 直接 bypass, 让 EDS 按 infer_stage=kDecode 路由到 decoding_reqs.
    if (req->infer_stage == InferStage::kDecode) {
      KLLM_LOG_DEBUG << "PdV2DecodeHook: req_id=" << req->req_id
                     << " infer_stage=kDecode (global cache full hit), bypass peer Prefill";
      continue;
    }

    // pd_v2 short-request fast path: when the prefix-cache hit on this
    // Decode node is large enough that the remaining prefill workload
    // is small (≤ local_complete_threshold tokens), forwarding to peer
    // Prefill is net negative — control-plane round-trip + KV transfer
    // overhead exceeds the local prefill cost. Skip Submit entirely;
    // return kContinue with no action. The request flows through normal
    // ksana_llm prefill+decode locally on this node, with kFlash on the
    // remaining (input − prefix_cache) tokens, then steady-state decode.
    //
    // Critical: kv_from_remote stays false on this path. The
    // ForwardRequest::GetType() fast-path won't fire, so GetType falls
    // through to the standard `GetInputIdsLength <= threshold &&
    // kv_cached_token_num > 0` check — which routes correctly for both
    // small-residual prefill (kFlash on the small tail) and subsequent
    // decode steps (kPage). LaunchPlanningTask:314 SetKvCachedTokenNum
    // also runs normally (the !kv_from_remote branch).
    //
    // 0 disables (always forward to Prefill). Default deployment opts
    // in via EngineConfig.local_complete_threshold.
    //
    // global cache 部分命中也应算入 prefix: fetcher 可能命中本地 prefix 之外的 token, 此时
    // remaining 真实长度 = input - max(local_prefix, fetcher_prefix). 取最大值即可统一覆盖
    // (a) 没启 global cache (fetcher_prefix=0, 退回 prefix_cache_len),
    // (b) global cache miss (fetcher_prefix=0),
    // (c) 部分命中 (fetcher_prefix > prefix_cache_len),
    // (d) 全命中 (上面 infer_stage=kDecode bypass 已 short-circuit, 不会到这里).
    const int prefix_len =
        std::max(std::max(0, req->prefix_cache_len), static_cast<int>(req->GetPlanningWorkload().prefill_start_offset));
    // Use the prefill sequence (accumulated on a recompute restart) so the
    // short-request fast path measures the real remaining prefill workload.
    const std::vector<int>& prefill_tokens = req->GetPrefillingTokens();
    const int remaining = static_cast<int>(prefill_tokens.size()) - prefix_len;
    const bool use_linucb = (selector_policy_ == SelectorPolicy::kLinUCB);
    // remaining <= 0: Decode-side prefix cache covers the entire prompt —
    // Prefill has zero work to do and zero KV to RDMA back, so the round-
    // trip is pure waste. Bypass unconditionally (independent of policy).
    if (remaining <= 0) {
      KLLM_LOG_DEBUG << "PdV2DecodeHook: req_id=" << req->req_id << " prefill_tokens=" << prefill_tokens.size()
                     << " prefix_cache=" << prefix_len << " remaining=" << remaining
                     << " → bypass Prefill (no residual work), run locally";
      continue;
    }
    // Static threshold soft-bypass: small residual is cheaper as local prefill
    // than the Prefill round-trip + KV transfer. Only when NOT using the
    // bandit — under kLinUCB the "small remaining" case is folded into the
    // router's remaining_small feature, so the bandit owns the decision.
    if (!use_linucb && local_complete_threshold_ > 0 && remaining <= local_complete_threshold_) {
      KLLM_LOG_DEBUG << "PdV2DecodeHook: req_id=" << req->req_id << " prefill_tokens=" << prefill_tokens.size()
                     << " prefix_cache=" << prefix_len << " remaining=" << remaining
                     << " threshold=" << local_complete_threshold_ << " → bypass Prefill, run locally";
      // No NextStep entry → schedule processor falls through to
      // default kContinue path → req goes to prefilling_reqs and runs
      // standard local prefill + decode. (Hooks return entries only
      // for reqs they intercept; absent entry == "no opinion".)
      continue;
    }

    // LOCAL-vs-REMOTE routing. The connector decides: non-kLinUCB policies
    // make RouteRequest equivalent to CanAccept (forward when a peer exists,
    // else fail); kLinUCB consults the contextual bandit. Build the bandit's
    // local-load context only when kLinUCB is active.
    LocalArmContext arm_ctx;
    arm_ctx.remaining_prefill_tokens = static_cast<uint32_t>(remaining);
    if (use_linucb) {
      const ScheduleLoadStat stat = load_stat_fn_ ? load_stat_fn_() : ScheduleLoadStat{};
      const LocalLoadView ld = ReadLocalLoad(context, static_cast<size_t>(req->attn_dp_group_id), stat.step_token_num,
                                             stat.step_latency_us, stat.step_latency_us_inst);
      arm_ctx.running_reqs = ld.running_reqs;
      arm_ctx.step_latency_us = ld.step_latency_us;
      arm_ctx.step_latency_us_inst = ld.step_latency_us_inst;
    }
    const std::optional<RouteArm> arm = connector_->RouteRequest(static_cast<uint64_t>(req->req_id), arm_ctx);
    if (!arm.has_value()) {
      KLLM_LOG_WARNING << "PdV2DecodeHook: RouteRequest declined req_id=" << req->req_id << ", no healthy peer";
      result[req->req_id] = NextStep{NextStepAction::kFailAndEnd, 0};
      continue;
    }
    if (*arm == RouteArm::kLocal) {
      KLLM_LOG_DEBUG << "PdV2DecodeHook: req_id=" << req->req_id << " remaining=" << remaining
                     << " → LinUCB kLocal, run remaining prefill locally";
      // Connector recorded the deferred LOCAL reward; no in_flight_ entry, no
      // SubmitPrefillRequest. Fall through to normal local prefill + decode.
      continue;
    }
    // kRemotePeer: connector admitted the request (in_flight_ recorded, peer
    // chosen by PeerSelector). Proceed to build + send the PrefillRequest.

    // 仅 kRemotePeer 路径会写入 connector 状态，析构时需要清理 in_flight_ 并释放 stage credits。
    // kLocal 的延迟 reward 由 SampleLocalReward 消费，bypass 路径也没有 connector 状态需要释放。
    if (connector_ != nullptr) {
      auto* connector_raw = connector_.get();
      const uint64_t req_id_capture = static_cast<uint64_t>(req->req_id);
      req->AddOnDestroy([connector_raw, req_id_capture]() { connector_raw->Release(req_id_capture); });
    }

    SamplingConfigWire wire = MakeWireSamplingConfig(req->sampling_config);

    const size_t swa_window_block_num = SwaWindowBlockNum();
    const size_t swa_total_before = req->swa_kv_cache_block_idx_offsets.size();
    if (swa_window_block_num > 0 && swa_total_before > swa_window_block_num && req->cache_manager != nullptr) {
      const size_t keep_start_block_idx = req->swa_kv_cache_block_idx_offsets[swa_total_before - swa_window_block_num];
      Status drop_status = req->cache_manager->DropUnbackedSwaBlocks(
          req->req_id, keep_start_block_idx, req->swa_kv_cache_blocks, req->swa_kv_cache_block_idx_offsets);
      if (!drop_status.OK()) {
        KLLM_LOG_WARNING << "PdV2DecodeHook: DropUnbackedSwaBlocks failed req_id=" << req->req_id
                         << " keep_start_block_idx=" << keep_start_block_idx << ", msg=" << drop_status.GetMessage()
                         << " → fall back to full SWA transfer";
      } else {
        KLLM_LOG_DEBUG << "[PD-DUMP][D-SWA裁剪] req=" << req->req_id << " W=" << swa_window_block_num
                       << " keep_start_block_idx=" << keep_start_block_idx << " swa_blocks=" << swa_total_before
                       << " → " << req->swa_kv_cache_block_idx_offsets.size();
      }
    }

    // SWA 模型：携带该请求的 SWA blocks 让 peer Prefill 全量传输（c4 /
    // c4-indexer compressor state 随 SWA block tail 一起传）。c128 compressor
    // slot 由 BuildPrefillRequest 侧预留（它知道 per-rank device_ids）。
    // swa_kv_cache_blocks 为空 ⇒ 非 SWA 模型 ⇒ 连接器按纯 FA 传输处理（不变）。
    // 逻辑字段折进下面的 DecodeTopologyLite（swa_kv_block_ids /
    // swa_cached_block_count），per-rank 物理 target 由连接器 BuildPrefillRequest 解析。

    // pd_v2 prefix-cache hint to peer Prefill. The cached prefix length combines:
    //   - 本地 prefix cache 命中 (req->prefix_cache_len)
    //   - global cache 部分命中 (planning_workload.prefill_start_offset 由 fetcher
    //     UpdateRequestWorkload 写入, 已包含本地 + global 的连续 prefix 长度)
    // 取两者最大值: planning_workload.prefill_start_offset 在 fetcher 跑完后是权威值;
    // 当 fetcher 没跑或返回 0 命中时, 退回到 prefix_cache_len. peer Prefill 用这个 offset
    // 跳过已经被 fetcher / 本地 prefix 写好的 block, 避免重算 + RDMA 覆盖.
    const int local_prefix = std::max(0, req->prefix_cache_len);
    const int fetcher_prefix = static_cast<int>(req->GetPlanningWorkload().prefill_start_offset);
    uint32_t decode_prefix_cache_offset = static_cast<uint32_t>(std::max(local_prefix, fetcher_prefix));
    const uint32_t block_token_num = req->block_token_num > 0 ? static_cast<uint32_t>(req->block_token_num) : 1u;
    uint32_t cached_block_count = decode_prefix_cache_offset / block_token_num;

    // 注意: 这里对 DeepSeek-V4 / SWA 模型不做任何特殊处理, 上报的是真实 prefix 提示。
    // 历史上曾对 ModelUsesDsv4Attention() 强制清零 offset/cached_block_count, 让 peer
    // Prefill 全量重传, 其前提是 GlobalCacheQueryHook 对这类 pd_v2 Decode 请求跳过 prefix
    // 查询、全新分配 block。上游 MR !2036 (D 节点自查 prefix cache) 已删除那个短路, D 侧
    // 现在照常做前缀匹配并可能持有 is_shareable 的共享块 —— 此时再上报 cached=0 会让
    // dispatcher 从 i=0 全量整块覆写别的请求正在 decode 的 KV。跳过共享前缀块的保护改由
    // Prefill 侧承担: FA 从 i=cached_block_count 起写, SWA 按下面统计出的
    // swa_cached_block_count 跳过头部, 并按 FA 全局索引配对。
    //
    // DeepSeek-V4 SWA prefix-cache 对称跳过：统计落在 prefix 命中区间内的前缀 SWA block 数。
    // swa_kv_cache_block_idx_offsets[i] 是第 i 个 SWA block 对应的 FA 全局 block 索引；
    // FA 前 cached_block_count 个 block 属于 prefix 命中 ⇒ offset < cached_block_count 的 SWA
    // block 即为 prefix-cache 命中、与其他请求物理共享的块。SWA 数组按 FA 索引升序排列，命中的
    // 前缀块必为最前面的连续段，遇到首个非命中即停。peer Prefill 会跳过这前 N 个 SWA block 的
    // 全量整块写，避免覆盖其他请求正在 decode 的滑窗 KV（否则 decode 立即乱码/重复输出）。
    uint32_t swa_cached_block_count = 0;
    for (size_t i = 0; i < req->swa_kv_cache_block_idx_offsets.size(); ++i) {
      if (req->swa_kv_cache_block_idx_offsets[i] < static_cast<size_t>(cached_block_count)) {
        ++swa_cached_block_count;
      } else {
        break;
      }
    }

    // ===== PD 传输前 (D传输前 / Decode 派发给 peer Prefill) 详细日志 =====
    // 汇总 Decode 侧计算出的、要告诉 Prefill 的全部前缀/块信息。重点看 FA 与 SWA 的
    // 前缀命中块数是否一致（swa_cached 是否 <= cached），以及 offsets 分布。
    KLLM_LOG_DEBUG << "[PD-DUMP][D传输前] req=" << req->req_id << " attn_dp_group_id=" << req->attn_dp_group_id
                   << " prefill_tokens(" << Vector2Str(prefill_tokens) << ")"
                   << " | prefix: prefix_cache_len=" << req->prefix_cache_len
                   << " fetcher_prefill_start_offset=" << fetcher_prefix
                   << " decode_prefix_cache_offset=" << decode_prefix_cache_offset
                   << " block_token_num=" << block_token_num << " cached_block_count=" << cached_block_count
                   << " | FA kv_cache_blocks(" << Vector2Str(req->kv_cache_blocks) << ")"
                   << " | SWA swa_kv_cache_blocks(" << Vector2Str(req->swa_kv_cache_blocks) << ")"
                   << " swa_kv_cache_block_idx_offsets(" << Vector2Str(req->swa_kv_cache_block_idx_offsets) << ")"
                   << " swa_cached_block_count=" << swa_cached_block_count;

    // GlobalCacheQueryHook 是 KV block 分配的单一所有者 (hook_idx=0)。pd_v2 Decode 角色下
    // 它在 alloc 失败时会自行挂起重试 (defer_admission_on_block_full), 因此能走到这里的 req
    // 一定已经分好了 block。kv_cache_blocks 为空属于不变量被破坏 — fail-fast 而不是带着空
    // RDMA target 列表去 SubmitPrefillRequest (会让 peer Prefill 在空 forwarding_tokens 上崩溃)。
    if (req->kv_cache_blocks.empty()) {
      KLLM_LOG_ERROR << "PdV2DecodeHook: req_id=" << req->req_id
                     << " reached PD dispatch with empty kv_cache_blocks (GlobalCacheQueryHook should own alloc); "
                        "failing request";
      result[req->req_id] = NextStep{NextStepAction::kFailAndEnd, 0};
      continue;
    }

    DecodeTopologyLite topo;
    topo.attn_dp_group_id = static_cast<uint32_t>(req->attn_dp_group_id);
    topo.cached_block_count = cached_block_count;
    topo.decode_prefix_cache_offset = decode_prefix_cache_offset;
    // DeepSeek-V4 logical SWA fields fold onto the topology: block ids ride the
    // stage payload, swa_cached_block_count rides the topology header; per-rank
    // physical SWA/compressor bases are resolved in BuildPrefillRequest.
    topo.swa_kv_block_ids = req->swa_kv_cache_blocks;
    topo.swa_block_idx_offsets.reserve(req->swa_kv_cache_block_idx_offsets.size());
    for (size_t offset : req->swa_kv_cache_block_idx_offsets) {
      topo.swa_block_idx_offsets.push_back(static_cast<uint32_t>(offset));
    }
    KLLM_CHECK_WITH_INFO(topo.swa_kv_block_ids.size() == topo.swa_block_idx_offsets.size(),
                         FormatStr("PdV2DecodeHook: req_id=%ld SWA ids/offsets size mismatch: %zu != %zu", req->req_id,
                                   topo.swa_kv_block_ids.size(), topo.swa_block_idx_offsets.size()));
    topo.swa_cached_block_count = swa_cached_block_count;
    Status s = connector_->SubmitPrefillRequest(static_cast<uint64_t>(req->req_id), prefill_tokens,
                                                req->kv_cache_blocks, wire, topo, &PdV2DecodeHook::OnPrefillComplete,
                                                /*ctx=*/this);

    if (!s.OK()) {
      KLLM_LOG_ERROR << "PdV2DecodeHook: SubmitPrefillRequest failed for req_id=" << req->req_id << ": "
                     << s.GetMessage();
      // Roll back admission so the connector doesn't leak in_flight state.
      connector_->Release(static_cast<uint64_t>(req->req_id)).GetMessage();
      result[req->req_id] = NextStep{NextStepAction::kFailAndEnd, 0};
      continue;
    }

    // pd_v2 RDMA flight window opens here. kv_cache_blocks is now wired
    // into peer Prefill's RDMA target list; recompute on this req between
    // now and the matching OnPrefillComplete callback would race with
    // in-flight RDMA writes and corrupt the victim's KV bytes.
    // The state-C req should sit in preprocessing_reqs (kWaitAsyncResult
    // routes it there) and be invisible to the prefilling_reqs / decoding
    // _reqs victim scans in continuous_batching_backend. The flag is a
    // bug-detector for that invariant: if backend ever sees this true,
    // it logs an ERROR (state machine drifted).
    req->pd_v2.awaiting_prefill = true;
    // T2: request dispatched to peer Prefill (RDMA flight window opens here).
    StampOnce(req->pd_v2.prefill_dispatched_time_us);
    // PD 链路关键点[1/4]: decode 已受理请求并派发给 peer Prefill (保留 INFO 便于阻塞定位)。
    KLLM_LOG_DEBUG << "PdV2DecodeHook: req_id=" << req->req_id << " submitted to peer Prefill, waiting for complete";
    result[req->req_id] = NextStep{NextStepAction::kWaitAsyncResult, 0};
  }
  return result;
}

void PdV2DecodeHook::OnPrefillComplete(uint64_t req_id, PdCompleteStatus status,
                                       const std::vector<int>& generated_tokens,
                                       const PdPrefillMetrics& prefill_metrics, const std::string& prefill_peer,
                                       void* ctx) {
  auto* self = static_cast<PdV2DecodeHook*>(ctx);
  if (self == nullptr) {
    KLLM_LOG_ERROR << "PdV2DecodeHook::OnPrefillComplete: null ctx for req_id=" << req_id;
    return;
  }

  // ===== PD 接收后 (D接收后 / Decode 收到 Prefill 完成回调，KV/首 token 已落地) 详细日志 =====
  KLLM_LOG_DEBUG << "[PD-DUMP][D接收后] req=" << req_id << " status=" << static_cast<int>(status)
                 << " prefill_peer=" << prefill_peer << " generated_tokens(" << Vector2Str(generated_tokens) << ")"
                 << " | pf_metrics: prefix_hit=" << prefill_metrics.prefix_cache_hit_tokens
                 << " queue_us=" << prefill_metrics.queue_us << " compute_us=" << prefill_metrics.compute_us
                 << " send_us=" << prefill_metrics.send_us << " draft_tokens("
                 << Vector2Str(prefill_metrics.draft_tokens) << ")";

  {
    std::lock_guard<std::mutex> lk(self->mu_);
    PendingResult pr;
    pr.status = status;
    pr.generated_tokens = generated_tokens;
    pr.prefill_metrics = prefill_metrics;
    pr.prefill_peer = prefill_peer;
    // T3: decode-clock arrival of PrefillComplete (KV/first token). Stamped here (on the
    // connector dispatch thread, the true network-landing moment), not in UpdateAsyncResult
    // which runs a scheduler tick later.
    pr.complete_time_us = ProfileTimer::GetCurrentTimeInUs();
    self->completion_results_[req_id] = std::move(pr);
  }

  // Wake the EDS main loop so it dispatches UpdateAsyncResult on its
  // own thread. We pass an AsyncTaskResult skeleton; the hook drains
  // its own side map by req_id, so task_id is unused here.
  if (self->async_callback_) {
    EventAsyncTaskFinishedInfo info;
    AsyncTaskResult tr;
    tr.hook_idx = self->hook_idx_;
    tr.task_id = 0;
    tr.task_ret_state = (status == PdCompleteStatus::kOk) ? 0 : 1;
    info.task_results.push_back(tr);
    self->async_callback_(info);
  }
}

ReqIdToNextStep PdV2DecodeHook::UpdateAsyncResult(const std::vector<AsyncTaskResult>& /*finished_tasks*/,
                                                  ScheduleContext& context) {
  ReqIdToNextStep result;

  // Block allocation + admission backpressure is owned entirely by
  // GlobalCacheQueryHook (hook_idx=0). This hook only reacts to peer-Prefill
  // completions (OnPrefillComplete → completion_results_); it neither allocates
  // blocks nor defers admission.

  // Snapshot + clear the side map under the lock. We then mutate req
  // fields outside the lock; reqs are looked up via ScheduleContext.
  std::unordered_map<uint64_t, PendingResult> drained;
  {
    std::lock_guard<std::mutex> lk(mu_);
    drained.swap(completion_results_);
  }

  for (auto& kv : drained) {
    const uint64_t req_id = kv.first;
    const PendingResult& pr = kv.second;

    auto req = context.GetReqById(static_cast<int64_t>(req_id));
    if (req == nullptr) {
      KLLM_LOG_WARNING << "PdV2DecodeHook::UpdateAsyncResult: req_id=" << req_id
                       << " no longer in schedule state, dropping";
      continue;
    }

    KLLM_LOG_DEBUG << "PdV2DecodeHook::UpdateAsyncResult: req_id=" << req_id
                   << " status=" << static_cast<int>(pr.status) << " tokens=" << pr.generated_tokens.size()
                   << " pd_v2_awaiting_prefill=" << req->pd_v2.awaiting_prefill
                   << " pd_v2_pending_stop=" << req->pd_v2.pending_stop
                   << " infer_stage=" << static_cast<int>(req->infer_stage);

    // Drop late PrefillComplete if the req was already stopped/finished.
    if (req->IsStopped() || req->finished) {
      req->pd_v2.awaiting_prefill = false;
      req->pd_v2.pending_stop = false;
      KLLM_LOG_WARNING << "PdV2DecodeHook::UpdateAsyncResult: req_id=" << req_id
                       << " already terminated (is_stopped=" << req->IsStopped() << " finished=" << req->finished
                       << "); dropping late PrefillComplete without writing req fields";
      result[req->req_id] = NextStep{NextStepAction::kFailAndEnd, 0};
      continue;
    }

    req->pd_v2.awaiting_prefill = false;

    // T3: record the decode-clock arrival of PrefillComplete (stamped on the dispatch thread
    // in OnPrefillComplete), and stash the peer Prefill's own-clock metrics for the access log.
    req->pd_v2.prefill_complete_time_us.store(pr.complete_time_us);
    req->pd_v2.pf_prefix_cache_hit_tokens.store(pr.prefill_metrics.prefix_cache_hit_tokens);
    req->pd_v2.pf_queue_us.store(pr.prefill_metrics.queue_us);
    req->pd_v2.pf_compute_us.store(pr.prefill_metrics.compute_us);
    req->pd_v2.pf_send_us.store(pr.prefill_metrics.send_us);
    // Selected peer Prefill engine, via the req_ctx side-channel (same path as mtp stats):
    // KsanaPythonOutput reads it back for the access log.
    if (req->req_ctx && !pr.prefill_peer.empty()) {
      (*req->req_ctx)["pd_v2_prefill_peer"] = pr.prefill_peer;
    }

    // DeepSeek-V4 PP cross-stage compressor slot: stamp the chief-reserved slot K onto the
    // request's own decode topology BEFORE it re-enters EDS for its first decode forward.
    // This is the ONLY moment K reaches the remote PP worker: the entry decode InferRequest's
    // topology is otherwise empty (model_driver only populates it on the Prefill path), so
    // the ScheduleOutput serialized to the worker carries K solely via this header scalar.
    // The worker's inflight_resource adopts it (AllocWithSlot) instead of self-allocating a
    // divergent slot, which would read stale compressor state Prefill never wrote (garble).
    if (pr.prefill_metrics.decode_compressor_slot >= 0) {
      req->pd_v2.decode_topology.pd_v2_compressor_slot = pr.prefill_metrics.decode_compressor_slot;
    }

    // User cancel / EDS timeout while WAITING_KVCACHE, or non-OK Prefill status.
    const bool pending_stop = req->pd_v2.pending_stop;
    if (pending_stop || pr.status != PdCompleteStatus::kOk || pr.generated_tokens.empty()) {
      req->pd_v2.pending_stop = false;
      KLLM_LOG_ERROR << "PdV2DecodeHook: req_id=" << req_id
                     << " prefill terminal, status=" << static_cast<int>(pr.status) << " pending_stop=" << pending_stop;
      result[req->req_id] = NextStep{NextStepAction::kFailAndEnd, 0};
      continue;
    }

    // Splice generated tokens into req. Order matters: append output
    // first so streaming sees the new token before we flip infer_stage
    // (which makes EDS route to decoding_reqs on the next sweep).
    // Every generated token is a sampled token, so all of them are output
    // (a peer that predates max_new_tokens = 1 may still return several).
    size_t out_token_num = 0;
    {
      std::lock_guard<std::mutex> ol(req->output_mutex);
      req->output_tokens.insert(req->output_tokens.end(), pr.generated_tokens.begin(), pr.generated_tokens.end());
      // Read the size inside the lock: output_tokens is guarded by output_mutex for its whole
      // lifetime (the abort path and the streaming snapshot both touch it concurrently).
      out_token_num = req->output_tokens.size();
    }
    // These tokens never pass through a local sampling step, so the finish checks that run after
    // one (stop token in UpdateAfterInflightTaskFinished, max_new_tokens / max_token_len in
    // IsRequestFinished) do not see them, and a request already complete here would decode at
    // least one extra token. Same three conditions as request_finish_checker.h; stop_token_ids
    // already excludes EOS under ignore_eos.
    const auto& stop_ids = req->sampling_config.stop_token_ids;
    const bool first_token_stops =
        std::find(stop_ids.begin(), stop_ids.end(), pr.generated_tokens.back()) != stop_ids.end();
    const bool reached_max_new_tokens =
        req->sampling_config.max_new_tokens > 0 &&
        out_token_num >= req->input_tokens.size() + req->sampling_config.max_new_tokens;
    const bool reached_max_token_len =
        SchedulerConfig().max_token_len > 0 && out_token_num >= SchedulerConfig().max_token_len;
    if (first_token_stops || reached_max_new_tokens || reached_max_token_len) {
      // Ends through HandleHookFailAndEnd, which keeps an OK status for a request the hook
      // completed and releases the KV blocks Prefill wrote; nothing is left to decode.
      req->MarkCompletedBeforeDecode();
      req->draft_tokens.clear();
      // HandleHookFailAndEnd does not run IsRequestFinished, the only other writer of
      // finish_reason, so write it here or the client sees an empty reason — which
      // Request::finish_reasons defines as "still generating". Same stop/length wording
      // and the same EOS-wins-over-length precedence as request_finish_checker.h.
      {
        std::lock_guard<std::mutex> ol(req->output_mutex);
        req->finish_reason = first_token_stops ? "stop" : "length";
      }
      KLLM_LOG_SCHEDULER << "PdV2DecodeHook: req_id=" << req_id << " finished by the Prefill token(s) ("
                         << (first_token_stops        ? "stop token"
                             : reached_max_new_tokens ? "max_new_tokens"
                                                      : "max_token_len")
                         << ")";
      result[req->req_id] = NextStep{NextStepAction::kFailAndEnd, 0};
      continue;
    }
    // MTP / DSpark drafts Prefill proposed after its last token. They are only
    // valid right after a single sampled token, and only as many as this node's
    // speculative decoder verifies per step (decode buffers are sized for that).
    req->draft_tokens.clear();
    if (pr.generated_tokens.size() == 1 && !pr.prefill_metrics.draft_tokens.empty()) {
      const size_t max_drafts = LocalDraftStepNum();
      const auto& drafts = pr.prefill_metrics.draft_tokens;
      req->draft_tokens.mtp.assign(drafts.begin(), drafts.begin() + std::min(drafts.size(), max_drafts));
    }
    // pd_v2 cache contract: peer Prefill RDMA-wrote K/V for the prompt
    // (positions 0..N-1). The first token Prefill sampled (= Paris) is
    // returned via the wire and goes through `generated_tokens` so that
    // InferRequest::LaunchPlanningTask appends it to
    // forwarding_tokens for the FIRST decode-step query.
    //
    // forwarding_tokens MUST equal input_tokens here, with kv_cached =
    // input_tokens.size() — that pair tells the rest of the pipeline:
    // "the prompt is fully cached; the next forward query is whatever
    // gets appended". After this hook returns, the EDS schedule
    // processor moves the req to decoding_reqs (the schedule processor
    // already gates on infer_stage == kDecode), then
    // LaunchPlanningTask runs:
    //   - `SetKvCachedTokenNum(forwarding_tokens.size())` is
    //     gated on !kv_from_remote (won't clobber our 6)
    //   - `forwarding_tokens.insert(generated_tokens)` appends
    //     [Paris] → forwarding_tokens becomes [prompt, Paris] (size 7)
    //   - GetInputIdsLength = 7 - 6 = 1 → kPage path
    // ForwardRequest::GetType() also checks kv_from_remote first as a
    // safety net.
    // Use prefilling_tokens_ (== input_tokens for a fresh request, ==
    // accumulated [prompt + generated] for a pd_v2 recompute restart). On
    // restart the peer re-prefilled the whole accumulated sequence and the
    // returned token is the genuine next token, so output_tokens.push_back
    // above appends it without duplicating already-generated tokens.
    const std::vector<int>& prefill_tokens = req->GetPrefillingTokens();
    req->forwarding_tokens = prefill_tokens;
    req->generated_tokens.assign(pr.generated_tokens.begin(), pr.generated_tokens.end());
    req->pd_v2.kv_from_remote = true;
    req->SetKvCachedTokenNum(prefill_tokens.size());
    req->infer_stage = InferStage::kDecode;

    // pd_v2 schedule plumbing fix (2026-05-16):
    // GlobalCacheQueryHook ran on this req at admission and set
    // remaining_workload_ as a PREFILL workload (prefill_token_num =
    // input_tokens.size()). After Prefill RDMA-wrote the KV and we
    // flipped infer_stage = kDecode, that prefill workload is stale —
    // but the schedule processor still copies remaining_workload_ →
    // planning_workload_ → planning_task_.workload at scheduling time.
    // LaunchPlanningTask then sees prefill_token_num > 0, enters its
    // "prefix cache hit" branch, calls SetKvCachedTokenNum(prefill_start_offset=0)
    // which CLOBBERS the kv_cached_token_num=N we just set.
    // Net effect: executor sees kv_cached=0 / forwarding=N / kv_from_remote=1,
    // paged_mla runs over N q_tokens instead of 1, output is 1 token
    // then nothing.
    //
    // Fix: zero out remaining prefill work AND set prefill_start_offset =
    // input_tokens.size() to keep SetPlanningTask's invariant
    //   remaining.prefill_token_num + remaining.prefill_start_offset
    //     == prefilling_tokens_.size()
    // happy (line 251 of infer_request.cpp). Plus seed generated_token_num
    // so the decode path at LaunchPlanningTask:356 has resource_ready_token_num
    // covering the spliced first token.
    ScheduleTaskWorkload remaining = req->GetRemainingWorkload();
    remaining.prefill_token_num = 0;
    remaining.prefill_start_offset = prefill_tokens.size();
    remaining.generated_token_num = req->generated_tokens.size();
    remaining.draft_token_num = req->draft_tokens.size();
    req->SetRemainingWorkload(remaining);

    // TTFT critical: wake the streaming iterator immediately, do NOT
    // wait for the next decode forward. NotifyStep is null-safe
    // (`if (step_waiter)`), so non-streaming requests no-op cleanly.
    req->NotifyStep();

    KLLM_LOG_SCHEDULER << "PdV2DecodeHook: req_id=" << req_id << " completed with " << pr.generated_tokens.size()
                       << " tokens and " << req->draft_tokens.size() << " draft tokens, flipped to kDecode";
    result[req->req_id] = NextStep{NextStepAction::kContinue, 0};
  }
  return result;
}

}  // namespace pd_v2
}  // namespace ksana_llm
