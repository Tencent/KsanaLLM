/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>

#include "configure/environment.h"
#include "configure/schedule_config_parser.h"
#include "utils/utils.h"

namespace ksana_llm {

class GlobalContext {
 public:
  // attn_cp_size/dcp_size default to 1 (CP disabled) so the ~50 existing call sites — most of
  // them CP-unrelated tests — keep compiling and behaving exactly as before.
  GlobalContext(const size_t tensor_parallel_size, const size_t attn_data_parallel_size,
                const size_t max_multi_batch_size, std::shared_ptr<Environment> env, const size_t attn_cp_size = 1,
                const size_t dcp_size = 1, const int deployment_mode = 0, const int decode_grouping = 0);

  size_t GetTensorParallelSize() { return tensor_parallel_size_; }
  // tp/dp: the head-sharding width of one TP group.
  size_t GetAttentionTensorParallelSize() { return tensor_parallel_size_ / attn_data_parallel_size_; }
  size_t GetAttentionDataParallelSize() { return attn_data_parallel_size_; }
  size_t GetContextParallelSize() { return attn_cp_size_; }
  size_t GetDcpSize() { return dcp_size_; }
  int GetDeploymentMode() { return deployment_mode_; }
  int GetDecodeGrouping() { return decode_grouping_; }

  // tp/cp: the width of one ATTN_TP group, which is what the CP group topology is built on.
  // Distinct from GetAttentionTensorParallelSize() (= tp/dp); feeding the tp/dp value into the CP
  // topology gives every rank its own colour and yields degenerate size-1 CP groups.
  size_t GetAttentionTensorParallelSizeForCp() { return tensor_parallel_size_ / attn_cp_size_; }

  // The actual head-sharding width attention weights (o_proj/kv_b_proj/q_b_proj and head_num_per_tp)
  // must use: tp/dp when CP is disabled (matches the pre-CP behavior GetAttentionTensorParallelSize()
  // already gives), tp/cp when CP is active. attn_data_parallel_size>1 and attn_cp_size>1 are
  // mutually exclusive (enforced at config-parse time), so exactly one of the two divisors is ever
  // > 1 and tp/(dp*cp) collapses to whichever one applies.
  //
  // DCP is intentionally NOT a divisor here: unlike PCP, DCP does not change head-sharding at all --
  // every rank keeps loading/computing its normal tp/dp-sharded head_num_per_tp, exactly as if DCP
  // were disabled (see vLLM vllm/v1/attention/ops/dcp.py / SGLang sglang/srt/layers/dcp/comm.py,
  // whose "gather Query across the DCP group + ReduceScatter the merged output back to this rank's
  // own heads" design keeps DCP orthogonal to TP/weight-loading). DCP's cross-rank KV-shard merge
  // lives entirely inside PagedMlaAttentionLayer/DcpCommunicator instead: it temporarily expands the
  // head dimension it feeds FlashMLA (Query AllGather within the dcp_comm group), and the
  // ReduceScatter step naturally lands each rank back on its own, unmodified head_num_per_tp -- so
  // O_PROJ's AllReduce and every weight-loading call site here also stay completely DCP-unaware.
  size_t GetAttentionWeightShardSize() { return tensor_parallel_size_ / (attn_data_parallel_size_ * attn_cp_size_); }

  // deployment_mode == 1 ("add-card"): under the add-card topology each CP group is an independent
  // tp-width replica of the model, so the MoE shared-expert weights must shard on the GROUP's width
  // (tensor_parallel_size_ / attn_cp_size_) rather than the node's full width. The matching
  // group-scoped AllReduce lives in DeepSeekV4DecoderLayer::Forward.
  //
  // IMPORTANT: this getter is for the shared expert ONLY. embed_tokens / lm_head must keep using
  // GetTensorParallelSize().
  //
  // deployment_mode == 0 (or attn_cp_size_==1) returns tensor_parallel_size_ unchanged.
  size_t GetModelTensorParallelSize() {
    if (attn_cp_size_ > 1 && deployment_mode_ == 1) {
      return tensor_parallel_size_ / attn_cp_size_;
    }
    return tensor_parallel_size_;
  }

  inline bool IsRunContextDecodeAndDecodeSerially() { return is_contextdecode_and_decode_run_serially_; }

  inline bool IsGemmFp8Supported() { return is_gemm_fp8_supported_; }

  // Whether current node is standalone mode.
  bool IsStandalone() const;

  // Whether current node is distributed master.
  bool IsDistributedMaster() const;

  // Whether current node is distributed worker.
  bool IsDistributedWorker() const;

  // Whether current node is distributed last worker.
  bool IsDistributedLastWorker() const;

  // Whether current node is result reporter.
  bool IsDistributedResultReporter() const;

  // Whether current node is standalone mode in Expert-Parallel.
  bool IsExpertParallelStandalone() const;

  // Whether current node is master node in Expert-Parallel.
  bool IsExpertParallelChief() const;

  // Whether current node need sampling.
  bool IsSamplingNode() const;

  // Total number of machines participating in Expert-Parallel
  size_t GetExpertParallelWorldSize() { return expert_parallel_config_.expert_world_size; }

  // Rank value of the current node in multi-machine Expert-Parallel scenario
  size_t GetExpertParallelExpertNodeRank() { return expert_parallel_config_.expert_node_rank; }

  // Reset chielf and standalone flag.
  void InitDistributedConfig();

  void SetEngineProcess(bool is_engine);
  bool IsEngine() const;

  size_t GetWorldSize() { return world_size_; }
  size_t GetNodeRank() { return node_rank_; }

  std::string GetMasterHost() { return master_host_; }
  uint16_t GetMasterPort() { return master_port_; }

  size_t GetMtpStepNum() const;
  size_t GetEagle3StepNum() const;
  size_t GetDraftStepNum() const;
  size_t GetDSparkBlockSize() const;
  int GetDSparkNoiseTokenId() const;

  // The maximum number of pipeline-parallel batches that can be in-flight concurrently.
  // Read from BatchSchedulerConfig::max_pp_batch_num.
  size_t GetMaxPpBatchNum() const;

 private:
  // The environments.
  std::shared_ptr<Environment> env_ = nullptr;

  const size_t tensor_parallel_size_{0};
  const size_t attn_data_parallel_size_{0};
  const size_t attn_cp_size_{1};
  const size_t dcp_size_{1};
  const int deployment_mode_{0};
  const int decode_grouping_{0};
  static constexpr int defalt_device_id_{0};

  // if true, only one thread execute context_decode/decode and context_decode decode run in sync
  bool is_contextdecode_and_decode_run_serially_{true};
  bool is_gemm_fp8_supported_{false};

  // pipeline config.
  ExpertParallelConfig expert_parallel_config_;

  bool is_expert_standalone_ = false;

  bool is_standalone_ = false;
  bool is_distributed_master_ = false;
  bool is_distributed_worker_ = false;
  bool is_distributed_last_worker_ = false;

  // Whether current process is engine process.
  bool is_engine_ = false;

  // The world size and node rank.
  size_t world_size_;
  size_t node_rank_;

  // The master host and port.
  std::string master_host_;
  uint16_t master_port_;

  // Single node or master node of expert parallel mode.
  bool is_expert_chief_ = false;
};

}  // namespace ksana_llm
