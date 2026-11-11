/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "configure/global_context.h"

#include <iostream>
#include <stdexcept>

#include "configure/environment.h"
#include "configure/schedule_config_parser.h"
#include "device/device_types.h"
#include "device/device_utils.h"
#include "fmt/core.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {

GlobalContext::GlobalContext(const size_t tensor_parallel_size, const size_t attn_data_parallel_size,
                             const size_t max_multi_batch_size, std::shared_ptr<Environment> env,
                             const size_t attn_cp_size, const size_t dcp_size, const int deployment_mode,
                             const int decode_grouping)
    : tensor_parallel_size_(tensor_parallel_size),
      attn_data_parallel_size_(attn_data_parallel_size),
      attn_cp_size_(attn_cp_size),
      dcp_size_(dcp_size),
      deployment_mode_(deployment_mode),
      decode_grouping_(decode_grouping) {
  env_ = env;
}

void GlobalContext::InitDistributedConfig() {
  // Initialize pipeline configure.
  PipelineConfig pipeline_config_;
  env_->GetPipelineConfig(pipeline_config_);

  world_size_ = pipeline_config_.world_size;
  node_rank_ = pipeline_config_.node_rank;

  master_host_ = pipeline_config_.master_host;
  master_port_ = pipeline_config_.master_port;

  is_standalone_ = (world_size_ == 1);
  is_distributed_master_ = (world_size_ > 1) && (node_rank_ == 0);
  is_distributed_worker_ = (world_size_ > 1) && (node_rank_ > 0);
  is_distributed_last_worker_ = (world_size_ > 1) && (node_rank_ == (world_size_ - 1));

  // Initialize expert parallel configure.  Make sure ep share is_chief_ with pp is ok later.
  env_->GetExpertParallelConfig(expert_parallel_config_);
  is_expert_chief_ = expert_parallel_config_.expert_world_size == 1 || expert_parallel_config_.expert_node_rank == 0;
  // Para-only EP (world==1, para>1) needs a cross-rank EP domain only in DeepEP mode; otherwise
  // it dispatches inside the TP group via expert_map. Aligning with MoeLayer's using_deepep_
  // keeps non-DeepEP platforms (e.g. Kunlun) from creating a DeepEPWrapper during EP config sync.
  RuntimeConfig runtime_config;
  env_->GetRuntimeConfig(runtime_config);
  const bool deep_ep_mode = runtime_config.moe_all_to_all_mode != MoeAllToAllMode::DISABLED;
  is_expert_standalone_ = expert_parallel_config_.expert_world_size == 1 &&
                          (expert_parallel_config_.expert_para_size == 1 || !deep_ep_mode);
}

size_t GlobalContext::GetMtpStepNum() const {
  BatchSchedulerConfig config;
  env_->GetBatchSchedulerConfig(config);
  return config.mtp_step_num;
}

size_t GlobalContext::GetEagle3StepNum() const {
  BatchSchedulerConfig config;
  env_->GetBatchSchedulerConfig(config);
  return config.eagle3_step_num;
}

size_t GlobalContext::GetDraftStepNum() const {
  BatchSchedulerConfig config;
  env_->GetBatchSchedulerConfig(config);
  return config.mtp_step_num + config.eagle3_step_num;
}

size_t GlobalContext::GetDSparkBlockSize() const {
  auto base_cfg = env_->GetBaseModelConfig();
  return base_cfg && base_cfg->dspark ? base_cfg->dspark->dspark_block_size : 0;
}

int GlobalContext::GetDSparkNoiseTokenId() const {
  auto base_cfg = env_->GetBaseModelConfig();
  return base_cfg && base_cfg->dspark ? static_cast<int>(base_cfg->dspark->dspark_noise_token_id) : 0;
}

size_t GlobalContext::GetMaxPpBatchNum() const {
  BatchSchedulerConfig config;
  env_->GetBatchSchedulerConfig(config);
  return config.max_pp_batch_num;
}

void GlobalContext::SetEngineProcess(bool is_engine) { is_engine_ = is_engine; }

bool GlobalContext::IsEngine() const { return is_engine_; }

bool GlobalContext::IsStandalone() const { return is_standalone_; }

bool GlobalContext::IsDistributedMaster() const { return is_distributed_master_; }

bool GlobalContext::IsDistributedWorker() const { return is_distributed_worker_; }

bool GlobalContext::IsDistributedLastWorker() const { return is_distributed_last_worker_; }

bool GlobalContext::IsDistributedResultReporter() const { return is_distributed_last_worker_; }

bool GlobalContext::IsExpertParallelStandalone() const { return is_expert_standalone_; }

bool GlobalContext::IsExpertParallelChief() const { return is_expert_chief_; }

bool GlobalContext::IsSamplingNode() const { return is_standalone_ || is_distributed_last_worker_; }

}  // namespace ksana_llm
