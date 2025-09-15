/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "utils/global_context.h"

#include <iostream>
#include <stdexcept>

#include "fmt/core.h"
#include "utils/device_types.h"
#include "utils/device_utils.h"
#include "utils/environment.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {

GlobalContext::GlobalContext(const size_t tensor_parallel_size, const size_t attn_data_parallel_size,
                             const size_t max_multi_batch_size, std::shared_ptr<Environment> env)
    : tensor_parallel_size_(tensor_parallel_size), attn_data_parallel_size_(attn_data_parallel_size) {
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

  is_standalone_ = world_size_ == 1;
  is_chief_ = is_standalone_ || node_rank_ == 0;

  // Initialize expert parallel configure.  Make sure ep share is_chief_ with pp is ok later.
  Singleton<Environment>::GetInstance()->GetExpertParallelConfig(expert_parallel_config_);
  is_expert_chief_ = expert_parallel_config_.expert_world_size == 1 || expert_parallel_config_.expert_node_rank == 0;
  is_expert_standalone_ = expert_parallel_config_.expert_world_size == 1;
}

void GlobalContext::SetEngineProcess(bool is_engine) { is_engine_ = is_engine; }

bool GlobalContext::IsEngine() const { return is_engine_; }

bool GlobalContext::IsStandalone() const { return is_standalone_; }

bool GlobalContext::IsChief() const { return is_chief_; }

bool GlobalContext::IsExpertParallelStandalone() const { return is_expert_standalone_; }

bool GlobalContext::IsExpertParallelChief() const { return is_expert_chief_; }

}  // namespace ksana_llm
