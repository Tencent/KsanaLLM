/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <filesystem>
#include <numeric>

#include "ksana_llm/block_manager/block_manager.h"
#include "ksana_llm/utils/memory_utils.h"
#include "tensor.h"
#include "ksana_llm/utils/singleton.h"

namespace ksana_llm {

inline std::shared_ptr<Context> SetTestBlockManager() {
  std::filesystem::path current_path = __FILE__;
  std::filesystem::path parent_path = current_path.parent_path();
  std::filesystem::path config_path_relate = parent_path / "../../../examples/llama7b/ksana_llm.yaml";
  std::string config_path = std::filesystem::absolute(config_path_relate).string();

  Singleton<Environment>::GetInstance()->ParseConfig(config_path);

  BlockManagerConfig block_manager_config;
  Singleton<Environment>::GetInstance()->InitializeBlockManagerConfig();
  Singleton<Environment>::GetInstance()->GetBlockManagerConfig(block_manager_config);
  std::shared_ptr<Context> context = std::make_shared<Context>(1, 1);
  BlockManager* block_manager = new BlockManager(block_manager_config, context);
  SetBlockManager(block_manager);
  return context;
}

inline void ClearTestBlockManager() { delete GetBlockManager(); }

}  // namespace ksana_llm
