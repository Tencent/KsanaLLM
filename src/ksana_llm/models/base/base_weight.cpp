/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/models/base/base_weight.h"

#include <regex>

#include "ksana_llm/utils/environment.h"
#include "ksana_llm/utils/safetensors_file_saver.h"
#include "ksana_llm/utils/safetensors_file_tensor_loader.h"
#include "ksana_llm/utils/singleton.h"

namespace ksana_llm {

BaseWeight::BaseWeight(const ModelConfig& model_config, int rank, std::shared_ptr<Context> context)
    : context_(context), model_config_(model_config), rank_(rank) {
  Singleton<Environment>::GetInstance()->GetPipelineConfig(pipeline_config_);
  tensor_manager_ = std::make_shared<TensorManager>(rank, weights_map_);

  // extract required layer idx
  for (auto idx = pipeline_config_.lower_layer_idx; idx <= pipeline_config_.upper_layer_idx; ++idx) {
    required_layer_idx_.all.emplace(idx);
  }
  KLLM_LOG_INFO << "CommonWeight IsChief:" << context_->IsChief() << ", layer:[" << pipeline_config_.lower_layer_idx
                << ", " << pipeline_config_.upper_layer_idx << "].";
  // add nextn predict layers
  if (static_cast<int>(pipeline_config_.lower_nextn_layer_idx) >= static_cast<int>(model_config_.num_layer)) {
    for (auto idx = pipeline_config_.lower_nextn_layer_idx; idx <= pipeline_config_.upper_nextn_layer_idx; ++idx) {
      required_layer_idx_.all.emplace(idx);
    }
    KLLM_LOG_INFO << "CommonWeight IsChief:" << context_->IsChief() << ", nextn layer:["
                  << pipeline_config_.lower_nextn_layer_idx << ", " << pipeline_config_.upper_nextn_layer_idx << "].";
  }
  // extract dense and moe layer idx
  for (const auto idx : required_layer_idx_.all) {
    if (!model_config_.is_moe || idx < model_config_.moe_config.first_k_dense_replace) {
      required_layer_idx_.dense.emplace(idx);
    } else {
      required_layer_idx_.moe.emplace(idx);
    }
  }
}

bool BaseWeight::IsPipelineNodeWeight(const std::string& tensor_name) {
  // Start get layer_idx
  int layer_idx = 0;
  std::regex re("\\d+");
  std::smatch match;
  if (std::regex_search(tensor_name, match, re)) {
    std::string layer_idx_str = match.str(0);
    layer_idx = std::stoi(layer_idx_str);
  }  // End get layer_idx
  if (required_layer_idx_.all.find(layer_idx) != required_layer_idx_.all.end()) {
    KLLM_LOG_DEBUG << "The weight named " << tensor_name << " layer idx : " << layer_idx << " loaders on node_rank "
                   << pipeline_config_.node_rank;
    return true;
  }
  return false;
}

bool BaseWeight::TryToLoadWeightsFromCache() {
  ModelFileFormat model_file_format;
  std::filesystem::path cache_path(GetCacheFolder());
  if (std::filesystem::exists(cache_path) && std::filesystem::is_directory(cache_path)) {
    std::vector<std::string> weights_file_list = SearchLocalPath(cache_path, model_file_format);
    for (std::string& file_name : weights_file_list) {
      auto weights_loader = std::make_shared<SafeTensorsLoader>(file_name, model_config_.load_bias);
      const std::vector<std::string>& tensor_name_list = weights_loader->GetTensorNameList();
      for (const std::string& tensor_name : tensor_name_list) {
        if (!IsPipelineNodeWeight(tensor_name)) {
          continue;
        }
        void* weight_ptr;
        size_t weight_size;
        std::vector<size_t> weight_shape = weights_loader->GetTensorShape(tensor_name);
        DataType weight_data_type = weights_loader->GetTensorDataType(tensor_name);
        weights_data_type_map_[tensor_name] = weight_data_type;
        std::tie(weight_ptr, weight_size) = weights_loader->GetTensor(tensor_name);
        Status status = tensor_manager_->AddWeightTensor(tensor_name, weight_shape, weight_data_type);
        if (status.OK()) {
          MemcpyAsync(weights_map_[tensor_name].GetPtr<void>(), weight_ptr, weights_map_[tensor_name].GetTotalBytes(),
                      MEMCPY_HOST_TO_DEVICE, context_->GetMemoryManageStreams()[rank_]);
        } else {
          KLLM_LOG_INFO << fmt::format("Faild to load cache model from {}", cache_path.string());
          return false;
        }
      }
    }
    return true;
  } else {
    KLLM_LOG_INFO << fmt::format("CacheFolder: {} is not exsit, skip load cache", cache_path.string());
  }
  return false;
}

bool BaseWeight::SaveWeightsToCacheFolder() {
  std::filesystem::path target_cache_path(GetCacheFolder());
  if (std::filesystem::exists(target_cache_path) && std::filesystem::is_directory(target_cache_path)) {
    KLLM_LOG_INFO << fmt::format("Skip save cache model: CacheFolder {} exists", target_cache_path.string());
    return true;
  }
  SafetensorsFileSaver saver(target_cache_path.append("model"), rank_, context_, 1024 * 1024 * 1024);
  saver.SaveTensors(weights_map_);
  if (std::filesystem::exists(target_cache_path) && std::filesystem::is_directory(target_cache_path)) {
    KLLM_LOG_INFO << fmt::format("cache model was saved to CacheFolder: {}", target_cache_path.string());
    return true;
  }
  return false;
}

std::string BaseWeight::GetCacheFolder() {
  const char* model_cache_path_env = std::getenv("MODEL_CACHE_PATH");
  std::string base_path = model_config_.path;
  if (model_cache_path_env != nullptr) {
    base_path = std::string(model_cache_path_env);
  }
  std::string model_cache_path = base_path +
                                 fmt::format("/cached_model_{}/tp{}", GetTypeString(model_config_.weight_data_type),
                                             model_config_.tensor_para_size) +
                                 fmt::format("/tp_rank_{}", rank_);
  KLLM_LOG_INFO << fmt::format("using cache folder: {}", model_cache_path);
  return model_cache_path;
}

}  // namespace ksana_llm
