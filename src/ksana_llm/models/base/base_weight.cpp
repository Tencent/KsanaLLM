/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/models/base/base_weight.h"

#include <future>
#include <regex>

#include "ksana_llm/runtime/threadpool.h"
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
  if (!std::filesystem::exists(cache_path) || !std::filesystem::is_directory(cache_path)) {
    KLLM_LOG_INFO << fmt::format("CacheFolder: {} does not exist, skip load cache", cache_path.string());
    return false;
  }
  struct TensorInfo {
    std::string tensor_name;
    std::vector<size_t> shape;
    DataType data_type;
    void* weight_ptr;
    TensorInfo(std::string name, std::vector<size_t> shp, DataType type, void* ptr)
        : tensor_name(std::move(name)), shape(std::move(shp)), data_type(type), weight_ptr(ptr) {}
  };
  std::vector<std::string> weights_file_list = SearchLocalPath(cache_path, model_file_format);
  const size_t file_count = weights_file_list.size();
  std::vector<std::shared_ptr<SafeTensorsLoader>> loaders(file_count);
  std::vector<std::vector<TensorInfo>> tensor_infos_per_file(file_count);
  std::shared_ptr<ThreadPool> worker_loader_threadpool = std::make_shared<ThreadPool>(16);
  worker_loader_threadpool->Start();
  // Phase 1: Parallel file loading and parsing
  std::atomic<bool> all_ok = true;
  std::vector<std::future<void>> futures;
  for (size_t i = 0; i < file_count; ++i) {
    const std::string& file_name = weights_file_list[i];
    futures.push_back(worker_loader_threadpool->Submit([&, i, file_name]() {
      try {
        auto loader = std::make_shared<SafeTensorsLoader>(file_name, model_config_.load_bias);
        const auto& tensor_names = loader->GetTensorNameList();
        std::vector<TensorInfo> local_infos;
        for (const std::string& tensor_name : tensor_names) {
          if (!IsPipelineNodeWeight(tensor_name)) {
            continue;
          }
          auto shape = loader->GetTensorShape(tensor_name);
          auto data_type = loader->GetTensorDataType(tensor_name);
          auto [weight_ptr, weight_size] = loader->GetTensor(tensor_name);
          local_infos.emplace_back(tensor_name, std::move(shape), data_type, weight_ptr);
        }
        loaders[i] = std::move(loader);
        tensor_infos_per_file[i] = std::move(local_infos);
      } catch (...) {
        all_ok = false;
      }
    }));
  }
  // Wait for all file processing
  for (auto& future : futures) future.wait();
  if (!all_ok) {
    KLLM_LOG_INFO << "Error occurred during parallel file loading";
    return false;
  }
  // Phase 2: Sequential tensor processing with CUDA operations
  for (auto& sub_vec : tensor_infos_per_file) {
    for (const auto& info : sub_vec) {
      weights_data_type_map_[info.tensor_name] = info.data_type;
      Status status = tensor_manager_->AddWeightTensor(info.tensor_name, info.shape, info.data_type);
      if (!status.OK()) {
        KLLM_LOG_INFO << fmt::format("Failed to add tensor {}: {}", info.tensor_name, status.ToString());
        worker_loader_threadpool->Stop();
        return false;
      }
      MemcpyAsync(weights_map_[info.tensor_name].GetPtr<void>(), info.weight_ptr,
                  weights_map_[info.tensor_name].GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                  context_->GetMemoryManageStreams()[rank_]);
    }
  }
  StreamSynchronize(context_->GetMemoryManageStreams()[rank_]);
  worker_loader_threadpool->Stop();
  return true;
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
