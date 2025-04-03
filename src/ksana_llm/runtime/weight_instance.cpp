/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/runtime/weight_instance.h"

#include <future>
#include <memory>
#include <vector>

#include "ksana_llm/runtime/worker.h"
#include "ksana_llm/utils/device_types.h"
#include "ksana_llm/utils/get_custom_weight_name.h"
#include "ksana_llm/utils/logger.h"
#include "ksana_llm/utils/optional_file.h"
#include "ksana_llm/utils/status.h"
#include "nlohmann/json.hpp"

#include "ksana_llm/models/baichuan/baichuan_weight.h"
#include "ksana_llm/models/chatglm/chatglm_weight.h"
#include "ksana_llm/models/deepseek_v3/deepseek_v3_weight.h"
#include "ksana_llm/models/gpt/gpt_weight.h"
#include "ksana_llm/models/hunyuan_large/hunyuan_large_weight.h"
#include "ksana_llm/models/internlm2/internlm2_weight.h"
#include "ksana_llm/models/llama/llama_weight.h"
#include "ksana_llm/models/mixtral/mixtral_weight.h"
#include "ksana_llm/models/qwen/qwen_weight.h"
#include "ksana_llm/models/qwen2_moe/qwen2_moe_weight.h"
#include "ksana_llm/models/qwen2_vl/qwen2_vl_weight.h"

#include "ksana_llm/utils/gguf_file_tensor_loader.h"
#include "ksana_llm/utils/pytorch_file_tensor_loader.h"
#include "ksana_llm/utils/safetensors_file_tensor_loader.h"

#include "ksana_llm/model_loader/config_parser/model_config_parser.h"
#include "ksana_llm/model_loader/weight_loader/model_weight_loader.h"

namespace ksana_llm {

// Create the object and return a shared pointer.
template <template <class> class ClassT, class... Args>
std::shared_ptr<BaseWeight> CreateModelWeight(int rank, ModelConfig& model_config, std::shared_ptr<Context>& context) {
  std::shared_ptr<BaseWeight> model_obj = nullptr;
  switch (model_config.weight_data_type) {
    case DataType::TYPE_FP16:
      model_obj = std::make_shared<ClassT<float16>>(model_config, rank, context);
      break;
#ifdef ENABLE_BFLOAT16
    case DataType::TYPE_BF16:
      model_obj = std::make_shared<ClassT<bfloat16>>(model_config, rank, context);
      break;
#endif
    case DataType::TYPE_FP32:
      model_obj = std::make_shared<ClassT<float>>(model_config, rank, context);
      break;
    default:
      KLLM_THROW(fmt::format("Unsupported Tensor type: {}.", model_config.weight_data_type));
  }
  return model_obj;
}

template <template <class> class WeightType>
void CreateWeightInstance(const std::string model_name, ModelConfig& model_config, std::shared_ptr<Context>& context,
                          std::vector<std::shared_ptr<BaseWeight>>& weights) {
  KLLM_LOG_INFO << "Start to init model instance " << model_name;
  for (int worker_id = 0; worker_id < context->GetTensorParallelSize(); ++worker_id) {
    KLLM_LOG_INFO << "Start to create empty model weight on device " << worker_id;
    weights.push_back(CreateModelWeight<WeightType>(worker_id, model_config, context));
  }
}

void WeightInstance::CreateWeightInstances() {
  std::string unified_model_type = model_config_.type;
  // unify it to lower case
  std::transform(unified_model_type.begin(), unified_model_type.end(), unified_model_type.begin(),
                 [](unsigned char c) { return std::tolower(c); });

  if (unified_model_type.find("llama") != std::string::npos) {
    CreateWeightInstance<LlamaWeight>(unified_model_type, model_config_, context_, weights_);
  } else if (unified_model_type.find("qwen2_moe") != std::string::npos) {
    CreateWeightInstance<Qwen2MoeWeight>(unified_model_type, model_config_, context_, weights_);
  } else if (unified_model_type.find("qwen2_vl") != std::string::npos) {
    CreateWeightInstance<Qwen2VLWeight>(unified_model_type, model_config_, context_, weights_);
  } else if (unified_model_type.find("qwen") != std::string::npos) {
    CreateWeightInstance<QwenWeight>(unified_model_type, model_config_, context_, weights_);
  } else if (unified_model_type.find("baichuan") != std::string::npos) {
    CreateWeightInstance<BaichuanWeight>(unified_model_type, model_config_, context_, weights_);
  } else if (unified_model_type.find("chatglm") != std::string::npos) {
    CreateWeightInstance<ChatglmWeight>(unified_model_type, model_config_, context_, weights_);
  } else if (unified_model_type.find("gpt") != std::string::npos ||
             unified_model_type.find("fairseq-transformer") != std::string::npos) {
    CreateWeightInstance<GPTWeight>(unified_model_type, model_config_, context_, weights_);
  } else if (unified_model_type.find("mixtral") != std::string::npos) {
    CreateWeightInstance<MixtralWeight>(unified_model_type, model_config_, context_, weights_);
  } else if (unified_model_type.find("internlm2") != std::string::npos ||
             unified_model_type.find("internlmxcomposer2") != std::string::npos) {
    CreateWeightInstance<Internlm2Weight>(unified_model_type, model_config_, context_, weights_);
  } else if (unified_model_type.find("hunyuan") != std::string::npos && model_config_.is_moe) {
    CreateWeightInstance<HunyuanLargeWeight>(unified_model_type, model_config_, context_, weights_);
  } else if (unified_model_type.find("deepseek_v3") != std::string::npos ||
             unified_model_type.find("deepseek_v2") != std::string::npos) {
    CreateWeightInstance<DeepSeekV3Weight>(unified_model_type, model_config_, context_, weights_);
  } else {
    // Optional weights map
    auto optional_file = Singleton<OptionalFile>::GetInstance();
    std::string& weight_map =
        optional_file->GetOptionalFile(model_config_.path, "weight_map", unified_model_type + "_weight_map.json");
    if (weight_map != "") {
      CreateWeightInstance<LlamaWeight>(unified_model_type, model_config_, context_, weights_);
    } else {
      KLLM_THROW(fmt::format("Model type {} is not supported.", unified_model_type));
    }
  }
}

void WeightInstance::Load() {
  static const char* enable_new_loader = std::getenv("ENABLE_NEW_LOADER");
  bool use_new_loader = (enable_new_loader != nullptr && strcmp(enable_new_loader, "1") == 0);
  if (use_new_loader) {
    ModelConfigParser model_config_parser;

    std::shared_ptr<BaseModelConfig> model_config;
    Status status = model_config_parser.ParseModelConfig(model_config_.path, model_config);
    STATUS_CHECK_FAILURE(status);

    ModelWeightLoader weight_loader(Singleton<Environment>::GetInstance(), context_);

    std::vector<std::shared_ptr<ModelWeight>> dev_weights;
    status = weight_loader.LoadWeights(model_config, dev_weights);
    STATUS_CHECK_FAILURE(status);

    for (auto weight : dev_weights) {
      weights_.push_back(weight);
    }
    return;
  }

  CreateWeightInstances();
  bool loaded_from_cache = false;
  LoadWeightsAndModelsMap(loaded_from_cache);
  if (loaded_from_cache) {
    KLLM_LOG_INFO << "Model was loaded from cache";
  }
}

void WeightInstance::SetEmbeddingsConfig() {
  for (auto& weight : weights_) {
    if (weight) {
      weight->SetEmbeddingsConfig();
    }
  }
}
/*
 * embed_token.weight 和 lm_head.weight 的检查和替换逻辑如下表所示：
 * （第一列为模型config.json中是否存在参数tie_word_embeddings）
 * （第二列为参数tie_word_embeddings实际默认值）
 *  (第三列为是否存在lm_head.weight)
 *  (第四列为embed_token.weight是否替换lm_head.weight)
 *   +-----------+--------+---------------+-------------+
 *   | exist tie | value  | exist lm_head | is replace  |
 *   +-----------+--------+---------------+-------------+
 *   |           |        |     true      |     NO      |
 *   |           |  true  +---------------+-------------|
 *   |           |        |     false     |     YES     |
 *   | false     +--------+---------------+-------------+
 *   |           |        |     true      |     NO      |
 *   |           |  false +---------------+-------------|
 *   |           |        |     false     |     YES     |
 *   +-----------+--------+---------------+-------------+
 *   |           |        |     true      |     YES     |
 *   |           |  true  +---------------+-------------|
 *   |           |        |     false     |     YES     |
 *   |  true     +--------+---------------+-------------+
 *   |           |  false |     true      |     NO      |
 *   +-----------+--------+---------------+-------------+
 */
void WeightInstance::CheckTieEmbeddings(int weight_file_size) {
  if (weight_file_size <= 1 || model_config_.exist_tie_embeddings_param) {
    return;
  }
  // When the quantity of weight files exceeds 1, retrieve the "index.json" file mapping the names of the weights
  // under the model path.
  for (const auto& entry : std::filesystem::directory_iterator(model_config_.path)) {
    std::string index_filename = entry.path().filename().string();
    if (index_filename.size() > 11 && index_filename.substr(index_filename.size() - 11) == ".index.json") {
      std::ifstream file(entry.path());
      nlohmann::json weights_index_json;
      file >> weights_index_json;
      if (!weights_index_json["weight_map"].contains("lm_head.weight") &&
          !weights_index_json["weight_map"].contains("transformer.output_layer.weight")) {
        SetEmbeddingsConfig();
        KLLM_LOG_INFO
            << "tie_word_embeddings param and lm_head.weight are not exist, replace it with embedd_tokens.weight";
        break;
      }
    }
  }
}

void WeightInstance::CheckTieEmbeddings(std::vector<std::string>& custom_name_list) {
  if (!model_config_.exist_tie_embeddings_param) {
    // When the quantity of weight files is equal to 1, the weight file should be loaded directly before the name search
    // is performed.
    std::string lm_head_weight = "lm_head.weight";
    auto exist_lm_head = std::find(custom_name_list.begin(), custom_name_list.end(), lm_head_weight);
    if (exist_lm_head == custom_name_list.end()) {
      SetEmbeddingsConfig();
      KLLM_LOG_INFO
          << "tie_word_embeddings param and lm_head.weight are not exist, replace it with the embedd_tokens.weight";
    }
  }
}

void WeightInstance::LoadWeightsAndModelsMap(bool& loaded_from_cache) {
  if (std::getenv("ENABLE_MODEL_CACHE") != nullptr) {
    loaded_from_cache = TryToLoadWeightsFromCache();
  }
  if (!loaded_from_cache) {
    LoadWeights();
  }
  if (std::getenv("ENABLE_MODEL_CACHE") != nullptr && !loaded_from_cache) {
    SaveWeightsToCache();
  }
  ProcessWeights();
}

bool WeightInstance::SaveWeightsToCache() {
  KLLM_LOG_INFO << "rockstart ro save";
  std::vector<std::future<void>> save_weight_tasks;

  for (int worker_id = 0; worker_id < context_->GetTensorParallelSize(); ++worker_id) {
    save_weight_tasks.push_back(loader_weight_threadpool_->Submit([worker_id, this]() {
      StreamSynchronize(this->context_->GetMemoryManageStreams()[worker_id]);
      this->weights_[worker_id]->SaveWeightsToCacheFolder();
      StreamSynchronize(this->context_->GetMemoryManageStreams()[worker_id]);
      return;
    }));
  }
  for (auto&& save_weight_task : save_weight_tasks) {
    save_weight_task.get();
  }
  KLLM_LOG_INFO << "rock end ro save rock";
  return true;
}

bool WeightInstance::TryToLoadWeightsFromCache() {
  auto start_time = std::chrono::high_resolution_clock::now();
  std::vector<std::future<bool>> load_weight_tasks;
  for (size_t worker_id = 0; worker_id < context_->GetTensorParallelSize(); ++worker_id) {
    load_weight_tasks.push_back(loader_weight_threadpool_->Submit([worker_id, this]() {
      bool res = this->weights_[worker_id]->TryToLoadWeightsFromCache();
      StreamSynchronize(this->context_->GetMemoryManageStreams()[worker_id]);
      return res;
    }));
  }
  bool is_succss = true;
  for (auto&& load_weight_task : load_weight_tasks) {
    is_succss = is_succss && load_weight_task.get();
  }
  std::chrono::duration<double> elapsed = std::chrono::high_resolution_clock::now() - start_time;
  KLLM_LOG_INFO << fmt::format("load cache cost: {} seconds", elapsed.count());
  if (is_succss) {
    KLLM_LOG_INFO << "Load model from cache successfully";
  }
  return is_succss;
}

void WeightInstance::LoadWeights() {
  auto start_time = std::chrono::high_resolution_clock::now();
  ModelFileFormat model_file_format;
  std::vector<std::string> weights_file_list = SearchLocalPath(model_config_.path, model_file_format);
  int weight_file_size = weights_file_list.size();
  CheckTieEmbeddings(weight_file_size);

  for (std::string& file_name : weights_file_list) {
    std::shared_ptr<BaseFileTensorLoader> weights_loader = nullptr;
    if (model_file_format == SAFETENSORS) {
      weights_loader = std::make_shared<SafeTensorsLoader>(file_name, model_config_.load_bias);
    } else if (model_file_format == GGUF) {
      weights_loader = std::make_shared<GGUFFileTensorLoader>(file_name, model_config_.load_bias);
    } else {
      weights_loader = std::make_shared<PytorchFileTensorLoader>(file_name, model_config_.load_bias);
    }
    std::vector<std::string> weight_name_list = weights_loader->GetTensorNameList();
    std::vector<std::string> custom_name_list;
    GetCustomNameList(model_config_.path, model_config_.type, weight_name_list, custom_name_list, model_file_format);
    if (weight_file_size == 1) {
      CheckTieEmbeddings(custom_name_list);
    }

    std::vector<std::future<void>> get_weight_tasks;

    for (int worker_id = 0; worker_id < context_->GetTensorParallelSize(); ++worker_id) {
      get_weight_tasks.push_back(
          loader_weight_threadpool_->Submit([worker_id, this, &weights_loader, &weight_name_list, &custom_name_list]() {
            this->weights_[worker_id]->LoadWeightsFromFile(weights_loader, weight_name_list, custom_name_list);
            StreamSynchronize(this->context_->GetMemoryManageStreams()[worker_id]);
            return;
          }));
    }
    for (auto&& get_weight_task : get_weight_tasks) {
      get_weight_task.get();
    }
  }
  std::chrono::duration<double> elapsed = std::chrono::high_resolution_clock::now() - start_time;
  KLLM_LOG_INFO << fmt::format("load cost: {} seconds", elapsed.count());
}

void WeightInstance::ProcessWeights() {
  auto start_time = std::chrono::high_resolution_clock::now();
  std::vector<std::future<void>> process_weight_tasks;
  for (int worker_id = 0; worker_id < context_->GetTensorParallelSize(); ++worker_id) {
    process_weight_tasks.push_back(loader_weight_threadpool_->Submit([worker_id, this]() {
      this->weights_[worker_id]->ProcessWeights();
      return;
    }));
  }
  for (auto&& process_weight_task : process_weight_tasks) {
    process_weight_task.get();
  }
  std::chrono::duration<double> elapsed = std::chrono::high_resolution_clock::now() - start_time;
  KLLM_LOG_INFO << fmt::format("process cost: {} seconds", elapsed.count());
}

}  // namespace ksana_llm
