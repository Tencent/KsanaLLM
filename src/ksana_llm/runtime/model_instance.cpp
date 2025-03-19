/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/runtime/model_instance.h"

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

#include "ksana_llm/models/baichuan/baichuan_model.h"
#include "ksana_llm/models/chatglm/chatglm_model.h"
#include "ksana_llm/models/deepseek_v3/deepseek_v3_model.h"
#include "ksana_llm/models/gpt/gpt_model.h"
#include "ksana_llm/models/hunyuan_large/hunyuan_large_model.h"
#include "ksana_llm/models/internlm2/internlm2_model.h"
#include "ksana_llm/models/llama/llama_model.h"
#include "ksana_llm/models/mixtral/mixtral_model.h"
#include "ksana_llm/models/qwen/qwen_model.h"
#include "ksana_llm/models/qwen2_moe/qwen2_moe_model.h"
#include "ksana_llm/models/qwen2_vl/qwen2_vl_model.h"

#include "ksana_llm/models_new/hunyuan_large/new_hunyuan_large_model.h"
#include "ksana_llm/models_new/llama/new_llama_model.h"

namespace ksana_llm {

// Create the object and return a shared pointer.
template <template <class> class ClassT>
std::shared_ptr<BaseModel> CreateModel(int rank, std::shared_ptr<BaseWeight> base_weight, ModelConfig& model_config,
                                       std::shared_ptr<Context>& context) {
  std::shared_ptr<BaseModel> model_obj = nullptr;
  switch (model_config.weight_data_type) {
    case DataType::TYPE_FP16:
      model_obj = std::make_shared<ClassT<float16>>(model_config, rank, context, base_weight);
      break;
#ifdef ENABLE_BFLOAT16
    case DataType::TYPE_BF16:
      model_obj = std::make_shared<ClassT<bfloat16>>(model_config, rank, context, base_weight);
      break;
#endif
    case DataType::TYPE_FP32:
      model_obj = std::make_shared<ClassT<float>>(model_config, rank, context, base_weight);
      break;
    default:
      KLLM_THROW(fmt::format("Unsupported Tensor type: {}.", model_config.weight_data_type));
  }
  return model_obj;
}

template <template <class> class ModelType>
void CreateModelInstance(const std::string model_name, ModelConfig& model_config, std::shared_ptr<Context>& context,
                         std::vector<std::shared_ptr<BaseModel>>& models,
                         std::shared_ptr<WeightInstanceInterface>& weight_instance) {
  KLLM_LOG_INFO << "Start to init model instance " << model_name;
  for (int worker_id = 0; worker_id < context->GetTensorParallelSize(); ++worker_id) {
    KLLM_LOG_INFO << "Start to create model on device " << worker_id;
    models.push_back(CreateModel<ModelType>(worker_id, weight_instance->GetWeight(worker_id), model_config, context));
  }
}

void ModelInstance::Load() {
  std::string unified_model_type = model_config_.type;
  // unify it to lower case
  std::transform(unified_model_type.begin(), unified_model_type.end(), unified_model_type.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  const char* s_use_old_common_model = std::getenv("USE_OLD_COMMON_MODEL");
  bool use_new_common_model = true;
  if (s_use_old_common_model != nullptr && strcmp(s_use_old_common_model, "1") == 0) {
    use_new_common_model = false;
  }
  if (unified_model_type.find("llama") != std::string::npos) {
    type = "llama";
    if (use_new_common_model) {
      KLLM_LOG_INFO << "create NewLlamaModel";
      CreateModelInstance<NewLlamaModel>(unified_model_type, model_config_, context_, models_, weight_instance_);
    } else {
      KLLM_LOG_INFO << "create LlamaModel";
      CreateModelInstance<LlamaModel>(unified_model_type, model_config_, context_, models_, weight_instance_);
    }
  } else if (unified_model_type.find("qwen2_moe") != std::string::npos) {
    type = "qwen2_moe";
    CreateModelInstance<Qwen2MoeModel>(unified_model_type, model_config_, context_, models_, weight_instance_);
  } else if (unified_model_type.find("qwen2_vl") != std::string::npos) {
    type = "qwen2_vl";
    CreateModelInstance<Qwen2VLModel>(unified_model_type, model_config_, context_, models_, weight_instance_);
  } else if (unified_model_type.find("qwen") != std::string::npos) {
    type = "qwen";
    CreateModelInstance<QwenModel>(unified_model_type, model_config_, context_, models_, weight_instance_);
  } else if (unified_model_type.find("baichuan") != std::string::npos) {
    type = "baichuan";
    CreateModelInstance<BaichuanModel>(unified_model_type, model_config_, context_, models_, weight_instance_);
  } else if (unified_model_type.find("chatglm") != std::string::npos) {
    type = "chatglm";
    CreateModelInstance<ChatglmModel>(unified_model_type, model_config_, context_, models_, weight_instance_);
  } else if (unified_model_type.find("gpt") != std::string::npos ||
             unified_model_type.find("fairseq-transformer") != std::string::npos) {
    type = "gpt";
    CreateModelInstance<GPTModel>(unified_model_type, model_config_, context_, models_, weight_instance_);
  } else if (unified_model_type.find("mixtral") != std::string::npos) {
    type = "mixtral";
    CreateModelInstance<MixtralModel>(unified_model_type, model_config_, context_, models_, weight_instance_);
  } else if (unified_model_type.find("internlm2") != std::string::npos ||
             unified_model_type.find("internlmxcomposer2") != std::string::npos) {
    type = "internlm2";
    CreateModelInstance<Internlm2Model>(unified_model_type, model_config_, context_, models_, weight_instance_);
  } else if (unified_model_type.find("hunyuan") != std::string::npos && model_config_.is_moe) {
    type = "hunyuan";
    if (use_new_common_model) {
      KLLM_LOG_INFO << "create NewHunyuanLargeModel";
      CreateModelInstance<NewHunyuanLargeModel>(unified_model_type, model_config_, context_, models_, weight_instance_);
    } else {
      KLLM_LOG_INFO << "create HunyuanLargeModel";
      CreateModelInstance<HunyuanLargeModel>(unified_model_type, model_config_, context_, models_, weight_instance_);
    }
  } else if (unified_model_type.find("deepseek_v3") != std::string::npos ||
             unified_model_type.find("deepseek_v2") != std::string::npos) {
    type = "deepseek_v3";
    // deepseek v2 and v3 share a weight and model build process
    CreateModelInstance<DeepSeekV3Model>(unified_model_type, model_config_, context_, models_, weight_instance_);
  } else {
    // Optional weights map
    auto optional_file = Singleton<OptionalFile>::GetInstance();
    std::string& weight_map =
        optional_file->GetOptionalFile(model_config_.path, "weight_map", unified_model_type + "_weight_map.json");
    if (weight_map != "") {
      type = "llama";
      if (use_new_common_model) {
        KLLM_LOG_INFO << "create NewLlamaModel";
        CreateModelInstance<NewLlamaModel>(unified_model_type, model_config_, context_, models_, weight_instance_);
      } else {
        KLLM_LOG_INFO << "create LlamaModel";
        CreateModelInstance<LlamaModel>(unified_model_type, model_config_, context_, models_, weight_instance_);
      }
    } else {
      KLLM_THROW(fmt::format("Model type {} is not supported.", unified_model_type));
    }
  }
}

std::vector<float*> ModelInstance::GetLogitsPtr() {
  std::vector<float*> results;
  for (auto& model : models_) {
    results.push_back(model->GetLogitsPtr());
  }
  return results;
}

std::vector<Tensor> ModelInstance::GetHiddenTensors() {
  std::vector<Tensor> results;
  for (auto& model : models_) {
    results.emplace_back(model->GetHiddenTensor());
  }
  return results;
}

std::vector<Status> ModelInstance::Forward(std::shared_ptr<WorkerGroup> worker_group, InferStage stage,
                                           std::vector<ForwardRequest>& forward_reqs, bool epilogue) {
  std::vector<Status> results;
  for (int worker_id = 0; worker_id < context_->GetTensorParallelSize(); ++worker_id) {
    results.push_back(worker_group->GetWorker(worker_id)->Forward(
        models_[worker_id], weight_instance_->GetWeight(worker_id), stage, forward_reqs, epilogue));
  }
  return results;
}

std::vector<std::future<Status>> ModelInstance::ForwardAsync(std::shared_ptr<WorkerGroup> worker_group,
                                                             InferStage stage,
                                                             std::vector<ForwardRequest>& forward_reqs, bool epilogue,
                                                             RunMode run_mode) {
  std::vector<std::future<Status>> results;
  for (int worker_id = 0; worker_id < context_->GetTensorParallelSize(); ++worker_id) {
    results.push_back(worker_group->GetWorker(worker_id)->ForwardAsync(
        models_[worker_id], weight_instance_->GetWeight(worker_id), stage, forward_reqs, epilogue, run_mode));
  }
  return results;
}

}  // namespace ksana_llm
