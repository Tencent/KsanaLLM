/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <future>
#include <memory>
#include <string>

#include "ksana_llm/kernels/cast.h"
#include "ksana_llm/models/base/base_model.h"
#include "ksana_llm/runtime/forward_request.h"
#include "ksana_llm/runtime/infer_stage.h"
#include "ksana_llm/runtime/threadpool.h"
#include "ksana_llm/runtime/weight_instance_inferface.h"
#include "ksana_llm/utils/context.h"
#include "ksana_llm/utils/environment.h"
#include "ksana_llm/utils/search_path.h"
#include "ksana_llm/utils/singleton.h"
#include "ksana_llm/utils/tensor.h"

namespace ksana_llm {
class Worker;
class WorkerGroup;

class ModelInstance {
 public:
  ModelInstance(const ModelConfig& model_config, std::shared_ptr<Context> context,
                std::shared_ptr<WeightInstanceInterface>& weight_instance)
      : model_config_(model_config), context_(context), weight_instance_(weight_instance) {
    loader_models_threadpool_ = std::make_shared<ThreadPool>(context->GetTensorParallelSize());
    loader_models_threadpool_->Start();
  }

  ~ModelInstance() {
    models_.clear();
    loader_models_threadpool_->Stop();
  }
  // Load model with specified model config.
  void Load();

  // The instance name.
  std::string name;
  std::string type;

  std::vector<Status> Forward(std::shared_ptr<WorkerGroup> worker_group, InferStage stage,
                              std::vector<ForwardRequest>& forward_reqs, bool epilogue);

  std::vector<std::future<Status>> ForwardAsync(std::shared_ptr<WorkerGroup> worker_group, InferStage stage,
                                                std::vector<ForwardRequest>& forward_reqs, bool epilogue,
                                                RunMode run_mode = RunMode::kMain);

  // Get  the data type.
  DataType GetWeightDataType() { return model_config_.weight_data_type; }

  // Get the base ptr of model's logits buf.
  std::vector<float*> GetLogitsPtr();

  // Get the tensors of model's hidden states.
  std::vector<Tensor> GetHiddenTensors();

  const ModelConfig& GetModelConfig() { return model_config_; }

  size_t GetMaxTokenNum() { return model_config_.max_token_num; }

  uint32_t GetLayerNum() {
    static bool initialized = false;
    if (!initialized) {
      Singleton<Environment>::GetInstance()->GetPipelineConfig(pipeline_config_);
      initialized = true;
    }
    return (pipeline_config_.upper_layer_idx - pipeline_config_.lower_layer_idx + 1);
  }

  static void Reset() {
    KLLM_LOG_INFO << "ModelInstance::Reset clear models and weights.";
    models_.clear();
  }

 private:
  // The model config.
  ModelConfig model_config_;

  PipelineConfig pipeline_config_;

  // The global context.
  std::shared_ptr<Context> context_ = nullptr;
  std::shared_ptr<WeightInstanceInterface> weight_instance_;

  // The base model and weight, shared by all model instances.
  static std::vector<std::shared_ptr<BaseModel>> models_;
  std::shared_ptr<ThreadPool> loader_models_threadpool_ = nullptr;
};

}  // namespace ksana_llm
