/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "runtime/model_instance.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "device/device_types.h"
#include "utils/logger.h"
#include "utils/optional_file.h"
#include "utils/status.h"

#include "models/arc_hunyuan_video/arc_hunyuan_video_model.h"
#include "models/bge_reranker_minicpm/bge_reranker_minicpm_model.h"
#include "models/chatglm/chatglm_model.h"
#include "models/deepseek_v3/deepseek_v3_model.h"
#include "models/deepseek_v4/deepseek_v4_model.h"
#include "models/deepseek_v41/deepseek_v41_model.h"
#include "models/glm4_moe/glm4_moe_model.h"
#include "models/glm5_next/glm5_next_model.h"
#include "models/gpt_moe/gpt_moe_model.h"
#include "models/hunyuan_turbo/hunyuan_turbo_model.h"
#include "models/hy_v3/hy_v3_model.h"
#include "models/internlm2/internlm2_model.h"
#include "models/internlmxcomposer2/internlmxcomposer2_model.h"
#include "models/kimi_k3/kimi_k3_model.h"
#include "models/kimi_linear/kimi_linear_model.h"
#include "models/llama/llama_model.h"
#include "models/mixtral/mixtral_model.h"
#include "models/qwen/qwen_embedding_model.h"
#include "models/qwen/qwen_model.h"
#include "models/qwen2_moe/qwen2_moe_model.h"
#include "models/qwen3_5/qwen3_5_model.h"
#include "models/qwen3_5_moe/qwen3_5_moe_model.h"
#include "models/qwen3_moe/qwen3_moe_model.h"
#include "models/qwen4_exp/qwen4_exp_model.h"

namespace ksana_llm {

template <class ModelType>
void CreateModelInstance(RuntimeConfig& runtime_config, std::shared_ptr<Context>& context,
                         std::shared_ptr<BaseModel>& model_instance, std::shared_ptr<BaseWeight>& weight,
                         std::shared_ptr<BaseModelCacheLayout> block_cache_layout) {
  size_t worker_id = context->device->GetDeviceId();
  KLLM_LOG_INFO << "Start to create model on device " << worker_id;
  model_instance = std::make_shared<ModelType>(runtime_config, worker_id, context, weight, block_cache_layout);
}

void ModelInstance::Load() {
  std::string unified_model_type = base_cfg_->type;
  // unify it to lower case
  std::transform(unified_model_type.begin(), unified_model_type.end(), unified_model_type.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (unified_model_type.find("llama") != std::string::npos) {
    type = "llama";
    CreateModelInstance<LlamaModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("qwen4_exp") != std::string::npos) {
    // Matched before "qwen3_5_moe" / "qwen" so the qwen4_exp text_config's
    // model_type keyword lands on the Qwen4ExpModel derived class instead of
    // falling through to Qwen35MoeModel.
    type = "qwen4_exp";
    CreateModelInstance<Qwen4ExpModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("qwen3_5_moe") != std::string::npos) {
    type = "qwen3_5_moe";
    CreateModelInstance<Qwen35MoeModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("qwen3_5") != std::string::npos) {
    type = "qwen3_5";
    CreateModelInstance<Qwen35Model>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("qwen3_moe") != std::string::npos) {
    type = "qwen3_moe";
    CreateModelInstance<Qwen3MoeModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("qwen3") != std::string::npos) {
    type = "qwen3";
    if (base_cfg_->is_embedding_model) {
      CreateModelInstance<QwenEmbeddingModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
    } else {
      CreateModelInstance<QwenModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
    }
  } else if (unified_model_type.find("qwen2_moe") != std::string::npos) {
    type = "qwen2_moe";
    CreateModelInstance<Qwen2MoeModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("qwen") != std::string::npos) {
    type = "qwen";
    // or qwen2_vl
    CreateModelInstance<QwenModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("chatglm") != std::string::npos) {
    type = "chatglm";
    CreateModelInstance<ChatglmModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("gpt_moe") != std::string::npos) {
    CreateModelInstance<GptMoeModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("internlm2") != std::string::npos ||
             unified_model_type.find("internvl_chat") != std::string::npos) {
    type = "internlm2";
    CreateModelInstance<Internlm2Model>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("internlmxcomposer2") != std::string::npos) {
    type = "internlm2";
    CreateModelInstance<InternlmxComposer2Model>(runtime_config_, context_, model_instance_, weight_,
                                                 block_cache_layout_);
  } else if (unified_model_type.find("arc_hunyuan_video") !=
             std::string::npos) {  // 要放在普通hunyuan的前面，避免错误匹配
    type = "arc_hunyuan_video";
    CreateModelInstance<ArcHunyuanVideoModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("hunyuan") != std::string::npos) {
    type = "hunyuan";
    CreateModelInstance<HunyuanTurboModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("mixtral") != std::string::npos) {
    type = "mixtral";
    CreateModelInstance<MixtralModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("glm5_next") != std::string::npos) {
    type = "glm5_next";
    CreateModelInstance<Glm5NextModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("glm4_moe") != std::string::npos) {
    type = "glm4_moe";
    CreateModelInstance<Glm4MoeModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("hy_v3") != std::string::npos) {
    type = "hy_v3";
    CreateModelInstance<HyV3Model>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("deepseek_v41") != std::string::npos) {
    type = "deepseek_v41";
    CreateModelInstance<DeepSeekV41Model>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("deepseek_v4") != std::string::npos) {
    type = "deepseek_v4";
    CreateModelInstance<DeepSeekV4Model>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("kimi_k3") != std::string::npos) {
    type = "kimi_k3";
    CreateModelInstance<KimiK3Model>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("kimi_linear") != std::string::npos) {
    type = "kimi_linear";
    CreateModelInstance<KimiLinearModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("deepseek") != std::string::npos ||
             unified_model_type.find("kimi_k2") != std::string::npos ||
             unified_model_type.find("glm_moe_dsa") != std::string::npos) {
    type = "deepseek_v3";
    CreateModelInstance<DeepSeekV3Model>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
  } else if (unified_model_type.find("minicpm") != std::string::npos) {
    type = "minicpm";
    CreateModelInstance<BgeRerankerMinicpmModel>(runtime_config_, context_, model_instance_, weight_,
                                                 block_cache_layout_);
  } else {
    // Optional weights map
    auto optional_file = Singleton<OptionalFile>::GetInstance();
    std::string& weight_map =
        optional_file->GetOptionalFile(base_cfg_->path, "weight_map", unified_model_type + "_weight_map.json");
    if (weight_map != "") {
      type = "llama";
      CreateModelInstance<LlamaModel>(runtime_config_, context_, model_instance_, weight_, block_cache_layout_);
    } else {
      KLLM_THROW(fmt::format("Model type {} is not supported.", unified_model_type));
    }
  }

  // Register inflight resources now that the base model is ready.
  // Precondition: SetInflightResourceManager() must have been called before Load()
  // (ModelRunner::Start() is responsible for this). If not, registration would be
  // silently skipped and PrepareCompressor would crash on the first forward step.
  KLLM_CHECK_WITH_INFO(inflight_resource_mgr_ != nullptr,
                       "ModelInstance::Load: inflight_resource_mgr_ is null. "
                       "SetInflightResourceManager() must be called before Load(). "
                       "Ensure ModelRunner::Start() runs before the LoadModel IPC request arrives.");
  model_instance_->RegisterInflightResources(*inflight_resource_mgr_);
  model_instance_->SetInflightResourceManager(inflight_resource_mgr_);
  KLLM_LOG_INFO << "ModelInstance::Load: inflight resources registered";
}

void ModelInstance::SetBlockCacheLayout(std::shared_ptr<BaseModelCacheLayout> block_cache_layout) {
  block_cache_layout_ = block_cache_layout;
}

float* ModelInstance::GetLogitsPtr() { return model_instance_->GetLogitsPtr(); }

DataType ModelInstance::GetLogitsDtype() const { return model_instance_->GetLogitsDtype(); }

float* ModelInstance::GetPromptScoresPtr() { return model_instance_->GetPromptScoresPtr(); }

size_t ModelInstance::GetPromptScoresCapacity() const { return model_instance_->GetPromptScoresCapacity(); }

Status ModelInstance::Forward(std::shared_ptr<BaseWeight> weight, InferStage stage,
                              std::vector<ForwardRequest>& forward_reqs, HiddenUnitDeviceBuffer* hidden_unit,
                              RunMode run_mode, size_t model_input_slot, const int64_t* prev_ring_dev,
                              bool gpu_input_already_prepared) {
  return model_instance_->Forward(weight, forward_reqs, hidden_unit, run_mode, model_input_slot, prev_ring_dev,
                                  gpu_input_already_prepared);
}

Status ModelInstance::ForwardHead(std::vector<ForwardRequest>& forward_reqs, size_t step_index,
                                  const uint32_t* prev_step_tokens_dev) {
  return model_instance_->ForwardHead(forward_reqs, step_index, prev_step_tokens_dev);
}

Status ModelInstance::PrepareModelInputGpu(std::vector<ForwardRequest>& forward_reqs, RunMode run_mode,
                                           size_t model_input_slot) {
  return model_instance_->PrepareModelInputGpu(forward_reqs, run_mode, model_input_slot);
}

void ModelInstance::GetCurBatchPairs(size_t model_input_slot, const int64_t** out_pairs_dev, int* out_batch_size) {
  if (model_instance_ == nullptr) {
    if (out_pairs_dev) *out_pairs_dev = nullptr;
    if (out_batch_size) *out_batch_size = 0;
    return;
  }
  model_instance_->GetCurBatchPairs(model_input_slot, out_pairs_dev, out_batch_size);
}

void ModelInstance::SetInflightResourceManager(InflightResourceManager* mgr) {
  // Store the pointer so Load() can use it for registration. Registration is
  // always performed inside Load() once the base model is available.
  inflight_resource_mgr_ = mgr;
}

void ModelInstance::SetForwardProfileMetrics(ProfileMetrics* pm, ForwardPerfMetrics* current) {
  if (model_instance_) {
    model_instance_->SetForwardProfileMetrics(pm, current);
  }
}

void ModelInstance::SetModelPerfTensorSaveContext(const ModelPerfTensorSaveContext& context) {
  if (model_instance_) {
    auto context_with_model_shape = context;
    context_with_model_shape.expected_hidden_size = base_cfg_->hidden_units;
    model_instance_->SetModelPerfTensorSaveContext(context_with_model_shape);
  }
}

}  // namespace ksana_llm
