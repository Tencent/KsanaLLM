/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "cache_manager/cache_manager_interface.h"
#include "configure/environment.h"
#include "helpers/model_test_helper.h"
#include "models/base/buffer_manager.h"
#include "models/base/forwarding_context.h"
#include "models/base/layer_creation_context.h"
#include "profiler/profile_event.h"

#include "layers/cast_layer.h"
#include "models/base/fake_weight_for_test.h"
#include "models/common/model_interface.h"
#include "utils/singleton.h"

namespace ksana_llm {

template <typename T>
class FakeModel {
 public:
  FakeModel(std::shared_ptr<ModelInterface> model, std::shared_ptr<Context> context, const int rank,
            const BaseModelConfig& model_config, RuntimeConfig& runtime_config, PipelineConfig pipeline_config,
            std::shared_ptr<BaseWeight> base_weight,
            bool reuse_prefix_config,  // TODO(robertyuan): reuse_prefix_config is a weird param
            std::shared_ptr<BaseModelCacheLayout> block_cache_layout = nullptr)
      : model_(model),
        context_(context),
        rank_(rank),
        head_num_(model_config.head_num),
        size_per_head_(model_config.size_per_head) {
    SetDevice(rank_);
    buffer_mgr_.SetRank(rank_);

    buffers_.Init(context_, rank_, runtime_config, &buffer_mgr_);
    forwarding_context_.Init(context, rank, runtime_config, pipeline_config, buffers_.buffers_.get(), &buffer_mgr_,
                             block_cache_layout);
    // Initialize instances for each layer.
    layer_creation_context_.Init(base_weight, context, rank, pipeline_config, runtime_config, &buffer_mgr_);

    // Create residual buffer for test
    size_t residual_buffer_size = runtime_config.max_step_token_num * model_config.hidden_units *
                                  (model_config.mhc ? model_config.mhc->hc_mult : 1);
    TensorBuffer* residual_buffer_tb = buffer_mgr_.CreateBufferTensor(
        "residual_buffer_for_test_", {residual_buffer_size}, model_config.weight_data_type);
    residual_buffer_ = residual_buffer_tb->GetTensors();

    Tensor& residual_buffer_tensor = residual_buffer_[0];
    host_residual_buffer_tensor_ =
        Tensor(MemoryLocation::LOCATION_HOST, residual_buffer_tensor.dtype, residual_buffer_tensor.shape);
    TensorBuffer* residual_fp32_buffer =
        buffer_mgr_.CreateBufferTensor("residual_fp32_buffer_", {residual_buffer_tensor.GetElementNumber()}, TYPE_FP32);
    residual_fp32_buffer_ = residual_fp32_buffer->GetTensors();
    ModelCreationConfig model_creation_config;
    // Flash Attention requires the input shape to match the actual token length.
    // When dealing with prefix_cache or speculative decoding, it is necessary to
    // first fill in the missing parts
    int layer_num_on_node = model_config.num_layer / runtime_config.parallel_basic_config.tensor_parallel_size;

    ModelRunConfig model_run_config;
    model_->GetModelRunConfig(model_run_config);

    if (model_config.type == "qwen2_vl") {
      mrotary_section_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {3});
      MemcpyAsync(mrotary_section_tensor_.GetPtr<void>(), model_config.rope_scaling_factor_config.mrope_section.data(),
                  3 * sizeof(int), MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
    }
    if (model_config.type == "arc_hunyuan_video") {
      xdrotary_section_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {4});
      MemcpyAsync(xdrotary_section_tensor_.GetPtr<void>(),
                  model_config.rope_scaling_factor_config.xdrope_section.data(), 4 * sizeof(int), MEMCPY_HOST_TO_DEVICE,
                  context_->device->GetMemoryManageStream());
    }
    model_creation_config.Init(runtime_config, context_, buffers_.cos_sin_cache_tensor_,
                               buffers_.compress_cos_sin_cache_tensor_, model_run_config.position_encoding,
                               reuse_prefix_config, layer_num_on_node, mrotary_section_tensor_.GetPtr<const int>(),
                               xdrotary_section_tensor_.GetPtr<const int>());

    model_->CreateLayers(layer_creation_context_, model_creation_config);

    cast_layer_ = std::make_shared<CastLayer>();
    cast_layer_->Init({}, runtime_config, context_, rank_);
  }

  ~FakeModel() {}

  Status Forward(std::vector<ForwardRequest>& forward_reqs, RunMode run_mode = RunMode::kMain) {
    forwarding_context_.UpdateBeforeForward(forward_reqs, run_mode);
    LookupEmbedding();
    model_->Forward(residual_buffer_, forwarding_context_);
    forwarding_context_.UpdateAfterForward(forward_reqs, run_mode);
    return Status();
  }

  Status GetOutputToCPU(std::vector<float>& cpu_fp32_data) {
    auto& residula_buffer_tensor = residual_buffer_[0];
    cpu_fp32_data.resize(residula_buffer_tensor.GetElementNumber());
    const auto& fs = forwarding_context_.GetAttentionForwardContext().forward_shape;
    STATUS_CHECK_RETURN(cast_layer_->Forward(&residula_buffer_tensor, fs.shape[0], fs.shape[1], fs.shape[2],
                                             &residual_fp32_buffer_[0]));
    DeviceSynchronize();
    Memcpy(cpu_fp32_data.data(), residual_fp32_buffer_[0].template GetPtr<void>(),
           sizeof(float) * residual_fp32_buffer_[0].GetElementNumber(), MEMCPY_DEVICE_TO_HOST);
    return Status();
  }

 protected:
  virtual void FakeEmbeddingResults(std::vector<int>& input_ids_cpu, std::vector<float>& residual_buffer_vector,
                                    size_t head_num, size_t size_per_head) {
    size_t input_ids_num = input_ids_cpu.size();
    // Fake embedding output
    float token_id_step = 0.001;
    float head_emb_step = 0.01;
    residual_buffer_vector.resize(input_ids_num * head_num * size_per_head);
    for (size_t idx = 0; idx < input_ids_num; idx++) {
      size_t idx_offset = idx * head_num * size_per_head;
      float token_id_value = input_ids_cpu[idx] * token_id_step;
      for (size_t head_idx = 0; head_idx < head_num; head_idx++) {
        size_t head_offset = head_idx * size_per_head;
        for (size_t emb_idx = 0; emb_idx < size_per_head; emb_idx++) {
          residual_buffer_vector[idx_offset + head_offset + emb_idx] = token_id_value + emb_idx * head_emb_step;
        }
      }
    }
  }

 private:
  Status LookupEmbedding() {
    std::vector<int> input_ids_cpu;
    std::vector<float> residual_buffer_vector;
    Tensor& input_ids = forwarding_context_.GetModelInput()->input_ids;
    size_t input_ids_num = input_ids.GetElementNumber();
    KLLM_LOG_INFO << "input_ids_num " << input_ids_num;

    // Fetch input ids from device
    input_ids_cpu.resize(input_ids_num);
    MemcpyAsync(input_ids_cpu.data(), input_ids.GetPtr<void>(), input_ids_cpu.size() * sizeof(int),
                MEMCPY_DEVICE_TO_HOST, context_->device->GetD2HStream());
    DeviceSynchronize();

    FakeEmbeddingResults(input_ids_cpu, residual_buffer_vector, head_num_, size_per_head_);

    Tensor& gpu_tensor = residual_buffer_[0];
    gpu_tensor.shape = {input_ids_num, head_num_ * size_per_head_};
    host_residual_buffer_tensor_.shape = gpu_tensor.shape;
    CopyVectorToHostTensor(host_residual_buffer_tensor_, host_residual_buffer_tensor_.dtype, residual_buffer_vector);
    Memcpy(gpu_tensor.GetPtr<void>(), host_residual_buffer_tensor_.GetPtr<void>(),
           host_residual_buffer_tensor_.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    return Status();
  }

 private:
  std::shared_ptr<ModelInterface> model_;
  std::shared_ptr<Context> context_;
  int rank_;

  LayerCreationContext layer_creation_context_;

  ModelBuffers buffers_;
  ForwardingContext forwarding_context_;

  size_t head_num_;
  uint32_t size_per_head_;

  BufferManager buffer_mgr_;

  Tensor host_residual_buffer_tensor_;
  std::vector<Tensor> residual_buffer_{1};
  std::vector<Tensor> residual_fp32_buffer_{1};
  std::shared_ptr<CastLayer> cast_layer_;

  // Only used for QWenVL
  Tensor mrotary_section_tensor_;
  // Only used for arc_hunyuan_video
  Tensor xdrotary_section_tensor_;
};

class ForwardRequestBuilderForTest {
 public:
  explicit ForwardRequestBuilderForTest(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config,
                                        std::shared_ptr<CacheManagerInterface> cache_manager)
      : layer_num_(model_config.num_layer),
        block_token_num_(runtime_config.attn_backend_config.block_token_num),
        tensor_para_size_(runtime_config.parallel_basic_config.tensor_parallel_size) {
    cache_manager_ = cache_manager;
  }
  ~ForwardRequestBuilderForTest() { Destroy(); }

  void CreateForwardRequest(int64_t req_id, ForwardRequest& forward_req, const std::vector<int>& input_ids) {
    KLLM_CHECK_WITH_INFO(reqs_.find(req_id) == reqs_.end(), FormatStr("req_id: {} exists ", req_id));

    // fake KsanaPythonInput and req_ctx to create Request
    std::shared_ptr<KsanaPythonInput> ksana_python_input = std::make_shared<KsanaPythonInput>();
    ksana_python_input->sampling_config.num_beams = 0;
    ksana_python_input->sampling_config.num_return_sequences = 1;
    python_inputs_[req_id] = ksana_python_input;

    auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>(
        std::unordered_map<std::string, std::string>{{"key1", "value1"}, {"key2", "value2"}});

    std::shared_ptr<Request> req = std::make_shared<Request>(ksana_python_input, req_ctx);
    req->req_id = req_id;
    req->input_tokens = input_ids;

    reqs_[req_id] = req;
    std::shared_ptr<InferRequest> infer_req = std::make_shared<InferRequest>(req, 0);
    infer_req->infer_stage = InferStage::kContext;  // This should be no need
    infer_req->cache_manager = cache_manager_;

    // Idealy, forward() related to these two variables.
    infer_req->forwarding_tokens = req->input_tokens;
    infer_req->kv_cached_token_num = 0;

    // alloc kv cache
    int use_block_num = (input_ids.size() + block_token_num_ - 1) / block_token_num_;
    // Allocate blocks on device0 and reuse ids across devices.
    KLLM_CHECK_WITH_INFO(cache_manager_->GetBlockAllocatorGroup()
                             ->GetDeviceBlockAllocator(0)
                             ->AllocateBlocks(use_block_num, infer_req->kv_cache_blocks)
                             .OK(),
                         "faild to allocate blocks");
    for (size_t rank = 1; rank < tensor_para_size_; ++rank) {
      std::vector<int> temp_blocks;
      KLLM_CHECK_WITH_INFO(cache_manager_->GetBlockAllocatorGroup()
                               ->GetDeviceBlockAllocator(rank)
                               ->AllocateBlocks(use_block_num, temp_blocks)
                               .OK(),
                           "faild to allocate blocks");
    }

    infer_reqs_[req_id] = infer_req;
  }

 private:
  void Destroy() {
    for (const auto& pair : infer_reqs_) {
      auto& infer_req = pair.second;
      // release blocks
      for (size_t rank = 0; rank < tensor_para_size_; ++rank) {
        SetDevice(rank);
        KLLM_CHECK_WITH_INFO(cache_manager_->GetBlockAllocatorGroup()
                                 ->GetDeviceBlockAllocator(rank)
                                 ->FreeBlocks(infer_req->kv_cache_blocks)
                                 .OK(),
                             "faild to free blocks");
      }
    }
  }

 private:
  uint32_t layer_num_;
  size_t block_token_num_;
  size_t tensor_para_size_;
  std::map<int, std::shared_ptr<KsanaPythonInput>> python_inputs_;
  std::map<int, std::shared_ptr<Request>> reqs_;
  std::map<int, std::shared_ptr<InferRequest>> infer_reqs_;

  std::shared_ptr<CacheManagerInterface> cache_manager_ = nullptr;
};
}  // namespace ksana_llm
