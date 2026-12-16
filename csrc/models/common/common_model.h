/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <memory>
#include <mutex>  // NOLINT
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef ENABLE_KUNLUN
#  include <cuda_runtime.h>
#endif

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "configure/context.h"
#include "configure/environment.h"
#include "layers/base_layer.h"
#include "layers/base_moe_layer.h"
#include "layers/norm_type.h"
#include "layers/position_encoding.h"
#include "models/base/base_model.h"
#include "models/base/draft_model_interface.h"
#include "models/base/forwarding_context.h"
#include "models/base/layer_creation_context.h"
#include "models/base/model_communicator.h"
#include "models/base/model_delegate.h"
#include "models/base/model_input.h"
#include "models/base/model_output.h"
#include "models/communicator/tp_communicator.h"
#include "modules/basic/mhc.h"
#include "runtime/hidden_unit_buffer.h"
#include "runtime/infer_stage.h"
#include "utils/status.h"
#include "utils/tensor.h"
#include "utils/utils.h"

namespace ksana_llm {

class InputRefitLayer;
class Linear;
class Layernorm;
#ifdef ENABLE_DCU
class GraphExecutor;
#endif

// The layernorm position type.
enum class LayerNormPosition { PRE_NORM = 0, POST_NORM = 1 };

// Describe the model architecture.
struct ModelRunConfig {
  // The model position embedding.
  PositionEncoding position_encoding = PositionEncoding::ROPE;

  // The norm type, rmsnorm or layernorm.
  NormType norm_type = NormType::RMSNORM;

  // Use pre-norm or post-norm.
  LayerNormPosition layernorm_position = LayerNormPosition::PRE_NORM;

  // If use rotary_embedding_pos for embedding lookup
  bool emb_lookup_use_rotary_embedding_pos = false;

  // Whether word embedding uses emb_scale.
  bool use_emb_scale = false;
  // The word embedding scale factor.
  float emb_scale = 1.f;
  // Scaling the hidden states of residual connections.
  float scale_depth = 1.f;
  // Whether to return hidden states before the final layer normalization.
  bool return_hidden_states_before_norm = true;
};

#ifdef ENABLE_KUNLUN
using XpuGraphExecKey = int;  // batch_size
#endif

// A common implement
class CommonModel : public BaseModel, public ModelDelegate {
 public:
  CommonModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context);
  ~CommonModel() override;

  // Initialize the run config.
  void InitRunConfig(const ModelRunConfig& model_run_config, std::shared_ptr<BaseWeight> base_weight,
                     std::shared_ptr<BaseModelCacheLayout> block_cache_layout);

  float* GetLogitsPtr() override;
  DataType GetLogitsDtype() const override { return logits_dtype_; }
  float* GetPromptScoresPtr() override;
  size_t GetPromptScoresCapacity() const override;

  // refer
  // github huggingface/transformers main/src/transformers/models/llama/modeling_llama.py#L942
  // prev_ring_dev: build-ahead (Phase 1) previous-step sampler ring [1 + 2*max_bs] int64
  // ([count, (req_id, token)*]); nullptr disables the device-side placeholder backfill. Passed
  // by the executor from Sampler::GetRing(); consumed by XpuReplaceLastToken before emb lookup.
  Status Forward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight, std::vector<ForwardRequest>& forward_reqs,
                 HiddenUnitDeviceBuffer* hidden_unit, RunMode run_mode = RunMode::kMain, size_t model_input_slot = 0,
                 const int64_t* prev_ring_dev = nullptr, bool gpu_input_already_prepared = false) override;
  // ABI shim for 5-arg Forward callers; forwards to the 7-arg override.
  Status Forward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight, std::vector<ForwardRequest>& forward_reqs,
                 HiddenUnitDeviceBuffer* hidden_unit, RunMode run_mode, const int64_t* prev_ring_dev);

  // Single-position correction applied after the final logits have been produced.
  Status ForwardHead(std::vector<ForwardRequest>& forward_reqs, size_t step_index,
                     const uint32_t* prev_step_tokens_dev = nullptr) override;

  Status PrepareModelInputGpu(std::vector<ForwardRequest>& forward_reqs, RunMode run_mode,
                              size_t model_input_slot) override;

  // 取本步 slot ModelInput 的 cur_batch_pairs_tensor 设备指针 + batch_size，供 Sampler::WriteRing 使用。
  void GetCurBatchPairs(size_t model_input_slot, const int64_t** out_pairs_dev, int* out_batch_size) override;

  // Propagate inflight resource manager reference down to ForwardingContext.
  void SetInflightResourceManager(InflightResourceManager* mgr) override;

  // --- ModelDelegate interface ---
  ForwardingContext* GetForwardingContext() override;
  Status SaveHiddenState(ForwardingContext& forwarding_context, HiddenStateSaveStage stage) override;
#ifdef ENABLE_DCU
  bool RequiresSerializedMtpForward() const override;
  bool RequiresSuccessfulMtpForward() const override;
  Status ExecuteMtpDraftLayer(ForwardingContext& forwarding_context,
                              const std::function<Status()>& execute_eager) override;
#endif
  Status LmHeadPost(ForwardingContext& forwarding_context, std::shared_ptr<BaseWeight>& base_weight,
                    std::vector<ForwardRequest>& forward_reqs, bool assemble_already_done,
                    std::vector<Tensor>& hidden_buffer_tensors_0) override;
  // --- End ModelDelegate ---

  // Expose the draft model for MtpDecoder creation in InferenceExecutor.
  DraftModelInterface* GetDraftModel() const { return draft_model_.get(); }

  // 设置/清除 ForwardingContext 中的 ProfileMetrics 及当前子 metrics 指针。
  void SetForwardProfileMetrics(ProfileMetrics* pm, ForwardPerfMetrics* current) override;
  void SetModelPerfTensorSaveContext(const ModelPerfTensorSaveContext& context) override;

  // Update response. Stop inference when the return value is true.
  bool UpdateResponse(std::vector<ForwardRequest>& forward_reqs, Tensor& output, const std::string& stage);

 private:
  Status ExportLogits(ForwardingContext& forwarding_context, std::vector<ForwardRequest>& forward_reqs,
                      std::vector<Tensor>& logits, std::vector<Tensor>& workspace, RunMode run_mode,
                      bool target_head_only, bool& response_handled);
#ifdef ENABLE_DCU
  bool SupportsBf16GreedyLogits() const;
  void InitDcuGraph();

  // Owns DCU Graph execution and its eager fallback; other backends call LayerForward directly.
  Status ForwardLayersWithDcuGraph(std::vector<ForwardRequest>& forward_reqs, RunMode run_mode,
                                   size_t model_input_slot);
#else
  bool SupportsBf16GreedyLogits() const { return false; }
#endif
  virtual Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) = 0;

  // Execute the embedding lookup.
  Status LookupEmbedding(ForwardingContext& forwarding_context, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                         std::vector<ForwardRequest>& forward_reqs, const RunMode run_mode = RunMode::kMain);

  // Execute the forward of specific layers.
  virtual Status LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode = RunMode::kMain) = 0;

#ifdef ENABLE_KUNLUN
  // Decode graph capture/replay (common_model_xpu_graph.cpp). TP=1: embed+layers+lm_head; TP>1: layers only.
  Status DecodeForwardWithGraph(std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                std::vector<ForwardRequest>& forward_reqs, const RunMode run_mode);
#endif

 protected:
  // V4/V4.1 call MQA directly and bypass CommonAttention's input-event waits. CUDA parsing records
  // rotary_embedding_event after all attention metadata uploads; wait once at the model entry.
  static void WaitForAttentionMetadata(Stream& compute_stream, ForwardingContext& forwarding_context);

  struct HiddenStateSaveConfig {
    Tensor* buffer = nullptr;
    HiddenStateSaveStage stage = HiddenStateSaveStage::kBeforeHeadFold;
    bool assemble_logits_rows = false;
    // Main GLM stages append hidden rows; the independent draft slot starts at row zero.
    size_t row_offset = 0;
  };

  virtual HiddenStateSaveConfig GetHiddenStateSaveConfig(ForwardingContext& forwarding_context, RunMode run_mode);
  Status CopyHiddenState(const HiddenStateSaveConfig& config, const Tensor& hidden,
                         const Tensor* logits_indices = nullptr);

  // Execute the lm head, and generate the logits. Protected (not private) so a derived model can
  // override it to insert extra pre-sampling steps and then delegate to this implementation --
  // e.g. DeepSeekV3Model::LmHead gathers hidden states across CP ranks before calling this.
  virtual Status LmHead(ForwardingContext& forwarding_context, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                        std::vector<ForwardRequest>& forward_reqs, RunMode run_mode);

  // Whether the hidden state reaching lm_head is still TP-partial and needs one more ReduceSum.
  // Models whose layers already deliver whole hidden states override this to false; reducing
  // an already-whole value multiplies it by TP.
  virtual bool NeedAllReduceBeforeLmHead() const { return runtime_config_.enable_full_shared_expert; }

 protected:
  // Get tensors hidden buffer.
  std::vector<Tensor>& GetHiddenUnitBufferTensors(ForwardingContext& forwarding_context) override;
  void SetHiddenUnitBufferTensors(HiddenUnitDeviceBuffer* const hidden_unit) override;

#ifdef ENABLE_KUNLUN
  // XPU Graph state — shared across all models, initialized from runtime_config_.
  bool xpu_graph_enabled_{false};
  // 流级失败（BeginCapture/EndCapture）才置位：此时 capture 机制本身不可用，全局降级为 eager。
  bool graph_replay_disabled_{false};
  // A per-batch_size failure (Instantiate) disables only that size; other sizes keep capturing/replaying.
  std::unordered_set<XpuGraphExecKey> graph_disabled_keys_;
  std::vector<int> cuda_graph_bs_;
  std::unordered_map<XpuGraphExecKey, int> warmup_counts_;
  std::unordered_map<XpuGraphExecKey, void*> decode_graph_execs_;
  static constexpr int kXpuGraphWarmupSteps = 3;
#endif

 public:
  using BaseModel::context_;
  using BaseModel::rank_;

  // Whether auto prefix caching is enabled.
  bool prefix_caching_enabled_;

  // Check if speculative decoding is enabled
  bool speculative_decoding_enabled_;

  // The unified model config (BaseModelConfig subclass).
  // Populated from Environment::GetBaseModelConfig() during construction.
  std::shared_ptr<BaseModelConfig> base_model_config_;

  RuntimeConfig runtime_config_;

  // The pipeline_config for distributed mode.
  PipelineConfig pipeline_config_;

  // The expert parallel config for multi nodes.
  ExpertParallelConfig expert_parallel_config_;
  // The model run config.
  ModelRunConfig model_run_config_;

  std::shared_ptr<BaseLayer> emb_lookup_layer_;
  std::shared_ptr<BaseLayer> cpu_emb_lookup_layer_;

  std::shared_ptr<BaseLayer> assemble_tokens_hidden_layer_;
  std::shared_ptr<BaseLayer> cast_layer_;
  std::shared_ptr<InputRefitLayer> input_refit_layer_;

  std::shared_ptr<Linear> lm_head_;
  std::shared_ptr<Layernorm> lm_head_prenorm_;

  // Used to switch between shared/full modes for batch shared
  std::unique_ptr<BaseLayer> gather_first_dim_layer_;

  // TODO(robertyuan): layer_creation_context_ should be deleted after layer creation.
  // However, matmul_layer_factory will delete the buffer during destroying.
  // Fix this after CommonModel is deleted.
  LayerCreationContext layer_creation_context_;

  ModelBuffers model_buffers_;
  // Single forwarding context shared by all Forward() callers on this rank.
  // Mutated state inside (ModelInput, *_meta, ForwardingBuffers, ModelOutput) is NOT thread-safe,
  // so concurrent Forward() invocations must be serialized via forward_mutex_ below.
  std::unique_ptr<ForwardingContext> forwarding_context_ = nullptr;

  // Serializes CommonModel::Forward(). On the sampling rank both ModelRunner::HandleExecute (main
  // forward) and ModelRunner::HandlePostprocess -> ExecutorRuntime::MtpForward (MTP forward) can
  // drive Forward() against the same forwarding_context_; under max_pp_batch_num >= 2 those calls
  // overlap and race on the shared host vectors / TensorBuffer in-use flags. This mutex enforces
  // the single-writer invariant the rest of the model layer assumes. Non-sampling ranks acquire it
  // unconditionally but are uncontended.
  std::mutex forward_mutex_;

  bool token_id_compact_enabled_ = false;
#ifdef ENABLE_DCU
  // Executor-level graph owner. The concrete HIP implementation is hidden
  // in device/hygon/graph and is created only for supported DCU configurations.
  std::unique_ptr<GraphExecutor> graph_executor_;
  std::mutex graph_executor_mutex_;
#endif

  DataType logits_dtype_{TYPE_FP32};

  // Be a replacement of residual_buffer_, for distributed mode only.
  std::vector<Tensor> distributed_device_buffer_;
  std::vector<Tensor> distributed_device_buffer_prefill_;

  Tensor cpu_input_tokens_tensor_;
  Tensor cpu_tokens_emb_tensor_;

  // Only used for QWenVL
  Tensor mrotary_section_tensor_;
  // Only used for arc_hunyuan_video
  Tensor xdrotary_section_tensor_;

 protected:
  bool IsPrefixCachingComputationReuse();

  // Override to return a model-specific AttentionMetaCreator.
  // Called during InitRunConfig(), once for each allocated ModelInput slot.
  // Keep ModelInput's standard creator unless the selected backend supplies a
  // specialized layout. Model subclasses can override the selection.
  virtual std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config);

  // Squeezes the Hyper-Connections residual stream from [t, hc, d] to [t, d] right
  // before the final norm / lm_head, using `workspace_tensors[0]` as scratch when it
  // runs in place. Called from LmHead() after the optional early assemble.
  // The default implementation is the original learned hc_head fold: nextn_final_mhc_
  // for speculative run modes (MTP/DSpark), otherwise final_mhc_. Models whose
  // checkpoint has no hc_head weights override this instead of duplicating LmHead().
  // Returns true when the input was also normed ahead of the head.
  virtual bool FoldHiddenBeforeLmHead(std::vector<Tensor>& input_tensors, std::vector<Tensor>& workspace_tensors,
                                      const RunMode run_mode) {
    if (run_mode != RunMode::kMain && nextn_final_mhc_) {
      // Use spec-specific hc_head for non-main run modes (MTP/DSpark).
      nextn_final_mhc_->FinalForward(input_tensors, input_tensors, &workspace_tensors[0]);
    } else if (final_mhc_) {
      final_mhc_->FinalForward(input_tensors, input_tensors, &workspace_tensors[0]);
    }
    return false;
  }

  // emb_output is the embedding output tensor, owned by the caller (residual_buffer, or the
  // batch-shared scratch buffer that LookupEmbedding gathers into residual_buffer afterwards).
  Status EmbedTokensUseCpu(Tensor& embedding_weight, std::vector<ForwardRequest>& forward_reqs,
                           ForwardingContext& forwarding_context, Tensor& emb_output);

  Status EmbedTokensUseGpu(Tensor& embedding_weight, ForwardingContext& forwarding_context,
                           Tensor& emb_output) override;

  // Only set by required models
  std::unique_ptr<Mhc> initial_mhc_;
  std::unique_ptr<Mhc> final_mhc_;
  MhcBuffers mhc_buffers_;

  // When set, LmHead uses these for non-main run modes (MTP/DSpark) instead of final_mhc_/lm_head_prenorm_.
  std::unique_ptr<Mhc> nextn_final_mhc_;
  std::unique_ptr<Layernorm> nextn_shared_head_norm_;
  std::unique_ptr<DraftModelInterface> draft_model_;
  // When set, non-main run modes project logits with this head instead of lm_head_. MTP leaves it null
  // because it shares the target's head; EAGLE3 sets it, since the draft ships its own lm_head whose
  // weights differ from the target's.
  std::shared_ptr<Linear> nextn_lm_head_;
};

}  // namespace ksana_llm
