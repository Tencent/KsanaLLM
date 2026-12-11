/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "layers/copy_layer.h"
#include "layers/dspark_layer.h"
#include "layers/gather_first_dim_layer.h"
#include "models/base/attention_meta/attention_meta_creator.h"
#include "models/common/common_model.h"
#include "models/communicator/cp_communicator.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#include "models/deepseek_v41/deepseek_v41_tail_workspace.h"
#include "modules/attention/dsv41_mqa.h"
#include "modules/basic/add.h"
#include "modules/basic/dspark_markov_head.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "modules/basic/mhc.h"
#include "modules/basic/moe.h"
#include "modules/engram/engram_module.h"
#include "modules/ffn/shared_expert_layer.h"
#include "modules/ffn/two_layered_ffn.h"
#include "utils/safetensor_mmap.h"

namespace ksana_llm {

class SpCommunicator;

// DeepSeek-V4.1 decoder layer: the V4.1 MQA attention (Dsv41Mqa, CSA2 with compress ratio
// 0/1/2 and kv-source / index-source layers) plus the DSv4 MoE backbone, wrapped in the
// *shift* variant of Hyper-Connections.
//
// Differences from DeepSeekV4DecoderLayer (see DeepSeek-V4.1-Flash/inference/model.py
// Block.forward and sglang deepseek_v4.py::forward_hc_pre_from_prev):
//   * each sublayer folds with the pre coefficients the *previous* sublayer produced
//     (Mhc::PreShiftForwardWithNorm) and publishes its own for the next one, instead of
//     folding with its own coefficients. The very first sublayer starts from the one-hot
//     identity mix. This is what `hc_pre_from_prev_sublayer` means in the reference;
//   * the checkpoint ships no hc_head_* weights, so the model-level fold goes through
//     Mhc::FinalShiftForward (see DeepSeekV41Model::FoldHiddenBeforeLmHead);
//   * attention is Dsv41Mqa instead of Dsv4Mqa;
//   * the Engram n-gram memory is NOT part of the layer: it is driven by the model's
//     EngramModule (SubmitStep before the layer loop, ApplyLayer right before each engram
//     layer, EndStep after the loop) because its hash + gather is asynchronous and spans
//     the whole step.
class DeepSeekV41DecoderLayer {
 public:
  DeepSeekV41DecoderLayer(int layer_idx, bool is_moe, LayerCreationContext& creation_context,
                          ModelCreationConfig& model_creation_config, MhcBuffers& mhc_buffers,
                          Dsv41AttnBuffer& dsv41_attn_buffer, TensorBuffer* moe_buffer,
                          TensorBuffer* shared_expert_buffer = nullptr,
                          std::shared_ptr<CpCommunicator> cp_communicator = nullptr,
                          SpCommunicator* sp_communicator = nullptr);

  ~DeepSeekV41DecoderLayer() = default;

  Status Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                 ForwardingContext& forwarding_context, bool apply_prev_post = false, bool defer_post = false,
                 const std::function<Status()>& before_ffn = {}, bool skip_vl_correction_bias = false);

  bool VisionEnabled() const { return vision_enabled_; }
  int32_t ImageTokenId() const { return image_token_id_; }

 private:
#ifdef ENABLE_KUNLUN
  Status ForwardSequenceParallel(bool is_multi_token_forward, ForwardingContext& forwarding_context,
                                 bool apply_prev_post, bool defer_post, bool skip_vl_correction_bias);
#endif

  // Full-order attention boundary shared by TP and the PCP/SP bridge. The
  // attention helper owns zigzag scatter/gather; mHC stays in the caller's domain.
  Status ForwardAttention(std::vector<Tensor>& hidden, std::vector<Tensor>& reduce, bool is_multi_token_forward,
                          ForwardingContext& forwarding_context);

  Status CommonMlp(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                   const bool is_multi_token_forward, ForwardingContext& forwarding_context,
                   bool skip_vl_correction_bias = false);

  Status MergeDecodeOutputs(const Tensor& local, Tensor& full, ForwardingContext& forwarding_context);

 private:
  const int layer_idx_;
  const int rank_;
  const bool is_moe_;
  // Only the model's first sublayer (layer 0's attention) uses the identity pre-mix:
  // every other sublayer consumes the coefficients its predecessor published.
  const bool is_first_global_sublayer_;
  const bool enable_full_shared_expert_;
  const bool enable_decode_moe_residual_fusion_;
  int32_t image_token_id_{-1};
  bool vision_enabled_{false};

  std::unique_ptr<Mhc> pre_attention_mhc_;
  std::unique_ptr<Mhc> post_attention_mhc_;
  std::shared_ptr<Add> add_;
  std::shared_ptr<TpCommunicator> tp_comm_;
  // Model-wide PCP communicator (constructed/Reserve'd once in DeepSeekV41Model::CreateLayers,
  // shared by every layer -- per-layer instances would re-allocate the CP scratch per layer).
  std::shared_ptr<CpCommunicator> cp_communicator_;
  SpCommunicator* const sp_communicator_;  // Owned by DeepSeekV41Model; shared by main and draft layers.
  // Device-to-device copies on the PCP path (CopyLayer: a copy kernel on KUNLUN, MemcpyAsync elsewhere).
  std::unique_ptr<CopyLayer> cp_copy_layer_;
  int cp_size_ = 1;
  bool dp_grouping_active_ = false;
  // The model-wide attn scratch (CP scatter/gather dance buffers included), bound at construction.
  Dsv41AttnBuffer& dsv41_attn_buffer_;

  std::shared_ptr<Dsv41Mqa> mqa_;

  std::shared_ptr<TwoLayeredFFN> mlp_;
  std::shared_ptr<SharedExpertLayer> shared_expert_;
  std::shared_ptr<Linear> expert_gate_;
  std::shared_ptr<MoE> moe_;

  TensorBuffer* const moe_buffer_;
  TensorBuffer* const shared_expert_buffer_;
};

// DSpark speculative layer forward declaration.
class DeepSeekV41DSparkLayer;

// TODO(winminkong): the classic MTP layer (e_proj / h_proj / enorm / hnorm) of
// DeepSeekV4MtpLayer is intentionally NOT ported: the V4.1 checkpoint ships no such
// weights (its draft head is `mtp.<N>.main_proj` / `main_norm` plus the DSpark stages),
// so only the DSpark path can be valid for this architecture. CreateLayers() fails
// loudly if the runtime ever selects the non-DSpark path.

// DeepSeek-V4.1-Flash model.
//
// Main-path LayerForward per step:
//   engram SubmitStep            (async hash + gather for every engram layer)
//   for each decoder layer:
//     DSpark target capture      (layer *input*, reduce-mean over hc)
//     engram ApplyLayer          (only on engram layers; adds the gathered bias to the residual)
//     layer Forward
//   engram EndStep               (waits for all gathers; must run even when a layer failed)
//   DSpark InjectKVForward       (sampling node only)
//
// Engram layers are registered only when this rank owns them (pipeline-parallel safe),
// although shift-mHC itself rejects PP for now (see CreateLayers).
class DeepSeekV41Model : public CommonModel {
 public:
  DeepSeekV41Model(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                   std::shared_ptr<BaseWeight> base_weight, std::shared_ptr<BaseModelCacheLayout> block_cache_layout);

  ~DeepSeekV41Model() override;

  // Override Forward to stash forward_reqs for LayerForward (the Engram step requests are
  // built from ForwardRequest::forwarding_tokens).
  Status Forward(std::shared_ptr<BaseWeight>& base_weight, std::vector<ForwardRequest>& forward_reqs,
                 HiddenUnitDeviceBuffer* hidden_unit, RunMode run_mode = RunMode::kMain, size_t model_input_slot = 0,
                 const int64_t* prev_ring_dev = nullptr, bool gpu_input_already_prepared = false) override;

  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override;

  Status LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode = RunMode::kMain) override;

  Status ForwardHead(std::vector<ForwardRequest>& forward_reqs, size_t step_index,
                     const uint32_t* prev_step_tokens_dev = nullptr) override;

  const Tensor* GetDraftScore() const override {
    return runtime_config_.enable_adaptive_mtp ? &dspark_confidence_host_ : nullptr;
  }

  // DSpark step: return current step's [B, V] row base when set by ForwardHead;
  // otherwise fall back to the model's whole logits base.
  float* GetLogitsPtr() override {
    return dspark_step_logits_ptr_ ? dspark_step_logits_ptr_ : CommonModel::GetLogitsPtr();
  }

  // Register compressor slot resource (and any future DSv4.1 inflight resources).
  void RegisterInflightResources(InflightResourceManager& mgr) override;

 protected:
  using CommonModel::GetHiddenUnitBufferTensors;
  using CommonModel::mhc_buffers_;

  HiddenStateSaveConfig GetHiddenStateSaveConfig(ForwardingContext& forwarding_context, RunMode run_mode) override {
    if (run_mode == RunMode::kDSpark && runtime_config_.enable_adaptive_mtp) {
      return {&next_step_hidden_tensors_[0], HiddenStateSaveStage::kBeforeHeadNorm, true};
    }
    return CommonModel::GetHiddenStateSaveConfig(forwarding_context, run_mode);
  }

  std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config) override {
    return std::make_unique<DeepSeekV41AttentionMetaCreator>(config);
  }

  // DeepSeek-V4.1 has no hc_head weights: fold with the pre coefficients that the last
  // FFN sublayer published (Mhc::FinalShiftForward) instead of the learned hc_head.
  bool FoldHiddenBeforeLmHead(std::vector<Tensor>& input_tensors, std::vector<Tensor>& workspace_tensors,
                              const RunMode run_mode) override;

  Status LmHead(ForwardingContext& forwarding_context, std::shared_ptr<BaseWeight>& base_weight,
                std::vector<ForwardRequest>& forward_reqs, RunMode run_mode) override;

  // Main-path decoder loop shared by every call site: DSpark target capture, engram
  // ApplyLayer and the layer forward. Does NOT call engram SubmitStep / EndStep.
  Status ForwardDecoderLayers(ForwardingContext& forwarding_context, std::vector<Tensor>& residual_buffer,
                              bool is_multi_token_forward, size_t& dspark_slot_out);
#ifdef ENABLE_KUNLUN
  Status BeginSequenceParallel(Tensor& full_residual, ForwardingContext& forwarding_context, bool seed_pre);
  Status MaterializeSequenceParallel(Tensor& full_residual, bool folded = false);
  Status FoldSequenceParallelForHead(Tensor& full_residual, Layernorm* norm = nullptr);
#endif

  std::unordered_map<int, std::shared_ptr<DeepSeekV41DecoderLayer>> layers_;
  std::unordered_map<int, std::shared_ptr<DeepSeekV41DSparkLayer>> dspark_layers_;

  // Shift-mHC head: constructed with an empty weight name, because FinalShiftForward needs
  // no learned weights (the checkpoint has no hc_head). It only carries the shared
  // MhcBuffers, so both the main path (FoldHiddenBeforeLmHead) and the draft model can fold
  // with the pre coefficients published by the last executed sublayer.
  std::unique_ptr<Mhc> nextn_final_shift_mhc_;

  // DSpark markov bias generator.
  std::unique_ptr<DSparkMarkovHead> dspark_markov_head_;

  // DSpark kernel wrapper.
  std::unique_ptr<DSparkLayer> dspark_layer_;

  // DSpark single-step markov input.
  Tensor dspark_step_token_ids_;
  std::vector<uint32_t> dspark_step_token_ids_host_;
  // DSpark cross-layer hidden state capture buffer.
  Tensor dspark_hidden_tensor_;
  // Confidence scores in [request, step] order.
  Tensor dspark_confidence_tensor_;
  Tensor dspark_confidence_host_;
  // Hidden saved for DSpark confidence.
  std::vector<Tensor> next_step_hidden_tensors_;
  size_t dspark_block_size_ = 0;

  // Base address of the current step's [batch_size, V] logits row within logits_tensor.
  float* dspark_step_logits_ptr_ = nullptr;

  // First layer after the last KV source; replay also narrows the source layer's FFN to the tail.
  int late_layer_start_ = 0;
#ifdef ENABLE_CUDA
  V41TailWorkspace tail_row_workspace_;
  Status GatherTailRowsInPlace(Tensor& tensor, const DeepSeekV41TailAttentionMetadata& tail, Stream& stream);
#endif
  struct LateLayerTailBuffers {
    Tensor residual;
    Tensor pre;
  } tail_buffers_;
  std::unique_ptr<GatherFirstDimLayer> tail_row_gather_;

  Status EnterLateLayerTail(ForwardingContext& forwarding_context, std::vector<Tensor>& residual_buffer,
                            size_t dspark_slots);

 private:
  // ── Engram ─────────────────────────────────────────────────────────────────
  // Build EngramModuleConfig from the parsed DeepSeekV41Config.
  EngramModuleConfig BuildEngramConfig(LayerCreationContext& creation_context);

  // Load engram layer weights: embed/embed_scale via mmap, q/k via BaseWeight.
  // The caller must ensure the mmap storage (engram_mmaps_) stays alive for the
  // module lifetime — embed_weight/embed_scale are views into mmap'd memory.
  // Returns error when embed.weight or embed.scale cannot be found in any mmap'd
  // safetensors file (the ~98GB tables are mandatory for the engram path).
  Status LoadEngramLayerWeights(int layer_idx, LayerCreationContext& creation_context, EngramLayerWeights& weights_out);

  // Mmap the safetensors files under the model directory that hold engram tables, and
  // register every engram layer this rank owns with the module.
  Status CreateEngram(LayerCreationContext& creation_context, const DeepSeekV41Config& v41_config);

  bool EngramActive() const { return v41_config_ != nullptr && v41_config_->engram_config.Enabled(); }

  std::shared_ptr<DeepSeekV41Config> v41_config_;
  EngramModule engram_module_;

  // Mmap wrappers for the safetensors files containing engram tables.
  // Lifetime must span the engram module — the weight tensors point into these.
  // Use vector<unique_ptr> so the module is movable (move ctor generated).
  std::vector<std::unique_ptr<SafetensorMmap>> engram_mmaps_;

  // Stashed by Forward, consumed by LayerForward. Valid only between Forward
  // entry and exit; model is single-threaded (forward_mutex_) so a raw pointer
  // is safe.
  std::vector<ForwardRequest>* forward_reqs_ = nullptr;
  std::vector<std::vector<int32_t>> engram_token_tags_;

 public:
  int16_t nextn_layer_idx_;  // Record the index of MTP layers used in this forward pass.

  const int first_k_dense_replace_;

  // Shared pre-allocated attention buffers for DSV4.1 MQA (kv_compressed_output, topk_indices).
  Dsv41AttnBuffer dsv41_attn_buffer_;
  // Model-wide PCP communicator, built and Reserve()'d once in CreateLayers (see
  // DeepSeekV4Model::cp_communicator_'s identical arrangement).
  std::shared_ptr<CpCommunicator> cp_communicator_;
#ifdef ENABLE_KUNLUN
  std::unique_ptr<SpCommunicator> sp_communicator_;
#endif

  TensorBuffer* moe_buffer_;
  TensorBuffer* shared_expert_buffer_ = nullptr;
};

// Build EngramStepRequest list from ForwardRequest::forwarding_tokens.
//
// Each request is split into tokens already in the KV cache (prefix) and tokens that are new
// this step.  When kv_cached > 0 the tail of the prefix (up to max_ngram - 1 tokens) is
// injected as history so n-grams bridge the prefix/new-token boundary.
//
// 图像占位和多模态 prefix cache 的 pad 都标成 dead token，内容哈希不进入 n-gram。
// 抽成自由函数，单测可以不构造完整 DeepSeekV41Model 就覆盖 history 边界。
std::vector<EngramStepRequest> BuildEngramRequests(const std::vector<ForwardRequest>& forward_reqs, int max_ngram,
                                                   int32_t image_token_id = -1,
                                                   std::vector<std::vector<int32_t>>* token_tags_storage = nullptr);

}  // namespace ksana_llm
