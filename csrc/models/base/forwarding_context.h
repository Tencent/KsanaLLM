/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "profiler/profile_event.h"
#include "runtime/model_perf_tensor_saver.h"
#include "runtime/profile_metrics.h"
#include "utils/tensor.h"

#include "models/base/attention_forward_context.h"
#include "models/base/model_communicator.h"
#include "models/base/model_input.h"
#include "models/base/model_output.h"

namespace ksana_llm {

// Forward declaration to avoid depending on executor/ from models/base/.
class InflightResourceManager;

// 计算 decode-only 节点的 forwarding buffer 所需 token 数。
// decode-only 节点不做 prefill，单 step 产出的 token 数上界为
//   max_batch_size * max_decode_tokens_per_req * attn_data_parallel_size
// 其中 max_decode_tokens_per_req = mtp_step_num + 2 * ptp_step_num + 1（与 schedule_config_parser 一致），
// 已涵盖 MTP / PTP / generated token。
// 该值通常远小于 max_step_token_num（按 prefill chunk 分配），省下的显存可用于 KV block。
size_t ComputeDecodeOnlyStepTokenNum(size_t max_batch_size, size_t max_decode_tokens_per_req,
                                     size_t attn_data_parallel_size);

// 从 RuntimeConfig + BatchSchedulerConfig 中选择 forwarding buffer 生效的 token_num。
// - is_decode_only == true: 使用 ComputeDecodeOnlyStepTokenNum 的缩减值（参考 max_decode_tokens_per_req）
// - 其他情况: 使用 max_step_token_num（保持原行为）
size_t SelectEffectiveStepTokenNum(const RuntimeConfig& runtime_config,
                                   const BatchSchedulerConfig& batch_scheduler_config);

// 构造 decode-only buffer 缩减的日志文本，方便 ForwardingBuffers::Init 打印 & 单测校验。
std::string FormatDecodeOnlyShrinkLog(const RuntimeConfig& runtime_config,
                                      const BatchSchedulerConfig& batch_scheduler_config, size_t effective_token_num);

// 节点内 attention-DP 的请求路由组数 = tp / attn_tp，下限 1。
//
// 这是 `dp_reduce_buffer` 是否存在的**唯一**判据，必须同时被下面两处使用：
//   1. ForwardingBuffers::CalculateBuffersShape / Init  —— 决定是否分配；
//   2. DeepSeekV41DecoderLayer::Forward                —— 决定是否取用。
// 两者一旦不同口径（历史上一个用 attn_data_parallel_size、另一个用
// ModelInput::attn_dp_group_size_），add-card CP 下就会出现「判据说有、实际是 nullptr」，
// 而 TensorBufferScope 的构造函数会立刻解引用该指针（buffer_manager.h:57）。
//
// 注意不能用 parallel_basic_config.attn_data_parallel_size 代替：add-card CP
// (attn_cp_size > 1 && decode_grouping == 1) 时它必须保持 1（KV block allocator 要保持
// 节点级单组），而请求路由组数实际是 cp_size。
// 要求 attn_tensor_parallel_size > 0 且 tensor_para_size % attn_tensor_parallel_size == 0，
// 否则记录告警并安全下限为 1，避免静默少分或除零。
size_t AttentionDpGroupCount(size_t tensor_para_size, size_t attn_tensor_parallel_size);

// `dp_reduce_buffer` 需要的元素个数；ADP 未开启时返回 0（不分配）。
//
// 该 buffer 承接的全部消费者都是 hidden_units 宽的行（残差流宽度 hc_mult * hidden_units
// 不进这个 buffer）：
//   * Dsv41Mqa::Forward        —— [total_tokens, hidden_units]，attention 输出 / AllReduce 输入
//   * CommonMlp                —— [total_tokens, inter_per_tp]（shared expert gate/up）与
//                                 [total_tokens, hidden_units]（shared expert 输出 / FFN 归约输入）
//   * TokenParallelAllGather   —— [(total_tokens + tp - 1) / tp * tp, hidden_units]
// 因此上界是 (max_token_num + tp) * hidden_units；`+ tp` 与 shared_buffer 自己那段
// "AllGather 按 TP 向上取整" 的余量保持同一口径（见 CalculateBuffersShape 的注释）。
size_t ComputeDpReduceBufferElements(size_t max_token_num, size_t hidden_units, size_t tensor_para_size,
                                     size_t attn_tensor_parallel_size);

struct ForwardingBuffers {
  //  NOTE(karlluo): The following 4 buffers(3 different kinds) are used as temporary buffers during the whole model
  //  inference:
  //  1. intermedia buffer: `hidden_buffer_0` and `hidden_buffer_1` serve as the input and output for each layer.
  //     We assume that the input of each layer is taken from `hidden_buffer_0`, the output is
  //     put into `hidden_buffer_1`, and then swapped with `hidden_buffer_0`. This convention
  //     makes each layer independent and pluggable.
  //  2. operators' extra buffer: `shared_buffer` is shared to store the output of the up layer for gated activation
  //     (`gated_buffer_`), as the fixed input buffer for custom reduce sum (`reduce_buffer_`),
  //     and as the extra workspace for paged attention (`paged_buffer_`).
  //  3. kv cache buffer: `kv_cache_buffer` stores the key-value pairs for all attention layers
  //     across different sequence positions. This enables efficient autoregressive generation
  //     by avoiding recomputation of previously calculated key-value pairs during inference.
  //     The buffer supports both paged attention and continuous memory layouts for optimal
  //     memory utilization and access patterns.
  TensorBuffer* hidden_buffer_0 = nullptr;
  TensorBuffer* hidden_buffer_1 = nullptr;
  TensorBuffer* shared_buffer = nullptr;
  // Per-rank reduce buffer for attention-DP: shared_buffer is multicast/shared across TP ranks,
  // while each DP group must contribute its own partial rows to AllReduce without other groups'
  // memset/writes racing on the same rows.
  TensorBuffer* dp_reduce_buffer = nullptr;
  TensorBuffer* kv_cache_buffer = nullptr;

  // Partial block prefix buffer for attn_res [max_token_num, hidden_units].
  TensorBuffer* prefix_residual_buffer = nullptr;

  // attn_output_gate 的 gate_proj 输出 [max_token_num, head_num_per_tp * size_per_head]。
  // 跨层共享：每层 Forward 内独占（TensorBuffer 的 in_use 保证），下一层开始前已释放。
  // 仅 use_linear_attn && gdn->attn_output_gate 时非零。
  TensorBuffer* attn_gate_buffer = nullptr;

  // External hidden buffer for speculative decoding (injected by model).
  // When non-null, CommonModel writes hidden states here for the next speculative step.
  std::vector<Tensor>* external_next_step_hidden_buffer_ = nullptr;

  void SetExternalNextStepHiddenBuffer(std::vector<Tensor>* buffer) { external_next_step_hidden_buffer_ = buffer; }

  // Returns the next-step hidden buffer injected by the model.
  std::vector<Tensor>& GetNextStepHiddenBuffer() { return *external_next_step_hidden_buffer_; }

  // Whether the model has injected a next-step hidden buffer.
  bool HasExternalNextStepHiddenBuffer() const { return external_next_step_hidden_buffer_ != nullptr; }

  void Init(std::shared_ptr<Context> context, const int rank, const RuntimeConfig& runtime_config,
            BufferManager* const buffer_mgr);
  void InitStandalone(std::shared_ptr<Context> context, const int rank, const RuntimeConfig& runtime_config,
                      const BaseModelConfig& base_config, BufferManager* const buffer_mgr,
                      const std::string& buffer_prefix);

  void CalculateBuffersShape(std::shared_ptr<Context> context, const size_t batch_size, const size_t max_token_num,
                             const DataType& weight_type, bool include_logits_workspace = true);

  const BaseModelConfig* base_cfg = nullptr;
  RuntimeConfig runtime_config;

  // Map to record each buffers shape.
  std::unordered_map<std::string, std::vector<size_t>> buffers_shape_map;

 private:
  void InitWithConfig(std::shared_ptr<Context> context, const int rank, const RuntimeConfig& runtime_config,
                      const BaseModelConfig& base_config, BufferManager* const buffer_mgr,
                      const std::string& buffer_prefix, bool include_logits_workspace);
};

struct ModelBuffers {
  std::unique_ptr<ForwardingBuffers> buffers_;

  Tensor cos_sin_cache_tensor_;
  Tensor compress_cos_sin_cache_tensor_;

  void Init(std::shared_ptr<Context> context, int rank, const RuntimeConfig& runtime_config, BufferManager* buffer_mgr);
};

class ForwardingContext {
 public:
  // ModelInput 槽位分配：
  //   0 — 主 forward；1 — build-ahead 第二槽（仅 FastPath）；2 — 投机草稿（MTP / DSpark）。
  // 每个已分配槽位自带一份 SharedAttentionMeta 与 AttentionForwardContext，
  // 草稿 forward 与主 forward 并发时互不覆盖。
  static constexpr size_t kMainModelInputSlot = 0;
  static constexpr size_t kBuildAheadModelInputSlot = 1;
  static constexpr size_t kDraftModelInputSlot = 2;
  static constexpr size_t kModelInputSlotCount = 3;

  ~ForwardingContext() {}
  void Init(std::shared_ptr<Context> context, int rank, const RuntimeConfig& runtime_config,
            const PipelineConfig& pipeline_config, ForwardingBuffers* buffers, BufferManager* buffer_mgr,
            std::shared_ptr<BaseModelCacheLayout> block_cache_layout,
            const ModelInput::AttentionMetaCreatorFactory& creator_factory = {});
  void InitStandalone(std::shared_ptr<Context> context, int rank, const BaseModelConfig& base_config,
                      const RuntimeConfig& runtime_config, const PipelineConfig& pipeline_config,
                      ForwardingBuffers* buffers, BufferManager* buffer_mgr,
                      std::shared_ptr<BaseModelCacheLayout> block_cache_layout,
                      std::shared_ptr<ModelCommunicator> shared_communicator = nullptr);
  // `shared_communicator`: reuse an existing (target) communicator instead of creating one. A second
  // DCU ModelCommunicator registers fresh AITER IPC buffers after the engine-wide IPC handle exchange,
  // so its custom collectives would pair this rank's private buffers with the peer's target buffers
  // and deadlock on the first AITER all-gather/all-reduce.

  // 切换当前激活的 ModelInput 槽位（build-ahead 在 0/1 ping-pong，慢路径恒为 0）。
  // 仅切 active_slot_，不做任何 device 操作；后续 GetModelInput() / UpdateBeforeForward 都基于该 slot。
  void SetActiveModelInputSlot(size_t slot);

  size_t GetActiveModelInputSlot() const { return active_slot_; }

  // model_input_slot: 见 NewModelInput::slot_index 注释。slow path 默认 0。
  void UpdateBeforeForward(std::vector<ForwardRequest>& forward_reqs, RunMode run_mode, size_t model_input_slot = 0,
                           bool gpu_input_already_prepared = false);
  ModelInput::ConsumptionGuard TrackInputConsumption(size_t model_input_slot);

  // Preprocess 线程: 在 slot 对应 H2D stream 上完成 ParseFromRequests (与 Execute forward 重叠)。
  void PrepareModelInputGpu(const std::vector<ForwardRequest>& forward_reqs, RunMode run_mode, size_t model_input_slot);

  // run_mode comes from the call site (the forward's own mode): non-main run modes write the compact
  // draft logits layout. Default kMain covers target-head-only paths (e.g. LmHeadPost) where the
  // target layout is the correct one regardless of the surrounding run mode.
  void UpdateAfterForward(std::vector<ForwardRequest>& forward_reqs, RunMode run_mode = RunMode::kMain);

  // Set the inflight resource manager reference, propagated from ExecutorRuntime.
  void SetInflightResourceManager(InflightResourceManager* mgr) {
    inflight_resource_mgr_ = mgr;
    for (auto& model_input : model_inputs_) {
      if (model_input) {
        model_input->SetInflightResourceManager(mgr);
      }
    }
  }

  // Get the inflight resource manager reference. Returns nullptr when not set.
  InflightResourceManager* GetInflightResourceManager() { return inflight_resource_mgr_; }

 public:
  ForwardingBuffers* GetForwardingBuffers() { return buffers_; }

  // 按当前线程的 active slot 返回对应的 attention forward context。
  AttentionForwardContext& GetAttentionForwardContext() { return attn_ctxs_[active_slot_]; }

  inline const size_t GetAttentionDataParallelSize() { return attn_data_parallel_size_; }

  std::shared_ptr<ModelCommunicator>& GetModelCommunicator() { return model_communicator_; }

  std::shared_ptr<ModelOutput>& GetModelOutput() { return model_output_; }

  // 返回当前 active slot 对应的 ModelInput。
  // 兼容旧调用: 不持有 slot 概念的代码会拿到 active_slot_ 所指的实例 (slow path 永远是 slot 0)。
  std::shared_ptr<ModelInput>& GetModelInput() { return model_inputs_[active_slot_]; }

  // 按 slot 显式获取，主要用于双 ModelInput 路径下的初始化/调试。
  std::shared_ptr<ModelInput>& GetModelInput(size_t slot) { return model_inputs_[slot]; }

  // 双 ModelInput 是否已分配（由 enable_executor_build_ahead 决定）。
  bool HasDoubleModelInput() const { return model_inputs_[1] != nullptr; }

  std::shared_ptr<BaseModelCacheLayout>& GetBlockCacheLayout() { return block_cache_layout_; }

  inline const bool IsForwardingLayers() { return is_forwarding_layers_; }

  inline void SetIsForwardingLayers(const bool is_forwarding_layers) { is_forwarding_layers_ = is_forwarding_layers; }

  inline const std::shared_ptr<Context>& GetContext() { return context_; }

  inline void SetContext(std::shared_ptr<Context> context) { context_ = context; }

  inline int GetCurrentRank() const { return rank_; }

  inline void SetCurrentRank(const int rank) { rank_ = rank; }

  void SetModelPerfTensorSaveContext(const ModelPerfTensorSaveContext& context);
  void ClearModelPerfTensorSaveContext();
  bool IsModelPerfTensorSaveEnabled() const { return model_perf_tensor_saver_ != nullptr; }
  void save_tensor(const Tensor& tensor, const std::string& layer_name, const std::string& tensor_name);

 public:
  // step 级 aggregate（整个 decode step 共用，含 main + speculative 子项）
  ProfileMetrics* profile_metrics = nullptr;

  // 当前 forward 正在写入的子 metrics（ModelExecutor 在 forward 前设置，结束后清空）
  ForwardPerfMetrics* current_forward_metrics = nullptr;
  std::unique_ptr<ModelPerfTensorSaver> model_perf_tensor_saver_;

  inline const PipelineConfig& GetPipelineConfig() { return pipeline_config_; }

  inline bool IsGraphCapturing() const { return is_graph_capturing_; }
  void SetGraphCapturing(bool capturing);

 private:
  // Rank of current inference device
  int rank_;

  // Current inference context
  std::shared_ptr<Context> context_;

  // The model input information.
  // 双 ModelInput：slot 0 为默认（慢路径唯一使用），slot 1 仅在 build-ahead 启用时分配。
  // 物理隔离 device tensor, 不做 buffer 复用 (开发简洁优先, 可接受额外显存开销)。
  std::array<std::shared_ptr<ModelInput>, kModelInputSlotCount> model_inputs_;

  // 每个槽位独立的一份 attention forward context（forward_shape / flag_tensor）。
  std::array<AttentionForwardContext, kModelInputSlotCount> attn_ctxs_;

  // 当前线程激活的 ModelInput 槽位编号。slow path 恒为 0。
  // 必须 thread_local：主 forward 与投机草稿 forward 在不同线程并发。
  static thread_local size_t active_slot_;

  // The model output.
  std::shared_ptr<ModelOutput> model_output_;

  // The model communicator.
  std::shared_ptr<ModelCommunicator> model_communicator_;

  // Pipeline parallel configuration
  PipelineConfig pipeline_config_;

  // Attention data parallel size
  size_t attn_data_parallel_size_ = 1;

  // Extra attributes for attention（按 ModelInput 槽位各一份，见 attn_ctxs_ 声明）

  // Buffers for temporary buffers during the whole model inference
  ForwardingBuffers* buffers_ = nullptr;

  // The cache layout of every kv cache block.
  std::shared_ptr<BaseModelCacheLayout> block_cache_layout_ = nullptr;

  // The original vocab size of the model
  size_t vocab_size_;

  // Vocab size aligned and padded with tensor_para_size
  size_t vocab_size_pad_;

  // EAGLE3 pruned-draft head vocabulary (hot-token subset of vocab_size_). Falls back to vocab_size_.
  size_t draft_vocab_size_ = 0;

  // draft_vocab_size_ aligned/padded with tensor_para_size
  size_t draft_vocab_size_pad_ = 0;

  // mark state for sched event recording
  bool is_forwarding_layers_ = false;

  // Inflight resource manager reference, set once before forward loops begin.
  InflightResourceManager* inflight_resource_mgr_ = nullptr;

  // XPU Graph: true during cudaStreamBeginCapture → EndCapture
  bool is_graph_capturing_ = false;
};
}  // namespace ksana_llm
