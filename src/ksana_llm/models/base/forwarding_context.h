/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "ksana_llm/models/base/layer_creation_context.h"
#include "ksana_llm/utils/perf_profiler.h"
#include "ksana_llm/utils/tensor.h"

#include "ksana_llm/models/base/model_communicator.h"
#include "ksana_llm/models/base/model_input.h"
#include "ksana_llm/models/base/model_output.h"

#ifdef ENABLE_CUDA
#  include "ksana_llm/runtime/cuda_graph_runner.h"
#endif

namespace ksana_llm {

struct ForwardingBuffers {
  /**
   * The following 4 buffers are used as temporary buffers during the whole model inference:
   * 1. `hidden_buffer_0_` and `hidden_buffer_1_` serve as the input and output for each layer.
   *    We assume that the input of each layer is taken from `hidden_buffer_0_`, the output is
   *    put into `hidden_buffer_1_`, and then swapped with `hidden_buffer_0_`. This convention
   *    makes each layer independent and pluggable.
   * 2. `residual_buffer_` is dedicated to storing the output used for residual connection.
   * 3. `shared_buffer_` is shared to store the output of the up layer for gated activation
   *    (`gated_buffer_`), as the fixed input buffer for custom reduce sum (`reduce_buffer_`),
   *    and as the extra workspace for paged attention (`paged_buffer_`).
   *
   * Below is an example of how these buffers are used:
   *
   * ```
   * // The input for layernorm is used for residual connection, so is stored in `residual_buffer_`.
   * layernorm_layer->Forward(residual_buffer_, hidden_buffer_0_);
   *
   * // Normally, a non-inplace layer takes input from `hidden_buffer_0_`, puts the output to `hidden_buffer_1_`.
   * attention_layer->Forward(hidden_buffer_0_, hidden_buffer_1_);
   * // Swap `hidden_buffer_1_` with `hidden_buffer_0` to ensure the next layer's input is in `hidden_buffer_0_`.
   * std::swap(hidden_buffer_1_, hidden_buffer_0_);
   *
   * // Residual layer takes the input from `hidden_buffer_0_` and `residual_buffer_`, and places the ouput
   * // to `residual_buffer_` for the residual connection after mlp.
   * residual_add_layer->Forward({hidden_buffer_0_[0], residual_buffer_[0]}, residual_buffer_);
   * ```
   *
   */
  std::vector<Tensor> hidden_buffer_0_{1};
  std::vector<Tensor> hidden_buffer_1_{1};
  std::vector<Tensor> shared_buffer_{1};
  std::vector<Tensor>& gated_buffer_{shared_buffer_};
  std::vector<Tensor>& reduce_buffer_{shared_buffer_};
  std::vector<Tensor>& paged_buffer_{shared_buffer_};
  std::vector<Tensor> mtp_hidden_buffer_{1};
};

// Too many obj, try to clear later
template <typename T>
class ForwardingContext {
 public:
  ~ForwardingContext() {}
  void Init(std::shared_ptr<Context> context, int rank, const ModelConfig& model_config,
            const PipelineConfig& pipeline_config, BufferManager* buffer_mgr, PerfProfiler* perf_profiler);

  void UpdateBeforeForward(std::vector<ForwardRequest>& forward_reqs, RunMode run_mode);

  void UpdateAfterForward(std::vector<ForwardRequest>& forward_reqs);

 public:
  ForwardingBuffers f_buffers_;

  /*
   * These variables must be set through functions, do not set them
   * TODO(robertyuan): change to Get functions
   */
  AttentionForwardContext attn_ctx_;

  std::shared_ptr<Context> context_;
  int rank_;
  PipelineConfig pipeline_config_;

  // The model input information.
  std::shared_ptr<ModelInput> model_input_;

  // The model output.
  std::shared_ptr<ModelOutput> model_output_;

  // The model communicator.
  std::shared_ptr<ModelCommunicator<T>> model_communicator_;

  PerfProfiler* perf_profiler_;

  std::vector<Tensor> local_residual_buffer_{1};

  Tensor& GetCosSinCacheTensor() { return cos_sin_cache_tensor_; }

 private:
  // The original vocab size of the model
  size_t vocab_size_;

  // Vocab size aligned and padded with tensor_para_size
  size_t vocab_size_pad_;

  Tensor cos_sin_cache_tensor_;
};
}  // namespace ksana_llm
