/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "models/base/forwarding_context.h"
#include "models/base/layer_creation_context.h"
#include "modules/engram/engram_meta.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

class SpCommunicator;

// Configuration for the engram module.
struct EngramModuleConfig {
  // Engram parameters read out of config.json. Use ParseEngramMetaSpec to fill this in;
  // it drives both the static hash parameters and the expected table geometry.
  EngramMetaSpec meta_spec;

  // Where the hash tables live. Host keeps the caller's buffer (the checkpoint is mmap'ed
  // already, so nothing is copied) and gathers on CPU; device uploads this rank's row shard
  // and gathers with a kernel.
  bool embed_on_device = false;

  // Worker threads for the host-side gather.
  int gather_thread_num = 4;

  // Largest token count the scheduler can produce in one step. Sizes dev_kv (the
  // [tokens, (hc_mult + 1) * hidden_units] wkv output). The dequant scratch and the
  // tp>1 wkv slice borrow hidden_buffer_1 per ApplyLayer call.
  size_t max_token_num = 0;

  // Fixed at Init; unsupported backends and geometries retain the token-major path.
  bool allow_rank_major_kv = false;

  // Opt-in storage policy; direct module callers retain private buffers by default.
  bool allow_kv_workspace_reuse = false;
};

// One engram layer's weights, handed to the module by the caller.
//
// The module never reads weights by name: a table is ~98GB, so how it is loaded (mmap,
// staged, sharded) is a decision for the model-integration owner, not for this module.
//
// Location and lifetime:
//   embed_weight / embed_scale must be host tensors. In host mode the module keeps a view of
//   them instead of copying 98GB, so the underlying memory has to stay valid for as long as
//   the module is used -- in practice, keep the checkpoint mapping alive for the process
//   lifetime. In device mode the module uploads its own row shard, after which the original
//   buffer is never touched again.
//   wkv / q_weight / k_weight are taken as the weight loader produced them (typically already
//   on device and sharded); the module does not move them.
struct EngramLayerWeights {
  // N-gram hash table and its per-block fp8 scales. Shapes [rows, head_dim] and
  // [rows, head_dim / block_size], rows being engram_num_embeddings for this layer.
  // Injected explicitly because at ~98GB the loading strategy has to be the caller's call.
  Tensor embed_weight;
  Tensor embed_scale;

  // Per-hc-copy gate parameters, [hc_mult, hidden_units] each.
  Tensor q_weight;
  Tensor k_weight;

  // Not carried here: the wkv projection is ~157MB and is fetched by name as
  //   model.layers.{id}.engram.wkv.weight
  // from the weight registry, the same way every other Linear in the model is built. Naming
  // 98GB of table implicitly would be reckless; naming a small projection is the convention.
};

// One request's contribution to a step.
struct EngramStepRequest {
  // Tokens to hash in this step, in sequence order. Raw (uncompressed) token ids.
  const int32_t* token_ids = nullptr;
  size_t token_num = 0;

  // Up to max_ngram_size - 1 tokens immediately preceding `token_ids`, oldest first.
  // May be null at the start of the sequence. Only the trailing entries are read.
  const int32_t* history = nullptr;
  size_t history_size = 0;
  const int32_t* history_tags = nullptr;

  // Optional per-token tags.  When non-null, token_tags[i] == kDeadToken marks position i
  // as a token that n-grams must not span (e.g. image tokens in VL models).  Size must
  // equal token_num when non-null.  Null means all tokens are normal text tokens.
  const int32_t* token_tags = nullptr;
};

// Facade over the engram n-gram embedding path.
//
// Setup: Init once, then AddLayer once per engram layer this rank owns.
// Per step:
//   1. SubmitStep(requests, ctx)   - once, as early as possible; returns immediately
//   2. ApplyLayer(layer_idx, ...)  - once per engram layer, just before that decoder layer
//   3. EndStep()                   - once, after the last engram layer of the step
//
// SubmitStep only launches the CPU-side hash and gather; ApplyLayer waits for the result it
// needs. Placing SubmitStep before the first decoder layer is what lets the table lookup
// overlap with GPU forward: layer 1 gets the input-preparation window, later layers get all
// the intervening decoder work.
//
// Which layers to add:
//   Only add the engram layers this rank is responsible for. Under pipeline parallelism that
//   means the layers inside this stage's range -- a table is ~98GB, so loading every layer's
//   table on every stage would not fit. Tensor-parallel ranks read row shards of the tables;
//   wkv remains column-parallel.
//
// Token ordering (read this before wiring it up):
//   The requests handed to SubmitStep must describe the full batch in token order. The
//   residual contains a contiguous range of that batch starting at token_offset. The module does
//   not slice by data-parallel group: under DP it also computes the positions owned by other
//   groups, which is wasted work but harmless, because those slots are cleared afterwards
//   anyway. Getting this correspondence wrong produces wrong output with no error, so
//   ApplyLayer checks the residual's token range against the staged batch.
//
// Streams:
//   SubmitStep and ApplyLayer both take the forwarding context so the module can pick its own
//   streams: host-to-device copies go on the h2d stream, compute on the primary compute
//   stream, and the module inserts the event synchronization between them. Callers do not
//   need to order anything themselves.
//
// Scope / not supported:
//   - Main-model layers only; engram is not applied on MTP or DSpark draft layers.
//   - Image-span handling: the V4.1 adapter marks image tokens with kDeadToken so n-grams
//     cannot cross image spans, and passes input_ids to ApplyLayer so image rows receive no
//     Engram residual increment.
//   - Not CUDA-graph compatible: SubmitStep issues asynchronous host-to-device copies, which
//     cannot be captured. Calling it while capturing is an error.
//
// Not thread safe. All calls are expected from the model-execution thread.
class EngramModule {
 public:
  EngramModule();
  ~EngramModule();

  EngramModule(const EngramModule&) = delete;
  EngramModule& operator=(const EngramModule&) = delete;

  // Resolve the static hash parameters (generating them with the python helper on first use)
  // and allocate the reusable step buffers. Does not touch any weights.
  //
  // The module keeps a reference to `creation_context` because AddLayer needs it again, so
  // the caller must keep it alive for as long as the module is used.
  Status Init(const EngramModuleConfig& config, LayerCreationContext& creation_context);

  // Register one engram layer and build its table and projections. Must be called after Init
  // and before the first SubmitStep. Only add layers this rank owns (see "Which layers").
  //
  // Shapes are checked against the parsed config and a mismatch is an error: embed rows must
  // equal engram_num_embeddings for this layer, embed width must equal engram_head_dim, and
  // q_weight / k_weight must be [hc_mult, hidden_units]. Handing in another layer's table is
  // an easy mistake -- the two tables differ by only ~10k rows -- and would otherwise hash
  // into the wrong buckets with no visible symptom.
  Status AddLayer(int layer_idx, const EngramLayerWeights& weights);

  static bool CanReuseKvWorkspace(const EngramModuleConfig& config, const LayerCreationContext& creation_context,
                                  bool backend_supports_reuse);

  // Call after all model layers have requested workspace, before the first SubmitStep.
  // Private-buffer callers do not need this call. Shared-buffer failures require stopping execution.
  Status FinalizeKvWorkspace();

  // Stage this step's hash and gather. Non-blocking: token data is copied into internal
  // staging first, so caller buffers only need to stay valid for the duration of this call.
  //
  // Fails if the previous step was not closed with EndStep, if no layers were added, or if
  // the module is capturing a CUDA graph.
  Status SubmitStep(const std::vector<EngramStepRequest>& requests, ForwardingContext& forwarding_context);

  // Apply the engram update for `layer_idx` onto `residual`, in place.
  //
  // `residual` is a slice view covering `[token_offset, token_offset + gate_tokens)` of the
  // staged batch, shaped `[gate_tokens, hc_mult * hidden_units]`.
  // `input_ids` (when non-null) is the full-batch 1-D `TYPE_INT32` tensor (NOT pre-sliced by
  // `token_offset`); ApplyLayer indexes it starting at `token_offset`, requiring
  // `token_offset + gate_tokens <= input_ids->shape[0]`. `SubmitStep` also describes the full
  // batch.
  //
  // Blocks until this layer's gathered rows are ready, then runs the wkv projection and fuses
  // the gated value into the residual. Kunlun INT8 WKV consumes FP16 table rows directly;
  // FP8 tables are dequantized to BF16.
  //
  // Fails if `layer_idx` was not added, if SubmitStep was not called, or if the residual's
  // token range exceeds the staged batch.
  Status ApplyLayer(int layer_idx, std::vector<Tensor>& residual, ForwardingContext& forwarding_context,
                    const Tensor* input_ids = nullptr, int32_t image_token_id = -1, size_t token_offset = 0,
                    SpCommunicator* sp_communicator = nullptr);

  // Wait for every outstanding gather to finish, then release the step's staging and buffers.
  //
  // This blocks rather than abandoning the work: gathers run on worker threads that write into
  // buffers owned by this module, so releasing early would leave them writing into memory that
  // has already been freed.
  //
  // Call this even when an ApplyLayer failed. It is idempotent, and skipping it makes the next
  // SubmitStep fail, which would wedge the step loop.
  Status EndStep();

  // Diagnostics. All of them are safe to call before Init and return defaults (false / 0)
  // when the module has not been set up, so they can be used on failure paths.
  bool IsInitialized() const;

  // Whether this rank owns an engram layer with the given id.
  bool HasLayer(int layer_idx) const;

  // Number of engram layers added to this module.
  size_t num_layers() const;

  // Table lookups per token per layer: (max_ngram_size - 1) * n_heads. Zero before Init.
  size_t n_hash_cols() const;

  bool embed_on_device() const;

  // TEST-ONLY. When set before AddLayer, AddLayer skips building the wkv projection and
  // ApplyLayer skips dequant/wkv/gate entirely -- it still waits for the real prefetch (the
  // actual table gather runs unchanged), but returns without touching the residual. This lets
  // the asynchronous submit/apply plumbing be exercised without constructing a full fp8 Linear,
  // whose kernel autotuning needs a fully initialized model runtime that this module does not
  // own (see engram_prefetch_test.cpp for what that takes). Never call this in production code:
  // it silently makes ApplyLayer a no-op.
  void SetSkipComputeForTest(bool skip);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ksana_llm
