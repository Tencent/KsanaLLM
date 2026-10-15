/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_module.h"

#include <chrono>
#include <unordered_map>

#include "device/device_utils.h"
#include "layers/engram_layer.h"
#include "layers/layer_exec_context.h"
#include "models/base/buffer_manager.h"
#include "modules/basic/linear.h"
#include "modules/engram/engram_embedding_table.h"
#include "modules/engram/engram_hash.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/string_utils.h"

namespace ksana_llm {
namespace {

// Rows of the engram table for layer `layer_idx`, according to the parsed config.
int64_t ExpectedRows(const EngramMetaSpec& spec, int layer_idx) {
  for (size_t i = 0; i < spec.layer_ids.size(); ++i) {
    if (spec.layer_ids[i] == layer_idx) {
      return spec.num_embeddings[i];
    }
  }
  return -1;
}

// Index of `layer_idx` within the hash output's layer axis, which follows meta_spec.layer_ids.
int HashLayerIndex(const EngramMetaSpec& spec, int layer_idx) {
  for (size_t i = 0; i < spec.layer_ids.size(); ++i) {
    if (spec.layer_ids[i] == layer_idx) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

}  // namespace

struct EngramModule::Impl {
  EngramModuleConfig config;
  EngramMetaSpec spec;
  EngramMeta meta;
  std::unique_ptr<EngramHashMap> hash_map;

  // Valid only during CreateLayers (Init/AddLayer phase).  Runtime functions
  // (SubmitStep, ApplyLayer, AllReduceInPlace) must use the ForwardingContext
  // parameter instead, which identifies the active inference context.
  LayerCreationContext* creation_context = nullptr;
  // The backend compute steps (dequant, cast, gate). Created in Init; the module never calls a device kernel directly.
  std::shared_ptr<EngramLayer> compute_layer;
  int hc_mult = 1;
  size_t hidden_units = 0;
  float layernorm_eps = 1e-6f;

  struct LayerState {
    EngramEmbeddingTable table;
    std::shared_ptr<Linear> wkv;
    Tensor q_weight;
    Tensor k_weight;

    // Gather destinations, per layer: the layers are prefetched back to back, so sharing these
    // would let a later layer overwrite an earlier one before it is consumed.
    Tensor dev_gathered;
    Tensor dev_gathered_scale;
    Tensor host_gathered;
    Tensor host_gathered_scale;

    // Filled by the prefetch task, consumed by ApplyLayer.
    std::vector<int32_t> local_indices;
  };
  std::unordered_map<int, LayerState> layers;

  // Inferred from the first registered layer's scale width.
  size_t block_size = 0;

  // Module-private wkv output buffer, [max_token_num, kv_width].
  Tensor dev_kv;
  Tensor dev_kv_permute;

  // Allocate dev_kv once the table geometry is known.
  Status EnsureStepBuffers() {
    if (block_size == 0) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "engram block_size is not known yet");
    }
    if (dev_kv.GetPtr<void>(false) == nullptr) {
      const size_t kv_width = static_cast<size_t>(hc_mult + 1) * hidden_units;
      dev_kv = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {config.max_token_num * kv_width});
      if (tp_size_ > 1) {
        dev_kv_permute = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {config.max_token_num * kv_width});
      }
    }
    return Status();
  }

  // One task hashes the step and then prefetches every layer in turn; ApplyLayer waits on it
  // before computing.
  void RunPrefetchStep(Stream& h2d_stream);
  void PrefetchAllLayers(Stream& stream);

  std::unique_ptr<ThreadPool> workers;
  // One pool shared by every layer's host-side gather: the layers are gathered back to back,
  // so per-table pools would sit idle while another layer's gather runs.
  std::unique_ptr<ThreadPool> gather_pool;
  std::future<void> prefetch_done;
  Event prefetch_event;

  ~Impl() {
    // In normal execution EndStep already drained prefetch_done, but a crash or
    // exception path may reach the destructor with work still in flight.  Wait
    // briefly — the prefetch runs on one of workers' threads, so that thread
    // must still be alive — then proceed with shutdown regardless.
    if (prefetch_done.valid()) {
      auto status = prefetch_done.wait_for(std::chrono::seconds(5));
      if (status != std::future_status::ready) {
        KLLM_LOG_WARNING << "Engram prefetch did not complete before shutdown";
      }
    }
    if (workers) {
      workers->Stop();
    }
    if (gather_pool) {
      gather_pool->Stop();
    }
    if (tp_size_ > 1) {
      EventDestroy(ar_ready_event_);
    }
  }

  // TEST-ONLY: see EngramModule::SetSkipComputeForTest.
  bool skip_compute_for_test = false;

  bool initialized = false;
  bool step_open = false;
  bool step_error = false;
  size_t step_tokens = 0;

  // Staging for the current step: compressed ids and the per-request views over them.
  std::vector<int32_t> compressed_tokens;
  std::vector<EngramHashRequest> step_requests;
  std::vector<int64_t> hash_ids;

  // ---- TP (tensor parallel) all-reduce infrastructure ----
  // Set in Init from the global tensor parallel size.  When tp_size_ > 1 the
  // embedding table is row-sharded: each rank gathers only its own shard (the
  // rest are zeros) and an all-reduce (SUM) reconstructs the full embedding
  // before the wkv projection.
  int tp_size_ = 1;

  // compute → comm stream hand-off event used for the embedding all-reduce
  // inside ApplyLayer.  The pattern matches
  // TpCommunicator::AllReduce: record on the compute stream, wait on the comm
  // stream, then ModelCommunicator::ReduceSum records the finish event and
  // waits the compute stream back.
  Event ar_ready_event_;

  // All-reduce a device tensor in-place, enforcing the NCCL path.  custom /
  // TRT all-reduce backends register their IPC buffers against model-owned
  // workspace tensors, which may not alias this buffer — passing
  // use_custom=false forces the ordinary ncclAllReduce path regardless of
  // size thresholds.
  Status AllReduceInPlace(Tensor& tensor, ForwardingContext& forwarding_context);

  // All-gather the column-parallel wkv output slices back into dev_kv.
  Status AllGatherKvSlice(Tensor& local, ForwardingContext& forwarding_context);
};

// Worker entry point: hash this step's staged requests, then prefetch every layer's rows.
void EngramModule::Impl::RunPrefetchStep(Stream& h2d_stream) {
  hash_map->ComputeHashIds(step_requests, hash_ids);
  PrefetchAllLayers(h2d_stream);
}

// Runs on a worker thread while the GPU is busy with the decoder layers, so the table lookup
// overlaps with forward. Host-to-device copies go on the h2d stream and are fenced by
// prefetch_event, which ApplyLayer waits on.
void EngramModule::Impl::PrefetchAllLayers(Stream& h2d_stream) {
  const size_t n_cols = static_cast<size_t>(meta.n_hash_cols());
  const size_t head_dim = static_cast<size_t>(meta.head_dim);
  const size_t scale_dim = head_dim / block_size;
  const size_t n_layers = static_cast<size_t>(meta.n_layers);
  const size_t tokens = step_tokens;
  const size_t lookup_num = tokens * n_cols;

  for (auto& entry : layers) {
    const int hash_layer = HashLayerIndex(spec, entry.first);
    if (hash_layer < 0) {
      continue;
    }
    LayerState& layer = entry.second;

    std::vector<int64_t> layer_hashes(lookup_num);
    for (size_t t = 0; t < tokens; ++t) {
      for (size_t c = 0; c < n_cols; ++c) {
        layer_hashes[t * n_cols + c] = hash_ids[(t * n_layers + static_cast<size_t>(hash_layer)) * n_cols + c];
      }
    }
    layer.table.BuildLocalIndices(layer_hashes.data(), lookup_num, layer.local_indices);

    // fp16 tables carry no scale: only the weight rows are gathered and copied.
    const bool has_scale = layer.table.has_scale();
    const size_t row_bytes = layer.table.row_bytes();
    if (config.embed_on_device) {
      layer.table.GatherWeight(layer.local_indices.data(), lookup_num, layer.dev_gathered.GetPtr<void>(), &h2d_stream);
      if (has_scale) {
        layer.table.GatherScale(layer.local_indices.data(), lookup_num, layer.dev_gathered_scale.GetPtr<void>(),
                                &h2d_stream);
      }
    } else {
      layer.table.GatherWeight(layer.local_indices.data(), lookup_num, layer.host_gathered.GetPtr<void>());
      MemcpyAsync(layer.dev_gathered.GetPtr<void>(), layer.host_gathered.GetPtr<void>(), lookup_num * row_bytes,
                  MEMCPY_HOST_TO_DEVICE, h2d_stream);
      if (has_scale) {
        layer.table.GatherScale(layer.local_indices.data(), lookup_num, layer.host_gathered_scale.GetPtr<void>());
        MemcpyAsync(layer.dev_gathered_scale.GetPtr<void>(), layer.host_gathered_scale.GetPtr<void>(),
                    lookup_num * scale_dim, MEMCPY_HOST_TO_DEVICE, h2d_stream);
      }
    }
  }

  // Fences every copy issued above, so the compute stream can order its kernels after them.
  EventRecord(prefetch_event, h2d_stream);
}

// All-reduce a device tensor in-place.  The tensor must already be on the primary compute
// stream (the caller has issued compute work into it).  This follows the same protocol as
// TpCommunicator::AllReduce:
//   1. record an event on the compute stream
//   2. wait on the comm stream, so the all-reduce starts after all compute work
//   3. call ModelCommunicator::ReduceSum with use_custom=false, forcing the plain
//      ncclAllReduce path — custom / TRT all-reduce backends register IPC buffers
//      against model workspace tensors that may not alias this buffer
//   4. ReduceSum internally records and waits back to the compute stream
//
// When tp_size_ == 1 this is a no-op (ReduceSum does a device-to-device copy internally).
Status EngramModule::Impl::AllReduceInPlace(Tensor& tensor, ForwardingContext& forwarding_context) {
  auto& device = forwarding_context.GetContext()->device;
  auto& compute_stream = device->GetPrimaryComputeStream();
  auto& comm_stream = device->GetCommStream();

  if (!forwarding_context.GetContext()->global->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(ar_ready_event_, compute_stream);
    StreamWaitEvent(comm_stream, ar_ready_event_);
  }

  auto model_comm = forwarding_context.GetModelCommunicator();
  if (!model_comm) {
    return Status(RET_RUNTIME_FAILED,
                  "Engram AllReduce requires a valid ModelCommunicator but none was set.  "
                  "Under TP > 1 NCCL must be initialized before the engram layer is reached.");
  }
  std::vector<Tensor> inputs = {tensor};
  std::vector<Tensor> outputs = {tensor};
  STATUS_CHECK_RETURN(model_comm->ReduceSum(inputs, outputs, /*is_multi_token_forward*/ false, /*use_custom*/ false));
  return Status();
}

// All-gather the column-parallel wkv output slices back into dev_kv.
Status EngramModule::Impl::AllGatherKvSlice(Tensor& local, ForwardingContext& forwarding_context) {
  auto& device = forwarding_context.GetContext()->device;
  auto& compute_stream = device->GetPrimaryComputeStream();
  auto& comm_stream = device->GetCommStream();

  auto model_comm = forwarding_context.GetModelCommunicator();
  if (!model_comm) {
    return Status(RET_RUNTIME_FAILED,
                  "Engram wkv all-gather requires a valid ModelCommunicator but none was set.  "
                  "Under TP > 1 NCCL must be initialized before the engram layer is reached.");
  }

  // The wkv GEMM wrote `local` on the compute stream; fence it before the comm stream reads.
  // The ar_ready_event_ is free here: the embedding all-reduce already consumed it, and NCCL
  // ops on the comm stream serialize the two collectives anyway.
  if (!forwarding_context.GetContext()->global->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(ar_ready_event_, compute_stream);
    StreamWaitEvent(comm_stream, ar_ready_event_);
  }

  std::vector<Tensor> inputs = {local, dev_kv_permute};
  std::vector<Tensor> outputs = {dev_kv};
  return model_comm->AllGather(inputs, outputs);
}

EngramModule::EngramModule() : impl_(std::make_unique<Impl>()) {}
EngramModule::~EngramModule() = default;

Status EngramModule::Init(const EngramModuleConfig& config, LayerCreationContext& creation_context) {
  if (config.max_token_num == 0) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram config needs a non-zero max_token_num");
  }
  if (config.meta_spec.layer_ids.empty()) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram config carries no layer ids");
  }

  EngramMeta meta;
  STATUS_CHECK_RETURN(EngramMetaLoader::LoadOrGenerate(config.meta_spec, meta));
  if (meta.n_layers != static_cast<int>(config.meta_spec.layer_ids.size())) {
    return Status(RetCode::RET_MODEL_INVALID, "engram meta does not cover the configured layer ids");
  }

  impl_->config = config;
  impl_->spec = config.meta_spec;
  impl_->meta = std::move(meta);
  impl_->hash_map = std::make_unique<EngramHashMap>(impl_->meta);
  impl_->creation_context = &creation_context;

  const BaseModelConfig* base_cfg = creation_context.base_cfg;
  impl_->hidden_units = base_cfg != nullptr ? static_cast<size_t>(base_cfg->hidden_units) : 0;
  impl_->hc_mult = (base_cfg != nullptr && base_cfg->mhc != nullptr) ? base_cfg->mhc->hc_mult : 1;
  impl_->layernorm_eps = base_cfg != nullptr ? static_cast<float>(base_cfg->layernorm_eps) : 1e-6f;
  if (impl_->hidden_units == 0 || impl_->hc_mult <= 0) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram needs hidden_units and hc_mult from the model config");
  }

  // A single prefetch worker: it gathers the layers back to back, and each gather already fans
  // out across the shared gather pool, so extra workers would only contend with them.
  impl_->workers = std::make_unique<ThreadPool>(1);
  impl_->workers->Start();
  if (!config.embed_on_device) {
    impl_->gather_pool = std::make_unique<ThreadPool>(std::max(1, config.gather_thread_num));
    impl_->gather_pool->Start();
  }
  EventCreateWithFlags(&impl_->prefetch_event, EVENT_DISABLE_TIMING);

  impl_->tp_size_ = static_cast<int>(creation_context.context->global->GetTensorParallelSize());
  if (impl_->tp_size_ > 1) {
    EventCreateWithFlags(&impl_->ar_ready_event_, EVENT_DISABLE_TIMING);
  }

  impl_->compute_layer = std::make_shared<EngramLayer>();
  impl_->compute_layer->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);

  impl_->initialized = true;
  return Status();
}

Status EngramModule::AddLayer(int layer_idx, const EngramLayerWeights& weights) {
  if (!impl_->initialized) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "AddLayer called before Init");
  }
  if (impl_->step_open) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "AddLayer called while a step is open");
  }
  if (impl_->layers.count(layer_idx) > 0) {
    return Status(RetCode::RET_INVALID_ARGUMENT, fmt::format("engram layer {} was already added", layer_idx));
  }
  // Building the wkv projection dereferences these; an unset creation context would crash
  // inside the matmul factory with no hint about what is missing.
  if (!impl_->skip_compute_for_test) {
    if (impl_->creation_context->weight_type == TYPE_INVALID || impl_->creation_context->input_type == TYPE_INVALID ||
        impl_->creation_context->output_type == TYPE_INVALID) {
      return Status(RetCode::RET_INVALID_ARGUMENT,
                    "engram needs weight/input/output data types on the creation context; check that the model "
                    "config was applied before AddLayer");
    }
    // The wkv weight is fp8 blockwise, and the matmul factory reads the quantization method off
    // the model config to pick a kernel -- without it the factory dereferences a null config.
    if (impl_->creation_context->base_cfg == nullptr || impl_->creation_context->base_cfg->quant == nullptr) {
      return Status(RetCode::RET_INVALID_ARGUMENT,
                    "engram wkv is fp8 blockwise, so the model config must carry a quantization config");
    }
  }

  const int64_t expected_rows = ExpectedRows(impl_->spec, layer_idx);
  if (expected_rows < 0) {
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  fmt::format("layer {} is not an engram layer in the model config", layer_idx));
  }

  // Shape checks: the two tables differ by only ~10k rows, so mixing them up is silent.
  const size_t head_dim = static_cast<size_t>(impl_->meta.head_dim);
  if (weights.embed_weight.shape.size() != 2 || weights.embed_weight.shape[0] != static_cast<size_t>(expected_rows) ||
      weights.embed_weight.shape[1] != head_dim) {
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  fmt::format("engram layer {}: embed_weight must be [{}, {}], got {}", layer_idx, expected_rows,
                              head_dim, Vector2Str(weights.embed_weight.shape)));
  }
  // fp16 tables are unscaled (empty embed_scale); fp8 tables must carry a [rows, head_dim / block] e8m0 scale.
  const bool has_scale = weights.embed_weight.dtype == TYPE_FP8_E4M3;
  const size_t scale_dim = has_scale && weights.embed_scale.shape.size() == 2 ? weights.embed_scale.shape[1] : 0;
  if (has_scale &&
      (weights.embed_scale.shape.size() != 2 || weights.embed_scale.shape[0] != static_cast<size_t>(expected_rows) ||
       weights.embed_scale.shape[1] != scale_dim)) {
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  fmt::format("engram layer {}: embed_scale must be [{}, {}], got {}", layer_idx, expected_rows,
                              scale_dim, Vector2Str(weights.embed_scale.shape)));
  }
  const std::vector<size_t> gate_shape{static_cast<size_t>(impl_->hc_mult), impl_->hidden_units};
  if (weights.q_weight.shape != gate_shape || weights.k_weight.shape != gate_shape) {
    return Status(RetCode::RET_INVALID_ARGUMENT, fmt::format("engram layer {}: q_weight and k_weight must be [{}]",
                                                             layer_idx, Vector2Str(gate_shape)));
  }

  Impl::LayerState state;
  EngramTableConfig table_config;
  table_config.rank = impl_->creation_context->rank;
  table_config.tensor_parallel_size =
      static_cast<int>(impl_->creation_context->context->global->GetTensorParallelSize());
  table_config.embed_on_device = impl_->config.embed_on_device;
  // block_size is the fp8 scale granularity, so only a table that has a scale can derive it. An fp16 table keeps
  // the config default: 0 is not a valid value here, because Impl::block_size feeds both EnsureStepBuffers (which
  // rejects 0 as "not known yet") and PrefetchAllLayers' unconditional head_dim / block_size.
  const int block_size = scale_dim > 0 ? static_cast<int>(head_dim / scale_dim) : EngramTableConfig::kDefaultBlockSize;
  table_config.block_size = block_size;
  table_config.gather_threads = impl_->gather_pool.get();
  STATUS_CHECK_RETURN(
      state.table.Init(weights.embed_weight, weights.embed_scale, table_config, impl_->creation_context->context));
  if (state.table.rows_total() != static_cast<size_t>(expected_rows) || state.table.head_dim() != head_dim) {
    return Status(RetCode::RET_MODEL_INVALID,
                  fmt::format("engram layer {}: table shape disagrees with config", layer_idx));
  }

  if (!impl_->skip_compute_for_test) {
    state.wkv = std::make_shared<Linear>(
        fmt::format("model.layers.{}.engram.wkv.weight", layer_idx), *impl_->creation_context,
        impl_->creation_context->base_cfg->quant != nullptr ? impl_->creation_context->base_cfg->quant->backend
                                                            : DEFAULT_LINEAR_BACKEND);
  }
  state.q_weight = weights.q_weight;
  state.k_weight = weights.k_weight;

  // Same value as table_config.block_size, kept on Impl because the shared step buffers and the per-layer launches
  // are sized from it. Non-zero for fp16 tables too -- see the derivation above.
  impl_->block_size = static_cast<size_t>(block_size);
  STATUS_CHECK_RETURN(impl_->EnsureStepBuffers());

  const size_t max_tokens = impl_->config.max_token_num;
  const size_t n_cols = static_cast<size_t>(impl_->meta.n_hash_cols());
  // Gather buffers are sized in the table's element width: fp8 rows are 1 byte per value, fp16 rows 2.
  const DataType gather_dtype = weights.embed_weight.dtype;
  state.dev_gathered = Tensor(MemoryLocation::LOCATION_DEVICE, gather_dtype, {max_tokens * n_cols * head_dim});
  if (has_scale) {
    state.dev_gathered_scale =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP8_E8M0, {max_tokens * n_cols * scale_dim});
  }
  // In host mode the gather happens on CPU first and the result is copied to device later,
  // so both host and device buffers are needed.  In device mode the table is on GPU and the
  // gather writes directly to dev_gathered — the host buffers are unused.
  if (!impl_->config.embed_on_device) {
    state.host_gathered = Tensor(MemoryLocation::LOCATION_HOST, gather_dtype, {max_tokens * n_cols * head_dim});
    if (has_scale) {
      state.host_gathered_scale =
          Tensor(MemoryLocation::LOCATION_HOST, TYPE_FP8_E8M0, {max_tokens * n_cols * scale_dim});
    }
  }

  impl_->layers.emplace(layer_idx, std::move(state));
  KLLM_LOG_INFO << fmt::format("Engram layer {} ready: {} rows, embed on {}", layer_idx, expected_rows,
                               impl_->config.embed_on_device ? "device" : "host");
  return Status();
}

Status EngramModule::SubmitStep(const std::vector<EngramStepRequest>& requests, ForwardingContext& forwarding_context) {
  if (!impl_->initialized) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "SubmitStep called before Init");
  }
  if (impl_->layers.empty()) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "SubmitStep called without any engram layer added");
  }
  if (impl_->step_open) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "SubmitStep called before EndStep closed the previous step");
  }
  if (forwarding_context.IsGraphCapturing()) {
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  "engram cannot run under CUDA graph capture: it issues asynchronous host-to-device copies");
  }

  size_t total_tokens = 0;
  for (const auto& request : requests) {
    if (request.token_num > 0 && request.token_ids == nullptr) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "engram request declares tokens but has no buffer");
    }
    total_tokens += request.token_num;
  }
  if (total_tokens > impl_->config.max_token_num) {
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  fmt::format("engram step has {} tokens, above the configured max_token_num {}", total_tokens,
                              impl_->config.max_token_num));
  }

  // Copy the token data before anything is handed to a worker thread, so the caller is free to
  // reuse its buffers as soon as this returns.
  impl_->compressed_tokens.clear();
  impl_->step_requests.clear();

  const size_t max_history_per_req = static_cast<size_t>(impl_->hash_map->max_ngram_size() - 1);

  // Compress each request's history and tokens, recording offsets only. The EngramHashRequest
  // views are built in a second pass, after the last push_back, so no pointer is saved while
  // compressed_tokens can still realloc.
  struct CompressedSpan {
    size_t history_offset;
    size_t history_size;
    size_t tokens_offset;
    size_t token_num;
  };
  std::vector<CompressedSpan> spans;
  spans.reserve(requests.size());

  for (const auto& request : requests) {
    if (request.token_num == 0) {
      continue;
    }
    CompressedSpan span;
    span.history_size = request.history != nullptr ? std::min(request.history_size, max_history_per_req) : 0;
    span.history_offset = impl_->compressed_tokens.size();
    for (size_t j = request.history_size - span.history_size; j < request.history_size; ++j) {
      int32_t compressed = impl_->hash_map->Compress(request.history[j]);
      if (request.history_tags != nullptr && request.history_tags[j] == EngramHashMap::kDeadToken) {
        compressed = EngramHashMap::kDeadToken;
      }
      impl_->compressed_tokens.push_back(compressed);
    }

    span.tokens_offset = impl_->compressed_tokens.size();
    for (size_t j = 0; j < request.token_num; ++j) {
      // VL: token_tags[j] == kDeadToken forces the compressed value to kDeadToken,
      // which ComputeHashIds' look-back logic then treats as an n-gram boundary.
      int32_t compressed = impl_->hash_map->Compress(request.token_ids[j]);
      if (request.token_tags != nullptr && request.token_tags[j] == EngramHashMap::kDeadToken) {
        compressed = EngramHashMap::kDeadToken;
      }
      impl_->compressed_tokens.push_back(compressed);
    }
    span.token_num = request.token_num;
    spans.push_back(span);
  }

  // compressed_tokens is final now, so the views below cannot dangle.
  impl_->step_requests.reserve(spans.size());
  for (const auto& span : spans) {
    EngramHashRequest hash_request;
    hash_request.history = span.history_size > 0 ? impl_->compressed_tokens.data() + span.history_offset : nullptr;
    hash_request.history_size = span.history_size;
    hash_request.tokens = impl_->compressed_tokens.data() + span.tokens_offset;
    hash_request.token_num = span.token_num;
    impl_->step_requests.push_back(hash_request);
  }

  impl_->step_tokens = total_tokens;
  impl_->step_open = true;
  impl_->step_error = false;

  // Kick the hash and the lookup off now and return: everything below runs on the worker while
  // the caller proceeds into the decoder layers.
  impl_->hash_ids.clear();
  if (total_tokens > 0) {
    Stream* h2d = &forwarding_context.GetContext()->device->GetH2DStream();
    const int device_id = forwarding_context.GetContext()->device->GetDeviceId();
    impl_->prefetch_done = impl_->workers->Submit([this, h2d, device_id]() {
      SetDevice(device_id);
      impl_->RunPrefetchStep(*h2d);
    });
  }
  return Status();
}

Status EngramModule::ApplyLayer(int layer_idx, std::vector<Tensor>& residual, ForwardingContext& forwarding_context,
                                const Tensor* input_ids, int32_t image_token_id) {
  if (!impl_->step_open) {
    impl_->step_error = true;
    return Status(RetCode::RET_INVALID_ARGUMENT, "ApplyLayer called without an open step");
  }
  // Reject subsequent ApplyLayer calls when an earlier call in the same step
  // failed.  The caller must still call EndStep regardless; this guard prevents
  // the step loop from stomping on a fresh step after EndStep closes the error.
  if (impl_->step_error) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "ApplyLayer called on a step with a previous error");
  }
  auto it = impl_->layers.find(layer_idx);
  if (it == impl_->layers.end()) {
    impl_->step_error = true;
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  fmt::format("layer {} is not an engram layer owned by this rank", layer_idx));
  }
  if (residual.empty() || residual[0].shape.size() != 2) {
    impl_->step_error = true;
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram expects a 2-D residual buffer");
  }
  if (residual[0].shape[0] != impl_->step_tokens) {
    impl_->step_error = true;
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  fmt::format("residual has {} tokens but SubmitStep staged {}; they must describe the same tokens in "
                              "the same order",
                              residual[0].shape[0], impl_->step_tokens));
  }
  if (residual[0].shape[1] != static_cast<size_t>(impl_->hc_mult) * impl_->hidden_units) {
    impl_->step_error = true;
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  fmt::format("residual width {} does not match hc_mult * hidden_units = {}", residual[0].shape[1],
                              static_cast<size_t>(impl_->hc_mult) * impl_->hidden_units));
  }

  const int hash_layer = HashLayerIndex(impl_->spec, layer_idx);
  if (hash_layer < 0) {
    impl_->step_error = true;
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  fmt::format("layer {} is missing from the engram layer ids", layer_idx));
  }
  Impl::LayerState& layer = it->second;
  const size_t n_cols = static_cast<size_t>(impl_->meta.n_hash_cols());
  const size_t head_dim = static_cast<size_t>(impl_->meta.head_dim);
  const size_t tokens = impl_->step_tokens;
  const size_t lookup_num = tokens * n_cols;

  ForwardingBuffers* buffers = forwarding_context.GetForwardingBuffers();
  if (buffers == nullptr || buffers->hidden_buffer_1 == nullptr) {
    impl_->step_error = true;
    return Status(RetCode::RET_RUNTIME_FAILED,
                  "engram step scratch borrows the forwarding context's hidden_buffer_1, but the context carries no "
                  "forwarding buffers");
  }
  CREATE_BUFFER_SCOPE(scratch, buffers->hidden_buffer_1);
  if (scratch[0].dtype != TYPE_BF16) {
    impl_->step_error = true;
    return Status(RetCode::RET_RUNTIME_FAILED,
                  fmt::format("engram step scratch requires hidden_buffer_1 of dtype bf16, got {}",
                              GetTypeString(scratch[0].dtype)));
  }
  const size_t kv_width = static_cast<size_t>(impl_->hc_mult + 1) * impl_->hidden_units;
  const size_t slice_width = kv_width / static_cast<size_t>(impl_->tp_size_);
  void* dequant_scratch = scratch[0].GetPtr<void>();
  void* kv_slice_scratch = impl_->tp_size_ > 1 ? static_cast<void*>(static_cast<uint8_t*>(dequant_scratch) +
                                                                    tokens * n_cols * head_dim * GetTypeSize(TYPE_BF16))
                                               : nullptr;

  auto& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();

  // The hash and the gather ran on the prefetch worker while earlier decoder layers were
  // executing.  Wait for it, then for the copies it enqueued on the h2d stream, so the kernels
  // below see fully transferred rows.
  if (impl_->prefetch_done.valid()) {
    impl_->prefetch_done.get();
  }
  StreamWaitEvent(stream, impl_->prefetch_event);

  // TEST-ONLY: when true, skip dequant/wkv/gate so the call path (future.get + StreamWaitEvent)
  // can be exercised without constructing a real fp8 Linear, whose autotuning needs a fully
  // initialized model runtime (see the discussion in engram_prefetch_test.cpp).
  if (impl_->skip_compute_for_test) {
    return Status();
  }

#ifdef ENABLE_KUNLUN
  // The Kunlun dequant kernel is written for a fixed 256-wide row: it derives its row count as
  // element_num / 256 (kEngramHeadDim in kernels/kunlun/engram_kernel_wrapper.cpp), and this call passes only
  // `lookup_num * head_dim`, never the row width. A head_dim of 128 whose product still divides by 256 would
  // therefore be read as half as many, twice-as-wide rows and silently dequantize only part of the data. The
  // fp16 cast in the else branch makes no row-width assumption itself, but the geometry is pinned for both so a
  // non-256 config fails loudly on whichever path runs first instead of corrupting only the fp8 layers.
  // engram_head_dim comes from config.json and is only checked for `> 0` on the way in
  // (deepseek_v41_config_parser.cpp:47, engram_meta.cpp:187), so the geometry has to be pinned here.
  KLLM_CHECK_WITH_INFO(head_dim == 256,
                       fmt::format("engram head_dim must be 256 for the Kunlun kernels, got {}", head_dim));
#endif  // ENABLE_KUNLUN

  // fp8 rows are dequantized with their per-block scale; fp16 rows (checkpoint format) only need a cast.
  if (layer.table.has_scale()) {
    STATUS_CHECK_RETURN(impl_->compute_layer->Dequant(
        layer.dev_gathered.GetPtr<void>(), layer.dev_gathered_scale.GetPtr<void>(), dequant_scratch,
        static_cast<int64_t>(lookup_num * head_dim), static_cast<int>(impl_->block_size), stream));
  } else {
    STATUS_CHECK_RETURN(impl_->compute_layer->CastF16ToBf16(layer.dev_gathered.GetPtr<void>(), dequant_scratch,
                                                            static_cast<int64_t>(lookup_num * head_dim), stream));
  }

  Tensor dequantized_view(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {tokens, n_cols * head_dim}, dequant_scratch);

  // Under tensor parallelism the embedding table is row-sharded.  Each rank
  // gathers only its own rows; the complement is filled with zeros.  Summing
  // across ranks reconstructs the full embedding before the wkv projection,
  // which must see every looked-up row to produce a correct gate.
  if (impl_->tp_size_ > 1) {
    STATUS_CHECK_RETURN(impl_->AllReduceInPlace(dequantized_view, forwarding_context));
  }

  // Column-parallel wkv: this rank computes its [tokens, kv_width/tp] output slice.  At tp == 1
  // the slice is the full row and the GEMM writes straight into dev_kv; otherwise a dim-1
  // all-gather permutes every rank's slice into dev_kv as the contiguous [tokens, kv_width] matrix.
  Tensor kv_slice_view(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {tokens, slice_width},
                       kv_slice_scratch != nullptr ? kv_slice_scratch : impl_->dev_kv.GetPtr<void>());
  LayerExecContext exec_ctx(stream);
  {
    Status s = layer.wkv->Forward(dequantized_view, kv_slice_view, exec_ctx);
    if (!s.OK()) {
      impl_->step_error = true;
      return s;
    }
  }
  if (impl_->tp_size_ > 1) {
    STATUS_CHECK_RETURN(impl_->AllGatherKvSlice(kv_slice_view, forwarding_context));
  }

  KLLM_CHECK_WITH_INFO(input_ids == nullptr || (input_ids->dtype == TYPE_INT32 && input_ids->shape[0] == tokens),
                       "Engram VL input_ids must be int32 and token-aligned");
  STATUS_CHECK_RETURN(impl_->compute_layer->Gate(
      residual[0].GetPtr<void>(), impl_->dev_kv.GetPtr<void>(), layer.q_weight.GetPtr<void>(),
      layer.k_weight.GetPtr<void>(), residual[0].GetPtr<void>(), static_cast<int>(tokens), impl_->hc_mult,
      static_cast<int>(impl_->hidden_units), impl_->layernorm_eps, stream,
      input_ids == nullptr ? nullptr : input_ids->GetPtr<int32_t>(), image_token_id));
  return Status();
}

Status EngramModule::EndStep() {
  // Drain the prefetch before releasing anything: it reads hash_ids and writes the gather
  // buffers, so returning early would leave the worker using freed or rewritten memory. This is
  // the blocking-behind-EndStep guarantee the header spells out.
  if (impl_->prefetch_done.valid()) {
    try {
      impl_->prefetch_done.get();
    } catch (const std::exception& e) {
      KLLM_LOG_ERROR << "Engram prefetch worker threw an exception: " << e.what();
    } catch (...) {
      KLLM_LOG_ERROR << "Engram prefetch worker threw an unknown exception";
    }
    impl_->prefetch_done = std::future<void>();
  }

  // Idempotent: a failed ApplyLayer must not wedge the step loop.
  impl_->step_open = false;
  impl_->step_error = false;
  impl_->step_tokens = 0;
  impl_->compressed_tokens.clear();
  impl_->step_requests.clear();
  impl_->hash_ids.clear();

  return Status();
}

bool EngramModule::IsInitialized() const { return impl_ != nullptr && impl_->initialized; }

bool EngramModule::HasLayer(int layer_idx) const { return impl_ != nullptr && impl_->layers.count(layer_idx) > 0; }

size_t EngramModule::num_layers() const { return impl_ != nullptr ? impl_->layers.size() : 0; }

size_t EngramModule::n_hash_cols() const {
  return impl_ != nullptr && impl_->initialized ? static_cast<size_t>(impl_->meta.n_hash_cols()) : 0;
}

bool EngramModule::embed_on_device() const { return impl_ != nullptr && impl_->config.embed_on_device; }

void EngramModule::SetSkipComputeForTest(bool skip) { impl_->skip_compute_for_test = skip; }

}  // namespace ksana_llm
