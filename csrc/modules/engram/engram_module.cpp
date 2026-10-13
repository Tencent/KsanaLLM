/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_module.h"

#include <chrono>
#include <unordered_map>

#include "device/device_utils.h"
#include "layers/engram_layer.h"
#include "layers/layer_exec_context.h"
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
  // Held by pointer: LayerState owns an EngramEmbeddingTable, whose worker threads make it
  // non-movable, so it is constructed in place rather than moved into the map.
  std::unordered_map<int, std::unique_ptr<LayerState>> layers;

  // Inferred from the first registered layer's scale width.
  size_t block_size = 0;

  // Reusable step buffers, shared by all layers: only one layer is in flight at a time.
  Tensor dev_dequantized;
  Tensor dev_kv;

  // Allocate the shared step buffers once the table geometry is known.
  Status EnsureStepBuffers() {
    if (block_size == 0) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "engram block_size is not known yet");
    }
    if (dev_dequantized.GetPtr<void>(false) != nullptr) {
      return Status();
    }
    const size_t max_tokens = config.max_token_num;
    const size_t n_cols = static_cast<size_t>(meta.n_hash_cols());
    const size_t head_dim = static_cast<size_t>(meta.head_dim);
    const size_t kv_width = static_cast<size_t>(hc_mult + 1) * hidden_units;

    dev_dequantized = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_tokens * n_cols * head_dim});
    dev_kv = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_tokens * kv_width});
    return Status();
  }

  // One task prefetches every layer in turn; ApplyLayer waits on it before computing.
  void PrefetchAllLayers(Stream& stream);

  std::unique_ptr<ThreadPool> workers;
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

  // Per-request hash cache avoids re-compressing the same max_ngram_size-1 history
  // tokens across consecutive decode steps.  After P1-1, each decode step only hashes
  // new tokens, but the history tokens still went through Compress() every time.
  struct PerRequestHashCache {
    std::vector<int32_t> compressed_history;  // max_ngram_size-1 items, oldest first
  };
  std::unordered_map<int64_t, PerRequestHashCache> hash_caches_;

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
};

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
    LayerState& layer = *entry.second;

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
  // out across the table's own thread pool, so extra workers would only contend with them.
  impl_->workers = std::make_unique<ThreadPool>(1);
  impl_->workers->Start();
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
  if (has_scale && (weights.embed_scale.shape.size() != 2 ||
                    weights.embed_scale.shape[0] != static_cast<size_t>(expected_rows) ||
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

  auto state = std::make_unique<Impl::LayerState>();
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
  table_config.gather_thread_num = impl_->config.gather_thread_num;
  STATUS_CHECK_RETURN(
      state->table.Init(weights.embed_weight, weights.embed_scale, table_config, impl_->creation_context->context));
  if (state->table.rows_total() != static_cast<size_t>(expected_rows) || state->table.head_dim() != head_dim) {
    return Status(RetCode::RET_MODEL_INVALID,
                  fmt::format("engram layer {}: table shape disagrees with config", layer_idx));
  }

  if (!impl_->skip_compute_for_test) {
    state->wkv = std::make_shared<Linear>(
        fmt::format("model.layers.{}.engram.wkv.weight", layer_idx), *impl_->creation_context,
        impl_->creation_context->base_cfg->quant != nullptr ? impl_->creation_context->base_cfg->quant->backend
                                                            : DEFAULT_LINEAR_BACKEND);
  }
  state->q_weight = weights.q_weight;
  state->k_weight = weights.k_weight;

  // Same value as table_config.block_size, kept on Impl because the shared step buffers and the per-layer launches
  // are sized from it. Non-zero for fp16 tables too -- see the derivation above.
  impl_->block_size = static_cast<size_t>(block_size);
  STATUS_CHECK_RETURN(impl_->EnsureStepBuffers());

  const size_t max_tokens = impl_->config.max_token_num;
  const size_t n_cols = static_cast<size_t>(impl_->meta.n_hash_cols());
  // Gather buffers are sized in the table's element width: fp8 rows are 1 byte per value, fp16 rows 2.
  const DataType gather_dtype = weights.embed_weight.dtype;
  state->dev_gathered = Tensor(MemoryLocation::LOCATION_DEVICE, gather_dtype, {max_tokens * n_cols * head_dim});
  if (has_scale) {
    state->dev_gathered_scale =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP8_E8M0, {max_tokens * n_cols * scale_dim});
  }
  // In host mode the gather happens on CPU first and the result is copied to device later,
  // so both host and device buffers are needed.  In device mode the table is on GPU and the
  // gather writes directly to dev_gathered — the host buffers are unused.
  if (!impl_->config.embed_on_device) {
    state->host_gathered = Tensor(MemoryLocation::LOCATION_HOST, gather_dtype, {max_tokens * n_cols * head_dim});
    if (has_scale) {
      state->host_gathered_scale =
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

  // Reserve for main tokens + worst-case history tokens (one cache miss per request pushes up
  // to max_ngram_size-1 compressed history ids).  Without this reserve, the history loop's
  // push_back can trigger a realloc after the main-token loop has already saved raw data()
  // pointers into step_requests — a use-after-realloc bug.
  const size_t max_history_per_req = static_cast<size_t>(impl_->hash_map->max_ngram_size() - 1);
  impl_->compressed_tokens.reserve(total_tokens + requests.size() * max_history_per_req);
  impl_->step_requests.reserve(requests.size());

  // Process history BEFORE main tokens: history writes can grow compressed_tokens, and if any
  // realloc happens it must complete before the main-token loop saves data() pointers into
  // step_requests.  The reversed order means the latest push_back (main tokens) always follows
  // the last realloc, so step_requests never holds dangling pointers.
  struct PendingHistory {
    size_t req_index;                   // index into requests[]
    const int32_t* compressed_history;  // already-compressed history ids
    size_t compressed_history_size;
  };
  std::vector<PendingHistory> pending_histories;
  pending_histories.reserve(requests.size());

  for (size_t i = 0; i < requests.size(); ++i) {
    const auto& request = requests[i];
    if (request.token_num == 0 || request.history == nullptr || request.history_size == 0) {
      continue;
    }

    // Try the per-request cache first.
    auto cache_it = impl_->hash_caches_.find(request.req_id);
    if (cache_it != impl_->hash_caches_.end()) {
      pending_histories.push_back(
          {i, cache_it->second.compressed_history.data(), cache_it->second.compressed_history.size()});
      continue;
    }

    // Miss: compress history.
    const size_t keep = std::min<size_t>(request.history_size, max_history_per_req);
    const size_t offset = impl_->compressed_tokens.size();
    for (size_t j = request.history_size - keep; j < request.history_size; ++j) {
      int32_t compressed = impl_->hash_map->Compress(request.history[j]);
      if (request.history_tags != nullptr && request.history_tags[j] == EngramHashMap::kDeadToken) {
        compressed = EngramHashMap::kDeadToken;
      }
      impl_->compressed_tokens.push_back(compressed);
    }

    Impl::PerRequestHashCache cache;
    cache.compressed_history.assign(impl_->compressed_tokens.data() + offset,
                                    impl_->compressed_tokens.data() + offset + keep);
    impl_->hash_caches_[request.req_id] = std::move(cache);

    pending_histories.push_back({i, impl_->compressed_tokens.data() + offset, keep});
  }

  // Build step_requests: main tokens are the last thing pushed into compressed_tokens, so
  // data() remains stable for the lifetime of step_requests.
  for (size_t i = 0; i < requests.size(); ++i) {
    const auto& request = requests[i];
    if (request.token_num == 0) {
      continue;
    }
    const size_t begin = impl_->compressed_tokens.size();
    for (size_t j = 0; j < request.token_num; ++j) {
      // VL: token_tags[j] == kDeadToken forces the compressed value to kDeadToken,
      // which ComputeHashIds' existing look-back logic then treats as a n-gram boundary.
      int32_t compressed = impl_->hash_map->Compress(request.token_ids[j]);
      if (request.token_tags != nullptr && request.token_tags[j] == EngramHashMap::kDeadToken) {
        compressed = EngramHashMap::kDeadToken;
      }
      impl_->compressed_tokens.push_back(compressed);
    }
    EngramHashRequest hash_request;
    hash_request.history = nullptr;
    hash_request.history_size = 0;
    hash_request.tokens = impl_->compressed_tokens.data() + begin;
    hash_request.token_num = request.token_num;
    impl_->step_requests.push_back(hash_request);
  }

  // Patch history pointers into the step_requests we just built.  Every pending history
  // entry maps to the request at its req_index, and the step_requests vector has one entry
  // per non-zero-token request in the same order as requests[], skipping zero-token entries.
  // Walk requests[], track the step_requests index separately — zero-token requests don't
  // produce a step_request entry, and history entries are in lockstep with the original
  // request order, so the two indices advance in sync.
  size_t hi = 0;
  size_t sri = 0;
  for (size_t i = 0; i < requests.size(); ++i) {
    if (requests[i].token_num == 0) {
      continue;
    }
    if (hi < pending_histories.size() && pending_histories[hi].req_index == i) {
      impl_->step_requests[sri].history = pending_histories[hi].compressed_history;
      impl_->step_requests[sri].history_size = pending_histories[hi].compressed_history_size;
      ++hi;
    }
    ++sri;
  }

  impl_->hash_ids.clear();
  STATUS_CHECK_RETURN(impl_->hash_map->ComputeHashIds(impl_->step_requests, impl_->hash_ids));

  impl_->step_tokens = total_tokens;
  impl_->step_open = true;
  impl_->step_error = false;

  // Kick the lookup off now and return: everything below runs on the worker while the caller
  // proceeds into the decoder layers.
  if (total_tokens > 0) {
    Stream* h2d = &forwarding_context.GetContext()->device->GetH2DStream();
    const int device_id = forwarding_context.GetContext()->device->GetDeviceId();
    impl_->prefetch_done = impl_->workers->Submit([this, h2d, device_id]() {
      SetDevice(device_id);
      impl_->PrefetchAllLayers(*h2d);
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
  if (impl_->hash_ids.empty()) {
    impl_->step_error = true;
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram step produced no hash ids");
  }

  const int hash_layer = HashLayerIndex(impl_->spec, layer_idx);
  if (hash_layer < 0) {
    impl_->step_error = true;
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  fmt::format("layer {} is missing from the engram layer ids", layer_idx));
  }
  {
    Status s = impl_->EnsureStepBuffers();
    if (!s.OK()) {
      impl_->step_error = true;
      return s;
    }
  }

  Impl::LayerState& layer = *it->second;
  const size_t n_cols = static_cast<size_t>(impl_->meta.n_hash_cols());
  const size_t head_dim = static_cast<size_t>(impl_->meta.head_dim);
  const size_t tokens = impl_->step_tokens;
  const size_t lookup_num = tokens * n_cols;

  auto& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();

  // The gather already ran on the prefetch worker while earlier decoder layers were executing.
  // Wait for it, then for the copies it enqueued on the h2d stream, so the kernels below see
  // fully transferred rows.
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
        layer.dev_gathered.GetPtr<void>(), layer.dev_gathered_scale.GetPtr<void>(),
        impl_->dev_dequantized.GetPtr<void>(), static_cast<int64_t>(lookup_num * head_dim),
        static_cast<int>(impl_->block_size), stream));
  } else {
    STATUS_CHECK_RETURN(impl_->compute_layer->CastF16ToBf16(layer.dev_gathered.GetPtr<void>(),
                                                            impl_->dev_dequantized.GetPtr<void>(),
                                                            static_cast<int64_t>(lookup_num * head_dim), stream));
  }

  Tensor dequantized_view(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {tokens, n_cols * head_dim},
                          impl_->dev_dequantized.GetPtr<void>());

  // Under tensor parallelism the embedding table is row-sharded.  Each rank
  // gathers only its own rows; the complement is filled with zeros.  Summing
  // across ranks reconstructs the full embedding before the wkv projection,
  // which must see every looked-up row to produce a correct gate.
  if (impl_->tp_size_ > 1) {
    STATUS_CHECK_RETURN(impl_->AllReduceInPlace(dequantized_view, forwarding_context));
  }

  const size_t kv_width = static_cast<size_t>(impl_->hc_mult + 1) * impl_->hidden_units;
  Tensor kv_view(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {tokens, kv_width}, impl_->dev_kv.GetPtr<void>());
  LayerExecContext exec_ctx(stream);
  {
    Status s = layer.wkv->Forward(dequantized_view, kv_view, exec_ctx);
    if (!s.OK()) {
      impl_->step_error = true;
      return s;
    }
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

  // Clear the per-request hash cache so stale entries do not accumulate across
  // long-running sessions.  Each entry is small (~36 bytes for a 3-token compressed
  // history), but the cache has no other eviction path — after millions of steps the
  // unresolved entries add up.  The downside is one cache miss per step, which costs
  // 3 Compress() calls (a small dictionary lookup) in the next SubmitStep — negligible.
  impl_->hash_caches_.clear();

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
