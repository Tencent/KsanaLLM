/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#pragma once

#include <c10/util/BFloat16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <vector>

#ifdef ENABLE_KUNLUN
#  include "device/kunlun/kunlun_device_context_impl.h"
#  include "models/communicator/sp_communicator.h"
#  include "models/quant/kunlun_int8_weight_quant.h"
#else
#  include "device/nvidia/nvidia_device_context_impl.h"
#endif

#include "executor/inflight_resource.h"
#include "helpers/block_cache_layout_helper.h"
#include "helpers/model_test_helper.h"
#include "models/base/buffer_manager.h"
#include "models/common/common_model.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#include "models/deepseek_v41/deepseek_v41_weight_loader.h"
#include "modules/attention/dsv41_mqa.h"
#include "tests/attention_backend_test_helper.h"
#include "tests/batch_meta_test_helper.h"
#include "tests/test.h"
#include "utils/attention_backend/attention_backend_manager.h"
#include "utils/memory_allocator.h"

namespace ksana_llm {
namespace dsv41_test {

#ifdef ENABLE_KUNLUN
constexpr DataType kCompressorStateType = TYPE_FP32;
#else
constexpr DataType kCompressorStateType = TYPE_BF16;
#endif

inline c10::BFloat16 HiddenValue(size_t position, size_t channel) {
  const size_t i = position * 512 + channel;
  return static_cast<c10::BFloat16>(1.0f / (i % 97 * 0.1f + 1.0f) * (i % 3 == 0 ? -1.0f : 1.0f));
}

class Dsv41MqaTestWeight : public BaseWeight {
 public:
  Dsv41MqaTestWeight(const RuntimeConfig& runtime, std::shared_ptr<Context> context)
      : BaseWeight(runtime, context->device->GetDeviceId(), context) {}

  Tensor GetModelWeights(const std::string& name) override {
    return weights_map_.count(name) ? weights_map_.at(name) : Tensor();
  }

  // `decode_tp` publishes the `.decode_tp` shards of the same weights: the CP peers split the decode
  // heads/output groups and wo_b's input channels, exactly like CreateDsv41DecodeTpWeights does.
  // `heads_override`/`groups_override` keep the Kunlun CP/SP fixtures on their wider head geometry.
  void Init(uint32_t ratio, bool zero_query = false, bool int8_queries = false, size_t tp_size = 1,
            size_t decode_tp = 1, size_t heads_override = 0, size_t groups_override = 0) {
    const std::string p = "model.layers.0.self_attn";
    const size_t heads = heads_override ? heads_override : std::max(size_t{8}, 4 * tp_size);
    // Sparse projections give the single-token SWA case an independent CPU reference.
    AddLinear(p + ".wqkv_a.weight", 512, 640,
              [](size_t k, size_t n) { return k == (n < 128 ? n : n - 128) ? 1.0f : 0.0f; });
    Add(p + ".q_norm.weight", {128}, [](size_t) { return 1.0f; });
    Add(p + ".kv_norm.weight", {512}, [](size_t) { return 1.0f; });
    AddLinear(p + ".wq_b.weight", 128, heads * 512 / tp_size,
              [zero_query](size_t k, size_t n) { return !zero_query && k == n % 128 ? 0.03125f : 0.0f; });
    // wo_a picks the first 64 non-RoPE channels from each output group.
#ifdef ENABLE_KUNLUN
    const size_t groups = groups_override ? groups_override : std::max(size_t{2}, tp_size);
    const size_t group_width = heads * 512 / groups;
    Add(p + ".wo_a.weight", {groups / tp_size, 64, group_width},
        [group_width](size_t i) { return i % group_width == (i / group_width) % 64 ? 1.0f : 0.0f; });
    const size_t out_rank = groups / tp_size * 64;
    AddLinear(p + ".wo_b.weight", out_rank, 512, [out_rank, heads_override](size_t k, size_t n) {
      if (heads_override) {
        // All CP head groups contribute to every output channel. Disjoint
        // identity outputs would miss BF16 summation-order/reduction errors.
        return k % 64 == n % 64 ? 1.0f + 0.125f * (k / 64) : 0.0f;
      }
      return k == n % out_rank ? 1.0f : 0.0f;
    });
#else
    Add(p + ".wo_a.weight", {2, 2048, 64}, [](size_t i) { return (i / 64) % 2048 == i % 64 ? 1.0f : 0.0f; });
    AddLinear(p + ".wo_b.weight", 128, 512, [](size_t k, size_t n) { return k == n % 128 ? 1.0f : 0.0f; });
#endif
#ifdef ENABLE_KUNLUN
    const size_t sink_rows = heads / tp_size;
#else
    // CUDA keeps the checkpoint's full sink vector: the loader only rotates it so this rank's local
    // heads come first, and the attention kernel reads the leading n_local_heads entries.
    const size_t sink_rows = heads;
#endif
    Tensor sink(LOCATION_DEVICE, TYPE_FP32, {sink_rows});
    const std::vector<float> sink_host(sink_rows, 0.0f);
    Memcpy(sink.GetPtr<void>(), sink_host.data(), sink.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    weights_map_[p + ".attn_sink"] = sink;

#ifdef ENABLE_KUNLUN
    if (ratio == 0) {
      CreateDecodeWeights();
      return;
    }
#else   // ENABLE_KUNLUN
    if (decode_tp > 1) {
      const size_t local_heads = heads / tp_size;
      const size_t rank = static_cast<size_t>(context_->device->GetDeviceId());
      const size_t decode_heads = local_heads / decode_tp;
      // wq_b: this peer's block of the decode-head columns.
      AddLinearShard(p + ".wq_b.decode_tp.weight", 128, rank * decode_heads * 512, decode_heads * 512,
                     [zero_query](size_t k, size_t n) { return !zero_query && k == n % 128 ? 0.03125f : 0.0f; });
      // wo_a: this peer's block of the output groups; every group holds the same values, so the block
      // is the same [groups, K, N] pattern at 1/decode_tp of the group count.
      Add(p + ".wo_a.decode_tp.weight", {2 / decode_tp, 2048, 64},
          [](size_t i) { return (i / 64) % 2048 == i % 64 ? 1.0f : 0.0f; });
      // wo_b: this peer's block of the input channels (o_groups * o_lora_rank = 128 rows).
      AddLinearRowShard(p + ".wo_b.decode_tp.weight", rank * (128 / decode_tp), 128 / decode_tp, 512,
                        [](size_t k, size_t n) { return k == n % 128 ? 1.0f : 0.0f; });
      Tensor decode_sink(LOCATION_DEVICE, TYPE_FP32, {local_heads / decode_tp});
      const std::vector<float> decode_sink_host(local_heads / decode_tp, 0.0f);
      Memcpy(decode_sink.GetPtr<void>(), decode_sink_host.data(), decode_sink.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      weights_map_[p + ".attn_sink.decode_tp"] = decode_sink;
    }

    if (ratio == 0) return;
#endif  // ENABLE_KUNLUN
    auto pseudo = [](size_t k, size_t n) {
      const size_t i = k * 128 + n;
      return (i % 3 == 0 ? -1.0f : 1.0f) / (32.0f * (i % 97 * 0.1f + 1.0f));
    };
    AddLinear(p + (ratio == 1 ? ".compressor.wkv.weight" : ".compressor.wkv_gate.weight"), 512, ratio * 512, pseudo);
    Add(p + ".compressor.norm.weight", {512}, [](size_t) { return 1.0f; });
    AddLinear(p + ".indexer.wq_b.weight", 128, 32 * 128, pseudo);
    // V4.1 wk consumes the compressor's 512-wide latent, not the hidden-state path.
    AddLinear(p + ".indexer.wk.weight", 512, 128, pseudo);
    AddLinear(p + ".indexer.weights_proj.weight", 512, 32, pseudo);
    Add(p + ".indexer.k_norm.weight", {128}, [](size_t) { return 1.0f; });
    Add(p + ".indexer.k_norm.bias", {128}, [](size_t) { return 0.0f; });
#ifdef ENABLE_KUNLUN
    if (int8_queries) {
      STATUS_CHECK_FAILURE(QuantizeWeightToInt8(context_, weights_map_, p + ".wq_b.weight"));
      STATUS_CHECK_FAILURE(QuantizeWeightToInt8(context_, weights_map_, p + ".indexer.wq_b.weight"));
      StreamSynchronize(context_->device->GetMemoryManageStream());
    }
#endif
    CreateDecodeWeights();
  }

 private:
  void CreateDecodeWeights() {
#ifdef ENABLE_KUNLUN
    if (runtime_config_.parallel_basic_config.attn_cp_size > 1 &&
        !runtime_config_.parallel_basic_config.IsAddCardDpGrouping()) {
      const int cp_size = runtime_config_.parallel_basic_config.attn_cp_size;
      const int cp_rank = (rank_ / context_->global->GetAttentionWeightShardSize()) % cp_size;
      ASSERT_TRUE(CreateDsv41DecodeTpWeights(weights_map_, cp_rank, cp_size, *context_).OK());
    }
#endif
  }

  void Add(const std::string& name, const std::vector<size_t>& shape, const std::function<float(size_t)>& value) {
    Tensor tensor(LOCATION_DEVICE, TYPE_BF16, shape);
    std::vector<c10::BFloat16> host(tensor.GetElementNumber());
    for (size_t i = 0; i < host.size(); ++i) host[i] = static_cast<c10::BFloat16>(value(i));
    Memcpy(tensor.GetPtr<void>(), host.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    weights_map_[name] = tensor;
  }

  // [in, out] weight whose output columns start at `out_offset` of the full weight.
  void AddLinearShard(const std::string& name, size_t in, size_t out_offset, size_t out_count,
                      const std::function<float(size_t, size_t)>& value) {
    AddLinear(name, in, out_count, [&](size_t k, size_t n) { return value(k, out_offset + n); });
  }

  // [in, out] weight whose input rows start at `in_offset` of the full weight.
  void AddLinearRowShard(const std::string& name, size_t in_offset, size_t in_count, size_t out,
                         const std::function<float(size_t, size_t)>& value) {
    AddLinear(name, in_count, out, [&](size_t k, size_t n) { return value(in_offset + k, n); });
  }

  void AddLinear(const std::string& name, size_t in, size_t out, const std::function<float(size_t, size_t)>& value) {
#ifdef ENABLE_KUNLUN
    // Kunlun keeps checkpoint [N,K] for trans_b=true.
    Add(name, {out, in}, [&](size_t i) { return value(i % in, i / in); });
#else
    // CUDA dense GEMM consumes [K,N].
    Add(name, {in, out}, [&](size_t i) { return value(i / out, i % out); });
#endif
  }
};

class Dsv41MqaTestModel : public CommonModel {
 public:
  enum class ParallelMode { kDefault, kCpScratch, kSpReduce, kCpSp };

  using CommonModel::forwarding_context_;

  // The same decision Forward makes for its output target, and the decoder makes before its
  // ATTN_TP all-reduce. Lets a fixture pin which of the two output paths it exercised.
  bool CanBypassAttnTpAllReduce() { return mqa_->CanBypassSingleRankAttnTpAllReduce(*forwarding_context_); }
  Dsv41AttnBuffer attn_buffers_{};
  LayerCreationContext query_creation_;
  ModelCreationConfig query_config_;

  Dsv41MqaTestModel(const RuntimeConfig& runtime, std::shared_ptr<Context> context, std::shared_ptr<BaseWeight> weights,
                    std::shared_ptr<BaseModelCacheLayout> layout)
      : CommonModel(runtime, context->device->GetDeviceId(), context) {
    ModelRunConfig run;
    run.position_encoding = PositionEncoding::ROPE;
    InitRunConfig(run, weights, layout);
  }

  std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config) override {
    return std::make_unique<DeepSeekV41AttentionMetaCreator>(config);
  }

  Status CreateLayers(LayerCreationContext& creation, ModelCreationConfig& config) override {
    query_creation_ = creation;
    query_config_ = config;
    STATUS_CHECK_RETURN(
        Dsv41Mqa::CreateBuffers(GetBufferManager(), config.attn_config, creation.runtime_config, attn_buffers_));
    mqa_ = std::make_unique<Dsv41Mqa>(0, false, creation, config, attn_buffers_);
    return Status();
  }

  Status LayerForward(ForwardingContext&, RunMode = RunMode::kMain) override { return Status(); }

  Status Run(const std::vector<ForwardRequest>& requests, std::vector<float>& output,
             std::shared_ptr<CpCommunicator> cp = nullptr, bool cp_collective_active = false,
             const std::function<void(ModelInput&)>& tweak = nullptr, SpCommunicator* sp = nullptr,
             ParallelMode mode = ParallelMode::kDefault) {
    const bool pcp_sp = mode == ParallelMode::kCpSp;
    auto& input = *forwarding_context_->GetModelInput();
    // Parsing filters by the member group id; restore this rank-0 fixture's default so a
    // previous attention-DP test tweak cannot leak into the next parse.
    input.attn_dp_group_id_ = 0;
    input.ParseFromRequests(requests);
    if (tweak) tweak(input);
    StreamSynchronize(context_->device->GetH2DStream());
    // This is normally populated by CommonModel before LayerForward.
    auto& shape = forwarding_context_->GetAttentionForwardContext().forward_shape.shape;
    shape = {input.multi_token_request_num,
             input.multi_token_request_max_tokens,
             input.context_kv_cache_block_num,
             input.single_token_request_num,
             input.single_token_request_max_tokens,
             input.decode_kv_cache_block_num,
             input.dp_max_forwarding_tokens,
             input.dp_multi_token_request_num,
             input.dp_multi_token_request_max_tokens,
             input.dp_single_token_request_num,
             input.dp_single_token_request_max_tokens,
             input.dp_total_prefix_len,
             input.dp_decode_tokens,
             input.dp_multi_token_request_max_prefix_tokens,
             input.dp_multi_token_request_max_new_tokens};

    CREATE_BUFFER_SCOPE(hidden, forwarding_context_->GetForwardingBuffers()->hidden_buffer_0);
    CREATE_BUFFER_SCOPE(reduce, forwarding_context_->GetForwardingBuffers()->shared_buffer);
    hidden[0].shape = {input.input_ids.shape[0], 512};
    hidden[0].dtype = TYPE_BF16;
    std::vector<c10::BFloat16> host;
    std::vector<const ForwardRequest*> ordered(input.GetFlashMeta().dp_reqs.begin(),
                                               input.GetFlashMeta().dp_reqs.end());
    for (const auto& meta : input.GetPagedMetas())
      ordered.insert(ordered.end(), meta->dp_reqs.begin(), meta->dp_reqs.end());
    for (const auto* request : ordered) {
      const size_t prefix = request->forwarding_tokens->size() - request->GetInputIdsLength();
      for (size_t t = 0; t < request->GetInputIdsLength(); ++t)
        for (size_t d = 0; d < 512; ++d) host.push_back(HiddenValue(prefix + t, d));
    }
    if (cp && cp_collective_active && !input.GetFlashMeta().dp_reqs.empty() && !pcp_sp) {
      // Mirror DecoderLayer's scatter before entering MQA; decode rows remain local.
      std::vector<c10::BFloat16> local;
      for (int position : testing_utils::HostValues<int>(input.GetFlashMeta().local_abs_positions_host))
        local.insert(local.end(), host.begin() + position * 512, host.begin() + (position + 1) * 512);
      size_t prefill_rows = 0;
      for (const auto* request : input.GetFlashMeta().dp_reqs) prefill_rows += request->GetInputIdsLength();
      local.insert(local.end(), host.begin() + prefill_rows * 512, host.end());
      host = std::move(local);
    }
    struct ContextTokensGuard {
      ModelInput& input;
      size_t full_context_tokens;
      ~ContextTokensGuard() { input.dp_context_tokens = full_context_tokens; }
    } guard{input, input.dp_context_tokens};
    if (cp_collective_active && !pcp_sp) {
      input.dp_context_tokens = input.GetFlashMeta().local_abs_positions.shape[0];
      hidden[0].shape[0] = input.dp_context_tokens + input.dp_decode_tokens;
    }
    const size_t output_rows =
        pcp_sp ? input.GetFlashMeta().local_abs_positions.shape[0] + input.dp_decode_tokens : hidden[0].shape[0];
    {
      // The decoder's pre-attention path normally gives hidden1 its logical shape.
      CREATE_BUFFER_SCOPE(scratch, forwarding_context_->GetForwardingBuffers()->hidden_buffer_1);
      scratch[0].shape = hidden[0].shape;
      scratch[0].dtype = TYPE_BF16;
    }
    EXPECT_EQ(host.size(), hidden[0].GetElementNumber());
    if (!host.empty()) Memcpy(hidden[0].GetPtr<void>(), host.data(), hidden[0].GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
#ifdef ENABLE_KUNLUN
    SpCommunicator::StepScope sp_scope(sp);
    if (sp) {
      KLLM_CHECK(sp->Active(hidden[0].shape[0]));
      Tensor local = sp->OutputBuffer(512);
      STATUS_CHECK_RETURN(sp->ScatterToLocal(hidden[0], local));
    }
#endif
    Tensor local_owner;
#ifdef ENABLE_KUNLUN
    if (pcp_sp) {
      STATUS_CHECK_RETURN(mqa_->ForwardWithPcpSp(hidden, reduce, *forwarding_context_, cp, *sp));
      // Compare direct CP->SP redistribution to the original full restore,
      // including empty SP/CP ranks and replicated mixed decode tails.
      const size_t full_rows = sp->Rows();
      const size_t local_pref = input.GetFlashMeta().local_abs_positions.shape[0];
      Tensor full_result(LOCATION_DEVICE, TYPE_BF16,
                         {RoundUp(full_rows, runtime_config_.parallel_basic_config.tensor_parallel_size), size_t{512}});
      full_result.shape[0] = full_rows;
      STATUS_CHECK_RETURN(cp->AllGatherKvWithLocalTail(reduce[0], full_result, input.GetFlashMeta().token_reverse_index,
                                                       input.GetFlashMeta().cp_max_rank_tokens, local_pref));
      Tensor expected_sp(LOCATION_DEVICE, TYPE_BF16, {sp->ShardRows(), size_t{512}});
      STATUS_CHECK_RETURN(sp->ScatterToLocal(full_result, expected_sp));
      Tensor actual_sp = sp->OutputBuffer(512);
      STATUS_CHECK_RETURN(cp->AllGatherKvToTokenShard(reduce[0], actual_sp, input.GetFlashMeta().token_reverse_index,
                                                      input.GetFlashMeta().cp_max_rank_tokens, local_pref,
                                                      sp->RowOffset(), sp->ValidRows()));
      StreamSynchronize(context_->device->GetPrimaryComputeStream());
      std::vector<c10::BFloat16> reference(sp->ValidRows() * 512), candidate(reference.size());
      if (!reference.empty()) {
        Memcpy(reference.data(), expected_sp.GetPtr<void>(), reference.size() * sizeof(c10::BFloat16),
               MEMCPY_DEVICE_TO_HOST);
        Memcpy(candidate.data(), actual_sp.GetPtr<void>(), candidate.size() * sizeof(c10::BFloat16),
               MEMCPY_DEVICE_TO_HOST);
      }
      EXPECT_EQ(candidate, reference);
    } else if (mode == ParallelMode::kCpScratch && cp_collective_active) {
      // Keep only hidden-width capacity for input; attention output is wider.
      local_owner = Tensor(LOCATION_DEVICE, TYPE_BF16, {std::max(size_t{1}, output_rows), size_t{512}});
      std::vector<Tensor> local{local_owner.GetView({output_rows, 512})};
      if (!host.empty()) Memcpy(local[0].GetPtr<void>(), host.data(), local[0].GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      STATUS_CHECK_RETURN(mqa_->ForwardWithPcpScratch(local, reduce, *forwarding_context_, cp, hidden[0]));
    } else {
      STATUS_CHECK_RETURN(mqa_->Forward(hidden, reduce, *forwarding_context_, cp, cp_collective_active, sp));
    }
#else
    STATUS_CHECK_RETURN(mqa_->Forward(hidden, reduce, *forwarding_context_, cp, cp_collective_active, sp));
#endif
#ifdef ENABLE_KUNLUN
    if (mode == ParallelMode::kSpReduce) {
      KLLM_CHECK(sp && sp->IsActive());
      Tensor local = sp->OutputBuffer(512);
      Tensor& full = forwarding_context_->GetModelCommunicator() ? reduce[0] : hidden[0];
      STATUS_CHECK_RETURN(sp->ReduceScatter(full, local));
      STATUS_CHECK_RETURN(sp->AllGather(local, full));
    }
#endif
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    // With a communicator Forward normally stages its output in the reduce buffer and the decoder's
    // all-reduce copies it into hidden_buffer_0; the single-rank ATTN_TP bypass writes hidden_buffer_0
    // directly (see Dsv41Mqa::CanBypassSingleRankAttnTpAllReduce).
    const Tensor& result =
        forwarding_context_->GetModelCommunicator() && !mqa_->CanBypassSingleRankAttnTpAllReduce(*forwarding_context_)
            ? reduce[0]
            : hidden[0];
    EXPECT_EQ(result.shape, (std::vector<size_t>{output_rows, 512}));
    host.resize(result.GetElementNumber());
    if (!host.empty()) Memcpy(host.data(), result.GetPtr<void>(), result.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    output.resize(host.size());
    float max_abs = 0.0f;
    for (size_t i = 0; i < host.size(); ++i) {
      output[i] = static_cast<float>(host[i]);
      EXPECT_TRUE(std::isfinite(output[i])) << "element " << i;
      max_abs = std::max(max_abs, std::fabs(output[i]));
    }
    // An attention-DP rank that owns no token rows does no compute: Dsv41Mqa memsets the whole
    // reduce buffer and returns early, so an all-zero output is the expected result there and
    // must not trip the non-zero sanity check that guards every other case.
    const bool idle_dp_group = input.dp_context_tokens == 0 && input.dp_decode_tokens == 0;
    if (!host.empty() && !idle_dp_group) {
      EXPECT_GT(max_abs, 1e-3f);
    }
    return Status();
  }

 private:
  std::unique_ptr<Dsv41Mqa> mqa_;
};

class Dsv41MqaTestBase : public testing::Test {
 protected:
  // Initialise environment / block manager / cache for a specific compress_ratio (0, 1 or 2).
  // Replaces the usual SetUp() since cache layout depends on compress_ratios.
  void InitWithRatio(uint32_t compress_ratio, DataType state_dtype = kCompressorStateType, size_t cp_size = 1,
                     bool bounded_replay = false, size_t max_tokens = 32, size_t tp_size = 0) {
    if (tp_size == 0) tp_size = cp_size;
    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../examples/ksana_llm_deepseekv2.yaml";
    std::string config_path = std::filesystem::absolute(config_path_relate).string();

    // Initialize() dlopens every FlashAttention lib; the singleton only needs one init per process.
    EnsureAttentionBackendInitialized();
    const auto& env = Singleton<Environment>::GetInstance();
    context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(tp_size, 1, 1, env, cp_size));
    context->global->InitDistributedConfig();

    context->device = std::make_shared<DeviceContext>(tp_size);
#ifdef ENABLE_CUDA
    if (cp_size == 1) context->device->ext->InitNcclParam(GenerateNCCLUniqueID());
#endif

    ASSERT_TRUE(env->ParseConfig(config_path,
                                 std::filesystem::absolute(config_path_relate.parent_path() / "deepseekv2").string())
                    .OK());
    // deepseekv2 parses into a DeepSeekV3Config; rebuild as DeepSeekV41Config so the
    // dsv41_attn/mhc/dspark pointers are bound to their value members.
    model_config = std::make_shared<DeepSeekV41Config>();
    CopyDeepSeekV3ConfigFields(*std::static_pointer_cast<DeepSeekV3Config>(env->GetBaseModelConfig()),
                               *static_cast<DeepSeekV3Config*>(model_config.get()));
    model_config->moe = &model_config->moe_config;
    model_config->mla = &model_config->mla_config;
    model_config->dsa = &model_config->dsa_config;
    model_config->quant = &model_config->quant_config;
    model_config->dsv4_attn = &model_config->dsv4_attn_config;
    model_config->dsv41_attn = &model_config->dsv41_attn_config;
    model_config->mhc = &model_config->mhc_config;
    model_config->dspark = &model_config->dspark_config;
    model_config->num_layer = 2;
    model_config->num_nextn_predict_layers = 0;
    model_config->hidden_units = 512;
    model_config->inter_size = 512;
    model_config->head_num = 8;
    model_config->size_per_head = 512;
    model_config->num_key_value_heads = 1;
    model_config->weight_data_type = TYPE_BF16;
    model_config->quant_config.method = QUANT_NONE;
    model_config->quant_config.backend = DEFAULT_LINEAR_BACKEND;
    model_config->layernorm_eps = 1e-6f;
    model_config->max_position_embeddings = 256;
    model_config->use_qk_norm = true;
    model_config->rope_theta = 10000.0f;
    model_config->rotary_embedding = 64;
    model_config->rope_scaling_factor_config.type = "yarn";
    model_config->rope_scaling_factor_config.use_deepseek_rope = true;
    model_config->rope_scaling_factor_config.factor = 1.0f;
    model_config->rope_scaling_factor_config.original_max_position_embeddings = 256;
    model_config->mla_config.q_lora_rank = 128;
    model_config->dsv4_attn_config.q_lora_rank = 128;
    model_config->dsv4_attn_config.o_lora_rank = 64;
    model_config->dsv4_attn_config.o_groups = 2;
    model_config->dsv4_attn_config.qk_rope_head_dim = 64;
    model_config->dsv4_attn_config.sliding_window = 128;
    model_config->dsv4_attn_config.compress_ratios = {compress_ratio, compress_ratio};
    model_config->dsv4_attn_config.compress_rope_theta = 160000.0f;
    model_config->dsv41_attn_config.kv_source_layer_ids = {0};
    model_config->dsv41_attn_config.index_source_layer_ids = {0};
#ifdef ENABLE_CUDA
    // CUDA's C1 index-source path requires hierarchical candidate selection.
    if (compress_ratio == 1) {
      model_config->dsv41_attn_config.candidate_source_layer_id = 0;
      model_config->dsv41_attn_config.candidate_block_size = 8;
      model_config->dsv41_attn_config.candidate_topk_blocks = 2048;
    }
#endif
    model_config->dsa_config.index_head_dim = 128;
    model_config->dsa_config.index_n_heads = 32;
    model_config->dsa_config.index_topk = 2048;
    model_config->dsa_config.index_topk_freq = 1;

    env->GetPipelineConfig(pipeline_config);
    pipeline_config.lower_layer_idx = 0;
    pipeline_config.upper_layer_idx = 1;
    pipeline_config.lower_nextn_layer_idx = -1;
    pipeline_config.upper_nextn_layer_idx = -1;
    env->SetPipelineConfig(pipeline_config);

    env->GetRuntimeConfig(runtime_config);
    runtime_config.enable_decoder_swa_bounded_replay = bounded_replay;
    runtime_config.inter_data_type = TYPE_BF16;
    runtime_config.mtp_step_num = 0;
    runtime_config.max_batch_size = 4;
    runtime_config.max_seq_len = max_tokens;
    runtime_config.max_step_token_num = max_tokens;
    runtime_config.enable_prefix_caching = true;
    runtime_config.parallel_basic_config.tensor_parallel_size = tp_size;
    runtime_config.parallel_basic_config.attn_tensor_parallel_size = tp_size;
    runtime_config.parallel_basic_config.attn_data_parallel_size = 1;
    runtime_config.parallel_basic_config.attn_cp_size = cp_size;
#ifdef ENABLE_KUNLUN
    runtime_config.attn_backend_config.kv_cache_dtype = TYPE_BF16;
#else
    runtime_config.attn_backend_config.kv_cache_dtype = TYPE_FP8_DS_MLA;
#endif
    // CUDA attention requires a supported SWA page size; C2 compression gives 128 tokens per compressed page.
    runtime_config.attn_backend_config.block_token_num = 256;
    runtime_config.compressor_config.state_dtype = state_dtype;
    env->SetRuntimeConfig(runtime_config);

    env->SetBaseModelConfig(model_config);
    block_cache_layout_ = GetTestModelCacheLayout(env);
    env->InitializeBlockManagerConfig(block_cache_layout_);
    BlockManagerConfig block_manager_config;
    env->GetBlockManagerConfig(block_manager_config);
    block_manager_config.block_host_memory_factor = 0;
    block_manager_config.reserved_device_memory_ratio = 0.98;
    block_manager_config.host_allocator_config.blocks_num = 0;
    block_manager_config.device_allocator_config.blocks_num = 10;
    env->SetBlockManagerConfig(block_manager_config);

    env->GetRuntimeConfig(runtime_config);
    env->SetRuntimeConfig(runtime_config);

    env->GetPipelineConfig(pipeline_config);

    BlockAllocatorGroupConfig group_0_config;
    for (size_t rank = 0; rank < tp_size; ++rank) group_0_config.devices.push_back(rank);
    group_0_config.device_block_num = block_manager_config.device_allocator_config.blocks_num;
    group_0_config.host_block_num = block_manager_config.host_allocator_config.blocks_num;
    group_0_config.block_size = block_manager_config.device_allocator_config.block_size;

    BlockAllocatorManagerConfig block_allocator_manager_config;
    block_allocator_manager_config[0] = group_0_config;

    auto memory_allocator_ = std::make_shared<MemoryAllocator>();
    engine_block_manager =
        std::make_shared<BlockAllocatorManager>(true, block_allocator_manager_config, memory_allocator_, context);
    engine_block_group = engine_block_manager->GetBlockAllocatorGroup(0);
    executor_block_manager =
        std::make_shared<BlockAllocatorManager>(false, block_allocator_manager_config, memory_allocator_, context);
    executor_block_group = executor_block_manager->GetBlockAllocatorGroup(0);

    const size_t swa_bytes = block_cache_layout_->GetBlockCacheLayout("SWA-cache")->GetBlockCacheSize();
    swa_pool_ = Tensor(LOCATION_DEVICE, TYPE_UINT8, {4 * swa_bytes});
  }

  Status ResolveSwaPool(Dsv41MqaTestModel& model) {
    auto& shared = static_cast<DeepSeekV41SharedAttentionMeta&>(
        *model.forwarding_context_->GetModelInput()->shared_attention_meta);
    STATUS_CHECK_RETURN(shared.mqa_v41.ResolveSwaBasePointers(swa_pool_.GetPtr<void>(), 4));
    return Status();
  }

  void InitTestModel(uint32_t ratio, bool zero_query = false, bool int8_queries = false, size_t tp_size = 1,
                     size_t decode_tp = 1, size_t heads = 0, size_t groups = 0) {
    weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
    weight->Init(ratio, zero_query, int8_queries, tp_size, decode_tp, heads, groups);
    ASSERT_FALSE(HasFatalFailure());
    model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
    ASSERT_TRUE(ResolveSwaPool(*model).OK());
    inflight = std::make_shared<InflightResourceManager>();
    slots = std::make_shared<CompressorSlotResource>();
    slots->Init(runtime_config);
    inflight->RegisterResource("compressor_slot", slots);
    model->SetInflightResourceManager(inflight.get());
  }

  // Build a forward request with a single block allocated.
  ForwardRequest MakeRequest(std::vector<int>& input_ids_storage, std::vector<FlexibleCachedCopyTask>& flex_tasks,
                             EmbeddingSlice& embedding_slice) {
    ForwardRequest forward;
    forward.block_allocator_manager = executor_block_manager;
    forward.forwarding_tokens = std::make_shared<std::vector<int>>(input_ids_storage);
    forward.flexible_cached_copy_tasks = &flex_tasks;
    embedding_slice.pos = {};
    embedding_slice.embeddings = {};
    forward.input_refit_embedding = &embedding_slice;

    std::vector<int> block_ids;
    const int rank = context->device->GetDeviceId();
    engine_block_group->GetDeviceBlockAllocator(rank)->AllocateBlocks(1, block_ids);
    executor_block_group->GetDeviceBlockAllocator(rank)->GetBlockPtrs(block_ids, forward.kv_cache_ptrs);
    forward.atb_kv_cache_base_blk_ids.clear();
    BuildFlatKVCacheBlockIds(GetTotalLayerNum(*model_config, pipeline_config), block_ids,
                             forward.atb_kv_cache_base_blk_ids, executor_block_group->GetDeviceBlockAllocator(rank));
    forward.req_id = next_request_id_++;
    forward.swa_block_base_addr = swa_pool_.GetPtr<void>();
    forward.swa_pool_block_num = 4;
    forward.swa_kv_cache_blocks = {static_cast<int>(forward.req_id - 1)};
    forward.swa_kv_cache_block_idx_offsets = {0};
    return forward;
  }

 protected:
  std::shared_ptr<DeepSeekV41Config> model_config;
  RuntimeConfig runtime_config;
  PipelineConfig pipeline_config;

  std::shared_ptr<BlockAllocatorManager> engine_block_manager;
  std::shared_ptr<BlockAllocatorManager> executor_block_manager;
  std::shared_ptr<BlockAllocatorGroupInterface> engine_block_group;
  std::shared_ptr<BlockAllocatorGroupInterface> executor_block_group;
  std::shared_ptr<Context> context;
  std::shared_ptr<BaseModelCacheLayout> block_cache_layout_;
  Tensor swa_pool_;
  int64_t next_request_id_ = 1;
  // Destroy the model before its inflight resources and device context.
  std::shared_ptr<InflightResourceManager> inflight;
  std::shared_ptr<CompressorSlotResource> slots;
  std::shared_ptr<Dsv41MqaTestWeight> weight;
  std::shared_ptr<Dsv41MqaTestModel> model;
};

}  // namespace dsv41_test
}  // namespace ksana_llm
