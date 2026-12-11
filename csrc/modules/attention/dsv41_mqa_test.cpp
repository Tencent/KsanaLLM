/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include <c10/util/BFloat16.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <thread>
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
#include "tests/test.h"
#include "utils/attention_backend/attention_backend_manager.h"
#include "utils/memory_allocator.h"

namespace ksana_llm {
namespace {

#ifdef ENABLE_KUNLUN
constexpr DataType kCompressorStateType = TYPE_FP32;
#else
constexpr DataType kCompressorStateType = TYPE_BF16;
#endif

// Re-exec each rank so neither backend inherits an initialized device runtime from
// the parent. Keep the parent alive: BKCL's UID bootstrap server lives here.
void RunCpTestRanks(int world = 2) {
#ifdef ENABLE_KUNLUN
  const std::array<BKCLUniqueId, 4> ids = {GenerateBKCLUniqueID(), GenerateBKCLUniqueID(), GenerateBKCLUniqueID(),
                                           GenerateBKCLUniqueID()};
#else
  const std::array<ncclUniqueId, 1> ids = {GenerateNCCLUniqueID()};
#endif
  char uid_path[] = "/tmp/ksana-dsv41-mqa-cp-XXXXXX";
  const int fd = mkstemp(uid_path);
  ASSERT_GE(fd, 0);
  close(fd);
  {
    std::ofstream file(uid_path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(ids.data()), sizeof(ids));
    ASSERT_TRUE(file.good());
  }
  std::vector<pid_t> children;
  for (int rank = 0; rank < world; ++rank) {
    const std::string rank_text = std::to_string(rank);
    const pid_t pid = fork();
    if (pid == 0) {
      setenv("KLLM_DSV41_TEST_CP_RANK", rank_text.c_str(), 1);
      setenv("KLLM_DSV41_TEST_CP_UIDS", uid_path, 1);
      const std::string filter =
          std::string("--gtest_filter=Dsv41MqaTest.") + testing::UnitTest::GetInstance()->current_test_info()->name();
      execl("/proc/self/exe", "module_dsv41_mqa_test", filter.c_str(), static_cast<char*>(nullptr));
      _exit(127);
    }
    EXPECT_GT(pid, 0);
    if (pid < 0) break;
    children.push_back(pid);
  }
  // A missed collective must fail the test instead of hanging the suite.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  for (pid_t pid : children) {
    int status = 0;
    pid_t result = 0;
    while ((result = waitpid(pid, &status, WNOHANG)) == 0 && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    if (result == 0) {
      kill(pid, SIGKILL);
      result = waitpid(pid, &status, 0);
      ADD_FAILURE() << "CP rank timed out";
    }
    EXPECT_EQ(result, pid);
    EXPECT_TRUE(WIFEXITED(status)) << "CP rank terminated with status " << status;
    if (WIFEXITED(status)) {
      EXPECT_EQ(WEXITSTATUS(status), 0);
    }
  }
  std::filesystem::remove(uid_path);
}

c10::BFloat16 HiddenValue(size_t position, size_t channel) {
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
#else  // ENABLE_KUNLUN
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
      Memcpy(decode_sink.GetPtr<void>(), decode_sink_host.data(), decode_sink.GetTotalBytes(),
             MEMCPY_HOST_TO_DEVICE);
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
             bool cp_scratch = false, bool sp_reduce = false, bool pcp_sp = false) {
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
      for (int position : input.GetFlashMeta().local_abs_positions)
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
      input.dp_context_tokens = input.GetFlashMeta().local_abs_positions.size();
      hidden[0].shape[0] = input.dp_context_tokens + input.dp_decode_tokens;
    }
    const size_t output_rows =
        pcp_sp ? input.GetFlashMeta().local_abs_positions.size() + input.dp_decode_tokens : hidden[0].shape[0];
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
      const size_t local_pref = input.GetFlashMeta().local_abs_positions.size();
      Tensor full_result(LOCATION_DEVICE, TYPE_BF16, {RoundUp(full_rows, size_t{4}), size_t { 512 }});
      full_result.shape[0] = full_rows;
      STATUS_CHECK_RETURN(cp->AllGatherKvWithLocalTail(reduce[0], full_result, input.GetFlashMeta().token_reverse_index,
                                                       input.GetFlashMeta().cp_max_rank_tokens, local_pref));
      Tensor expected_sp(LOCATION_DEVICE, TYPE_BF16, {sp->ShardRows(), size_t { 512 }});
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
    } else if (cp_scratch && cp_collective_active) {
      // Keep only hidden-width capacity for input; attention output is wider.
      local_owner = Tensor(LOCATION_DEVICE, TYPE_BF16, {std::max(size_t{1}, output_rows), size_t { 512 }});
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
    if (sp_reduce) {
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
    const Tensor& result = forwarding_context_->GetModelCommunicator() &&
                                   !mqa_->CanBypassSingleRankAttnTpAllReduce(*forwarding_context_)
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

class Dsv41MqaTest : public testing::Test {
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

  void CheckPrefillDecode(uint32_t ratio, DataType state_dtype = kCompressorStateType, bool int8_queries = false);
#ifdef ENABLE_KUNLUN
  void CheckCpQueryQuantization(uint32_t ratio);
  void CheckSpQueryQuantization(uint32_t ratio, size_t tp_size);
  void CheckCpSpDecode(uint32_t ratio);
  void CheckCpSpMixed(uint32_t ratio);
#endif
};

TEST(TensorBufferScopeTest, PreservesExclusiveOwnershipAndUnwindRelease) {
  TensorBuffer buffer;
  EXPECT_FALSE(buffer.IsInUse());
  {
    TensorBufferScope owner(&buffer);
    EXPECT_TRUE(buffer.IsInUse());
    EXPECT_THROW(TensorBufferScope competing(&buffer), std::runtime_error);
    EXPECT_TRUE(buffer.IsInUse());
  }
  EXPECT_FALSE(buffer.IsInUse());
  EXPECT_THROW(
      {
        TensorBufferScope compatible(&buffer, "direct caller");
        EXPECT_TRUE(buffer.IsInUse());
        throw std::runtime_error("unwind");
      },
      std::runtime_error);
  EXPECT_FALSE(buffer.IsInUse());
  CREATE_BUFFER_SCOPE(tensors, &buffer);
  EXPECT_EQ(tensors.size(), 1u);
  EXPECT_TRUE(buffer.IsInUse());
}

TEST(Dsv41IndexerScratchTest, AllocatesDedicatedQForLocalAndCpProfiles) {
  int device_count = 0;
  GetDeviceCount(&device_count);
  if (device_count <= 0) GTEST_SKIP() << "Dedicated Q allocation needs a visible device";
  SetDevice(0);
  DeepSeekV41Config base;
  base.hidden_units = 5120;
  base.size_per_head = 128;
  base.weight_data_type = TYPE_BF16;
  base.dsv4_attn = &base.dsv4_attn_config;
  base.dsv4_attn_config.q_lora_rank = 128;
  base.dsa_config.index_n_heads = 32;
  base.dsa_config.index_head_dim = 128;
  base.dsa_config.index_topk = 512;
  AttentionCreationConfig attention{};
  attention.layer_info.base_cfg = &base;
  attention.layer_info.dsa = &base.dsa_config;
  attention.layer_info.tensor_para_size = 4;
  attention.layer_info.head_num_per_tp = 8;
  RuntimeConfig runtime{};
  runtime.max_step_token_num = 17;
  runtime.max_batch_size = 2;
  runtime.inter_data_type = TYPE_BF16;
  for (size_t cp_size : {size_t{1}, size_t{2}}) {
    SCOPED_TRACE(cp_size);
    attention.layer_info.cp_size = cp_size;
    BufferManager manager;
    manager.SetRank(0);
    Dsv41AttnBuffer buffers{};
    ASSERT_TRUE(Dsv41Mqa::CreateBuffers(&manager, attention, runtime, buffers).OK());
    ASSERT_NE(buffers.q_indexer_buffer, nullptr);
    const Tensor& q = buffers.q_indexer_buffer->PeekTensor();
    const size_t rows = cp_size == 1 ? runtime.max_step_token_num : buffers.topk_indices_buffer->PeekTensor().shape[0];
    ASSERT_GE(rows, runtime.max_step_token_num);
    // The indexer's Q scratch is sized by the step budget on every backend: under PCP the indexer runs on
    // this rank's own rows (cp_local_tokens), but the late-layer tail replay runs it without CP over up to
    // total_tail_tokens rows, and max_step_token_num bounds both.
    const size_t q_rows = runtime.max_step_token_num;
    EXPECT_EQ(q.dtype, TYPE_BF16);
    EXPECT_EQ(q.GetElementNumber(), q_rows * base.dsa_config.index_n_heads * base.dsa_config.index_head_dim);
    ASSERT_NE(q.GetPtr<void>(false), nullptr);
    EXPECT_NE(q.GetPtr<void>(false), buffers.kv_compressed_output_buffer->PeekTensor().GetPtr<void>(false));
    if (cp_size > 1) {
      EXPECT_NE(q.GetPtr<void>(false), buffers.cp_full_x_buffer->PeekTensor().GetPtr<void>(false));
    }
  }
#ifdef ENABLE_KUNLUN
  attention.layer_info.cp_size = 1;
  runtime.max_step_token_num = 512;
  runtime.max_seq_len = 8192;
  for (size_t world : {size_t{4}, size_t{8}}) {
    SCOPED_TRACE(world);
    runtime.parallel_basic_config.tensor_parallel_size = world;
    runtime.max_batch_size = world;
    BufferManager manager;
    manager.SetRank(0);
    Dsv41AttnBuffer buffers{};
    ASSERT_TRUE(Dsv41Mqa::CreateBuffers(&manager, attention, runtime, buffers).OK());
    // One prefill row precedes a decode bucket that fills the remaining step budget.
    const size_t first = 1;
    const size_t decode_rows = runtime.max_step_token_num - first;
    const size_t gather_rows = (decode_rows + world - 1) / world * world;
    const Tensor& topk = buffers.topk_indices_buffer->PeekTensor();
    EXPECT_LE(first + gather_rows, topk.shape[0]);
  }
#endif
}

void Dsv41MqaTest::CheckPrefillDecode(uint32_t ratio, DataType state_dtype, bool int8_queries) {
  InitWithRatio(ratio, state_dtype);
  ASSERT_FALSE(HasFatalFailure());
  auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
  weight->Init(ratio, /*zero_query=*/false, int8_queries);
  auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
  ASSERT_TRUE(ResolveSwaPool(*model).OK());
  if (int8_queries) {
    ASSERT_NE(model->attn_buffers_.q_quant_workspace_mgr, nullptr);
    const auto& workspace = model->attn_buffers_.q_quant_workspace_mgr->GetWorkspace(0);
    ASSERT_NE(workspace, nullptr);
    EXPECT_EQ(workspace->GetTotalBytes(), RoundUp(runtime_config.max_step_token_num * size_t{128}, size_t{64}) +
                                              runtime_config.max_step_token_num * sizeof(float));
    EXPECT_NE(workspace->GetPtr<void>(), model->query_creation_.workspace_mgr->GetWorkspace(0)->GetPtr<void>());
  }
  auto inflight = std::make_shared<InflightResourceManager>();
  auto slots = std::make_shared<CompressorSlotResource>();
  slots->Init(runtime_config);
  inflight->RegisterResource("compressor_slot", slots);
  model->SetInflightResourceManager(inflight.get());

  {
    CREATE_BUFFER_SCOPE(latent, model->attn_buffers_.kv_compressed_output_buffer);
    CREATE_BUFFER_SCOPE(topk, model->attn_buffers_.topk_indices_buffer);
    // Flat capacity-sized allocation; the compressor stamps the [tokens, head_dim] shape on its
    // output at Forward time.
    EXPECT_EQ(latent[0].shape, (std::vector<size_t>{runtime_config.max_step_token_num * 512}));
    EXPECT_EQ(latent[0].dtype, TYPE_BF16);
    EXPECT_EQ(topk[0].shape, (std::vector<size_t>{runtime_config.max_step_token_num, 2048}));
    EXPECT_EQ(topk[0].dtype, TYPE_INT32);
  }

  std::vector<int> tokens = {233, 1681, 321, 42};
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  auto full = MakeRequest(tokens, tasks, slice);
  auto incremental = MakeRequest(tokens, tasks, slice);
  slots->Alloc(full.req_id);
  slots->Alloc(incremental.req_id);
  std::vector<float> expected, actual;
  ASSERT_TRUE(model->Run({full}, expected).OK());
  ASSERT_EQ(expected.size(), 4 * 512u);

  // Leave the even-position C2 token unpaired; decode must pair it with saved state.
  incremental.forwarding_tokens->resize(3);
  ASSERT_TRUE(model->Run({incremental}, actual).OK());
  ASSERT_EQ(actual.size(), 3 * 512u);
  for (size_t i = 0; i < actual.size(); ++i)
    EXPECT_NEAR(actual[i], expected[i], 0.03f + 0.03f * std::fabs(expected[i])) << "prefill element " << i;
  incremental.forwarding_tokens->push_back(tokens.back());
  incremental.kv_cached_token_num = 3;
  ASSERT_TRUE(model->Run({incremental}, actual).OK());
  ASSERT_EQ(actual.size(), 512u);
  for (size_t i = 0; i < actual.size(); ++i)
    EXPECT_NEAR(actual[i], expected[3 * 512 + i], 0.03f + 0.03f * std::fabs(expected[3 * 512 + i]))
        << "decode element " << i << " ratio " << ratio;
  if (int8_queries) {
    // A different GEMM row count with prefill and decode in one packed batch must reuse the
    // matching per-token scales after the indexer has used the ordinary shared workspace.
    ASSERT_TRUE(model->Run({full, incremental}, actual).OK());
    ASSERT_EQ(actual.size(), 5 * 512u);
    for (size_t i = 0; i < actual.size(); ++i) {
      const float reference = expected[i < expected.size() ? i : 3 * 512 + i - expected.size()];
      EXPECT_NEAR(actual[i], reference, 0.03f + 0.03f * std::fabs(reference)) << "mixed element " << i;
    }
  }
  slots->Free(full.req_id);
  slots->Free(incremental.req_id);
}

TEST_F(Dsv41MqaTest, ForwardSwa) { CheckPrefillDecode(0); }
TEST_F(Dsv41MqaTest, ForwardC1) { CheckPrefillDecode(1); }
TEST_F(Dsv41MqaTest, ForwardC2) { CheckPrefillDecode(2); }
#ifdef ENABLE_KUNLUN
TEST_F(Dsv41MqaTest, ForwardC1WithSharedQueryQuantization) { CheckPrefillDecode(1, kCompressorStateType, true); }
TEST_F(Dsv41MqaTest, ForwardC2WithSharedQueryQuantization) { CheckPrefillDecode(2, kCompressorStateType, true); }

TEST_F(Dsv41MqaTest, SharedQueryQuantizationSurvivesOtherWorkspaceWriters) {
  InitWithRatio(1);
  ASSERT_FALSE(HasFatalFailure());
  auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
  weight->Init(1, /*zero_query=*/false, /*int8_queries=*/true);
  auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
  ASSERT_TRUE(ResolveSwaPool(*model).OK());
  const std::string prefix = "model.layers.0.self_attn";
  Linear reference_query(prefix + ".wq_b.weight", model->query_creation_, DEFAULT_LINEAR_BACKEND);
  Linear workspace_writer(prefix + ".indexer.wq_b.weight", model->query_creation_, DEFAULT_LINEAR_BACKEND);
  LayerCreationContext query_creation = model->query_creation_;
  query_creation.workspace_mgr = model->attn_buffers_.q_quant_workspace_mgr;
  Linear index_query(prefix + ".indexer.wq_b.weight", query_creation, DEFAULT_LINEAR_BACKEND, /*skip_quant=*/true);
  Linear main_query(prefix + ".wq_b.weight", query_creation, DEFAULT_LINEAR_BACKEND, /*skip_quant=*/true);
  for (size_t rows : {size_t{0}, size_t{1}, size_t{7}, size_t{32}}) {
    SCOPED_TRACE(rows);
    Tensor input(LOCATION_DEVICE, TYPE_BF16, {rows, 128});
    std::vector<c10::BFloat16> host(rows * 128);
    for (size_t t = 0; t < rows; ++t)
      for (size_t d = 0; d < 128; ++d)
        host[t * 128 + d] = static_cast<c10::BFloat16>(static_cast<float>(HiddenValue(t, d)) * (t + 1));
    if (rows) Memcpy(input.GetPtr<void>(), host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    Tensor reference(LOCATION_DEVICE, TYPE_BF16, {rows, 8 * 512});
    Tensor actual(LOCATION_DEVICE, TYPE_BF16, {rows, 8 * 512});
    Tensor index_output(LOCATION_DEVICE, TYPE_BF16, {rows, 32 * 128});
    ASSERT_TRUE(reference_query.Forward(input, reference).OK());
    Tensor quantized, scales;
    ASSERT_TRUE(main_query.QuantizeInput(input, quantized, scales).OK());
    ASSERT_TRUE(index_query.Forward(quantized, index_output).OK());
    if (rows) MemsetAsync(input.GetPtr<void>(), 0, input.GetTotalBytes(), context->device->GetPrimaryComputeStream());
    // Overwrite the global quantization workspace with different rows/scales. Main Q must still
    // consume the original quantization, even though the BF16 input has also changed.
    ASSERT_TRUE(workspace_writer.Forward(input, index_output).OK());
    ASSERT_TRUE(main_query.Forward(quantized, actual).OK());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    EXPECT_EQ(actual.shape, (std::vector<size_t>{rows, 8 * 512}));
    if (rows) {
      std::vector<uint8_t> expected(reference.GetTotalBytes()), result(actual.GetTotalBytes());
      Memcpy(expected.data(), reference.GetPtr<void>(), expected.size(), MEMCPY_DEVICE_TO_HOST);
      Memcpy(result.data(), actual.GetPtr<void>(), result.size(), MEMCPY_DEVICE_TO_HOST);
      EXPECT_EQ(result, expected);
    }
  }
}

TEST_F(Dsv41MqaTest, ForwardCpC1WithSharedQueryQuantization) { CheckCpQueryQuantization(1); }
TEST_F(Dsv41MqaTest, ForwardCpC2WithSharedQueryQuantization) { CheckCpQueryQuantization(2); }

TEST_F(Dsv41MqaTest, ForwardSpTp2C1WithSharedQueryQuantization) { CheckSpQueryQuantization(1, 2); }
TEST_F(Dsv41MqaTest, ForwardSpTp2C2WithSharedQueryQuantization) { CheckSpQueryQuantization(2, 2); }
TEST_F(Dsv41MqaTest, ForwardSpTp4C1WithSharedQueryQuantization) { CheckSpQueryQuantization(1, 4); }
TEST_F(Dsv41MqaTest, ForwardSpTp4C2WithSharedQueryQuantization) { CheckSpQueryQuantization(2, 4); }

TEST_F(Dsv41MqaTest, Cp4IndexerQueryProjectionUsesScoringOwnership) {
  for (uint32_t ratio : {1u, 2u}) {
    for (bool quantized : {false, true}) {
      InitWithRatio(ratio);
      auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
      weight->Init(ratio, false, quantized);
      auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
      auto& indexer = *model->mqa_->sparse_mla_indexer_;
      auto& ctx = *model->forwarding_context_;
      constexpr size_t q_width = 128;
      constexpr size_t out_width = 32 * 128;
      auto& stream = context->device->GetPrimaryComputeStream();
      for (size_t prefill : {0u, 3u}) {
        for (size_t decode : {1u, 2u, 5u, 6u, 9u}) {
          const size_t rows = prefill + decode;
          Tensor raw(LOCATION_DEVICE, TYPE_BF16, {rows, q_width});
          std::vector<c10::BFloat16> values(rows * q_width);
          for (size_t t = 0; t < rows; ++t)
            for (size_t d = 0; d < q_width; ++d)
              values[t * q_width + d] =
                  c10::BFloat16(static_cast<float>(1u << t) * (static_cast<int>((t * 7 + d) % 19) - 9) / 64.f);
          Memcpy(raw.GetPtr<void>(), values.data(), raw.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
          Tensor qr = raw, scales;
          if (quantized) {
            ASSERT_TRUE(model->mqa_->wq_b_proj_->QuantizeInput(raw, qr, scales).OK());
          }
          Tensor expected(LOCATION_DEVICE, TYPE_BF16, {rows, out_width});
          ASSERT_TRUE(indexer.wq_b_->Forward(qr, expected).OK());
          StreamSynchronize(stream);
          std::vector<c10::BFloat16> reference(rows * out_width);
          Memcpy(reference.data(), expected.GetPtr<void>(), expected.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
          for (int rank = 0; rank < 4; ++rank) {
            for (bool shard_enabled : {false, true}) {
              for (bool context_dsa : {false, true}) {
                SCOPED_TRACE(testing::Message()
                             << ratio << ":quant=" << quantized << ":pref=" << prefill << ":decode=" << decode
                             << ":rank=" << rank << ":shard=" << shard_enabled << ":dsa=" << context_dsa);
                auto& meta = static_cast<DeepSeekV41SharedAttentionMeta&>(ctx.GetModelInput()->GetSharedAttentionMeta())
                                 .shared_indexer.decode;
                meta = Dsv4IndexerBatchMeta{};
                meta.type = Dsv4IndexerBatchMeta::Type::kDecode;
                meta.token_num = decode;
                auto& shard = meta.ratio_metas[ratio - 1].shard;
                shard.enabled = shard_enabled;
                shard.padded_rows = DivRoundUp(decode, size_t{4});
                shard.token_begin = std::min(decode, rank * shard.padded_rows);
                shard.token_num = std::min(shard.padded_rows, decode - shard.token_begin);
                const size_t begin = shard_enabled ? shard.token_begin : 0;
                const size_t count = shard_enabled ? shard.token_num : decode;
                Tensor actual(LOCATION_DEVICE, TYPE_BF16, {rows, out_width});
                std::vector<c10::BFloat16> sentinel(rows * out_width, c10::BFloat16(-123.f));
                Memcpy(actual.GetPtr<void>(), sentinel.data(), actual.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
                ASSERT_TRUE(indexer.ProjectScoringQueries(qr, actual, prefill, decode, context_dsa, ctx).OK());
                StreamSynchronize(stream);
                std::vector<c10::BFloat16> result(rows * out_width);
                Memcpy(result.data(), actual.GetPtr<void>(), actual.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
                for (size_t t = 0; t < rows; ++t) {
                  const bool written =
                      (context_dsa && t < prefill) || (t >= prefill + begin && t < prefill + begin + count);
                  for (size_t d = 0; d < out_width; ++d) {
                    const size_t i = t * out_width + d;
                    ASSERT_EQ(result[i], written ? reference[i] : sentinel[i]) << "token=" << t;
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

TEST_F(Dsv41MqaTest, PcpSpMixedRowDomainRoundTrip) {
  const char* rank_env = std::getenv("KLLM_DSV41_TEST_CP_RANK");
  if (!rank_env) {
    int device_count = 0;
    GetDeviceCount(&device_count);
    if (device_count < 4) GTEST_SKIP() << "PCP/SP bridge requires four devices";
    RunCpTestRanks(4);
    return;
  }
  const int rank = std::stoi(rank_env);
  SetDevice(rank);
  std::array<BKCLUniqueId, 4> ids;
  std::ifstream file(std::getenv("KLLM_DSV41_TEST_CP_UIDS"), std::ios::binary);
  ASSERT_TRUE(file.read(reinterpret_cast<char*>(ids.data()), sizeof(ids)));
  InitWithRatio(1, kCompressorStateType, 4);
  // Each ATTN_TP group has one rank and its own bootstrap ID.
  const auto singleton_uid = GenerateBKCLUniqueID();
  context->device->ext->InitBkclParam(ids[0], {ids[1]}, std::vector<BKCLUniqueId>(4, singleton_uid), 1, 4);
  model_config->mhc_config.hc_use_shift = true;
  runtime_config.enable_full_shared_expert = false;
  SpCommunicator sp(runtime_config, model_config->mhc_config, context, 1, true, true);
  ASSERT_TRUE(sp.Reserve(32, 32, 32).OK());
  CpCommunicator cp(runtime_config, context);
  cp.Reserve(4, 32, 32);
  auto& stream = context->device->GetPrimaryComputeStream();
  CopyLayer copy;
  ASSERT_TRUE(copy.Init({}, runtime_config, context, rank).OK());
  for (size_t rows : {1u, 3u, 5u, 17u, 32u, 3u}) {
    SCOPED_TRACE(testing::Message() << "rows=" << rows << " rank=" << rank);
    SpCommunicator::StepScope step(&sp);
    ASSERT_TRUE(sp.Active(rows));
    constexpr size_t width = 16;
    Tensor full(LOCATION_DEVICE, TYPE_BF16, {32, width});
    Tensor restored(LOCATION_DEVICE, TYPE_BF16, {32, width});
    std::vector<c10::BFloat16> values(32 * width);
    for (size_t i = 0; i < values.size(); ++i) values[i] = c10::BFloat16((i % 128) * 0.125f);
    MemcpyAsync(full.GetPtr<void>(), values.data(), full.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
    // XRE DMA and kernels do not share a FIFO. Complete host staging before
    // launching kernels; the production model receives kernel-produced hidden.
    StreamSynchronize(stream);
    full.shape[0] = restored.shape[0] = rows;
    Tensor local = sp.OutputBuffer(width);
    ASSERT_TRUE(sp.ScatterToLocal(full, local).OK());
    ASSERT_TRUE(sp.AllGather(local, restored).OK());
    const size_t prefill = rows > 2 ? rows - 2 : rows;
    const size_t decode = rows - prefill;
    const size_t chunk = DivRoundUp(prefill, size_t{8});
    std::array<std::vector<int32_t>, 4> positions;
    size_t max_local = 0;
    for (size_t r = 0; r < 4; ++r) {
      for (size_t c : {r, 7 - r}) {
        for (size_t t = c * chunk; t < std::min((c + 1) * chunk, prefill); ++t) positions[r].push_back(t);
      }
      max_local = std::max(max_local, positions[r].size());
    }
    std::vector<int32_t> reverse(prefill);
    for (size_t r = 0; r < 4; ++r) {
      for (size_t i = 0; i < positions[r].size(); ++i) reverse[positions[r][i]] = r * max_local + i;
    }
    Tensor indices(LOCATION_DEVICE, TYPE_INT32, {positions[rank].size()});
    Tensor reverse_dev(LOCATION_DEVICE, TYPE_INT32, {prefill});
    if (!positions[rank].empty()) {
      MemcpyAsync(indices.GetPtr<void>(), positions[rank].data(), indices.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                  stream);
    }
    MemcpyAsync(reverse_dev.GetPtr<void>(), reverse.data(), reverse_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
    StreamSynchronize(stream);
    Tensor cp_local(LOCATION_DEVICE, TYPE_BF16, {positions[rank].size(), width});
    ASSERT_TRUE(cp.ScatterToLocal(restored, cp_local, indices).OK());
    Tensor cp_full(LOCATION_DEVICE, TYPE_BF16, {32, width});
    ASSERT_TRUE(cp.AllGatherKv(cp_local, cp_full, reverse_dev, max_local).OK());
    if (decode) {
      // Match the decoder's kernel copy, not XRE DMA: ScatterToLocal must not
      // overtake the decode-tail write on a separate DMA queue.
      Tensor src = restored.GetView({decode, width}, prefill * width);
      Tensor dst = cp_full.GetView({decode, width}, prefill * width);
      ASSERT_TRUE(copy.Forward(&src, &dst).OK());
    }
    cp_full.shape[0] = rows;
    // Attention output was already reduced. Do not use ReduceScatter here.
    ASSERT_TRUE(sp.ScatterToLocal(cp_full, local).OK());
    ASSERT_TRUE(sp.AllGather(local, restored).OK());
    std::vector<c10::BFloat16> actual(rows * width);
    MemcpyAsync(actual.data(), restored.GetPtr<void>(), actual.size() * sizeof(c10::BFloat16), MEMCPY_DEVICE_TO_HOST,
                stream);
    StreamSynchronize(stream);
    EXPECT_TRUE(std::equal(actual.begin(), actual.end(), values.begin()));

    // Only the FFN partial sums enter SP's reduction, exactly once.
    for (size_t i = 0; i < values.size(); ++i) values[i] = c10::BFloat16((rank + 1) * 0.125f);
    MemcpyAsync(full.GetPtr<void>(), values.data(), values.size() * sizeof(c10::BFloat16), MEMCPY_HOST_TO_DEVICE,
                stream);
    StreamSynchronize(stream);
    ASSERT_TRUE(sp.ReduceScatter(full, local).OK());
    ASSERT_TRUE(sp.AllGather(local, restored).OK());
    MemcpyAsync(actual.data(), restored.GetPtr<void>(), actual.size() * sizeof(c10::BFloat16), MEMCPY_DEVICE_TO_HOST,
                stream);
    StreamSynchronize(stream);
    for (auto value : actual) EXPECT_EQ(static_cast<float>(value), 1.25f);
  }
}

TEST_F(Dsv41MqaTest, Cp4SpMixedC1MatchesOriginalPcp) { CheckCpSpMixed(1); }
TEST_F(Dsv41MqaTest, Cp4SpMixedC2MatchesOriginalPcp) { CheckCpSpMixed(2); }

void Dsv41MqaTest::CheckCpSpMixed(uint32_t ratio) {
  const char* rank_env = std::getenv("KLLM_DSV41_TEST_CP_RANK");
  if (!rank_env) {
    int devices = 0;
    GetDeviceCount(&devices);
    if (devices < 4) GTEST_SKIP() << "Mixed PCP/SP requires four devices";
    RunCpTestRanks(4);
    return;
  }
  const int rank = std::stoi(rank_env);
  SetDevice(rank);
  std::array<BKCLUniqueId, 4> ids;
  std::ifstream file(std::getenv("KLLM_DSV41_TEST_CP_UIDS"), std::ios::binary);
  ASSERT_TRUE(file.read(reinterpret_cast<char*>(ids.data()), sizeof(ids)));
  InitWithRatio(ratio, kCompressorStateType, 4, false, 512);
  const auto singleton_uid = GenerateBKCLUniqueID();
  context->device->ext->InitBkclParam(ids[0], {ids[1]}, std::vector<BKCLUniqueId>(4, singleton_uid), 1, 4);
  model_config->head_num = 16;
  model_config->dsv4_attn_config.o_groups = 4;
  model_config->mhc_config.hc_use_shift = true;
  runtime_config.enable_full_shared_expert = false;
  auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
  weight->Init(ratio, false, true, 1, /*decode_tp=*/1, /*heads_override=*/16, /*groups_override=*/4);
  auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
  // The old PCP reference also needs its fixture's projection width to fit.
  model->attn_buffers_.cp_full_workspace_buffer = model->GetBufferManager()->CreateBufferTensor(
      "cp_sp_mixed_test.projection", {runtime_config.max_step_token_num * 2048}, TYPE_BF16);
  // Kunlun's meta refuses to Prepare without a registered SWA pool base (CUDA has no such gate).
  ASSERT_TRUE(ResolveSwaPool(*model).OK());
  SpCommunicator sp(runtime_config, model_config->mhc_config, context, 1, true, true);
  ASSERT_TRUE(sp.Reserve(512, 4096, 4096).OK());
  auto cp = std::make_shared<CpCommunicator>(runtime_config, context);
  cp->Reserve(4, 512, 16 * 512);
  auto inflight = std::make_shared<InflightResourceManager>();
  auto slots = std::make_shared<CompressorSlotResource>();
  slots->Init(runtime_config);
  inflight->RegisterResource("compressor_slot", slots);
  model->SetInflightResourceManager(inflight.get());
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  std::array<std::vector<int>, 3> prefixes{std::vector<int>(64, 42), std::vector<int>(128, 43),
                                           std::vector<int>(192, 44)};
  std::vector<ForwardRequest> requests;
  for (auto& prefix : prefixes) {
    requests.push_back(MakeRequest(prefix, tasks, slice));
    slots->Alloc(requests.back().req_id);
  }
  auto compare = [&](const std::vector<ForwardRequest>& batch) {
    std::vector<float> expected, actual;
    std::vector<uint8_t> state;
    void* state_ptr = nullptr;
    if (ratio == 2) {
      // Multi-token C2 updates its ring. Replaying the same cached request
      // without restoring it is not an equivalent input for the candidate.
      auto& input = *model->forwarding_context_->GetModelInput();
      input.ParseFromRequests(batch);
      StreamSynchronize(context->device->GetH2DStream());
      const auto& shared = static_cast<const DeepSeekV41SharedAttentionMeta&>(input.GetSharedAttentionMeta());
      const auto& meta = shared.shared_compressor_v41.batch;
      state_ptr = meta.layer_state_ptr_tensor.GetPtr<void*>()[0];
      state.resize(meta.state_blocks * meta.ring_size * 2 * 512 * GetTypeSize(kCompressorStateType));
      Memcpy(state.data(), state_ptr, state.size(), MEMCPY_DEVICE_TO_HOST);
    }
    ASSERT_TRUE(model->Run(batch, expected, cp, true).OK());
    if (ratio == 2) {
      std::vector<float> replay;
      ASSERT_TRUE(model->Run(batch, replay, cp, true).OK());
      float replay_error = 0;
      for (size_t i = 0; i < replay.size(); ++i)
        replay_error = std::max(replay_error, std::abs(replay[i] - expected[i]));
      std::cout << "PCP_REFERENCE_REPLAY rank=" << rank << " max_abs_error=" << replay_error << std::endl;
      Memcpy(state_ptr, state.data(), state.size(), MEMCPY_HOST_TO_DEVICE);
    }
    ASSERT_TRUE(model->Run(batch, actual, cp, true, nullptr, &sp, false, false, true).OK());
    ASSERT_EQ(actual.size(), expected.size());
    float error = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
      error = std::max(error, std::abs(actual[i] - expected[i]));
      EXPECT_NEAR(actual[i], expected[i], std::max(0.015625f, std::abs(expected[i]) * 0.015625f)) << i;
    }
    std::cout << "CP4_SP_MIXED ratio=" << ratio << " rank=" << rank << " max_abs_error=" << error << std::endl;
  };
  // Fresh prefill spans followed by cached mixed q1/q2/q5/q6 and shrinking
  // batches. Retain global host input for SP; only the reference scatters it.
  compare(requests);
  for (const auto& widths : std::vector<std::vector<size_t>>{{1, 1, 2}, {2, 5, 6}, {5, 2, 1}, {6, 1, 5}, {1, 0, 0}}) {
    SCOPED_TRACE(testing::Message() << "ratio=" << ratio << " rank=" << rank << "pref_q=" << widths[0]);
    std::vector<ForwardRequest> batch;
    for (size_t i = 0; i < widths.size(); ++i) {
      if (!widths[i]) continue;
      requests[i].kv_cached_token_num = requests[i].forwarding_tokens->size();
      requests[i].forwarding_tokens->insert(requests[i].forwarding_tokens->end(), widths[i], 99 + i);
      requests[i].force_flash_attention = i == 0;
      requests[i].force_paged_attention = i != 0;
      batch.push_back(requests[i]);
    }
    compare(batch);
  }
  for (const auto& request : requests) slots->Free(request.req_id);
}

TEST_F(Dsv41MqaTest, Cp4SpDecodeC1MatchesHeadAllReduce) { CheckCpSpDecode(1); }
TEST_F(Dsv41MqaTest, Cp4SpDecodeC2MatchesHeadAllReduce) { CheckCpSpDecode(2); }

void Dsv41MqaTest::CheckCpSpDecode(uint32_t ratio) {
  const char* rank_env = std::getenv("KLLM_DSV41_TEST_CP_RANK");
  if (!rank_env) {
    int devices = 0;
    GetDeviceCount(&devices);
    if (devices < 4) GTEST_SKIP() << "CP4/SP decode requires four devices";
    RunCpTestRanks(4);
    return;
  }
  const int rank = std::stoi(rank_env);
  SetDevice(rank);
  std::array<BKCLUniqueId, 4> ids;
  std::ifstream file(std::getenv("KLLM_DSV41_TEST_CP_UIDS"), std::ios::binary);
  ASSERT_TRUE(file.read(reinterpret_cast<char*>(ids.data()), sizeof(ids)));
  InitWithRatio(ratio, kCompressorStateType, 4, false, 512);
  ASSERT_FALSE(HasFatalFailure());
  const auto singleton_uid = GenerateBKCLUniqueID();
  context->device->ext->InitBkclParam(ids[0], {ids[1]}, std::vector<BKCLUniqueId>(4, singleton_uid), 1, 4);
  // Sixteen CP-prefill heads become four decode heads per rank; the fused
  // kernel requires four rather than the tiny fixture's usual two.
  model_config->head_num = 16;
  model_config->dsv4_attn_config.o_groups = 4;
  model_config->mhc_config.hc_use_shift = true;
  runtime_config.enable_full_shared_expert = false;
  auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
  weight->Init(ratio, false, true, 1, /*decode_tp=*/1, /*heads_override=*/16, /*groups_override=*/4);
  auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
  // The synthetic hidden width512 is smaller than the packed qkv/compressor
  // fields; real DS41 hidden5120 accommodates them in the original allocation.
  model->attn_buffers_.cp_full_workspace_buffer = model->GetBufferManager()->CreateBufferTensor(
      "cp_sp_decode_test.projection", {runtime_config.max_step_token_num * 2048}, TYPE_BF16);
  ASSERT_TRUE(ResolveSwaPool(*model).OK());
  SpCommunicator sp(runtime_config, model_config->mhc_config, context, 1, true, true);
  ASSERT_TRUE(sp.Reserve(512, 2048, 2048).OK());
  auto cp = std::make_shared<CpCommunicator>(runtime_config, context);
  cp->Reserve(4, 512, 16 * 512);
  auto inflight = std::make_shared<InflightResourceManager>();
  auto slots = std::make_shared<CompressorSlotResource>();
  slots->Init(runtime_config);
  inflight->RegisterResource("compressor_slot", slots);
  model->SetInflightResourceManager(inflight.get());
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  std::array<std::vector<int>, 3> prefixes{std::vector<int>(64, 42), std::vector<int>(128, 43),
                                           std::vector<int>(192, 44)};
  std::vector<ForwardRequest> requests;
  for (auto& prefix : prefixes) {
    requests.push_back(MakeRequest(prefix, tasks, slice));
    slots->Alloc(requests.back().req_id);
  }
  std::vector<float> warm;
  ASSERT_TRUE(model->Run(requests, warm, cp, true).OK());
  // Cached prefixes use real compressor/SWA state. Include q1, q2, q5, q6,
  // uneven token fragments, empty SP ranks and shrinking batches.
  for (const auto& widths : std::vector<std::vector<size_t>>{{1}, {1, 2, 6}, {6, 5, 2}, {1}}) {
    SCOPED_TRACE(testing::Message() << "ratio=" << ratio << " rank=" << rank << "requests=" << widths.size());
    std::vector<ForwardRequest> decode;
    size_t rows = 0;
    for (size_t i = 0; i < widths.size(); ++i) {
      requests[i].kv_cached_token_num = requests[i].forwarding_tokens->size();
      requests[i].forwarding_tokens->insert(requests[i].forwarding_tokens->end(), widths[i], 99 + i);
      requests[i].force_paged_attention = true;
      decode.push_back(requests[i]);
      rows += widths[i];
    }
    auto verify_paged = [&](ModelInput& input) {
      EXPECT_EQ(input.dp_context_tokens, 0u);
      EXPECT_EQ(input.dp_decode_tokens, rows);
      EXPECT_TRUE(input.GetFlashMeta().dp_reqs.empty());
    };
    std::vector<float> expected, actual;
    ASSERT_TRUE(model->Run(decode, expected, cp, false, verify_paged).OK());
    // The reference is already CP-head reduced; the SP candidate must reduce
    // head partials once, not compare the raw per-head projection directly.
    ASSERT_TRUE(model->Run(decode, actual, cp, false, verify_paged, &sp, false, true).OK());
    ASSERT_EQ(actual.size(), expected.size());
    float max_error = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
      max_error = std::max(max_error, std::abs(actual[i] - expected[i]));
      EXPECT_NEAR(actual[i], expected[i], std::max(0.015625f, std::abs(expected[i]) * 0.015625f))
          << "element " << i << " (at most two BF16 ULPs; reject double reduction)";
    }
    std::cout << "CP4_SP_DECODE ratio=" << ratio << " rank=" << rank << " rows=" << rows
              << " max_abs_error=" << max_error << std::endl;
  }
  for (const auto& request : requests) slots->Free(request.req_id);
}

void Dsv41MqaTest::CheckSpQueryQuantization(uint32_t ratio, size_t tp_size) {
  const char* rank_env = std::getenv("KLLM_DSV41_TEST_CP_RANK");
  if (rank_env == nullptr) {
    int device_count = 0;
    GetDeviceCount(&device_count);
    if (device_count < tp_size) GTEST_SKIP() << "SP test requires " << tp_size << " visible devices";
    RunCpTestRanks(tp_size);
    return;
  }
  const int rank = std::stoi(rank_env);
  SetDevice(rank);
  const char* uid_path = std::getenv("KLLM_DSV41_TEST_CP_UIDS");
  ASSERT_NE(uid_path, nullptr);
  std::array<BKCLUniqueId, 4> ids;
  std::ifstream file(uid_path, std::ios::binary);
  ASSERT_TRUE(file.read(reinterpret_cast<char*>(ids.data()), sizeof(ids)));
  InitWithRatio(ratio, kCompressorStateType, /*cp_size=*/1, /*bounded_replay=*/false, /*max_tokens=*/32, tp_size);
  ASSERT_FALSE(HasFatalFailure());
  context->device->ext->InitBkclParam(ids[0], {}, {}, tp_size, /*cp_size=*/1);
  // The fused SWA RoPE kernel rejects two local heads; use four for TP4.
  model_config->head_num = std::max(size_t{8}, 4 * tp_size);
  model_config->dsv4_attn_config.o_groups = std::max(size_t{2}, tp_size);
  model_config->mhc_config.hc_use_shift = true;
  runtime_config.enable_full_shared_expert = false;
  SpCommunicator sp(runtime_config, model_config->mhc_config, context, /*min_tokens=*/1);
  // The tiny fixture's packed projections are wider than its 512-wide hidden state.
  ASSERT_TRUE(sp.Reserve(runtime_config.max_step_token_num, 2048, 2048).OK());
  auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
  weight->Init(ratio, /*zero_query=*/false, /*int8_queries=*/true, tp_size);
  auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
  ASSERT_TRUE(ResolveSwaPool(*model).OK());
  auto independent_main_query =
      std::make_unique<Linear>("model.layers.0.self_attn.wq_b.weight", model->query_creation_, DEFAULT_LINEAR_BACKEND);
  auto independent_index_query = std::make_shared<Linear>("model.layers.0.self_attn.indexer.wq_b.weight",
                                                          model->query_creation_, DEFAULT_LINEAR_BACKEND);
  auto inflight = std::make_shared<InflightResourceManager>();
  auto slots = std::make_shared<CompressorSlotResource>();
  slots->Init(runtime_config);
  inflight->RegisterResource("compressor_slot", slots);
  model->SetInflightResourceManager(inflight.get());
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  std::vector<int> tokens{233, 1681, 321, 42, 17};
  auto request = MakeRequest(tokens, tasks, slice);
  slots->Alloc(request.req_id);
  auto compare = [&] {
    std::vector<float> expected, actual;
    // Replay the same rows in one model: BF16 gather followed by independent quantization,
    // then local quantization followed by INT8/scale gather and both pre-quantized GEMMs.
    model->mqa_->reuse_q_quant_ = false;
    std::swap(model->mqa_->wq_b_proj_, independent_main_query);
    std::swap(model->mqa_->sparse_mla_indexer_->wq_b_, independent_index_query);
    const Status reference_status = model->Run({request}, expected, nullptr, false, nullptr, &sp);
    std::swap(model->mqa_->sparse_mla_indexer_->wq_b_, independent_index_query);
    std::swap(model->mqa_->wq_b_proj_, independent_main_query);
    model->mqa_->reuse_q_quant_ = true;
    ASSERT_TRUE(reference_status.OK());
    ASSERT_TRUE(model->Run({request}, actual, nullptr, false, nullptr, &sp).OK());
    EXPECT_EQ(actual, expected) << "rank " << rank;
  };
  for (size_t rows : {size_t{1}, size_t{3}, size_t{5}, size_t{32}, size_t{3}}) {
    SCOPED_TRACE(rows);
    request.forwarding_tokens->resize(rows, 42);
    compare();
  }
  request.kv_cached_token_num = request.forwarding_tokens->size();
  request.forwarding_tokens->push_back(99);
  compare();
  slots->Free(request.req_id);
}

void Dsv41MqaTest::CheckCpQueryQuantization(uint32_t ratio) {
  const char* rank_env = std::getenv("KLLM_DSV41_TEST_CP_RANK");
  if (rank_env == nullptr) {
    int device_count = 0;
    GetDeviceCount(&device_count);
    if (device_count < 2) GTEST_SKIP() << "CP test requires two visible devices";
    RunCpTestRanks();
    return;
  }
  const int rank = std::stoi(rank_env);
  ASSERT_GE(rank, 0);
  ASSERT_LT(rank, 2);
  SetDevice(rank);
  const char* uid_path = std::getenv("KLLM_DSV41_TEST_CP_UIDS");
  ASSERT_NE(uid_path, nullptr);
  std::array<BKCLUniqueId, 4> ids;
  std::ifstream file(uid_path, std::ios::binary);
  ASSERT_TRUE(file.read(reinterpret_cast<char*>(ids.data()), sizeof(ids)));
  SCOPED_TRACE(ratio);
  InitWithRatio(ratio, kCompressorStateType, /*cp_size=*/2);
  ASSERT_FALSE(HasFatalFailure());
  context->device->ext->InitBkclParam(ids[0], {ids[1]}, {ids[2], ids[3]}, /*attn_tp_size=*/1, /*cp_size=*/2);
  auto cp = std::make_shared<CpCommunicator>(runtime_config, context);
  cp->Reserve(2, runtime_config.max_step_token_num, 8 * 512);
  auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
  weight->Init(ratio, /*zero_query=*/false, /*int8_queries=*/true);
  auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
  ASSERT_TRUE(ResolveSwaPool(*model).OK());
  auto independent_main_query =
      std::make_unique<Linear>("model.layers.0.self_attn.wq_b.weight", model->query_creation_, DEFAULT_LINEAR_BACKEND);
  auto independent_index_query = std::make_shared<Linear>("model.layers.0.self_attn.indexer.wq_b.weight",
                                                          model->query_creation_, DEFAULT_LINEAR_BACKEND);
  auto independent_decode_query = std::make_unique<Linear>("model.layers.0.self_attn.wq_b.decode_tp.weight",
                                                           model->query_creation_, DEFAULT_LINEAR_BACKEND);
  ASSERT_EQ(weight->GetModelWeights("model.layers.0.self_attn.wq_b.decode_tp.weight").dtype, TYPE_INT8);
  auto inflight = std::make_shared<InflightResourceManager>();
  auto slots = std::make_shared<CompressorSlotResource>();
  slots->Init(runtime_config);
  inflight->RegisterResource("compressor_slot", slots);
  model->SetInflightResourceManager(inflight.get());
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  std::vector<int> tokens{233, 1681, 321, 42, 17};
  auto request = MakeRequest(tokens, tasks, slice);
  std::vector<int> fresh_tokens{233, 1681, 321};
  auto fresh = MakeRequest(fresh_tokens, tasks, slice);
  for (const auto* req : {&request, &fresh}) {
    slots->Alloc(req->req_id);
  }
  auto compare = [&](const std::vector<ForwardRequest>& requests, bool cp_active) {
    std::vector<float> expected, actual;
    // Compare both projection modes in the same model and replay the same input positions.
    model->mqa_->reuse_q_quant_ = false;
    std::swap(model->mqa_->wq_b_proj_, independent_main_query);
    std::swap(model->mqa_->decode_wq_b_proj_, independent_decode_query);
    std::swap(model->mqa_->sparse_mla_indexer_->wq_b_, independent_index_query);
    const Status reference_status = model->Run(requests, expected, cp, cp_active);
    std::swap(model->mqa_->sparse_mla_indexer_->wq_b_, independent_index_query);
    std::swap(model->mqa_->decode_wq_b_proj_, independent_decode_query);
    std::swap(model->mqa_->wq_b_proj_, independent_main_query);
    model->mqa_->reuse_q_quant_ = true;
    ASSERT_TRUE(reference_status.OK());
    ASSERT_TRUE(model->Run(requests, actual, cp, cp_active).OK());
    EXPECT_EQ(actual, expected) << "rank " << rank;
    if (cp_active) {
      std::vector<float> scratch_output;
      ASSERT_TRUE(model->Run(requests, scratch_output, cp, true, nullptr, nullptr, true).OK());
      EXPECT_EQ(scratch_output, actual) << "independent CP input/wide output scratch on rank " << rank;
    }
  };
  // Uneven CP prefill, then decode with CP configured but inactive.
  compare({request}, true);
  request.kv_cached_token_num = tokens.size();
  request.forwarding_tokens->push_back(99);
  compare({request}, false);
  // Full gathered prefill plus this rank's local decode rows must share matching scales.
  request.kv_cached_token_num = request.forwarding_tokens->size();
  request.forwarding_tokens->push_back(100);
  compare({fresh, request}, true);
  for (const auto* req : {&request, &fresh}) {
    slots->Free(req->req_id);
  }
}

#endif
#ifdef ENABLE_CUDA
TEST_F(Dsv41MqaTest, ForwardC2Fp32State) { CheckPrefillDecode(2, TYPE_FP32); }
#endif

TEST_F(Dsv41MqaTest, ForwardCpSwaMatchesCpuReference) {
  const char* rank_env = std::getenv("KLLM_DSV41_TEST_CP_RANK");
  if (rank_env == nullptr) {
    int device_count = 0;
    GetDeviceCount(&device_count);
    if (device_count < 2) GTEST_SKIP() << "CP test requires two visible devices";
    RunCpTestRanks();
    return;
  }
  const int rank = std::stoi(rank_env);
  ASSERT_GE(rank, 0);
  ASSERT_LT(rank, 2);
  SetDevice(rank);
  InitWithRatio(0, kCompressorStateType, /*cp_size=*/2);
  ASSERT_FALSE(HasFatalFailure());
  const char* uid_path = std::getenv("KLLM_DSV41_TEST_CP_UIDS");
  ASSERT_NE(uid_path, nullptr);
#ifdef ENABLE_KUNLUN
  std::array<BKCLUniqueId, 4> ids;
#else
  std::array<ncclUniqueId, 1> ids;
#endif
  std::ifstream file(uid_path, std::ios::binary);
  ASSERT_TRUE(file.read(reinterpret_cast<char*>(ids.data()), sizeof(ids)));
#ifdef ENABLE_KUNLUN
  context->device->ext->InitBkclParam(ids[0], {ids[1]}, {ids[2], ids[3]}, /*attn_tp_size=*/1, /*cp_size=*/2);
#else
  context->device->ext->InitNcclParam(ids[0], /*attn_tp_size=*/1, /*cp_size=*/2);
#endif
  auto cp = std::make_shared<CpCommunicator>(runtime_config, context);
  cp->Reserve(2, runtime_config.max_step_token_num, 8 * 512);
  auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
  weight->Init(0, /*zero_query=*/true, /*int8_queries=*/false, /*tp_size=*/1, /*decode_tp=*/2);
  auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
  ASSERT_TRUE(ResolveSwaPool(*model).OK());
  auto inflight = std::make_shared<InflightResourceManager>();
  auto slots = std::make_shared<CompressorSlotResource>();
  slots->Init(runtime_config);
  inflight->RegisterResource("compressor_slot", slots);
  model->SetInflightResourceManager(inflight.get());
  // Q=0 and sink=0: each causal value and the sink have equal probability.
  // wo_a only selects non-RoPE channels, so their CPU reference is the normalized
  // KV sum divided by (position + 2), including the sink's zero value.
  auto check_output = [&](const std::vector<float>& output, const std::vector<int>& positions) {
    ASSERT_EQ(output.size(), positions.size() * 512);
    for (size_t row = 0; row < positions.size(); ++row) {
      const int position = positions[row];
      std::vector<float> expected(64, 0.0f);
      for (int p = 0; p <= position; ++p) {
        float squares = 0.0f;
        for (size_t d = 0; d < 512; ++d) {
          const float x = static_cast<float>(HiddenValue(p, d));
          squares += x * x;
        }
        const float inv_rms = 1.0f / std::sqrt(squares / 512 + model_config->layernorm_eps);
        for (size_t d = 0; d < expected.size(); ++d)
          expected[d] += static_cast<float>(HiddenValue(p, d)) * inv_rms / (position + 2);
      }
      for (size_t d = 0; d < 512; ++d)
        EXPECT_NEAR(output[row * 512 + d], expected[d % 64], 0.03f + 0.05f * std::fabs(expected[d % 64]))
            << "rank " << rank << " position " << position << " channel " << d;
    }
  };
  std::vector<int> tokens = {233, 1681, 321, 42, 17};
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  auto request = MakeRequest(tokens, tasks, slice);
  slots->Alloc(request.req_id);
  std::vector<float> output;
  // Five tokens give unequal zigzag shard sizes and exercise gather padding.
  ASSERT_TRUE(model->Run({request}, output, cp, /*cp_collective_active=*/true).OK());
  // tp == cp == 2 with attn_tp == 1 and a single attention-DP group: on CUDA the step above ran the
  // P0-1a in-place bypass instead of the reduce-buffer + D2D round trip. Checked after the first Run
  // because the decision also requires a non-empty step, and every step below keeps that shape.
  // Kunlun deliberately keeps its BKCL reduce (BkclAllReduceSumLayer already turns it into a memcpy)
  // and ForwardKunlunPcp publishes its own output layout, so the bypass must stay off there.
#ifdef ENABLE_KUNLUN
  EXPECT_FALSE(model->CanBypassAttnTpAllReduce());
#else
  EXPECT_TRUE(model->CanBypassAttnTpAllReduce());
#endif
  const auto& flash = model->forwarding_context_->GetModelInput()->GetFlashMeta();
  ASSERT_FALSE(flash.local_abs_positions.empty());
  ASSERT_LT(flash.local_abs_positions.size(), tokens.size());
  check_output(output, flash.local_abs_positions);

  // The same communicator remains present during decode, while cp_active is false.
  request.kv_cached_token_num = tokens.size();
  request.forwarding_tokens->push_back(99);
  ASSERT_TRUE(model->Run({request}, output, cp, /*cp_collective_active=*/false).OK());
  check_output(output, {5});

  // Rank 1 has no local rows but must still join the gathers and write its cache.
  std::vector<int> one_token = {233};
  auto short_request = MakeRequest(one_token, tasks, slice);
  slots->Alloc(short_request.req_id);
#ifdef ENABLE_KUNLUN
  // Mixed batch: rank 1 owns no prefill rows, but both ranks compute disjoint
  // decode heads and participate in the decode-only head-shard AllReduce.
  request.kv_cached_token_num = request.forwarding_tokens->size();
  request.forwarding_tokens->push_back(17);
  ASSERT_TRUE(model->Run({short_request, request}, output, cp, /*cp_collective_active=*/true).OK());
  check_output(output, rank == 0 ? std::vector<int>{0, 6} : std::vector<int>{6});
#else
  ASSERT_TRUE(model->Run({short_request}, output, cp, /*cp_collective_active=*/true).OK());
#endif
  const auto& short_flash = model->forwarding_context_->GetModelInput()->GetFlashMeta();
  EXPECT_EQ(short_flash.local_abs_positions.size(), rank == 0 ? 1u : 0u);
#ifndef ENABLE_KUNLUN
  check_output(output, short_flash.local_abs_positions);
#endif
  short_request.kv_cached_token_num = 1;
  short_request.forwarding_tokens->push_back(1681);
  ASSERT_TRUE(model->Run({short_request}, output, cp, /*cp_collective_active=*/false).OK());
  check_output(output, {1});  // Also verifies the empty rank populated its replicated cache.
  slots->Free(short_request.req_id);
  slots->Free(request.req_id);
}

#ifdef ENABLE_KUNLUN
TEST_F(Dsv41MqaTest, ForwardCpC2RetainsCapacityAfterDecode) {
  const char* rank_env = std::getenv("KLLM_DSV41_TEST_CP_RANK");
  if (rank_env == nullptr) {
    int devices = 0;
    GetDeviceCount(&devices);
    if (devices < 2) GTEST_SKIP() << "CP regression requires two devices";
    RunCpTestRanks();
    return;
  }
  const int rank = std::stoi(rank_env);
  SetDevice(rank);
  // Keep the synthetic 512-wide model's CP scratch generously provisioned;
  // production V4.1 has wider hidden rows than this tiny fixture.
  InitWithRatio(2, kCompressorStateType, /*cp_size=*/2, /*bounded_replay=*/false, /*max_tokens=*/128);
  ASSERT_FALSE(HasFatalFailure());
  const char* uid_path = std::getenv("KLLM_DSV41_TEST_CP_UIDS");
  ASSERT_NE(uid_path, nullptr);
  std::array<BKCLUniqueId, 4> ids;
  std::ifstream uid_file(uid_path, std::ios::binary);
  ASSERT_TRUE(uid_file.read(reinterpret_cast<char*>(ids.data()), sizeof(ids)));
  context->device->ext->InitBkclParam(ids[0], {ids[1]}, {ids[2], ids[3]}, 1, 2);
  auto cp = std::make_shared<CpCommunicator>(runtime_config, context);
  cp->Reserve(2, runtime_config.max_step_token_num, 8 * 512);
  auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
  weight->Init(2);
  auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
  ASSERT_TRUE(ResolveSwaPool(*model).OK());
  auto inflight = std::make_shared<InflightResourceManager>();
  auto slots = std::make_shared<CompressorSlotResource>();
  slots->Init(runtime_config);
  inflight->RegisterResource("compressor_slot", slots);
  model->SetInflightResourceManager(inflight.get());
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  std::vector<int> short_tokens(6, 233), long_tokens(16, 321);
  auto short_request = MakeRequest(short_tokens, tasks, slice);
  auto long_request = MakeRequest(long_tokens, tasks, slice);
  auto reference_request = MakeRequest(long_tokens, tasks, slice);
  for (auto id : {short_request.req_id, long_request.req_id, reference_request.req_id}) slots->Alloc(id);
  std::vector<float> expected, actual;
  // Fresh PCP prefill is the reference, using the same rank-local indexer plan.
  ASSERT_TRUE(model->Run({reference_request}, expected, cp, true).OK());
  ASSERT_TRUE(model->Run({short_request}, actual, cp, true).OK());
  short_request.kv_cached_token_num = 6;
  short_request.forwarding_tokens->push_back(42);
  ASSERT_TRUE(model->Run({short_request}, actual, cp, false).OK());
  const size_t capacity = model->attn_buffers_.kv_compressed_capacity_rows;
  ASSERT_GE(capacity, 128u);
  {
    CREATE_BUFFER_SCOPE(compressed, model->attn_buffers_.kv_compressed_output_buffer);
    EXPECT_EQ(compressed[0].shape, (std::vector<size_t>{1, 512}));
  }
  // Before the fix this C2 AllGather interpreted the preceding one-row decode
  // shape as capacity and rejected the 16-row PCP write.
  ASSERT_TRUE(model->Run({long_request}, actual, cp, true).OK());
  const auto& positions = model->forwarding_context_->GetModelInput()->GetFlashMeta().local_abs_positions;
  ASSERT_EQ(actual.size(), positions.size() * 512);
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t t = 0; t < positions.size(); ++t) {
    for (size_t d = 0; d < 512; ++d) {
      const float ref = expected[t * 512 + d];
      EXPECT_NEAR(actual[t * 512 + d], ref, 0.03f + 0.05f * std::fabs(ref));
    }
  }
  EXPECT_EQ(model->attn_buffers_.kv_compressed_capacity_rows, capacity);
  for (auto id : {short_request.req_id, long_request.req_id, reference_request.req_id}) slots->Free(id);
}
#endif

#ifndef ENABLE_KUNLUN
// With CP enabled but no context rows for this step (the decoder's late-layer tail), Forward takes the
// non-CP branch while decode TP is still on: the context rows run at the full head width and the decode
// rows at 1/decode_tp of it, in one batch. Both CP peers hold the same batch here, so each one computes
// its own head/group shard and the wo_b partial products are summed across the peers.
TEST_F(Dsv41MqaTest, ForwardDecodeTpMixedStepMatchesCpuReference) {
  const char* rank_env = std::getenv("KLLM_DSV41_TEST_CP_RANK");
  if (rank_env == nullptr) {
    int device_count = 0;
    GetDeviceCount(&device_count);
    if (device_count < 2) GTEST_SKIP() << "decode TP test requires two visible devices";
    RunCpTestRanks();
    return;
  }
  const int rank = std::stoi(rank_env);
  ASSERT_GE(rank, 0);
  ASSERT_LT(rank, 2);
  SetDevice(rank);
#ifndef ENABLE_KUNLUN
  // Serving's allocator configuration (see run_pcp4_qps.sh): without it both all-reduce layers
  // synchronize their stream after every call, which would also disable the TRT route checked below.
  setenv("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync", 1);
#endif
  InitWithRatio(0, kCompressorStateType, /*cp_size=*/2);
  ASSERT_FALSE(HasFatalFailure());
  const char* uid_path = std::getenv("KLLM_DSV41_TEST_CP_UIDS");
  ASSERT_NE(uid_path, nullptr);
#ifdef ENABLE_KUNLUN
  std::array<BKCLUniqueId, 4> ids;
#else
  std::array<ncclUniqueId, 1> ids;
#endif
  std::ifstream file(uid_path, std::ios::binary);
  ASSERT_TRUE(file.read(reinterpret_cast<char*>(&ids), sizeof(ids)));
#ifdef ENABLE_KUNLUN
  context->device->ext->InitBkclParam(ids[0], {ids[1]}, {ids[2], ids[3]}, /*attn_tp_size=*/1, /*cp_size=*/2);
#else
  context->device->ext->InitNcclParam(ids[0], /*attn_tp_size=*/1, /*cp_size=*/2);
#endif
  auto cp = std::make_shared<CpCommunicator>(runtime_config, context);
  cp->Reserve(2, runtime_config.max_step_token_num, 8 * 512);
  auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
  weight->Init(0, /*zero_query=*/true, /*int8_queries=*/false, /*tp_size=*/1, /*decode_tp=*/2);
  auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
  auto inflight = std::make_shared<InflightResourceManager>();
  auto slots = std::make_shared<CompressorSlotResource>();
  slots->Init(runtime_config);
  inflight->RegisterResource("compressor_slot", slots);
  model->SetInflightResourceManager(inflight.get());
#ifndef ENABLE_KUNLUN
  ASSERT_TRUE(model->forwarding_context_->GetModelInput()
                  ->shared_attention_meta->GetMqaV41()
                  ->ResolveSwaBasePointers(swa_pool_.GetPtr<void>(), 4)
                  .OK());
  // P0-1b: tp == cp == 2 with attn_tp == 1, so cp_comm and the TP group are the same two ranks in the
  // same order -- the topology the TRT reduction may serve. This fixture never runs the engine's IPC
  // bootstrap (InitCustomCommunication), so the TRT workspaces have no peer pointers: the guard has to
  // refuse them, and the in-place NCCL fallback still has to be numerically exact. The TRT route
  // itself is exercised by the serving runs (temperature=0 consistency + PCP4 QPS gate).
  {
    auto communicator = model->forwarding_context_->GetModelCommunicator();
    ASSERT_NE(communicator, nullptr);
    const auto& decode_cp_comm = context->device->ext->GetNCCLParam().cp_comm;
    constexpr size_t kRows = 3;
    constexpr size_t kWidth = 512;
    Tensor values(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kRows, kWidth});
    std::vector<c10::BFloat16> per_rank(kRows * kWidth);
    for (size_t i = 0; i < per_rank.size(); ++i) {
      // Exactly representable in bf16, so the sum must be bit-exact.
      per_rank[i] = static_cast<c10::BFloat16>((rank + 1) * 0.5f + 0.25f * (i % 4));
    }
    Memcpy(values.GetPtr<void>(), per_rank.data(), values.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    Stream& stream = context->device->GetPrimaryComputeStream();
    StreamSynchronize(stream);
    EXPECT_FALSE(communicator->CanReuseTrtReduceForCpSum(decode_cp_comm, values))
        << "rank " << rank << ": the TRT reduction needs IPC-exchanged peer workspaces";
    ASSERT_TRUE(communicator->ReduceCpSum(values, decode_cp_comm, stream).OK());
    StreamSynchronize(stream);
    std::vector<c10::BFloat16> summed(kRows * kWidth);
    Memcpy(summed.data(), values.GetPtr<void>(), values.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    for (size_t i = 0; i < summed.size(); ++i) {
      // Rank 0 contributes 0.5 + 0.25 * (i % 4), rank 1 contributes 1.0 + 0.25 * (i % 4).
      ASSERT_FLOAT_EQ(static_cast<float>(summed[i]), 1.5f + 0.5f * static_cast<float>(i % 4))
          << "rank " << rank << " element " << i;
    }
  }
#endif
  // Uniform attention over the cached KV (Q=0, sink=0), so the expected value of a row at position p is
  // the sum of the normalized KV values of positions [0, p] divided by (p + 2).
  auto check_output = [&](const std::vector<float>& output, const std::vector<int>& positions) {
    ASSERT_EQ(output.size(), positions.size() * 512);
    double dot = 0.0;
    double lhs_norm = 0.0;
    double rhs_norm = 0.0;
    for (size_t row = 0; row < positions.size(); ++row) {
      const int position = positions[row];
      std::vector<float> expected(64, 0.0f);
      for (int p = 0; p <= position; ++p) {
        float squares = 0.0f;
        for (size_t d = 0; d < 512; ++d) {
          const float x = static_cast<float>(HiddenValue(p, d));
          squares += x * x;
        }
        const float inv_rms = 1.0f / std::sqrt(squares / 512 + model_config->layernorm_eps);
        for (size_t d = 0; d < expected.size(); ++d)
          expected[d] += static_cast<float>(HiddenValue(p, d)) * inv_rms / (position + 2);
      }
      for (size_t d = 0; d < 512; ++d) {
        const float actual = output[row * 512 + d];
        EXPECT_NEAR(actual, expected[d % 64], 0.03f + 0.05f * std::fabs(expected[d % 64]))
            << "rank " << rank << " position " << position << " channel " << d;
        dot += static_cast<double>(actual) * expected[d % 64];
        lhs_norm += static_cast<double>(actual) * actual;
        rhs_norm += static_cast<double>(expected[d % 64]) * expected[d % 64];
      }
    }
    ASSERT_GT(lhs_norm, 0.0);
    ASSERT_GT(rhs_norm, 0.0);
    // The test cache stores fp8_e4m3/DS-MLA, so the reference can only match to the quantization
    // error of the cached KV; a wrong head/group shard is off by orders of magnitude more.
    const double cos = dot / std::sqrt(lhs_norm * rhs_norm);
    EXPECT_GE(cos, 0.999) << "rank " << rank << " cos " << cos;
  };

  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  // The decode request builds its own cache first, so its later single-token step is a real decode.
  std::vector<int> decode_tokens = {233, 1681};
  auto decode_request = MakeRequest(decode_tokens, tasks, slice);
  slots->Alloc(decode_request.req_id);
  std::vector<float> output;
  ASSERT_TRUE(model->Run({decode_request}, output, cp, /*cp_collective_active=*/false).OK());
  // The steps below -- a pure decode step and then a mixed prefill+decode step -- all run the P0-1a
  // in-place bypass (tp == cp == 2, attn_tp == 1, single attention-DP group).
  EXPECT_TRUE(model->CanBypassAttnTpAllReduce());
  check_output(output, {0, 1});

  // One three-token context request plus one single-token decode request: dp_context_tokens = 3 and
  // dp_decode_tokens = 1 in the same batch, which is the only shape that reaches Forward's mixed
  // decode-TP output path.
  std::vector<int> context_tokens = {42, 17, 99};
  auto context_request = MakeRequest(context_tokens, tasks, slice);
  slots->Alloc(context_request.req_id);
  decode_request.kv_cached_token_num = decode_tokens.size();
  decode_request.forwarding_tokens->push_back(321);
  ASSERT_TRUE(model->Run({context_request, decode_request}, output, cp, /*cp_collective_active=*/false).OK());
  const auto& input = *model->forwarding_context_->GetModelInput();
  EXPECT_EQ(input.dp_context_tokens, 3u);
  EXPECT_EQ(input.dp_decode_tokens, 1u);
  check_output(output, {0, 1, 2, 2});
  slots->Free(context_request.req_id);
  slots->Free(decode_request.req_id);
}
#endif  // ENABLE_KUNLUN

TEST_F(Dsv41MqaTest, SingleTokenSwaMatchesCpuReference) {
  InitWithRatio(0);
  ASSERT_FALSE(HasFatalFailure());
  auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
  weight->Init(0, /*zero_query=*/true);
  auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
  ASSERT_TRUE(ResolveSwaPool(*model).OK());
  auto inflight = std::make_shared<InflightResourceManager>();
  auto slots = std::make_shared<CompressorSlotResource>();
  slots->Init(runtime_config);
  inflight->RegisterResource("compressor_slot", slots);
  model->SetInflightResourceManager(inflight.get());
  std::vector<int> tokens = {233};
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  auto request = MakeRequest(tokens, tasks, slice);
  slots->Alloc(request.req_id);
  std::vector<float> output;
  ASSERT_TRUE(model->Run({request}, output).OK());
  ASSERT_EQ(output.size(), 512u);

  // Identity KV projection followed by RMSNorm. At position zero RoPE is identity;
  // Q=0 and sink=0 give equal logits, so the only value receives probability 1/2.
  float squares = 0.0f;
  for (size_t d = 0; d < 512; ++d) {
    const float x = static_cast<float>(HiddenValue(0, d));
    squares += x * x;
  }
  const float inv_rms = 1.0f / std::sqrt(squares / 512 + model_config->layernorm_eps);
  for (size_t d = 0; d < output.size(); ++d) {
    const float expected = 0.5f * static_cast<float>(HiddenValue(0, d % 64)) * inv_rms;
    // The CUDA cache stores FP8 and Kunlun stores XB; include their quantization error.
    EXPECT_NEAR(output[d], expected, 0.03f + 0.05f * std::fabs(expected)) << "channel " << d;
  }
  slots->Free(request.req_id);
}

#ifdef ENABLE_CUDA
// A non-null communicator switches the output path to the attention-DP reduce buffer: this rank
// writes its own row range and clears every row owned by another DP group before the full-TP
// all-reduce. Cover both the leading and trailing zero-fill branches.
TEST_F(Dsv41MqaTest, ForwardZeroPadsAttentionDpRowsOutsideOwnGroup) {
  InitWithRatio(0);
  ASSERT_FALSE(HasFatalFailure());
  auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
  weight->Init(0);
  auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
  ASSERT_TRUE(ResolveSwaPool(*model).OK());
  auto inflight = std::make_shared<InflightResourceManager>();
  auto slots = std::make_shared<CompressorSlotResource>();
  slots->Init(runtime_config);
  inflight->RegisterResource("compressor_slot", slots);
  model->SetInflightResourceManager(inflight.get());
  // TP=1 in this fixture, so the communicator is only used as the ADP-path predicate. The
  // constructor skips the custom/TRT layers when tp_size == 1.
  Tensor comm_input(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {4, 512});
  model->forwarding_context_->GetModelCommunicator() =
      std::make_shared<ModelCommunicator>(&comm_input, 0, runtime_config, context);
  // cp_size == 1 in this fixture, so the ATTN_TP bypass must stay off and the DP zero-fill path runs.
  EXPECT_FALSE(model->CanBypassAttnTpAllReduce());

  std::vector<int> tokens = {233, 1681, 321, 42};
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  auto req = MakeRequest(tokens, tasks, slice);
  slots->Alloc(req.req_id);
  std::vector<float> output;

  auto run_and_check_zero_pad = [&](size_t group_id, std::vector<int> offsets, size_t dp_ctx_tokens, size_t own_begin,
                                    size_t own_end) {
    {
      CREATE_BUFFER_SCOPE(reduce, model->forwarding_context_->buffers_->shared_buffer);
      Stream& stream = context->device->GetPrimaryComputeStream();
      MemsetAsync(reduce[0].GetPtr<void>(), 0x3f, 4u * 512u * sizeof(uint16_t), stream);
      StreamSynchronize(stream);
    }
    ASSERT_TRUE(model
                    ->Run({req}, output, /*cp=*/nullptr, /*cp_collective_active=*/false,
                          [&](ModelInput& input) {
                            input.attn_dp_group_id_ = group_id;
                            input.attn_dp_group_offsets_ = offsets;
                            input.dp_context_tokens = dp_ctx_tokens;
                          })
                    .OK());
    CREATE_BUFFER_SCOPE(reduce, model->forwarding_context_->buffers_->shared_buffer);
    std::vector<uint16_t> raw(4u * 512u, 0xffffu);
    Memcpy(raw.data(), reduce[0].GetPtr<void>(), raw.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
    for (size_t row = 0; row < 4; ++row) {
      if (row >= own_begin && row < own_end) continue;
      for (size_t col = 0; col < 512; ++col) {
        ASSERT_EQ(raw[row * 512 + col], 0u) << "group=" << group_id << " row=" << row << " col=" << col;
      }
    }
  };

  // Group 1 owns [2, 4): leading rows [0, 2) must be cleared.
  run_and_check_zero_pad(1, {0, 2}, 2, 2, 4);
  // Group 0 owns [0, 2): trailing rows [2, 4) must be cleared.
  run_and_check_zero_pad(0, {0, 2}, 2, 0, 2);
  // Middle group 1 owns [1, 3): both leading [0, 1) and trailing [3, 4) must be cleared.
  run_and_check_zero_pad(1, {0, 1, 3}, 2, 1, 3);
  // Idle group (dp_total_tokens == 0): entire buffer [0, 4) must be cleared.
  run_and_check_zero_pad(0, {0, 2}, 0, 0, 0);

  slots->Free(req.req_id);
}

// Enabling the bounded-replay path makes ParseFromRequests hand the whole request list to the
// attention-meta creator, which skips short single-DP prompts (all rows fit in the SWA window)
// and builds the tail metadata once a prompt exceeds the window.
TEST_F(Dsv41MqaTest, LateLayerTailMetadataBuildsUnderBoundedReplay) {
  InitWithRatio(0, kCompressorStateType, /*cp_size=*/1, /*bounded_replay=*/true, /*max_tokens=*/256);
  ASSERT_FALSE(HasFatalFailure());
  auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
  weight->Init(0);
  auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
  ASSERT_TRUE(ResolveSwaPool(*model).OK());
  auto inflight = std::make_shared<InflightResourceManager>();
  auto slots = std::make_shared<CompressorSlotResource>();
  slots->Init(runtime_config);
  inflight->RegisterResource("compressor_slot", slots);
  model->SetInflightResourceManager(inflight.get());
  std::vector<int> short_tokens = {233, 1681, 321, 42};
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  auto short_request = MakeRequest(short_tokens, tasks, slice);
  slots->Alloc(short_request.req_id);
  std::vector<float> output;
  ASSERT_TRUE(model->Run({short_request}, output).OK());
  auto& tail =
      static_cast<DeepSeekV41SharedAttentionMeta&>(*model->forwarding_context_->GetModelInput()->shared_attention_meta)
          .late_layer_tail;
  ASSERT_NE(tail, nullptr);
  EXPECT_FALSE(tail->prepared);
  slots->Free(short_request.req_id);

  std::vector<int> long_tokens(130, 42);
  auto long_request = MakeRequest(long_tokens, tasks, slice);
  slots->Alloc(long_request.req_id);
  ASSERT_TRUE(model->Run({long_request}, output).OK());
  EXPECT_TRUE(tail->prepared);
  EXPECT_FALSE(tail->shared->mqa_v41.NeedsSwaBasePointers());
  EXPECT_EQ(tail->full_tokens, long_tokens.size());
  EXPECT_EQ(tail->layout.total_tail_tokens, kDsv41SwaSize);
  slots->Free(long_request.req_id);
}

// Attention-DP allocates a private per-rank reduce buffer while plain TP keeps reusing the
// multicast/IPC shared_buffer. Cover the allocation branch that ADP-disabled serving skips.
TEST_F(Dsv41MqaTest, ForwardingBuffersAllocateDpReduceBuffer) {
  InitWithRatio(2);
  ASSERT_FALSE(HasFatalFailure());
  runtime_config.parallel_basic_config.tensor_parallel_size = 2;
  runtime_config.parallel_basic_config.attn_data_parallel_size = 2;
  runtime_config.parallel_basic_config.attn_tensor_parallel_size = 1;
  runtime_config.max_step_token_num = 64;
  runtime_config.max_batch_size = 4;
  BufferManager buffer_mgr;
  ForwardingBuffers buffers;
  buffers.Init(context, 0, runtime_config, &buffer_mgr);
  ASSERT_NE(buffers.dp_reduce_buffer, nullptr);
  const auto& tensors = buffers.dp_reduce_buffer->GetTensors();
  ASSERT_EQ(tensors.size(), 1u);
  EXPECT_EQ(tensors[0].GetElementNumber(), (64u + 2u) * 512u);
  EXPECT_NE(buffers.shared_buffer, nullptr);
  EXPECT_NE(buffers.hidden_buffer_0, nullptr);
}

// Non-V4.1 models do not consume dp_reduce_buffer and must not pay its device allocation under ADP.
TEST_F(Dsv41MqaTest, ForwardingBuffersSkipDpReduceBufferForNonV41Models) {
  InitWithRatio(2);
  ASSERT_FALSE(HasFatalFailure());
  model_config->dsv41_attn = nullptr;
  runtime_config.parallel_basic_config.tensor_parallel_size = 2;
  runtime_config.parallel_basic_config.attn_data_parallel_size = 2;
  runtime_config.parallel_basic_config.attn_tensor_parallel_size = 1;
  runtime_config.max_step_token_num = 64;
  runtime_config.max_batch_size = 4;
  BufferManager buffer_mgr;
  ForwardingBuffers buffers;
  buffers.Init(context, 0, runtime_config, &buffer_mgr);
  EXPECT_EQ(buffers.dp_reduce_buffer, nullptr);
}
#endif

// ── P0-1a: the attn_tp == 1 bypass decision ─────────────────────────────────
// Boundary cases of the pure decision core. The runtime wrapper only adds the context lookups; the CP
// fixtures above cover it end to end through Dsv41MqaTestModel::CanBypassAttnTpAllReduce.
TEST(Dsv41MqaAttnTpBypassTest, RejectsEveryNonMatchingTopology) {
  constexpr size_t kHidden = 5120;
  constexpr size_t kQStride = 8192;  // DSv4.1 PCP4: full local heads at head_dim 128 (excerpt)
  // PCP4 (tp == cp == 4, attn_tp == 1, a single attention-DP group): the shape P0-1a targets.
  EXPECT_TRUE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(4, 1, 1, 32, kHidden, kQStride));
  // cp_size == 1: no CP staging of the attention output, nothing to bypass.
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(1, 1, 1, 32, kHidden, kQStride));
  // attn_tp > 1: the ATTN_TP collective really sums other ranks' head/output shards.
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(4, 2, 1, 32, kHidden, kQStride));
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(4, 4, 1, 32, kHidden, kQStride));
  // Attention-DP routing groups (add-card CP): a group owns only a sub-range of the batch, so the
  // outer all-reduce still has to scatter and the other groups' rows still have to be zeroed.
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(4, 1, 2, 32, kHidden, kQStride));
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(4, 1, 4, 32, kHidden, kQStride));
  // An empty group has no rows to place; keep the historical shape bookkeeping on that edge.
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(4, 1, 1, 0, kHidden, kQStride));
}

TEST(Dsv41MqaAttnTpBypassTest, RequiresTrunkToFitInsideOneAttentionRow) {
  // In-place safety: the trunk row must fit inside one q_stride-wide attention row. The boundary is
  // inclusive -- at hidden == q_stride a mixed step's prefill output ends exactly where attn_output's
  // decode region starts, so it still cannot clobber it.
  EXPECT_TRUE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(4, 1, 1, 8, 5120, 8192));
  EXPECT_TRUE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(4, 1, 1, 8, 8192, 8192));
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(4, 1, 1, 8, 8193, 8192));
}

}  // namespace
}  // namespace ksana_llm
