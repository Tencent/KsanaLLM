/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "cache_manager/prefix_cache_manager.h"
#include "configure/context.h"
#ifdef ENABLE_CUDA
#  include "device/nvidia/cuda_utils.h"
#  include "device/nvidia/nccl_utils.h"
#endif
#include "executor/inflight_resource.h"
#include "helpers/block_cache_layout_helper.h"
#include "helpers/model_test_helper.h"
#include "models/glm5_next/attention_meta/glm5_next_attention_meta.h"
#ifdef ENABLE_CUDA
#  include "kernels/nvidia/triton_wrapper.h"
#endif
#include "models/base/base_weight.h"
#include "models/common/common_model.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#include "models/glm5_next/attention_meta/glm5_next_attention_meta_creator.h"
#include "models/glm5_next/glm5_next_config.h"
#include "modules/attention/sparse_mla_indexer.h"
#include "tests/test.h"
#include "utils/attention_backend/attention_backend_manager.h"
#include "utils/memory_allocator.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

constexpr uint32_t kIndexTopk = 2048;
constexpr uint32_t kIndexKpool = 4;
constexpr size_t kQLoraRank = 1536;
constexpr size_t kPrefillTokens = 8;  // exactly two complete pools, no tail remainder
// topk_indices width: align64(index_topk + index_kpool - 1), same as MlaBuffers.
constexpr size_t kTopkCols = (kIndexTopk + kIndexKpool - 1 + 63) / 64 * 64;
constexpr uint32_t kCandidateGroup = 8;          // candidate_block_size (the only supported value)
constexpr uint32_t kCandidateTopkBlocks = 2048;  // level-one top-k blocks (the only supported value)
// 17 tokens: ceil(17 / 8) = 3 candidate blocks, all inside one 64-token kv block.
constexpr size_t kHierPrefillTokens = 17;

bfloat16 MakePseudoBf16(size_t index) {
  return static_cast<bfloat16>(1.0f / (index % 97 * 0.1f + 1.0f) * ((index % 7) % 2 ? -1.0f : 1.0f));
}

// Short-sequence check (seq_len <= topk): the topk kernels' naive path emits
// every visible position in order, -1 padded, page-transformed as
// (block_id << 6) | col.
void ExpectOrderedTopkRows(const std::vector<int32_t>& out, size_t cols, const std::vector<int32_t>& seq_lens,
                           int32_t block_id) {
  for (size_t r = 0; r < seq_lens.size(); ++r) {
    const int32_t* row = out.data() + r * cols;
    const int32_t valid = std::min(seq_lens[r], static_cast<int32_t>(cols));
    for (int32_t c = 0; c < static_cast<int32_t>(cols); ++c) {
      EXPECT_EQ(row[c], c < valid ? ((block_id << 6) | c) : -1) << "row " << r << " col " << c;
    }
  }
}

// The kpool AOT cubins live in per-job subdirectories of the triton kernel dir.
#ifdef ENABLE_CUDA
bool HasKpoolArtifacts(size_t max_decode_tokens) {
  const std::string kernels_dir = Singleton<TritonWrapper>::GetInstance()->GetKernelsDir();
  auto has_stem = [&](const std::string& stem) {
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(kernels_dir, ec)) {
      if (entry.is_directory() && std::filesystem::is_regular_file(entry.path() / (stem + ".cubin"))) {
        return true;
      }
    }
    return false;
  };
  const std::string tail = std::to_string(kIndexKpool - 1 + max_decode_tokens);
  for (size_t n = 2; n <= max_decode_tokens; ++n) {
    if (!has_stem("_kpool_write_tail_and_maybe_compress_kernel_N_" + std::to_string(n) + "_PS_4_TS_" + tail +
                  "_SPP_64_HD_128_RS_1"))
      return false;
  }
  return has_stem("_kpool_assemble_softmax_rotate_write_cache_kernel_PS_4_TS_" + tail +
                  "_SPP_64_HD_128_PT_0_RS_1_HWM_0") &&
         has_stem("_scatter_kpool_tail_updates_kernel_PS_4_TS_" + tail + "_HD_128") &&
         has_stem("_kpool_decode_update_and_maybe_write_cache_kernel_PS_4_TS_" + tail +
                  "_SPP_64_PGS_64_HD_128_PT_0_RS_1");
}

// The hierarchical (DSV-4.1) candidate-filter AOT cubins, burned with
// candidate_block_size=8 / candidate_topk_blocks=2048.
bool HasHierarchicalArtifacts() {
  const std::string kernels_dir = Singleton<TritonWrapper>::GetInstance()->GetKernelsDir();
  auto has_stem = [&](const std::string& stem) {
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(kernels_dir, ec)) {
      if (entry.is_directory() && std::filesystem::is_regular_file(entry.path() / (stem + ".cubin"))) {
        return true;
      }
    }
    return false;
  };
  return has_stem("_candidate_scores_kernel_G_8_LD_f32_LI_i32") && has_stem("_candidate_flags_kernel_G_8_K_2048") &&
         has_stem("_mask_candidates_kernel_G_8_LD_f32_LI_i32");
}

// Source-mode check: each row publishes candidate blocks 0..ceil(seq_len /
// group)-1 in order, -1 padded (short-sequence naive topk over block scores).
void ExpectPublishedCandidateBlocks(const std::vector<int32_t>& out, size_t topk_blocks,
                                    const std::vector<int32_t>& seq_lens, uint32_t group) {
  for (size_t r = 0; r < seq_lens.size(); ++r) {
    const int32_t* row = out.data() + r * topk_blocks;
    const int32_t blocks = DivRoundUp(seq_lens[r], static_cast<int32_t>(group));
    for (int32_t c = 0; c < static_cast<int32_t>(topk_blocks); ++c) {
      EXPECT_EQ(row[c], c < blocks ? c : -1) << "candidate row " << r << " col " << c;
    }
  }
}
#endif  // ENABLE_CUDA

}  // namespace

class SparseMlaIndexerTestModel : public CommonModel {
 public:
  using CommonModel::base_model_config_;
  using CommonModel::context_;
  using CommonModel::forwarding_context_;

  std::unique_ptr<SparseMlaIndexer> indexer_;
  size_t layer_idx_;

  SparseMlaIndexerTestModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                            std::shared_ptr<BaseWeight> base_weight,
                            std::shared_ptr<BaseModelCacheLayout> block_cache_layout, size_t layer_idx = 0)
      : CommonModel(runtime_config, rank, context), layer_idx_(layer_idx) {
    ModelRunConfig model_run_config;
    model_run_config.position_encoding = PositionEncoding::NO_ROPE;  // GLM-5-next pure-nope MLA
    CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
  }

  std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config) override {
    return std::make_unique<Glm5NextAttentionMetaCreator>(config);
  }

  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override {
    model_creation_config.attn_config.idx = creation_context.pipeline_config.ComputeLocalLayerIdx(
        layer_idx_, static_cast<int>(base_model_config_->num_layer));
    indexer_ = std::make_unique<SparseMlaIndexer>(layer_idx_, creation_context, model_creation_config);
    return Status();
  }

  Status LayerForward(ForwardingContext& /*forwarding_context*/, const RunMode /*run_mode*/ = RunMode::kMain) override {
    return Status();
  }

  // Runs one indexer forward step and checks the kpool topk_indices: for short
  // sequences (seq_len <= index_topk) each row keeps exactly seq_len valid
  // entries mapped through the request's physical block table, and -1 elsewhere.
  Status RunIndexer(const std::vector<ForwardRequest>& forward_reqs, const bool context_use_dsa, const int32_t block_id,
                    RunMode mode = RunMode::kMain) {
    auto& mi = *forwarding_context_->GetModelInput();
    mi.ParseFromRequests(forward_reqs, mode);
    // The attention meta builders upload tensors on the H2D stream.
    StreamSynchronize(context_->device->GetH2DStream());

    // forward_shape[7]/[11] carry batch size / prefix tokens into the flash indexer layer.
    auto& attn_ctx = forwarding_context_->GetAttentionForwardContext();
    attn_ctx.forward_shape.shape = {mi.multi_token_request_num,
                                    mi.multi_token_request_max_tokens,
                                    mi.context_kv_cache_block_num,
                                    mi.single_token_request_num,
                                    mi.single_token_request_max_tokens,
                                    mi.decode_kv_cache_block_num,
                                    mi.dp_max_forwarding_tokens,
                                    mi.dp_multi_token_request_num,
                                    mi.dp_multi_token_request_max_tokens,
                                    mi.dp_single_token_request_num,
                                    mi.dp_single_token_request_max_tokens,
                                    mi.dp_total_prefix_len,
                                    mi.dp_decode_tokens,
                                    mi.dp_max_prefix_per_req};

    const size_t total_tokens = mi.input_ids.shape[0];
    const size_t hidden_units = base_model_config_->hidden_units;

    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context_->buffers_->hidden_buffer_0);
    Tensor& x = hidden_buffer_tensors_0[0];
    x.shape = {total_tokens, hidden_units};
    x.dtype = base_model_config_->weight_data_type;
    std::vector<bfloat16> x_host(x.GetElementNumber());
    size_t row = 0;
    for (const auto& req : forward_reqs) {
      const size_t prefix = req.forwarding_tokens->size() - req.GetInputIdsLength();
      for (size_t t = 0; t < req.GetInputIdsLength(); ++t, ++row) {
        for (size_t d = 0; d < hidden_units; ++d)
          x_host[row * hidden_units + d] =
              MakePseudoBf16((prefix + t) * hidden_units + d + req.forwarding_tokens->at(prefix + t));
      }
    }
    Memcpy(x.GetPtr<void>(), x_host.data(), x.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);

    Tensor qr(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {total_tokens, kQLoraRank});
    std::vector<bfloat16> qr_host(qr.GetElementNumber());
    for (size_t i = 0; i < qr_host.size(); ++i) {
      qr_host[i] = MakePseudoBf16(i + 12345);
    }
    Memcpy(qr.GetPtr<void>(), qr_host.data(), qr.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);

    CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context_->buffers_->shared_buffer);
    Tensor topk_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {total_tokens, kTopkCols});

#ifdef ENABLE_CUDA
    // Per-token raw sequence lengths, mirroring the kpool seq_lens meta.
    std::vector<int32_t> seq_lens;
    std::vector<const ForwardRequest*> row_requests;
    for (const auto& req : forward_reqs) {
      const int32_t prefix = static_cast<int32_t>(req.forwarding_tokens->size() - req.GetInputIdsLength());
      for (size_t i = 1; i <= req.GetInputIdsLength(); ++i) {
        seq_lens.push_back(prefix + static_cast<int32_t>(i));
        row_requests.push_back(&req);
      }
    }

    const Status status =
        indexer_->Forward(x, qr, reduce_buffer_tensors[0], context_use_dsa, topk_indices, *forwarding_context_);
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    EXPECT_TRUE(status.OK()) << status.GetMessage();
    EXPECT_EQ(topk_indices.shape, (std::vector<size_t>{total_tokens, kTopkCols}));

    std::vector<int32_t> out(topk_indices.GetElementNumber());
    Memcpy(out.data(), topk_indices.GetPtr<void>(), out.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(seq_lens.size(), total_tokens);
    for (size_t r = 0; r < total_tokens; ++r) {
      const int32_t* row = out.data() + r * kTopkCols;
      if (seq_lens[r] > static_cast<int32_t>(kIndexTopk)) {
        size_t visible = 0;
        const auto& blocks = row_requests[r]->atb_kv_cache_base_blk_ids;
        for (size_t c = 0; c < kTopkCols; ++c) {
          if (row[c] == -1) continue;
          KLLM_CHECK_WITH_INFO(row[c] >= 0, "Invalid negative TopK index");
          auto block = std::find(blocks.begin(), blocks.end(), row[c] >> 6);
          KLLM_CHECK_WITH_INFO(block != blocks.end(), "TopK returned another request's block");
          const size_t logical = std::distance(blocks.begin(), block) * 64 + (row[c] & 63);
          EXPECT_LT(logical, seq_lens[r]) << "future/rejected token visible at row " << r;
          ++visible;
        }
        EXPECT_GT(visible, 0u);
        continue;
      }
      const int32_t valid = std::min(seq_lens[r], static_cast<int32_t>(kTopkCols));
      const auto& blocks = row_requests[r]->atb_kv_cache_base_blk_ids;
      std::vector<int32_t> expected(kTopkCols, -1);
      for (int32_t c = 0; c < valid; ++c) {
        KLLM_CHECK_WITH_INFO(static_cast<size_t>(c / 64) < blocks.size(), "Short TopK block table is incomplete");
        expected[c] = (blocks[c / 64] << 6) | (c & 63);
      }
      EXPECT_EQ(std::vector<int32_t>(row, row + kTopkCols), expected) << "row " << r;
    }
    return status;
#else
    // Non-CUDA backends (e.g. Kunlun XPU): the flash/paged indexer layers are
    // stubs whose Forward KLLM_THROWs. Keep coverage of the portable prefix
    // (attention meta build + the wk/weights_proj/wq_b/gate linears) up to the
    // stub, then skip: the kpool topk verification needs the CUDA triton kernels.
    (void)block_id;
    try {
      indexer_->Forward(x, qr, reduce_buffer_tensors[0], context_use_dsa, topk_indices, *forwarding_context_);
    } catch (const std::exception& e) {
      const std::string skip_reason =
          "SparseMlaIndexer forward not supported on this backend: " + std::string(e.what());
      GTEST_MESSAGE_(skip_reason.c_str(), ::testing::TestPartResult::kSkip);
    }
    return Status();
#endif
  }
};

class SparseMlaIndexerWeight : public BaseWeight {
 public:
  SparseMlaIndexerWeight(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config, int rank,
                         std::shared_ptr<Context> context)
      : BaseWeight(runtime_config, rank, context) {}
  ~SparseMlaIndexerWeight() override = default;

  Tensor GetModelWeights(const std::string& weight_name) override {
    if (weights_map_.count(weight_name)) {
      return weights_map_[weight_name];
    }
    return Tensor();
  }

  // Indexer weights for one layer. Linear weight layout follows each backend's
  // MatMulLayer convention: CUDA consumes [K, N] = [in, out] (the loader
  // permutes the HF checkpoint); Kunlun keeps the HF [N, K] = [out, in]
  // layout with w_trans=true (fc_use_transb_layout_).
  void AddIndexerWeights(const BaseModelConfig& cfg, const int layer_idx) {
    const size_t hidden = cfg.hidden_units;
    const size_t heads = cfg.dsa->index_n_heads;
    const size_t head_dim = cfg.dsa->index_head_dim;
    const std::string p = "model.layers." + std::to_string(layer_idx) + ".self_attn.indexer";

#ifdef ENABLE_KUNLUN
    AddBf16(p + ".wq_b.weight", {heads * head_dim, kQLoraRank});
    AddBf16(p + ".wk.weight", {head_dim, hidden});
    AddBf16(p + ".weights_proj.weight", {heads, hidden});
    if (cfg.dsa->index_kpool > 1) {
      AddBf16(p + ".index_kpool_compress_gate", {head_dim, hidden});
    }
#else
    AddBf16(p + ".wq_b.weight", {kQLoraRank, heads * head_dim});
    AddBf16(p + ".wk.weight", {hidden, head_dim});
    AddBf16(p + ".weights_proj.weight", {hidden, heads});
    if (cfg.dsa->index_kpool > 1) {
      AddBf16(p + ".index_kpool_compress_gate", {hidden, head_dim});
    }
#endif
    AddBf16(p + ".k_norm.weight", {head_dim});
    AddBf16(p + ".k_norm.bias", {head_dim});
    // index_kpool > 1 extras: gate projection (no ".weight" suffix) + fp32 APE table.
    if (cfg.dsa->index_kpool > 1) {
      AddFp32(p + ".index_kpool_compress_ape", {kIndexKpool, head_dim});
    }
  }

 private:
  void AddBf16(const std::string& name, const std::vector<size_t>& shape) {
    Tensor tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, shape);
    std::vector<bfloat16> host(tensor.GetElementNumber());
    for (size_t i = 0; i < host.size(); ++i) {
      host[i] = MakePseudoBf16(i);
    }
    Memcpy(tensor.GetPtr<void>(), host.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    weights_map_.emplace(name, tensor);
  }

  void AddFp32(const std::string& name, const std::vector<size_t>& shape) {
    Tensor tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, shape);
    std::vector<float> host(tensor.GetElementNumber());
    for (size_t i = 0; i < host.size(); ++i) {
      host[i] = 0.01f * static_cast<float>(i % 7);
    }
    Memcpy(tensor.GetPtr<void>(), host.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    weights_map_.emplace(name, tensor);
  }
};

class SparseMlaIndexerTest : public testing::Test {
 protected:
  virtual size_t GetTestMaxSeqLen() const { return 128; }
  virtual size_t GetTestBlockCount() const { return 16; }
  void SetUp() override {
    const size_t mtp_steps = 5;
#ifdef ENABLE_CUDA
    int device = 0;
    int major = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 9) {
      GTEST_SKIP() << "kpool indexer requires SM90 (DeepGEMM + AOT cubins)";
    }
    ASSERT_TRUE(HasKpoolArtifacts(mtp_steps + 1)) << "Required kpool AOT artifacts not found";
#endif

    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../examples/ksana_llm_deepseekv2.yaml";
    const std::string config_path = std::filesystem::absolute(config_path_relate).string();

    AttentionBackendManager::GetInstance()->Initialize();
    const auto& env = Singleton<Environment>::GetInstance();
    context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(1, 1, 1, env));
    context->global->InitDistributedConfig();

    context->device = std::make_shared<DeviceContext>(1);
#ifdef ENABLE_CUDA
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context->device->ext->InitNcclParam(nccl_uid);
#endif

    env->ParseConfig(config_path, std::filesystem::absolute(config_path_relate.parent_path() / "deepseekv2").string());
    // deepseekv2 parses into a DeepSeekV3Config; rebuild as Glm5NextConfig so the
    // kimi_linear pointer (hybrid KDA/DSA model) is bound to its value member.
    model_config = std::make_shared<Glm5NextConfig>();
    CopyDeepSeekV3ConfigFields(*std::static_pointer_cast<DeepSeekV3Config>(env->GetBaseModelConfig()),
                               *static_cast<DeepSeekV3Config*>(model_config.get()));
    model_config->moe = &model_config->moe_config;
    model_config->mla = &model_config->mla_config;
    model_config->dsa = &model_config->dsa_config;
    model_config->kimi_linear = &model_config->kimi_linear_config;
    model_config->quant = nullptr;
    InitPipelineConfigForTest(env, *model_config, /*enable_mtp=*/false);

    // GLM-5-next style hybrid: layer 0 is the full-attention DSA kpool layer under
    // test; layer 1 is a KDA layer (1-based id 2) so the mamba-state layout is non-empty.
    model_config->num_layer = 2;
    model_config->type = "glm5_next";
    model_config->num_nextn_predict_layers = 1;
    model_config->use_linear_attn = true;
    model_config->weight_data_type = TYPE_BF16;
    model_config->kimi_linear_config.head_dim = 128;
    model_config->kimi_linear_config.short_conv_kernel_size = 4;
    model_config->kimi_linear_config.kda_layers = {2};
    model_config->mla_config.q_lora_rank = kQLoraRank;
    model_config->mla_config.kv_lora_rank = 512;
    model_config->mla_config.qk_nope_head_dim = 128;
    model_config->mla_config.qk_rope_head_dim = 0;  // pure-nope MLA: indexer runs without rope
    model_config->mla_config.v_head_dim = 128;
    model_config->mla_config.mla_use_nope = true;
    model_config->size_per_head = 128;
    model_config->rotary_embedding = 0;
    model_config->dsa_config.index_head_dim = 128;
    model_config->dsa_config.index_n_heads = 32;
    model_config->dsa_config.index_topk = kIndexTopk;
    model_config->dsa_config.indexer_rope_interleave = true;
    model_config->dsa_config.index_kpool = kIndexKpool;  // > 1: enable the k-pool path

    env->SetBaseModelConfig(model_config);

    PipelineConfig forced_pipeline;
    env->GetPipelineConfig(forced_pipeline);
    forced_pipeline.lower_layer_idx = 0;
    forced_pipeline.upper_layer_idx = 1;
    forced_pipeline.lower_nextn_layer_idx = 2;
    forced_pipeline.upper_nextn_layer_idx = 2;
    env->SetPipelineConfig(forced_pipeline);

    // kpool requires 64-token blocks; must be set before the cache layout is built.
    env->GetRuntimeConfig(runtime_config);
    runtime_config.inter_data_type = TYPE_BF16;
    runtime_config.mtp_step_num = mtp_steps;
    env->schedule_config_parser_.batch_scheduler_config_.mtp_step_num = mtp_steps;
    env->schedule_config_parser_.batch_scheduler_config_.max_decode_tokens_per_req = mtp_steps + 1;
    runtime_config.max_batch_size = 4;
    runtime_config.max_seq_len = GetTestMaxSeqLen();
    runtime_config.max_step_token_num = GetTestMaxSeqLen();
    runtime_config.enable_prefix_caching = true;
    runtime_config.attn_backend_config.block_token_num = 64;
    runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
    env->schedule_config_parser_.runtime_config_ = runtime_config;

    block_cache_layout_ = GetTestModelCacheLayout(env);
    env->InitializeBlockManagerConfig(block_cache_layout_);
    BlockManagerConfig block_manager_config;
    env->GetBlockManagerConfig(block_manager_config);
    block_manager_config.block_host_memory_factor = 0;
    block_manager_config.reserved_device_memory_ratio = 0.98;
    block_manager_config.host_allocator_config.blocks_num = 0;
    block_manager_config.device_allocator_config.blocks_num = GetTestBlockCount();
    env->SetBlockManagerConfig(block_manager_config);

    env->GetRuntimeConfig(runtime_config);
    runtime_config.inter_data_type = TYPE_BF16;
    runtime_config.max_batch_size = 4;
    runtime_config.max_seq_len = GetTestMaxSeqLen();
    runtime_config.max_step_token_num = GetTestMaxSeqLen();
    runtime_config.enable_prefix_caching = true;
    env->schedule_config_parser_.runtime_config_ = runtime_config;
    env->GetPipelineConfig(pipeline_config);

    BlockAllocatorGroupConfig group_0_config;
    group_0_config.devices = {0};
    group_0_config.device_block_num = block_manager_config.device_allocator_config.blocks_num;
    group_0_config.host_block_num = block_manager_config.host_allocator_config.blocks_num;
    group_0_config.block_size = block_manager_config.device_allocator_config.block_size;

    BlockAllocatorManagerConfig block_allocator_manager_config;
    block_allocator_manager_config[0] = group_0_config;
    auto memory_allocator = std::make_shared<MemoryAllocator>();
    engine_block_manager =
        std::make_shared<BlockAllocatorManager>(true, block_allocator_manager_config, memory_allocator, context);
    engine_block_group = engine_block_manager->GetBlockAllocatorGroup(0);
    executor_block_manager =
        std::make_shared<BlockAllocatorManager>(false, block_allocator_manager_config, memory_allocator, context);
    executor_block_group = executor_block_manager->GetBlockAllocatorGroup(0);
  }

  ForwardRequest MakeRequest(std::vector<int>& input_ids_storage, std::vector<FlexibleCachedCopyTask>& flex_tasks,
                             EmbeddingSlice& embedding_slice, int64_t req_id) {
    ForwardRequest forward;
    forward.req_id = req_id;
    forward.block_allocator_manager = executor_block_manager;
    forward.forwarding_tokens = std::make_shared<std::vector<int>>(input_ids_storage);
    forward.flexible_cached_copy_tasks = &flex_tasks;
    embedding_slice.pos = {};
    embedding_slice.embeddings = {};
    forward.input_refit_embedding = &embedding_slice;

    const size_t block_token_num = std::max<size_t>(runtime_config.attn_backend_config.block_token_num, 1);
    const size_t blocks_needed =
        std::max<size_t>(1, (input_ids_storage.size() + block_token_num - 1) / block_token_num);
    std::vector<int> block_ids;
    engine_block_group->GetDeviceBlockAllocator(0)->AllocateBlocks(blocks_needed, block_ids);
    executor_block_group->GetDeviceBlockAllocator(0)->GetBlockPtrs(block_ids, forward.kv_cache_ptrs);
    forward.atb_kv_cache_base_blk_ids.clear();
    BuildFlatKVCacheBlockIds(GetTotalLayerNum(*model_config, pipeline_config), block_ids,
                             forward.atb_kv_cache_base_blk_ids, executor_block_group->GetDeviceBlockAllocator(0));
    return forward;
  }

  std::shared_ptr<Glm5NextConfig> model_config;
  RuntimeConfig runtime_config;
  PipelineConfig pipeline_config;
  std::shared_ptr<BlockAllocatorManager> engine_block_manager;
  std::shared_ptr<BlockAllocatorManager> executor_block_manager;
  std::shared_ptr<BlockAllocatorGroupInterface> engine_block_group;
  std::shared_ptr<BlockAllocatorGroupInterface> executor_block_group;
  std::shared_ptr<Context> context;
  std::shared_ptr<BaseModelCacheLayout> block_cache_layout_;
};

// Prefill 8 tokens (2 complete pools) then decode 1 token on top of them
// (9 = 2 pools + 1 tail token). Exercises the kpool flash path (assemble +
// scatter + MQA topk) and the paged decode-update path.
TEST_F(SparseMlaIndexerTest, ForwardKpoolPrefillAndDecode) {
  SetDevice(0);
  auto base_weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
  base_weight->AddIndexerWeights(*model_config, /*layer_idx=*/0);
  std::shared_ptr<BaseWeight> bs1 = base_weight;
  auto test_model = std::make_shared<SparseMlaIndexerTestModel>(runtime_config, 0, context, bs1, block_cache_layout_);

  // The GLM5-next meta creator wires both slot pools ("mamba_slot" via KimiK3,
  // "kpool_slot" for the indexer).
  auto inflight_mgr = std::make_shared<InflightResourceManager>();
  auto mamba_slot = std::make_shared<CompressorSlotResource>();
  mamba_slot->Init(runtime_config);
  inflight_mgr->RegisterResource("mamba_slot", mamba_slot);
  auto kpool_slot = std::make_shared<CompressorSlotResource>();
  kpool_slot->Init(runtime_config);
  inflight_mgr->RegisterResource("kpool_slot", kpool_slot);
  test_model->SetInflightResourceManager(inflight_mgr.get());

  std::vector<int> input_ids(kPrefillTokens);
  for (size_t i = 0; i < kPrefillTokens; ++i) {
    input_ids[i] = static_cast<int>(233 + i);
  }
  std::vector<FlexibleCachedCopyTask> flexible_cached_copy_tasks;
  EmbeddingSlice embedding_slice;
  ForwardRequest forward = MakeRequest(input_ids, flexible_cached_copy_tasks, embedding_slice, /*req_id=*/1);
  mamba_slot->Alloc(forward.req_id);
  kpool_slot->Alloc(forward.req_id);

  ASSERT_TRUE(test_model->RunIndexer({forward}, /*context_use_dsa=*/true, forward.atb_kv_cache_base_blk_ids[0]).OK());

  forward.forwarding_tokens->push_back(321);
  forward.prefix_cache_len = 0;
  forward.kv_cached_token_num = kPrefillTokens;
  ASSERT_TRUE(test_model->RunIndexer({forward}, /*context_use_dsa=*/true, forward.atb_kv_cache_base_blk_ids[0]).OK());
}

#ifdef ENABLE_CUDA

// DSV-4.1-style model exercising the hierarchical indexer. Layer 0 is the
// kv-source candidate source (hierarchical mode 1): its wk output is stored by
// the compressor's indexer K store and its forward publishes the candidate
// table. Layer 1 is a pure index-source consumer (mode 2): the cache layout
// aliases it onto layer 0's regions, so it gathers the stored K and scores it
// restricted to the published candidate blocks.
class SparseMlaIndexerHierarchicalTestModel : public CommonModel {
 public:
  using CommonModel::base_model_config_;
  using CommonModel::context_;
  using CommonModel::forwarding_context_;

  std::unique_ptr<SparseMlaIndexer> source_indexer_;    // layer 0, hierarchical mode 1
  std::unique_ptr<SparseMlaIndexer> consumer_indexer_;  // layer 1, hierarchical mode 2

  SparseMlaIndexerHierarchicalTestModel(const RuntimeConfig& runtime_config, const int rank,
                                        std::shared_ptr<Context> context, std::shared_ptr<BaseWeight> base_weight,
                                        std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
      : CommonModel(runtime_config, rank, context) {
    ModelRunConfig model_run_config;
    model_run_config.position_encoding = PositionEncoding::ROPE;
    CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
  }

  std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config) override {
    return std::make_unique<DeepSeekV41AttentionMetaCreator>(config);
  }

  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override {
    for (const int layer_idx : {0, 1}) {
      model_creation_config.attn_config.idx = creation_context.pipeline_config.ComputeLocalLayerIdx(
          layer_idx, static_cast<int>(base_model_config_->num_layer));
      auto indexer = std::make_unique<SparseMlaIndexer>(layer_idx, creation_context, model_creation_config);
      (layer_idx == 0 ? source_indexer_ : consumer_indexer_) = std::move(indexer);
    }
    return Status();
  }

  Status LayerForward(ForwardingContext& /*forwarding_context*/, const RunMode /*run_mode*/ = RunMode::kMain) override {
    return Status();
  }

  // Runs one indexer forward step and checks the topk_indices rows; source
  // layers additionally check the published hierarchical candidate table.
  Status RunIndexer(SparseMlaIndexer& indexer, const std::vector<ForwardRequest>& forward_reqs,
                    const bool verify_candidates, const int32_t block_id) {
    auto& mi = *forwarding_context_->GetModelInput();
    mi.ParseFromRequests(forward_reqs);
    // The attention meta builders upload tensors on the H2D stream.
    StreamSynchronize(context_->device->GetH2DStream());

    // forward_shape[7]/[11] carry batch size / prefix tokens into the flash indexer layer.
    auto& attn_ctx = forwarding_context_->GetAttentionForwardContext();
    attn_ctx.forward_shape.shape = {mi.multi_token_request_num,
                                    mi.multi_token_request_max_tokens,
                                    mi.context_kv_cache_block_num,
                                    mi.single_token_request_num,
                                    mi.single_token_request_max_tokens,
                                    mi.decode_kv_cache_block_num,
                                    mi.dp_max_forwarding_tokens,
                                    mi.dp_multi_token_request_num,
                                    mi.dp_multi_token_request_max_tokens,
                                    mi.dp_single_token_request_num,
                                    mi.dp_single_token_request_max_tokens,
                                    mi.dp_total_prefix_len,
                                    mi.dp_decode_tokens,
                                    mi.dp_max_prefix_per_req};

    const size_t total_tokens = mi.input_ids.shape[0];
    const size_t hidden_units = base_model_config_->hidden_units;

    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context_->buffers_->hidden_buffer_0);
    Tensor& x = hidden_buffer_tensors_0[0];
    x.shape = {total_tokens, hidden_units};
    x.dtype = base_model_config_->weight_data_type;
    std::vector<bfloat16> x_host(x.GetElementNumber());
    for (size_t i = 0; i < x_host.size(); ++i) {
      x_host[i] = MakePseudoBf16(i);
    }
    Memcpy(x.GetPtr<void>(), x_host.data(), x.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);

    Tensor qr(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {total_tokens, kQLoraRank});
    std::vector<bfloat16> qr_host(qr.GetElementNumber());
    for (size_t i = 0; i < qr_host.size(); ++i) {
      qr_host[i] = MakePseudoBf16(i + 12345);
    }
    Memcpy(qr.GetPtr<void>(), qr_host.data(), qr.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);

    CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context_->buffers_->shared_buffer);
    // Plain DSA (index_kpool == 1): the radix topk writes k contiguous entries
    // per row, so the width must be exactly index_topk (no MlaBuffers padding).
    Tensor topk_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {total_tokens, kIndexTopk});

    const Status status =
        indexer.Forward(x, qr, reduce_buffer_tensors[0], /*context_use_dsa=*/true, topk_indices, *forwarding_context_);
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    EXPECT_TRUE(status.OK()) << status.GetMessage();
    EXPECT_EQ(topk_indices.shape, (std::vector<size_t>{total_tokens, kIndexTopk}));

    // Per-token visible lengths; compress_ratio 1 keeps raw positions.
    std::vector<int32_t> seq_lens;
    for (const auto& req : forward_reqs) {
      const int32_t prefix = static_cast<int32_t>(req.forwarding_tokens->size() - req.GetInputIdsLength());
      for (size_t i = 1; i <= req.GetInputIdsLength(); ++i) {
        seq_lens.push_back(prefix + static_cast<int32_t>(i));
      }
    }
    EXPECT_EQ(seq_lens.size(), total_tokens);

    std::vector<int32_t> out(topk_indices.GetElementNumber());
    Memcpy(out.data(), topk_indices.GetPtr<void>(), out.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
    ExpectOrderedTopkRows(out, kIndexTopk, seq_lens, block_id);

    if (verify_candidates) {
      const Tensor& candidates = mi.shared_attention_meta->GetDSA()->hierarchical_candidate_blocks;
      std::vector<int32_t> cand_host(total_tokens * kCandidateTopkBlocks);
      Memcpy(cand_host.data(), candidates.GetPtr<void>(), cand_host.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
      ExpectPublishedCandidateBlocks(cand_host, kCandidateTopkBlocks, seq_lens, kCandidateGroup);
    }
    return status;
  }
};

class SparseMlaIndexerHierarchicalTest : public testing::Test {
 protected:
  void SetUp() override {
    int device = 0;
    int major = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 9) {
      GTEST_SKIP() << "hierarchical indexer requires SM90 (DeepGEMM + AOT cubins)";
    }
    if (!HasHierarchicalArtifacts()) {
      GTEST_SKIP() << "hierarchical AOT artifacts not found";
    }

    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../examples/ksana_llm_deepseekv2.yaml";
    const std::string config_path = std::filesystem::absolute(config_path_relate).string();

    AttentionBackendManager::GetInstance()->Initialize();
    const auto& env = Singleton<Environment>::GetInstance();
    context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(1, 1, 1, env));
    context->global->InitDistributedConfig();

    context->device = std::make_shared<DeviceContext>(1);
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context->device->ext->InitNcclParam(nccl_uid);

    env->ParseConfig(config_path, std::filesystem::absolute(config_path_relate.parent_path() / "deepseekv2").string());
    // deepseekv2 parses into a DeepSeekV3Config; rebuild as DeepSeekV41Config so
    // the dsv41_attn pointer is bound to its value member.
    model_config = std::make_shared<DeepSeekV41Config>();
    CopyDeepSeekV3ConfigFields(*std::static_pointer_cast<DeepSeekV3Config>(env->GetBaseModelConfig()),
                               *static_cast<DeepSeekV3Config*>(model_config.get()));
    model_config->moe = &model_config->moe_config;
    model_config->mla = &model_config->mla_config;
    model_config->dsa = &model_config->dsa_config;
    model_config->dsv4_attn = &model_config->dsv4_attn_config;
    model_config->dsv41_attn = &model_config->dsv41_attn_config;
    model_config->quant = nullptr;
    InitPipelineConfigForTest(env, *model_config);

    // Two ratio-1 layers: layer 0 is the kv-source candidate source under test,
    // layer 1 (cache-aliased onto layer 0) consumes the published candidates.
    model_config->num_layer = 2;
    model_config->num_nextn_predict_layers = 0;
    model_config->weight_data_type = TYPE_BF16;
    model_config->mla_config.q_lora_rank = kQLoraRank;
    model_config->size_per_head = 512;
    model_config->num_key_value_heads = 1;
    model_config->dsv4_attn_config.qk_rope_head_dim = 64;
    model_config->rotary_embedding = model_config->dsv4_attn_config.qk_rope_head_dim;
    model_config->dsv4_attn_config.compress_ratios = {1, 1};  // hierarchical requires ratio-1 layers
    model_config->dsv4_attn_config.compress_rope_theta = 160000.0f;
    model_config->dsv4_attn_config.sliding_window = 128;
    model_config->dsv41_attn_config.kv_source_layer_ids = {0};
    model_config->dsv41_attn_config.candidate_source_layer_id = 0;
    model_config->dsv41_attn_config.candidate_block_size = kCandidateGroup;
    model_config->dsv41_attn_config.candidate_topk_blocks = kCandidateTopkBlocks;
    model_config->dsa_config.index_head_dim = 128;
    model_config->dsa_config.index_n_heads = 32;
    model_config->dsa_config.index_topk = kIndexTopk;  // index_kpool stays 1: plain DSA path

    env->SetBaseModelConfig(model_config);

    PipelineConfig forced_pipeline;
    env->GetPipelineConfig(forced_pipeline);
    forced_pipeline.lower_layer_idx = 0;
    forced_pipeline.upper_layer_idx = 1;
    env->SetPipelineConfig(forced_pipeline);

    // The indexer pages hold 64 fp8 rows; must be set before the cache layout is built.
    env->GetRuntimeConfig(runtime_config);
    runtime_config.inter_data_type = TYPE_BF16;
    runtime_config.max_batch_size = 4;
    runtime_config.max_seq_len = 128;
    runtime_config.max_step_token_num = 128;
    runtime_config.enable_prefix_caching = true;
    runtime_config.attn_backend_config.block_token_num = 64;
    env->schedule_config_parser_.runtime_config_ = runtime_config;

    block_cache_layout_ = GetTestModelCacheLayout(env);
    env->InitializeBlockManagerConfig(block_cache_layout_);
    BlockManagerConfig block_manager_config;
    env->GetBlockManagerConfig(block_manager_config);
    block_manager_config.block_host_memory_factor = 0;
    block_manager_config.reserved_device_memory_ratio = 0.98;
    block_manager_config.host_allocator_config.blocks_num = 0;
    block_manager_config.device_allocator_config.blocks_num = 16;
    env->SetBlockManagerConfig(block_manager_config);

    env->GetRuntimeConfig(runtime_config);
    runtime_config.inter_data_type = TYPE_BF16;
    runtime_config.max_batch_size = 4;
    runtime_config.max_seq_len = 128;
    runtime_config.max_step_token_num = 128;
    runtime_config.enable_prefix_caching = true;
    env->schedule_config_parser_.runtime_config_ = runtime_config;
    env->GetPipelineConfig(pipeline_config);

    BlockAllocatorGroupConfig group_0_config;
    group_0_config.devices = {0};
    group_0_config.device_block_num = block_manager_config.device_allocator_config.blocks_num;
    group_0_config.host_block_num = block_manager_config.host_allocator_config.blocks_num;
    group_0_config.block_size = block_manager_config.device_allocator_config.block_size;

    BlockAllocatorManagerConfig block_allocator_manager_config;
    block_allocator_manager_config[0] = group_0_config;
    auto memory_allocator = std::make_shared<MemoryAllocator>();
    engine_block_manager =
        std::make_shared<BlockAllocatorManager>(true, block_allocator_manager_config, memory_allocator, context);
    engine_block_group = engine_block_manager->GetBlockAllocatorGroup(0);
    executor_block_manager =
        std::make_shared<BlockAllocatorManager>(false, block_allocator_manager_config, memory_allocator, context);
    executor_block_group = executor_block_manager->GetBlockAllocatorGroup(0);
  }

  ForwardRequest MakeRequest(std::vector<int>& input_ids_storage, std::vector<FlexibleCachedCopyTask>& flex_tasks,
                             EmbeddingSlice& embedding_slice, int64_t req_id) {
    ForwardRequest forward;
    forward.req_id = req_id;
    forward.block_allocator_manager = executor_block_manager;
    forward.forwarding_tokens = std::make_shared<std::vector<int>>(input_ids_storage);
    forward.flexible_cached_copy_tasks = &flex_tasks;
    embedding_slice.pos = {};
    embedding_slice.embeddings = {};
    forward.input_refit_embedding = &embedding_slice;

    const size_t block_token_num = std::max<size_t>(runtime_config.attn_backend_config.block_token_num, 1);
    const size_t blocks_needed =
        std::max<size_t>(1, (input_ids_storage.size() + block_token_num - 1) / block_token_num);
    std::vector<int> block_ids;
    engine_block_group->GetDeviceBlockAllocator(0)->AllocateBlocks(blocks_needed, block_ids);
    executor_block_group->GetDeviceBlockAllocator(0)->GetBlockPtrs(block_ids, forward.kv_cache_ptrs);
    forward.atb_kv_cache_base_blk_ids.clear();
    BuildFlatKVCacheBlockIds(GetTotalLayerNum(*model_config, pipeline_config), block_ids,
                             forward.atb_kv_cache_base_blk_ids, executor_block_group->GetDeviceBlockAllocator(0));
    return forward;
  }

  std::shared_ptr<DeepSeekV41Config> model_config;
  RuntimeConfig runtime_config;
  PipelineConfig pipeline_config;
  std::shared_ptr<BlockAllocatorManager> engine_block_manager;
  std::shared_ptr<BlockAllocatorManager> executor_block_manager;
  std::shared_ptr<BlockAllocatorGroupInterface> engine_block_group;
  std::shared_ptr<BlockAllocatorGroupInterface> executor_block_group;
  std::shared_ptr<Context> context;
  std::shared_ptr<BaseModelCacheLayout> block_cache_layout_;
};

// Prefill 17 tokens (3 candidate blocks) then decode 1 token. Each step runs
// the layer-0 source (mode 1: compressor indexer K store, causal block scores,
// published candidate table + topk) and then the layer-1 consumer (mode 2:
// flags + mask over the published blocks + topk over the same stored K). Short
// sequences keep every visible block published, so both modes' topk rows hold
// the ordered (block_id << 6) | col pattern.
TEST_F(SparseMlaIndexerHierarchicalTest, ForwardHierarchicalPrefillAndDecode) {
  SetDevice(0);
  auto base_weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
  base_weight->AddIndexerWeights(*model_config, /*layer_idx=*/0);
  base_weight->AddIndexerWeights(*model_config, /*layer_idx=*/1);
  std::shared_ptr<BaseWeight> bs1 = base_weight;
  auto test_model =
      std::make_shared<SparseMlaIndexerHierarchicalTestModel>(runtime_config, 0, context, bs1, block_cache_layout_);

  // The V4.1 meta creator reads the compressor slot pool; the MQA SWA pointers
  // are resolved eagerly in production and explicitly here.
  auto inflight_mgr = std::make_shared<InflightResourceManager>();
  auto compressor_slot = std::make_shared<CompressorSlotResource>();
  compressor_slot->Init(runtime_config);
  inflight_mgr->RegisterResource("compressor_slot", compressor_slot);
  test_model->SetInflightResourceManager(inflight_mgr.get());
  {
    std::vector<void*> block_ptrs;
    executor_block_group->GetDeviceBlockAllocator(0)->GetBlockPtrs({0}, block_ptrs);
    auto* mqa_v41 = test_model->forwarding_context_->GetModelInput()->shared_attention_meta->GetMqaV41();
    EXPECT_TRUE(mqa_v41->ResolveSwaBasePointers(block_ptrs[0], /*pool_block_num=*/16).OK());
  }

  std::vector<int> input_ids(kHierPrefillTokens);
  for (size_t i = 0; i < kHierPrefillTokens; ++i) {
    input_ids[i] = static_cast<int>(233 + i);
  }
  std::vector<FlexibleCachedCopyTask> flexible_cached_copy_tasks;
  EmbeddingSlice embedding_slice;
  ForwardRequest forward = MakeRequest(input_ids, flexible_cached_copy_tasks, embedding_slice, /*req_id=*/1);
  compressor_slot->Alloc(forward.req_id);

  const int32_t block_id = forward.atb_kv_cache_base_blk_ids[0];
  ASSERT_TRUE(
      test_model->RunIndexer(*test_model->source_indexer_, {forward}, /*verify_candidates=*/true, block_id).OK());
  ASSERT_TRUE(
      test_model->RunIndexer(*test_model->consumer_indexer_, {forward}, /*verify_candidates=*/false, block_id).OK());

  forward.forwarding_tokens->push_back(321);
  forward.prefix_cache_len = 0;
  forward.kv_cached_token_num = kHierPrefillTokens;
  ASSERT_TRUE(
      test_model->RunIndexer(*test_model->source_indexer_, {forward}, /*verify_candidates=*/true, block_id).OK());
  ASSERT_TRUE(
      test_model->RunIndexer(*test_model->consumer_indexer_, {forward}, /*verify_candidates=*/false, block_id).OK());
}

#endif  // ENABLE_CUDA
TEST_F(SparseMlaIndexerTest, NextNAllExtendLengthsPreserveKdaAndRejectReplayMatchesSequentialCache) {
  ASSERT_GE(runtime_config.mtp_step_num, 1u);
  SetDevice(0);
  auto weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
  weight->AddIndexerWeights(*model_config, 2);
  auto model = std::make_shared<SparseMlaIndexerTestModel>(runtime_config, 0, context, weight, block_cache_layout_, 2);
  auto resources = std::make_shared<InflightResourceManager>();
  auto mamba = std::make_shared<CompressorSlotResource>();
  auto kpool = std::make_shared<CompressorSlotResource>();
  mamba->Init(runtime_config);
  kpool->Init(runtime_config);
  resources->RegisterResource("mamba_slot", mamba);
  resources->RegisterResource("kpool_slot", kpool);
  model->SetInflightResourceManager(resources.get());
  std::vector<int> storage(32, 233);
  std::vector<FlexibleCachedCopyTask> flex;
  EmbeddingSlice embedding;
  auto speculative = MakeRequest(storage, flex, embedding, 41);
  auto sequential = MakeRequest(storage, flex, embedding, 42);
  for (auto id : {41, 42}) {
    mamba->Alloc(id);
    kpool->Alloc(id);
  }
  auto& shared =
      static_cast<Glm5NextSharedAttentionMeta&>(*model->forwarding_context_->GetModelInput()->shared_attention_meta);
  auto run = [&](ForwardRequest& req, size_t prefix, std::vector<int> extend) {
    req.forwarding_tokens->resize(prefix);
    req.forwarding_tokens->insert(req.forwarding_tokens->end(), extend.begin(), extend.end());
    req.kv_cached_token_num = prefix;
    req.prefix_cache_len = prefix;
    req.num_accepted_tokens = 1;
    return model->RunIndexer({req}, true, req.atb_kv_cache_base_blk_ids[0], RunMode::kNextN);
  };
  ASSERT_TRUE(run(speculative, 0, {233, 234}).OK());
  ASSERT_TRUE(run(sequential, 0, {233, 234}).OK());
  Memset(shared.mamba_state_buffer.GetPtr<void>(), 0x63, shared.mamba_state_buffer.GetTotalBytes());
  std::vector<uint8_t> kda_before(shared.mamba_state_buffer.GetTotalBytes());
  Memcpy(kda_before.data(), shared.mamba_state_buffer.GetPtr<void>(), kda_before.size(), MEMCPY_DEVICE_TO_HOST);
  // L=2, S=2, A=1: token 999 is rejected, and the next step replaces position 3.
  ASSERT_TRUE(run(speculative, 2, {235, 999}).OK());
  ASSERT_TRUE(run(speculative, 3, {236}).OK());
  ASSERT_TRUE(run(sequential, 2, {235}).OK());
  ASSERT_TRUE(run(sequential, 3, {236}).OK());
  auto read_pool = [&](const ForwardRequest& req) {
    auto* base = shared.GetDSA()->layer_indexer_kv_cache_ptr.GetPtr<uint8_t*>()[1 + 2 * 2];
    auto* page = base + req.atb_kv_cache_base_blk_ids[0] * runtime_config.attn_backend_config.block_size;
    std::vector<uint8_t> value(128 + 4);
    Memcpy(value.data(), page, 128, MEMCPY_DEVICE_TO_HOST);
    Memcpy(value.data() + 128, page + 64 * 128, 4, MEMCPY_DEVICE_TO_HOST);
    return value;
  };
  EXPECT_EQ(read_pool(speculative), read_pool(sequential));
  auto read_tail = [&](const ForwardRequest& req) {
    const size_t slot = kpool->Get(req.req_id);
    const size_t pitch = shared.kpool.dsa_kpool_state_buffer.shape[1];
    auto* pointers = shared.kpool.layer_kpool_state_ptr_tensor.GetPtr<uint8_t*>();
    std::vector<uint8_t> value(2 * 4 * 128 * sizeof(bfloat16));
    for (size_t component = 0; component < 2; ++component)
      Memcpy(value.data() + component * 4 * 128 * sizeof(bfloat16), pointers[1 + 2 * 2 + component] + slot * pitch,
             4 * 128 * sizeof(bfloat16), MEMCPY_DEVICE_TO_HOST);
    return value;
  };
  EXPECT_EQ(read_tail(speculative), read_tail(sequential));
  for (size_t extend = 1; extend <= runtime_config.mtp_step_num + 1; ++extend) {
    SCOPED_TRACE(extend);
    ASSERT_TRUE(run(speculative, 4, std::vector<int>(extend, 237)).OK());
    auto& input = *model->forwarding_context_->GetModelInput();
    ASSERT_EQ(input.page_metas.size(), 1u);
    const auto& meta = static_cast<const Glm5NextPagedAttentionMeta&>(*input.page_metas[0]);
    EXPECT_EQ(meta.q_seq_len, extend);
    if (extend == 1) {
      EXPECT_EQ(meta.kpool.kpool_state_indices_host, (std::vector<int32_t>{kpool->Get(speculative.req_id)}));
      EXPECT_EQ(meta.kpool.kpool_state_indices_tensor.shape, (std::vector<size_t>{1}));
      EXPECT_EQ(shared.kpool.kpool_state_indices_tensor.shape[0], 1u);
      EXPECT_EQ(shared.kpool.assemble_plan_rows, 0u);
      EXPECT_EQ(shared.kpool.tail_plan_rows, 0u);
    } else {
      EXPECT_TRUE(meta.kpool.kpool_state_indices_host.empty());
      EXPECT_EQ(meta.kpool.kpool_state_indices_tensor.GetPtr<void>(), nullptr);
      EXPECT_EQ(shared.kpool.kpool_state_indices_tensor.shape[0], 0u);
      EXPECT_EQ(meta.kpool.write_plan.req.shape, (std::vector<size_t>{meta.dp_reqs.size()}));
      EXPECT_EQ(meta.kpool.write_plan.write_loc.shape,
                (std::vector<size_t>{meta.dp_reqs.size(), (runtime_config.mtp_step_num + 4) / 4}));
      EXPECT_EQ(meta.kpool.kpool_write_start_host, (std::vector<int32_t>(meta.dp_reqs.size(), 4)));
      EXPECT_TRUE(meta.kpool.kpool_assemble_req_host.empty());
      EXPECT_TRUE(meta.kpool.kpool_tail_req_host.empty());
    }
  }
  std::vector<uint8_t> kda_after(kda_before.size());
  Memcpy(kda_after.data(), shared.mamba_state_buffer.GetPtr<void>(), kda_after.size(), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(kda_after, kda_before);
}

TEST_F(SparseMlaIndexerTest, NextNMixedExtendBucketsKeepRelativeSourceRowsAndKdaUnchanged) {
  SetDevice(0);
  auto weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
  weight->AddIndexerWeights(*model_config, 2);
  auto model = std::make_shared<SparseMlaIndexerTestModel>(runtime_config, 0, context, weight, block_cache_layout_, 2);
  auto resources = std::make_shared<InflightResourceManager>();
  auto mamba = std::make_shared<CompressorSlotResource>();
  auto kpool = std::make_shared<CompressorSlotResource>();
  mamba->Init(runtime_config);
  kpool->Init(runtime_config);
  resources->RegisterResource("mamba_slot", mamba);
  resources->RegisterResource("kpool_slot", kpool);
  model->SetInflightResourceManager(resources.get());
  std::vector<int> storage(32, 233);
  std::vector<FlexibleCachedCopyTask> flex;
  EmbeddingSlice embedding;
  std::vector<ForwardRequest> reqs;
  for (int64_t id : {51, 52, 53}) {
    auto req = MakeRequest(storage, flex, embedding, id);
    mamba->Alloc(id);
    kpool->Alloc(id);
    req.forwarding_tokens->resize(4);
    reqs.push_back(req);
  }
  ASSERT_TRUE(model->RunIndexer(reqs, true, 0, RunMode::kNextN).OK());
  auto& shared =
      static_cast<Glm5NextSharedAttentionMeta&>(*model->forwarding_context_->GetModelInput()->shared_attention_meta);
  Memset(shared.mamba_state_buffer.GetPtr<void>(), 0x71, shared.mamba_state_buffer.GetTotalBytes());
  std::vector<uint8_t> before(shared.mamba_state_buffer.GetTotalBytes());
  Memcpy(before.data(), shared.mamba_state_buffer.GetPtr<void>(), before.size(), MEMCPY_DEVICE_TO_HOST);
  const size_t p = runtime_config.mtp_step_num + 1;
  const size_t extends[] = {1, std::min<size_t>(3, p), p};
  for (size_t i = 0; i < reqs.size(); ++i) {
    reqs[i].kv_cached_token_num = 4;
    reqs[i].prefix_cache_len = 4;
    reqs[i].num_accepted_tokens = extends[i];
    for (size_t t = 0; t < extends[i]; ++t) reqs[i].forwarding_tokens->push_back(300 + 13 * i + t);
  }
  ASSERT_TRUE(model->RunIndexer(reqs, true, 0, RunMode::kNextN).OK());
  const auto& metas = model->forwarding_context_->GetModelInput()->page_metas;
  std::vector<size_t> bucket_lengths;
  size_t state_indices_count = 0;
  for (const auto& value : metas) {
    const auto& meta = static_cast<const Glm5NextPagedAttentionMeta&>(*value);
    bucket_lengths.push_back(meta.q_seq_len);
    if (meta.q_seq_len == 1) {
      state_indices_count += meta.dp_reqs.size();
      EXPECT_EQ(meta.kpool.kpool_state_indices_host.size(), meta.dp_reqs.size());
      EXPECT_EQ(meta.kpool.kpool_state_indices_tensor.shape, (std::vector<size_t>{meta.dp_reqs.size()}));
    } else {
      EXPECT_TRUE(meta.kpool.kpool_state_indices_host.empty());
      EXPECT_EQ(meta.kpool.kpool_state_indices_tensor.GetPtr<void>(), nullptr);
      EXPECT_EQ(meta.kpool.write_plan.req.shape, (std::vector<size_t>{meta.dp_reqs.size()}));
      EXPECT_EQ(meta.kpool.write_plan.write_loc.shape, (std::vector<size_t>{meta.dp_reqs.size(), (p + 3) / 4}));
      EXPECT_EQ(meta.kpool.kpool_write_start_host, (std::vector<int32_t>(meta.dp_reqs.size(), 4)));
      EXPECT_TRUE(meta.kpool.kpool_assemble_req_host.empty());
      EXPECT_TRUE(meta.kpool.kpool_tail_req_host.empty());
    }
  }
  EXPECT_EQ(shared.kpool.kpool_state_indices_tensor.shape[0], state_indices_count);
  std::sort(bucket_lengths.begin(), bucket_lengths.end());
  std::vector<size_t> expected(std::begin(extends), std::end(extends));
  std::sort(expected.begin(), expected.end());
  expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
  EXPECT_EQ(bucket_lengths, expected);
  std::vector<uint8_t> after(before.size());
  Memcpy(after.data(), shared.mamba_state_buffer.GetPtr<void>(), after.size(), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(before, after);
}

class SparseMlaLongIndexerTest : public SparseMlaIndexerTest {
 protected:
  size_t GetTestMaxSeqLen() const override { return 16384; }
  size_t GetTestBlockCount() const override { return 512; }
};

TEST_F(SparseMlaLongIndexerTest, NextNCrossPooledPageRejectReplayMasksFutureTokensForEveryAcceptance) {
  SetDevice(0);
  auto weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
  weight->AddIndexerWeights(*model_config, 2);
  auto model = std::make_shared<SparseMlaIndexerTestModel>(runtime_config, 0, context, weight, block_cache_layout_, 2);
  auto resources = std::make_shared<InflightResourceManager>();
  auto mamba = std::make_shared<CompressorSlotResource>();
  auto kpool = std::make_shared<CompressorSlotResource>();
  mamba->Init(runtime_config);
  kpool->Init(runtime_config);
  resources->RegisterResource("mamba_slot", mamba);
  resources->RegisterResource("kpool_slot", kpool);
  model->SetInflightResourceManager(resources.get());
  constexpr size_t prefix = 8190;
  const size_t p = runtime_config.mtp_step_num + 1;
  std::vector<int> storage(prefix + 2 * p, 233);
  std::vector<FlexibleCachedCopyTask> flex;
  EmbeddingSlice embedding;
  auto req = MakeRequest(storage, flex, embedding, 61);
  mamba->Alloc(req.req_id);
  kpool->Alloc(req.req_id);
  for (size_t accepted = 1; accepted <= p; ++accepted) {
    SCOPED_TRACE(accepted);
    req.forwarding_tokens->assign(prefix, 233);
    req.kv_cached_token_num = req.prefix_cache_len = 0;
    req.num_accepted_tokens = 1;
    ASSERT_TRUE(model->RunIndexer({req}, true, 0, RunMode::kNextN).OK());
    req.kv_cached_token_num = req.prefix_cache_len = prefix;
    req.forwarding_tokens->insert(req.forwarding_tokens->end(), p, 999);
    ASSERT_TRUE(model->RunIndexer({req}, true, 0, RunMode::kNextN).OK());
    req.forwarding_tokens->resize(prefix + accepted);
    req.forwarding_tokens->insert(req.forwarding_tokens->end(), p, 345);
    req.kv_cached_token_num = req.prefix_cache_len = prefix + accepted;
    req.num_accepted_tokens = accepted;
    ASSERT_TRUE(model->RunIndexer({req}, true, 0, RunMode::kNextN).OK());
  }
}

}  // namespace ksana_llm
