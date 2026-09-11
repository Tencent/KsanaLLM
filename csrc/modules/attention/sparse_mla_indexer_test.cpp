/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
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
#ifdef ENABLE_CUDA
#  include "kernels/nvidia/triton_wrapper.h"
#endif
#include "models/base/base_weight.h"
#include "models/common/common_model.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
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

bfloat16 MakePseudoBf16(size_t index) {
  return static_cast<bfloat16>(1.0f / (index % 97 * 0.1f + 1.0f) * ((index % 7) % 2 ? -1.0f : 1.0f));
}

// The kpool AOT cubins live in per-job subdirectories of the triton kernel dir.
#ifdef ENABLE_CUDA
bool HasKpoolArtifacts() {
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
  // tail_size = index_kpool - 1 + decode token threshold = 4 - 1 + 1 = 4.
  return has_stem("_kpool_assemble_softmax_rotate_write_cache_kernel_PS_4_TS_4_SPP_64_HD_128_PT_0_RS_1_HWM_0") &&
         has_stem("_scatter_kpool_tail_updates_kernel_PS_4_TS_4_HD_128") &&
         has_stem("_kpool_decode_update_and_maybe_write_cache_kernel_PS_4_TS_4_SPP_64_PGS_64_HD_128_PT_0_RS_1");
}
#endif  // ENABLE_CUDA

}  // namespace

class SparseMlaIndexerTestModel : public CommonModel {
 public:
  using CommonModel::base_model_config_;
  using CommonModel::context_;
  using CommonModel::forwarding_context_;

  std::unique_ptr<SparseMlaIndexer> indexer_;

  SparseMlaIndexerTestModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                            std::shared_ptr<BaseWeight> base_weight,
                            std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
      : CommonModel(runtime_config, rank, context) {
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
        /*layer_idx=*/0, static_cast<int>(base_model_config_->num_layer));
    indexer_ = std::make_unique<SparseMlaIndexer>(/*layer_idx=*/0, creation_context, model_creation_config);
    return Status();
  }

  Status LayerForward(ForwardingContext& /*forwarding_context*/, const RunMode /*run_mode*/ = RunMode::kMain) override {
    return Status();
  }

  // Runs one indexer forward step and checks the kpool topk_indices: for short
  // sequences (seq_len <= index_topk) each row keeps exactly seq_len valid
  // entries holding (block_id << 6) | token_pos, and -1 elsewhere.
  Status RunIndexer(const std::vector<ForwardRequest>& forward_reqs, const bool context_use_dsa,
                    const int32_t block_id) {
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
    Tensor topk_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {total_tokens, kTopkCols});

#ifdef ENABLE_CUDA
    // Per-token raw sequence lengths, mirroring the kpool seq_lens meta.
    std::vector<int32_t> seq_lens;
    for (const auto& req : forward_reqs) {
      const int32_t prefix = static_cast<int32_t>(req.forwarding_tokens->size() - req.GetInputIdsLength());
      for (size_t i = 1; i <= req.GetInputIdsLength(); ++i) {
        seq_lens.push_back(prefix + static_cast<int32_t>(i));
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
      const int32_t valid = std::min(seq_lens[r], static_cast<int32_t>(kTopkCols));
      for (int32_t c = 0; c < static_cast<int32_t>(kTopkCols); ++c) {
        EXPECT_EQ(row[c], c < valid ? ((block_id << 6) | c) : -1) << "row " << r << " col " << c;
      }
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

  // Indexer weights for layer 0. Linear weight layout follows each backend's
  // MatMulLayer convention: CUDA consumes [K, N] = [in, out] (the loader
  // permutes the HF checkpoint); Kunlun keeps the HF [N, K] = [out, in]
  // layout with w_trans=true (fc_use_transb_layout_).
  void AddIndexerWeights(const Glm5NextConfig& cfg) {
    const size_t hidden = cfg.hidden_units;
    const size_t heads = cfg.dsa->index_n_heads;
    const size_t head_dim = cfg.dsa->index_head_dim;
    const std::string p = "model.layers.0.self_attn.indexer";

#ifdef ENABLE_KUNLUN
    AddBf16(p + ".wq_b.weight", {heads * head_dim, kQLoraRank});
    AddBf16(p + ".wk.weight", {head_dim, hidden});
    AddBf16(p + ".weights_proj.weight", {heads, hidden});
    AddBf16(p + ".index_kpool_compress_gate", {head_dim, hidden});
#else
    AddBf16(p + ".wq_b.weight", {kQLoraRank, heads * head_dim});
    AddBf16(p + ".wk.weight", {hidden, head_dim});
    AddBf16(p + ".weights_proj.weight", {hidden, heads});
    AddBf16(p + ".index_kpool_compress_gate", {hidden, head_dim});
#endif
    AddBf16(p + ".k_norm.weight", {head_dim});
    AddBf16(p + ".k_norm.bias", {head_dim});
    // index_kpool > 1 extras: gate projection (no ".weight" suffix) + fp32 APE table.
    AddFp32(p + ".index_kpool_compress_ape", {kIndexKpool, head_dim});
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
  void SetUp() override {
#ifdef ENABLE_CUDA
    int device = 0;
    int major = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 9) {
      GTEST_SKIP() << "kpool indexer requires SM90 (DeepGEMM + AOT cubins)";
    }
    if (!HasKpoolArtifacts()) {
      GTEST_SKIP() << "kpool AOT artifacts not found";
    }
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
    model_config->num_nextn_predict_layers = 0;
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
    env->SetPipelineConfig(forced_pipeline);

    // kpool requires 64-token blocks; must be set before the cache layout is built.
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
  base_weight->AddIndexerWeights(*model_config);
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

}  // namespace ksana_llm
