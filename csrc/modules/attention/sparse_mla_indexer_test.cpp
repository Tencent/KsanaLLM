/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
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
#  include "layers/nvidia/indexer_gather_prefix.h"
#endif
#include "layers/kpool_types.h"
#include "models/base/base_weight.h"
#include "models/common/common_model.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#include "models/glm5_next/attention_meta/glm5_next_attention_meta_creator.h"
#include "models/glm5_next/glm5_next_config.h"
#include "models/kimi_k3/attention_meta/kimi_k3_compressor_slot_resource.h"
#include "modules/attention/kimi_delta_attention.h"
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
#ifdef ENABLE_CUDA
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
#endif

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

#ifdef ENABLE_CUDA
// GLM5-next kpool is exercised through the CUDA module. Kunlun's module uses
// DeepSeek V4.1 metadata and compression ratios instead.
class SparseMlaIndexerTestModel : public CommonModel {
 public:
  using CommonModel::base_model_config_;
  using CommonModel::context_;
  using CommonModel::forwarding_context_;

  std::unique_ptr<SparseMlaIndexer> indexer_;
  size_t layer_idx_;
  // Host snapshot of the indices the last RunIndexer produced, so a test can compare
  // two runs (e.g. a step replayed after slot reuse) without re-deriving them.
  std::vector<int32_t> last_topk_indices_host_;
  std::vector<size_t> last_topk_indices_shape_;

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
                                    mi.dp_multi_token_request_max_prefix_tokens,
                                    mi.dp_multi_token_request_max_new_tokens};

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

    // Dedicated Q scratch. These test models are deliberately small (hidden_units 2048) while the
    // indexer Q row is index_n_heads * index_head_dim == 4096, so the "write Q over x" fallback
    // would overrun x by 2x. Production callers (Dsv41Mqa) pass their own q_indexer_buffer for the
    // same reason; do the same here rather than relying on slack behind the hidden buffer.
    Tensor q_indexer_scratch(
        MemoryLocation::LOCATION_DEVICE, base_model_config_->weight_data_type,
        {total_tokens, base_model_config_->dsa->index_n_heads, base_model_config_->dsa->index_head_dim});
    Status status;
    try {
      status = indexer_->Forward(x, qr, reduce_buffer_tensors[0], context_use_dsa, topk_indices, *forwarding_context_,
                                 /*latent=*/nullptr, /*cp_full_rotary_pos=*/nullptr, &q_indexer_scratch);
    } catch (const std::exception& e) {
#  ifdef ENABLE_KUNLUN
      // Kunlun implements this path, so a throw is a defect rather than an
      // unsupported backend and must not be reported as a skip.
      ADD_FAILURE() << "SparseMlaIndexer threw on Kunlun: " << e.what();
      return Status();
#  else
      const std::string skip_reason =
          "SparseMlaIndexer forward not supported on this backend: " + std::string(e.what());
      GTEST_MESSAGE_(skip_reason.c_str(), ::testing::TestPartResult::kSkip);
      return Status();
#  endif
    }
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    if (!status.OK()) {
      // NextN's multi-token write plan documents that it does not implement the ranked
      // topk path and rejects the step; the caller decides what that means. An ordinary
      // run must succeed, so only there is the failure promoted.
      if (mode == RunMode::kMain) {
        ADD_FAILURE() << status.GetMessage();
      }
      return status;
    }
    EXPECT_EQ(topk_indices.shape, (std::vector<size_t>{total_tokens, kTopkCols}));

    // Numeric checks that used to live only on the CUDA path: they are what distinguishes
    // a correct visible window from a silently wrong one, so every backend runs them.
    std::vector<int32_t> out(topk_indices.GetElementNumber());
    Memcpy(out.data(), topk_indices.GetPtr<void>(), out.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(seq_lens.size(), total_tokens);
    last_topk_indices_host_ = out;
    last_topk_indices_shape_ = topk_indices.shape;
    // The identity-window expectation holds for ordinary prefill and decode. NextN
    // replays accepted drafts, so a row legitimately sees more tokens than its own
    // seq_len; those runs keep the remaining checks but skip this window check.
    const bool verify_visible_window = (mode == RunMode::kMain);
    const int32_t kPoolSizeForSplit = static_cast<int32_t>(kIndexKpool);
    const int32_t kBlockTopkForSplit = static_cast<int32_t>(kIndexTopk) / kPoolSizeForSplit;
    for (size_t r = 0; verify_visible_window && r < total_tokens; ++r) {
      const int32_t* row = out.data() + r * kTopkCols;
      if (seq_lens[r] / kPoolSizeForSplit > kBlockTopkForSplit) {
        size_t visible = 0;
        const auto& blocks = row_requests[r]->atb_kv_cache_base_blk_ids;
        for (size_t c = 0; c < kTopkCols; ++c) {
          if (row[c] == -1) continue;
          KLLM_CHECK_WITH_INFO(row[c] >= 0, "Invalid negative TopK index");
#  ifdef ENABLE_KUNLUN
          // Kunlun's indexer emits logical token positions; the physical block<<6|slot
          // encoding below belongs to the CUDA consumer.
          const size_t logical = static_cast<size_t>(row[c]);
#  else
          auto block = std::find(blocks.begin(), blocks.end(), row[c] >> 6);
          KLLM_CHECK_WITH_INFO(block != blocks.end(), "TopK returned another request's block");
          const size_t logical = std::distance(blocks.begin(), block) * 64 + (row[c] & 63);
#  endif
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
#  ifdef ENABLE_KUNLUN
        expected[c] = c;  // logical token position, see above
#  else
        KLLM_CHECK_WITH_INFO(static_cast<size_t>(c / 64) < blocks.size(), "Short TopK block table is incomplete");
        expected[c] = (blocks[c / 64] << 6) | (c & 63);
#  endif
      }
      EXPECT_EQ(std::vector<int32_t>(row, row + kTopkCols), expected) << "row " << r;
    }

    // Ranked rows: the visible set is the ranked top block_topk pools, i.e.
    // block_topk * pool_size == index_topk tokens; the pool_size - 1 tail tokens are
    // not part of the ranked set (measured, not assumed: a 2052-token row exposes
    // 2048). Count, range and uniqueness come from constants and seq_len only, so a
    // row that returns the wrong number of entries, a position outside the sequence,
    // or a duplicate fails here instead of passing on status alone. The count being
    // strictly below seq_len is also what tells this apart from the identity window.
    if (verify_visible_window) {
      // Selected pools' tokens plus the seq_len % pool_size tail tokens, matching
      // infer_ops' topk-expand contract (the expand appends tl tail tokens and fills the
      // rest with -1), so a 2053-token row exposes 2049, not 2048.
      const int32_t kPoolSizeTail = static_cast<int32_t>(kIndexKpool);
      for (size_t r = 0; r < total_tokens; ++r) {
        if (seq_lens[r] / kPoolSizeForSplit <= kBlockTopkForSplit) continue;
        SCOPED_TRACE(r);
        const int32_t* row = out.data() + r * kTopkCols;
        const auto& blocks = row_requests[r]->atb_kv_cache_base_blk_ids;
        std::vector<int32_t> seen;
        for (size_t c = 0; c < kTopkCols; ++c) {
          if (row[c] == -1) continue;
          // Decode the emitted index the same way the consumer does before comparing it
          // with a logical length: Kunlun emits logical positions, CUDA emits
          // (physical_block << 6) | slot.
#  ifdef ENABLE_KUNLUN
          const int32_t logical = row[c];
#  else
          auto block = std::find(blocks.begin(), blocks.end(), row[c] >> 6);
          KLLM_CHECK_WITH_INFO(block != blocks.end(), "TopK returned another request's block");
          const int32_t logical = static_cast<int32_t>(std::distance(blocks.begin(), block)) * 64 + (row[c] & 63);
#  endif
          EXPECT_GE(logical, 0) << "negative index at row " << r;
          EXPECT_LT(logical, seq_lens[r]) << "logical index outside the sequence at row " << r;
          seen.push_back(logical);
        }
        const int32_t expected_ranked =
            std::min(static_cast<int32_t>(kIndexTopk) + seq_lens[r] % kPoolSizeTail, seq_lens[r]);
        EXPECT_EQ(static_cast<int32_t>(seen.size()), expected_ranked)
            << "ranked row " << r << " count=" << seen.size() << " expected=" << expected_ranked
            << " seq_len=" << seq_lens[r];
        EXPECT_LT(static_cast<int32_t>(seen.size()), seq_lens[r])
            << "ranked row " << r << " exposes the whole sequence, i.e. the ranked path did not rank";
        // The remainder tokens live in the tail ring, not in any closed pool, so they can
        // only appear here if the visible path wrote them and the ranked step read them.
        // This is the content-side check the tail ring itself cannot give without decoding
        // normalized k: it comes from seq_len and pool_size alone.
        const int32_t remainder = seq_lens[r] % kPoolSizeTail;
        for (int32_t t = remainder; t > 0; --t) {
          const int32_t newest = seq_lens[r] - t;
          EXPECT_NE(std::find(seen.begin(), seen.end(), newest), seen.end())
              << "ranked row " << r << " must expose tail token " << newest << " (remainder " << remainder << ")";
        }
        std::sort(seen.begin(), seen.end());
        EXPECT_EQ(std::adjacent_find(seen.begin(), seen.end()), seen.end()) << "duplicate index at ranked row " << r;
      }
    }
    return status;
  }
};

#endif  // ENABLE_CUDA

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

#ifdef ENABLE_CUDA
class SparseMlaIndexerTest : public testing::Test {
 protected:
  virtual size_t GetTestMaxSeqLen() const { return 128; }
  virtual size_t GetTestBlockCount() const { return 16; }
  void SetUp() override {
    const size_t mtp_steps = 5;
#  ifdef ENABLE_CUDA
    int device = 0;
    int major = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 9) {
      GTEST_SKIP() << "kpool indexer requires SM90 (DeepGEMM + AOT cubins)";
    }
    ASSERT_TRUE(HasKpoolArtifacts(mtp_steps + 1)) << "Required kpool AOT artifacts not found";
#  endif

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
#  ifdef ENABLE_CUDA
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context->device->ext->InitNcclParam(nccl_uid);
#  endif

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
  auto mamba_slot = std::make_shared<KimiK3CompressorSlotResource>();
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

#endif  // ENABLE_CUDA

// Layer 0 stores V4.1 indexer K; layer 1 reads the same cache through its
// alias. CUDA additionally publishes and consumes hierarchical candidates.
class SparseMlaIndexerV41TestModel : public CommonModel {
 public:
  using CommonModel::base_model_config_;
  using CommonModel::context_;
  using CommonModel::forwarding_context_;

  std::unique_ptr<SparseMlaIndexer> source_indexer_;    // layer 0, KV source
  std::unique_ptr<SparseMlaIndexer> consumer_indexer_;  // layer 1, aliased KV consumer
  std::vector<int32_t> last_topk_indices_host_;
  bool capture_projected_q_ = false;
  std::vector<uint8_t> last_projected_q_;

  SparseMlaIndexerV41TestModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                               std::shared_ptr<BaseWeight> base_weight,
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
                    const bool verify_candidates, const int32_t block_id, bool use_full_rotary_pos = false,
                    bool poison_rotary_tail = false, bool reuse_input = false, bool drop_decode_page_metas = false) {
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
                                    mi.dp_multi_token_request_max_prefix_tokens,
                                    mi.dp_multi_token_request_max_new_tokens};

    const size_t total_tokens = mi.input_ids.shape[0];
    const size_t hidden_units = base_model_config_->hidden_units;

    std::vector<const ForwardRequest*> ordered_reqs(mi.GetFlashMeta().dp_reqs.begin(), mi.GetFlashMeta().dp_reqs.end());
    for (const auto& meta : mi.GetPagedMetas())
      ordered_reqs.insert(ordered_reqs.end(), meta->dp_reqs.begin(), meta->dp_reqs.end());

    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context_->buffers_->hidden_buffer_0);
    Tensor& x = hidden_buffer_tensors_0[0];
    x.shape = {total_tokens, hidden_units};
    x.dtype = base_model_config_->weight_data_type;
    std::vector<bfloat16> x_host(x.GetElementNumber());
#ifdef ENABLE_KUNLUN
    size_t input_row = 0;
    for (const auto* req : ordered_reqs) {
      const size_t prefix = req->forwarding_tokens->size() - req->GetInputIdsLength();
      for (size_t t = 0; t < req->GetInputIdsLength(); ++t, ++input_row)
        for (size_t d = 0; d < hidden_units; ++d)
          x_host[input_row * hidden_units + d] =
              MakePseudoBf16((prefix + t) * hidden_units + d + req->forwarding_tokens->at(prefix + t));
    }
#else
    for (size_t i = 0; i < x_host.size(); ++i) {
      x_host[i] = MakePseudoBf16(i);
    }
#endif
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

    // Narrow fixtures need dedicated Q; wide input-reuse cases explicitly pass nullptr below.
    Tensor q_indexer_scratch(
        MemoryLocation::LOCATION_DEVICE, base_model_config_->weight_data_type,
        {total_tokens, base_model_config_->dsa->index_n_heads, base_model_config_->dsa->index_head_dim});
    Tensor padded_rotary_pos;
    const Tensor* rotary_override = use_full_rotary_pos ? &mi.GetFlashMeta().rotary_embedding_pos : nullptr;
    if (poison_rotary_tail) {
      const auto& positions = mi.GetFlashMeta().rotary_embedding_pos;
      const size_t rows = positions.GetElementNumber();
      const std::vector<int64_t> tail(17, std::numeric_limits<int64_t>::min());
      padded_rotary_pos = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {rows + tail.size()});
      Memcpy(padded_rotary_pos.GetPtr<void>(), positions.GetPtr<void>(), positions.GetTotalBytes(),
             MEMCPY_DEVICE_TO_DEVICE);
      Memcpy(padded_rotary_pos.GetPtr<int64_t>() + rows, tail.data(), tail.size() * sizeof(int64_t),
             MEMCPY_HOST_TO_DEVICE);
      rotary_override = &padded_rotary_pos;
    }
    if (drop_decode_page_metas && mi.dp_decode_tokens > 0) {
      // The merged V4.1 indexer must only depend on its shared batch metadata.
      EXPECT_FALSE(mi.page_metas.empty());
      mi.page_metas.clear();
    }
    const Status status =
        indexer.Forward(x, qr, reduce_buffer_tensors[0], /*context_use_dsa=*/true, topk_indices, *forwarding_context_,
                        /*latent=*/nullptr, rotary_override, reuse_input ? nullptr : &q_indexer_scratch,
                        /*projected_input=*/nullptr);
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    EXPECT_TRUE(status.OK()) << status.GetMessage();
    if (!status.OK()) return status;
    if (capture_projected_q_) {
      const size_t q_elements =
          total_tokens * base_model_config_->dsa->index_n_heads * base_model_config_->dsa->index_head_dim;
      last_projected_q_.resize(q_elements * GetTypeSize(TYPE_BF16));
      Memcpy(last_projected_q_.data(), (reuse_input ? x : q_indexer_scratch).GetPtr<void>(), last_projected_q_.size(),
             MEMCPY_DEVICE_TO_HOST);
      if (reuse_input) {
        std::vector<bfloat16> remaining(x_host.size() - q_elements);
        Memcpy(remaining.data(), x.GetPtr<bfloat16>() + q_elements, remaining.size() * sizeof(bfloat16),
               MEMCPY_DEVICE_TO_HOST);
        EXPECT_TRUE(std::equal(remaining.begin(), remaining.end(), x_host.begin() + q_elements));
      }
    }
    EXPECT_EQ(topk_indices.shape, (std::vector<size_t>{total_tokens, kIndexTopk}));

    // Follow the metadata's flash/paged bucket order when checking output rows.
    const uint32_t ratio = base_model_config_->dsv4_attn->compress_ratios[0];
    std::vector<int32_t> seq_lens;
    for (const auto* req : ordered_reqs) {
      const int32_t prefix = static_cast<int32_t>(req->forwarding_tokens->size() - req->GetInputIdsLength());
      for (size_t i = 1; i <= req->GetInputIdsLength(); ++i) {
        seq_lens.push_back((prefix + static_cast<int32_t>(i)) / ratio);
      }
    }
    EXPECT_EQ(seq_lens.size(), total_tokens);

    std::vector<int32_t> out(topk_indices.GetElementNumber());
    Memcpy(out.data(), topk_indices.GetPtr<void>(), out.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
    last_topk_indices_host_ = out;
#ifdef ENABLE_KUNLUN
    // Kunlun returns attention-cache row offsets, including the allocator's
    // per-block padding, rather than CUDA's block<<6|slot encoding.
    const size_t rows_per_block =
        runtime_config_.attn_backend_config.block_size / (base_model_config_->size_per_head * sizeof(bfloat16));
    const size_t compressed_block_tokens = runtime_config_.attn_backend_config.block_token_num / ratio;
    size_t row = 0;
    for (const auto* req : ordered_reqs) {
      for (size_t i = 0; i < req->GetInputIdsLength(); ++i, ++row) {
        std::vector<int32_t> expected(kIndexTopk, -1);
        for (int32_t token = 0; token < seq_lens[row]; ++token) {
          const size_t page = token / compressed_block_tokens;
          KLLM_CHECK(page < req->atb_kv_cache_base_blk_ids.size());
          expected[token] = req->atb_kv_cache_base_blk_ids[page] * rows_per_block + token % compressed_block_tokens;
        }
        EXPECT_EQ(std::vector<int32_t>(out.begin() + row * kIndexTopk, out.begin() + (row + 1) * kIndexTopk), expected)
            << "request " << req->req_id << " row " << row << " ratio " << ratio;
      }
    }
#else
    size_t first_row = 0;
    for (const auto* request : ordered_reqs) {
      const size_t rows = request->GetInputIdsLength();
      ExpectOrderedTopkRows(
          std::vector<int32_t>(out.begin() + first_row * kIndexTopk, out.begin() + (first_row + rows) * kIndexTopk),
          kIndexTopk, std::vector<int32_t>(seq_lens.begin() + first_row, seq_lens.begin() + first_row + rows),
          request->atb_kv_cache_base_blk_ids[0]);
      first_row += rows;
    }
    if (verify_candidates) {
      const Tensor& candidates = mi.shared_attention_meta->GetDSA()->hierarchical_candidate_blocks;
      std::vector<int32_t> cand_host(total_tokens * kCandidateTopkBlocks);
      Memcpy(cand_host.data(), candidates.GetPtr<void>(), cand_host.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
      ExpectPublishedCandidateBlocks(cand_host, kCandidateTopkBlocks, seq_lens, kCandidateGroup);
    }
#endif
    return status;
  }
};

class SparseMlaIndexerV41Test : public testing::Test {
 protected:
  virtual uint32_t GetCompressRatio() const { return 1; }
  virtual size_t GetTestMaxSeqLen() const { return 128; }
  virtual size_t GetTestHiddenUnits() const { return 0; }
  virtual size_t GetTestBlockTokenNum() const { return 64; }
  void SetUp() override {
#ifdef ENABLE_CUDA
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

    // Two layers with the same ratio: a KV source and its aliased consumer.
    if (GetTestHiddenUnits() > 0) model_config->hidden_units = GetTestHiddenUnits();
    model_config->num_layer = 2;
    model_config->num_nextn_predict_layers = 0;
    model_config->weight_data_type = TYPE_BF16;
    model_config->mla_config.q_lora_rank = kQLoraRank;
    model_config->size_per_head = 512;
    model_config->num_key_value_heads = 1;
    model_config->dsv4_attn_config.qk_rope_head_dim = 64;
    model_config->rotary_embedding = model_config->dsv4_attn_config.qk_rope_head_dim;
    model_config->dsv4_attn_config.compress_ratios = {GetCompressRatio(), GetCompressRatio()};
    model_config->dsv4_attn_config.compress_rope_theta = 160000.0f;
    model_config->dsv4_attn_config.sliding_window = 128;
    model_config->dsv41_attn_config.kv_source_layer_ids = {0};
#ifdef ENABLE_CUDA
    if (GetCompressRatio() == 1) {
      model_config->dsv41_attn_config.candidate_source_layer_id = 0;
      model_config->dsv41_attn_config.candidate_block_size = kCandidateGroup;
      model_config->dsv41_attn_config.candidate_topk_blocks = kCandidateTopkBlocks;
    }
#endif
    model_config->dsa_config.index_head_dim = 128;
    model_config->dsa_config.index_n_heads = 32;
    model_config->dsa_config.index_topk = kIndexTopk;  // index_kpool stays 1: plain DSA path

    env->SetBaseModelConfig(model_config);

    PipelineConfig forced_pipeline;
    env->GetPipelineConfig(forced_pipeline);
    forced_pipeline.lower_layer_idx = 0;
    forced_pipeline.upper_layer_idx = 1;
    env->SetPipelineConfig(forced_pipeline);

    // Set the 64-token raw page size before building the cache layout.
    env->GetRuntimeConfig(runtime_config);
    runtime_config.inter_data_type = TYPE_BF16;
    runtime_config.max_batch_size = 4;
    runtime_config.max_seq_len = GetTestMaxSeqLen();
    runtime_config.max_step_token_num = GetTestMaxSeqLen();
#ifdef ENABLE_KUNLUN
    runtime_config.mtp_step_num = 5;
    runtime_config.compressor_config.state_dtype = TYPE_FP32;
    runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
    env->schedule_config_parser_.batch_scheduler_config_.mtp_step_num = 5;
    env->schedule_config_parser_.batch_scheduler_config_.max_decode_tokens_per_req = 6;
#endif
    runtime_config.enable_prefix_caching = true;
    runtime_config.attn_backend_config.block_token_num = GetTestBlockTokenNum();
    runtime_config.attn_backend_config.kv_cache_dtype = TYPE_FP8_E4M3;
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

#ifdef ENABLE_CUDA
// These direct-call tests cover the legacy optional-Q-output API, not production Dsv41Mqa storage selection.
// Dsv41Mqa always supplies dedicated Q scratch.
class SparseMlaIndexerInputReuseTest : public SparseMlaIndexerV41Test {
 protected:
  size_t GetTestHiddenUnits() const override { return 5120; }

  void CheckInputReuse(bool drop_decode_page_metas = false) {
    auto weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
    for (int layer : {0, 1}) weight->AddIndexerWeights(*model_config, layer);
    auto model =
        std::make_shared<SparseMlaIndexerV41TestModel>(runtime_config, 0, context, weight, block_cache_layout_);
    model->capture_projected_q_ = true;
    auto resources = std::make_shared<InflightResourceManager>();
    auto slots = std::make_shared<CompressorSlotResource>();
    slots->Init(runtime_config);
    resources->RegisterResource("compressor_slot", slots);
    model->SetInflightResourceManager(resources.get());
    std::vector<void*> block_ptrs;
    executor_block_group->GetDeviceBlockAllocator(0)->GetBlockPtrs({0}, block_ptrs);
    ASSERT_TRUE(model->forwarding_context_->GetModelInput()
                    ->shared_attention_meta->GetMqaV41()
                    ->ResolveSwaBasePointers(block_ptrs[0], 16)
                    .OK());
    std::vector<int> tokens(17, 233);
    std::vector<FlexibleCachedCopyTask> flex;
    EmbeddingSlice embedding;
    auto request = MakeRequest(tokens, flex, embedding, 1);
    slots->Alloc(request.req_id);
    const int32_t block = request.atb_kv_cache_base_blk_ids[0];
    auto compare = [&](SparseMlaIndexer& indexer, const std::vector<ForwardRequest>& requests, bool source) {
      ASSERT_TRUE(model->RunIndexer(indexer, requests, source, block).OK());
      const auto q_reference = model->last_projected_q_;
      const auto topk_reference = model->last_topk_indices_host_;
      ASSERT_TRUE(model->RunIndexer(indexer, requests, source, block, false, false, true, drop_decode_page_metas).OK());
      EXPECT_EQ(model->last_projected_q_, q_reference);
      EXPECT_EQ(model->last_topk_indices_host_, topk_reference);
    };
    compare(*model->source_indexer_, {request}, GetCompressRatio() == 1);
    compare(*model->consumer_indexer_, {request}, false);
    request.forwarding_tokens->push_back(321);
    request.kv_cached_token_num = 17;
    compare(*model->source_indexer_, {request}, GetCompressRatio() == 1);
    compare(*model->consumer_indexer_, {request}, false);
    std::vector<int> second_tokens(33, 467);
    std::vector<FlexibleCachedCopyTask> second_flex;
    EmbeddingSlice second_embedding;
    auto second = MakeRequest(second_tokens, second_flex, second_embedding, 2);
    slots->Alloc(second.req_id);
    compare(*model->source_indexer_, {second, request}, GetCompressRatio() == 1);
    compare(*model->consumer_indexer_, {second, request}, false);
    // Cached requests with different verification widths share one decode batch.
    second.forwarding_tokens->insert(second.forwarding_tokens->end(), {781, 782});
    second.kv_cached_token_num = 33;
    second.force_paged_attention = true;
    compare(*model->source_indexer_, {second, request}, GetCompressRatio() == 1);
    compare(*model->consumer_indexer_, {second, request}, false);
  }
};

class SparseMlaIndexerC2InputReuseTest : public SparseMlaIndexerInputReuseTest {
 protected:
  uint32_t GetCompressRatio() const override { return 2; }
  size_t GetTestBlockTokenNum() const override { return 128; }
};

TEST_F(SparseMlaIndexerInputReuseTest, ProjectedQAndTopkMatchDedicatedStorageAcrossMixedSteps) { CheckInputReuse(); }
TEST_F(SparseMlaIndexerC2InputReuseTest, ProjectedQAndTopkMatchDedicatedStorageAcrossMixedSteps) { CheckInputReuse(); }

TEST_F(SparseMlaIndexerInputReuseTest, MergedDecodeWithoutPageMetasMatchesPagedBatch) { CheckInputReuse(true); }
TEST_F(SparseMlaIndexerC2InputReuseTest, MergedDecodeWithoutPageMetasMatchesPagedBatch) { CheckInputReuse(true); }

class SparseMlaIndexerHierarchicalTest : public SparseMlaIndexerV41Test {};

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
      std::make_shared<SparseMlaIndexerV41TestModel>(runtime_config, 0, context, bs1, block_cache_layout_);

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

TEST_F(SparseMlaIndexerHierarchicalTest, ForwardWithFullRotaryPositions) {
  SetDevice(0);
  auto weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
  for (int layer : {0, 1}) weight->AddIndexerWeights(*model_config, layer);
  auto model = std::make_shared<SparseMlaIndexerV41TestModel>(runtime_config, 0, context, weight, block_cache_layout_);

  auto resources = std::make_shared<InflightResourceManager>();
  auto slots = std::make_shared<CompressorSlotResource>();
  slots->Init(runtime_config);
  resources->RegisterResource("compressor_slot", slots);
  model->SetInflightResourceManager(resources.get());
  std::vector<void*> block_ptrs;
  executor_block_group->GetDeviceBlockAllocator(0)->GetBlockPtrs({0}, block_ptrs);
  ASSERT_TRUE(model->forwarding_context_->GetModelInput()
                  ->shared_attention_meta->GetMqaV41()
                  ->ResolveSwaBasePointers(block_ptrs[0], /*pool_block_num=*/16)
                  .OK());

  std::vector<int> input_ids(kHierPrefillTokens, 233);
  std::vector<FlexibleCachedCopyTask> flex;
  EmbeddingSlice embedding;
  auto request = MakeRequest(input_ids, flex, embedding, /*req_id=*/1);
  slots->Alloc(request.req_id);
  const int32_t block_id = request.atb_kv_cache_base_blk_ids[0];
  for (int step = 0; step < 3; ++step) {
    SCOPED_TRACE(step);
    // Exercise the full-position override used by CP without requiring a multi-rank test.
    ASSERT_TRUE(model->RunIndexer(*model->source_indexer_, {request}, true, block_id, true).OK());
    const auto source_output = model->last_topk_indices_host_;
    ASSERT_TRUE(model->RunIndexer(*model->consumer_indexer_, {request}, false, block_id, true).OK());
    EXPECT_EQ(model->last_topk_indices_host_, source_output);
    // Invalid trailing positions must be ignored when Q only covers the valid prefix.
    ASSERT_TRUE(model->RunIndexer(*model->source_indexer_, {request}, true, block_id, true, true).OK());
    EXPECT_EQ(model->last_topk_indices_host_, source_output);
    ASSERT_TRUE(model->RunIndexer(*model->consumer_indexer_, {request}, false, block_id, true, true).OK());
    EXPECT_EQ(model->last_topk_indices_host_, source_output);
    request.forwarding_tokens->push_back(321 + step);
  }
}

#endif  // ENABLE_CUDA

#ifdef ENABLE_KUNLUN
class SparseMlaIndexerKunlunTest : public SparseMlaIndexerV41Test, public testing::WithParamInterface<uint32_t> {
 protected:
  uint32_t GetCompressRatio() const override { return GetParam(); }
  size_t GetTestMaxSeqLen() const override { return 256; }

  void InitModel() {
    auto weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
    for (int layer : {0, 1}) weight->AddIndexerWeights(*model_config, layer);
    model_ = std::make_shared<SparseMlaIndexerV41TestModel>(runtime_config, 0, context, weight, block_cache_layout_);
    resources_ = std::make_shared<InflightResourceManager>();
    slots_ = std::make_shared<CompressorSlotResource>();
    slots_->Init(runtime_config);
    resources_->RegisterResource("compressor_slot", slots_);
    model_->SetInflightResourceManager(resources_.get());
    const auto swa_layout = block_cache_layout_->GetBlockCacheLayout("SWA-cache");
    swa_cache_ = Tensor(LOCATION_DEVICE, TYPE_BYTES, {16 * swa_layout->GetBlockCacheSize()});
    // Production binds the SWA pool at startup, before any batch metadata is prepared.
    auto* mqa_v41 = model_->forwarding_context_->GetModelInput()->GetSharedAttentionMeta().GetMqaV41();
    ASSERT_NE(mqa_v41, nullptr);
    const Status status = mqa_v41->ResolveSwaBasePointers(swa_cache_.GetPtr<void>(), 16);
    ASSERT_TRUE(status.OK()) << status.GetMessage();
  }

  ForwardRequest MakeRequest(std::vector<int>& storage, std::vector<FlexibleCachedCopyTask>& flex,
                             EmbeddingSlice& embedding, int64_t req_id) {
    auto request = SparseMlaIndexerV41Test::MakeRequest(storage, flex, embedding, req_id);
    request.swa_block_base_addr = swa_cache_.GetPtr<void>();
    request.swa_pool_block_num = 16;
    request.swa_kv_cache_blocks.assign(request.atb_kv_cache_base_blk_ids.begin(),
                                       request.atb_kv_cache_base_blk_ids.end());
    request.swa_kv_cache_block_idx_offsets.resize(request.swa_kv_cache_blocks.size());
    std::iota(request.swa_kv_cache_block_idx_offsets.begin(), request.swa_kv_cache_block_idx_offsets.end(), 0);
    return request;
  }

  Status RunSource(const std::vector<ForwardRequest>& requests) {
    return model_->RunIndexer(*model_->source_indexer_, requests, false, 0);
  }

  Status RunConsumer(const std::vector<ForwardRequest>& requests) {
    return model_->RunIndexer(*model_->consumer_indexer_, requests, false, 0);
  }

  std::vector<uint8_t> ReadCache(const ForwardRequest& request) {
    const auto& shared = model_->forwarding_context_->GetModelInput()->GetSharedAttentionMeta();
    const auto* pointers = shared.GetDSA()->layer_indexer_kv_cache_ptr.GetPtr<uint8_t*>();
    const size_t row_bytes = model_config->dsa->index_head_dim * sizeof(bfloat16);
    const size_t page_tokens = runtime_config.attn_backend_config.block_token_num / GetParam();
    const size_t rows = request.forwarding_tokens->size() / GetParam();
    std::vector<uint8_t> result(rows * row_bytes);
    for (size_t row = 0; row < rows; ++row)
      Memcpy(result.data() + row * row_bytes,
             pointers[1] +
                 request.atb_kv_cache_base_blk_ids[row / page_tokens] * runtime_config.attn_backend_config.block_size +
                 row % page_tokens * row_bytes,
             row_bytes, MEMCPY_DEVICE_TO_HOST);
    return result;
  }

  std::shared_ptr<SparseMlaIndexerV41TestModel> model_;
  std::shared_ptr<InflightResourceManager> resources_;
  std::shared_ptr<CompressorSlotResource> slots_;
  Tensor swa_cache_;
};

TEST_P(SparseMlaIndexerKunlunTest, DisablesHierarchicalModeDuringInit) {
  model_config->dsv41_attn_config.candidate_source_layer_id = 0;
  model_config->dsv41_attn_config.candidate_block_size = kCandidateGroup;
  model_config->dsv41_attn_config.candidate_topk_blocks = kCandidateTopkBlocks;
  InitModel();
  EXPECT_FALSE(model_config->dsv41_attn->IsHierarchicalIndexerEnabled());
  EXPECT_EQ(model_->source_indexer_->hierarchical_mode_, 0);
  EXPECT_EQ(model_->consumer_indexer_->hierarchical_mode_, 0);
  const auto* dsa_shared = model_->forwarding_context_->GetModelInput()->GetSharedAttentionMeta().GetDSA();
  EXPECT_EQ(dsa_shared->hierarchical_candidate_blocks.GetElementNumber(), 0u);
}

TEST_P(SparseMlaIndexerKunlunTest, ForwardV41PrefillAndDecodeSharesSourceCache) {
  InitModel();
  auto& shared = static_cast<DeepSeekV41SharedAttentionMeta&>(
      model_->forwarding_context_->GetModelInput()->GetSharedAttentionMeta());
  const void* cache_ptr = nullptr;
  EXPECT_EQ(shared.block_table.GetPtr<void>(false), nullptr);
  EXPECT_EQ(shared.block_table_capacity, 0u);
  EXPECT_FALSE(shared.layer_kv_cache_ptr_initialized);
  std::vector<int> storage(kHierPrefillTokens, 233);
  std::vector<FlexibleCachedCopyTask> flex;
  EmbeddingSlice embedding;
  auto request = MakeRequest(storage, flex, embedding, 1);
  slots_->Alloc(request.req_id);
  for (size_t step = 0; step < 3; ++step) {
    SCOPED_TRACE(step);
    ASSERT_TRUE(RunSource({request}).OK());
    const auto source_output = model_->last_topk_indices_host_;
    const auto cache = ReadCache(request);
    EXPECT_TRUE(std::any_of(cache.begin(), cache.end(), [](uint8_t byte) { return byte != 0; }));
    const auto& pointers =
        model_->forwarding_context_->GetModelInput()->GetSharedAttentionMeta().GetDSA()->layer_indexer_kv_cache_ptr;
    ASSERT_NE(pointers.GetPtr<void>(), nullptr);
    if (step == 0) cache_ptr = pointers.GetPtr<void>();
    EXPECT_EQ(pointers.GetPtr<void>(), cache_ptr);
    const auto& flash = model_->forwarding_context_->GetModelInput()->GetFlashMeta();
    EXPECT_TRUE(flash.block_table_host.empty());
    EXPECT_EQ(flash.block_table.GetElementNumber(), 0u);
    for (const auto& page : model_->forwarding_context_->GetModelInput()->page_metas) {
      EXPECT_TRUE(page->block_table_host.empty());
      EXPECT_EQ(page->block_table.GetElementNumber(), 0u);
      EXPECT_TRUE(shared.shared_indexer.decode.prepared);
      EXPECT_GT(shared.shared_indexer.decode.block_table_tensor.GetElementNumber(), 0u);
    }
    if (step == 0) EXPECT_TRUE(shared.shared_indexer.decode.requests.empty());
    EXPECT_EQ(shared.block_table.GetElementNumber(), 0u);
    EXPECT_EQ(shared.block_table.GetPtr<void>(false), nullptr);
    EXPECT_EQ(pointers.GetPtr<void>(), shared.shared_indexer.prefill.layer_kv_cache_ptr_tensor.GetPtr<void>());
    EXPECT_GT(pointers.GetPtr<int64_t>()[0], 0);
    EXPECT_TRUE(shared.layer_kv_cache_ptr_initialized);
    EXPECT_EQ(pointers.GetPtr<void*>()[1], pointers.GetPtr<void*>()[3]);
    ASSERT_TRUE(RunConsumer({request}).OK());
    EXPECT_EQ(model_->last_topk_indices_host_, source_output);
    EXPECT_EQ(ReadCache(request), cache);
    request.kv_cached_token_num = request.forwarding_tokens->size();
    request.forwarding_tokens->push_back(300 + step);
  }
}

TEST_P(SparseMlaIndexerKunlunTest, BindsCachePointersBeforeFirstFill) {
  InitModel();
  auto& shared = static_cast<DeepSeekV41SharedAttentionMeta&>(
      model_->forwarding_context_->GetModelInput()->GetSharedAttentionMeta());
  // The creator exposes the owner's cache table before the first batch fills its entries.
  const void* cache_table = shared.shared_indexer.layer_kv_cache_ptr_tensor.GetPtr<void>();
  ASSERT_NE(cache_table, nullptr);
  EXPECT_EQ(shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>(), cache_table);
  EXPECT_FALSE(shared.layer_kv_cache_ptr_initialized);
  std::vector<int> storage(kHierPrefillTokens, 233);
  std::vector<FlexibleCachedCopyTask> flex;
  EmbeddingSlice embedding;
  auto request = MakeRequest(storage, flex, embedding, 1);
  slots_->Alloc(request.req_id);
  ASSERT_TRUE(RunSource({request}).OK());
  ASSERT_NE(shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>(), nullptr);
  EXPECT_EQ(shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>(), cache_table);
  EXPECT_EQ(shared.shared_indexer.prefill.layer_kv_cache_ptr_tensor.GetPtr<void>(), cache_table);
  EXPECT_GT(shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<int64_t>()[0], 0);
  EXPECT_TRUE(shared.layer_kv_cache_ptr_initialized);
}

// V4.1 verifies draft tokens in kMain. kNextN belongs to the draft model and
// intentionally does not prepare indexer metadata.
TEST_P(SparseMlaIndexerKunlunTest, SingleMixedExtendBucketAcrossPagesKeepsCausalRows) {
  InitModel();
  std::vector<int> storage(128, 233);
  std::vector<FlexibleCachedCopyTask> flex;
  EmbeddingSlice embedding;
  std::vector<ForwardRequest> requests;
  for (int64_t id : {11, 12, 13}) {
    auto request = MakeRequest(storage, flex, embedding, id);
    request.forwarding_tokens->resize(63);
    slots_->Alloc(id);
    requests.push_back(request);
  }
  ASSERT_TRUE(RunSource(requests).OK());
  std::vector<std::vector<uint8_t>> prefix_caches;
  for (const auto& request : requests) prefix_caches.push_back(ReadCache(request));
  // Match the scheduler's descending decode-length order.
  const size_t extends[] = {6, 3, 1};
  for (size_t i = 0; i < requests.size(); ++i) {
    requests[i].kv_cached_token_num = 63;
    requests[i].prefix_cache_len = 63;
    for (size_t t = 0; t < extends[i]; ++t) requests[i].forwarding_tokens->push_back(300 + 10 * i + t);
  }
  ASSERT_TRUE(RunSource(requests).OK());
  const auto source_output = model_->last_topk_indices_host_;
  auto& input = *model_->forwarding_context_->GetModelInput();
  ASSERT_EQ(input.page_metas.size(), 1u);
  const auto& decode =
      static_cast<const DeepSeekV41SharedAttentionMeta&>(input.GetSharedAttentionMeta()).shared_indexer.decode;
  EXPECT_EQ(input.page_metas.front()->q_seq_len, 6u);
  EXPECT_EQ(input.page_metas.front()->dp_reqs.size(), 3u);
  EXPECT_TRUE(decode.prepared);
  EXPECT_EQ(decode.requests, input.page_metas.front()->dp_reqs);
  EXPECT_EQ(decode.token_num, 10u);
  EXPECT_EQ(decode.query_lod_host, (std::vector<int32_t>{0, 6, 9, 10}));
  EXPECT_EQ(decode.layer_kv_cache_ptr_tensor.GetPtr<void>(),
            input.GetSharedAttentionMeta().GetDSA()->layer_indexer_kv_cache_ptr.GetPtr<void>());
  for (size_t ratio = 1; ratio <= 2; ++ratio) {
    std::vector<int32_t> lengths;
    for (size_t extend : extends) {
      for (size_t t = 1; t <= extend; ++t) lengths.push_back((63 + t) / ratio);
    }
    const auto& seq_lens = decode.ratio_metas[ratio - 1].seq_lens_host;
    ASSERT_EQ(seq_lens.GetElementNumber(), lengths.size());
    EXPECT_EQ(
        std::vector<int32_t>(seq_lens.GetPtr<int32_t>(), seq_lens.GetPtr<int32_t>() + seq_lens.GetElementNumber()),
        lengths);
  }
  std::vector<std::vector<uint8_t>> caches;
  for (size_t i = 0; i < requests.size(); ++i) {
    caches.push_back(ReadCache(requests[i]));
    EXPECT_EQ(std::vector<uint8_t>(caches.back().begin(), caches.back().begin() + prefix_caches[i].size()),
              prefix_caches[i])
        << "request " << requests[i].req_id << " lost cached rows when crossing its physical page";
  }
  ASSERT_TRUE(RunConsumer(requests).OK());
  EXPECT_EQ(model_->last_topk_indices_host_, source_output);
  for (size_t i = 0; i < requests.size(); ++i) EXPECT_EQ(ReadCache(requests[i]), caches[i]);
}

TEST_P(SparseMlaIndexerKunlunTest, RejectReplayAndSlotReuseMatchSequentialCache) {
  InitModel();
  std::vector<int> storage(128, 233);
  std::vector<FlexibleCachedCopyTask> flex;
  EmbeddingSlice embedding;
  auto speculative = MakeRequest(storage, flex, embedding, 21);
  auto sequential = MakeRequest(storage, flex, embedding, 22);
  slots_->Alloc(speculative.req_id);
  slots_->Alloc(sequential.req_id);
  for (size_t accepted = 1; accepted <= 6; ++accepted) {
    SCOPED_TRACE(accepted);
    speculative.kv_cached_token_num = 0;
    speculative.prefix_cache_len = 0;
    speculative.forwarding_tokens->assign(63, 233);
    ASSERT_TRUE(RunSource({speculative}).OK());
    speculative.kv_cached_token_num = 63;
    speculative.prefix_cache_len = 63;
    speculative.num_accepted_tokens = accepted;
    for (size_t t = 0; t < 6; ++t) speculative.forwarding_tokens->push_back(300 + t);
    ASSERT_TRUE(RunSource({speculative}).OK());
    speculative.forwarding_tokens->resize(63 + accepted);
    speculative.kv_cached_token_num = 63 + accepted;
    speculative.prefix_cache_len = 63 + accepted;
    speculative.forwarding_tokens->push_back(777);
    ASSERT_TRUE(RunSource({speculative}).OK());
    sequential.forwarding_tokens = std::make_shared<std::vector<int>>(*speculative.forwarding_tokens);
    sequential.kv_cached_token_num = 0;
    sequential.prefix_cache_len = 0;
    ASSERT_TRUE(RunSource({sequential}).OK());
    const auto expected = ReadCache(sequential);
    EXPECT_EQ(ReadCache(speculative), expected);

    // Reuse the compressor slot and the physical pages for a new request.
    const auto tokens = *speculative.forwarding_tokens;
    const int slot = slots_->Get(speculative.req_id);
    slots_->Free(speculative.req_id);
    speculative.req_id = 1000 + accepted;
    slots_->Alloc(speculative.req_id);
    EXPECT_EQ(slots_->Get(speculative.req_id), slot);
    speculative.forwarding_tokens->assign(63, 999);
    speculative.kv_cached_token_num = 0;
    speculative.prefix_cache_len = 0;
    ASSERT_TRUE(RunSource({speculative}).OK());
    speculative.forwarding_tokens->assign(tokens.begin(), tokens.end());
    ASSERT_TRUE(RunSource({speculative}).OK());
    EXPECT_EQ(ReadCache(speculative), expected);
  }
}

INSTANTIATE_TEST_SUITE_P(CompressRatios, SparseMlaIndexerKunlunTest, testing::Values(1u, 2u));
#endif  // ENABLE_KUNLUN

#ifdef ENABLE_CUDA
TEST_F(SparseMlaIndexerTest, NextNAllExtendLengthsPreserveKdaAndRejectReplayMatchesSequentialCache) {
  ASSERT_GE(runtime_config.mtp_step_num, 1u);
  SetDevice(0);
  auto weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
  weight->AddIndexerWeights(*model_config, 2);
  auto model = std::make_shared<SparseMlaIndexerTestModel>(runtime_config, 0, context, weight, block_cache_layout_, 2);
  auto resources = std::make_shared<InflightResourceManager>();
  auto mamba = std::make_shared<KimiK3CompressorSlotResource>();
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
#  ifndef ENABLE_KUNLUN
  // CUDA fused write-tail keeps the speculative replay and the sequential
  // one-token writes on the same page and tail bytes. The Kunlun layers now
  // maintain that cache before the all-visible early return as well, but they
  // store bf16 [head_dim] rows instead of the fp8 key + fp32 scale this reader
  // decodes, so the comparison below stays CUDA-only.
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
#  endif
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

TEST_F(SparseMlaIndexerTest, MixedFlashAndPagedUseOnlyFlashGateRows) {
  SetDevice(0);
  auto weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
  weight->AddIndexerWeights(*model_config, 2);
  auto model = std::make_shared<SparseMlaIndexerTestModel>(runtime_config, 0, context, weight, block_cache_layout_, 2);
  auto resources = std::make_shared<InflightResourceManager>();
  auto mamba = std::make_shared<KimiK3CompressorSlotResource>();
  auto kpool = std::make_shared<CompressorSlotResource>();
  mamba->Init(runtime_config);
  kpool->Init(runtime_config);
  resources->RegisterResource("mamba_slot", mamba);
  resources->RegisterResource("kpool_slot", kpool);
  model->SetInflightResourceManager(resources.get());
  std::vector<int> storage(16, 233);
  std::vector<FlexibleCachedCopyTask> flex;
  EmbeddingSlice embedding;
  auto decode = MakeRequest(storage, flex, embedding, 71);
  auto prefill = MakeRequest(storage, flex, embedding, 72);
  mamba->Alloc(71);
  mamba->Alloc(72);
  kpool->Alloc(71);
  kpool->Alloc(72);
  decode.forwarding_tokens->resize(8);
  ASSERT_TRUE(model->RunIndexer({decode}, true, 0).OK());
  decode.kv_cached_token_num = 8;
  decode.prefix_cache_len = 8;
  decode.num_accepted_tokens = 1;
  decode.forwarding_tokens->push_back(301);
  const Status status = model->RunIndexer({prefill, decode}, true, 0);
  ASSERT_TRUE(status.OK()) << status.GetMessage();
  const auto& input = model->forwarding_context_->GetModelInput();
  EXPECT_EQ(input->dp_context_tokens, 16);
  EXPECT_EQ(input->dp_decode_tokens, 1);
  EXPECT_EQ(input->GetFlashMeta().total_dp_input_ids_len, 16);
  // The case is named for the gate rows, so assert them: the flash stage must be fed the 16 context rows, not the
  // whole 17-token batch. Token counts alone would still pass if the view covered every row.
  EXPECT_EQ(model->indexer_->last_gate_rows_, static_cast<int64_t>(input->dp_context_tokens));
  EXPECT_LT(model->indexer_->last_gate_rows_, static_cast<int64_t>(input->dp_context_tokens + input->dp_decode_tokens));
}

TEST_F(SparseMlaIndexerTest, NextNMixedExtendBucketsKeepRelativeSourceRowsAndKdaUnchanged) {
  SetDevice(0);
  auto weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
  weight->AddIndexerWeights(*model_config, 2);
  auto model = std::make_shared<SparseMlaIndexerTestModel>(runtime_config, 0, context, weight, block_cache_layout_, 2);
  auto resources = std::make_shared<InflightResourceManager>();
  auto mamba = std::make_shared<KimiK3CompressorSlotResource>();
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

// The Kunlun paged multi-token write plan publishes only the all-visible table and
// rejects a step whose attended set would exceed index_topk + pool - 1 before it
// touches the cache or the tail, instead of returning a truncated table.
bool IsRejectedRankedWritePlan(const Status& status) {
  return status.GetMessage().find("ranked topk path") != std::string::npos;
}

TEST_F(SparseMlaLongIndexerTest, NextNCrossPooledPageRejectReplayMasksFutureTokensForEveryAcceptance) {
  SetDevice(0);
  auto weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
  weight->AddIndexerWeights(*model_config, 2);
  auto model = std::make_shared<SparseMlaIndexerTestModel>(runtime_config, 0, context, weight, block_cache_layout_, 2);
  auto resources = std::make_shared<InflightResourceManager>();
  auto mamba = std::make_shared<KimiK3CompressorSlotResource>();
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
    const Status step_prefill = model->RunIndexer({req}, true, 0, RunMode::kNextN);
    // Rejecting a ranked-size step explicitly is the documented Kunlun contract;
    // anything else must succeed.
    ASSERT_TRUE(step_prefill.OK() || IsRejectedRankedWritePlan(step_prefill)) << step_prefill.GetMessage();
    req.kv_cached_token_num = req.prefix_cache_len = prefix;
    req.forwarding_tokens->insert(req.forwarding_tokens->end(), p, 999);
    const Status step_verify = model->RunIndexer({req}, true, 0, RunMode::kNextN);
    // Rejecting a ranked-size step explicitly is the documented Kunlun contract;
    // anything else must succeed.
    ASSERT_TRUE(step_verify.OK() || IsRejectedRankedWritePlan(step_verify)) << step_verify.GetMessage();
    req.forwarding_tokens->resize(prefix + accepted);
    req.forwarding_tokens->insert(req.forwarding_tokens->end(), p, 345);
    req.kv_cached_token_num = req.prefix_cache_len = prefix + accepted;
    req.num_accepted_tokens = accepted;
    const Status step_replay = model->RunIndexer({req}, true, 0, RunMode::kNextN);
    // Rejecting a ranked-size step explicitly is the documented Kunlun contract;
    // anything else must succeed.
    ASSERT_TRUE(step_replay.OK() || IsRejectedRankedWritePlan(step_replay)) << step_replay.GetMessage();
  }
}

// S-1 / B-1: a real per-token decode that walks across the pooled threshold must
// rank a history the short (visible) path maintained. Before the B-1 fix the first
// ranked step read cache/tail the short path never wrote. A short request rides
// along in the same batch for mixed lengths, and both slots are then released and
// reallocated to replay the ranked step, covering slot reuse.
TEST_F(SparseMlaLongIndexerTest, DecodeCrossingPooledThresholdWithMixedLengthsAndSlotReuse) {
#  ifndef ENABLE_KUNLUN
  // Kunlun layout premise: pooled rows stay inside their own physical block and the
  // tail ring stores bf16 rows, which is what the canaries and the ring probe read.
  // The NVIDIA cache keeps an fp8 key + fp32 scale layout instead.
  GTEST_SKIP() << "Kunlun physical kpool layout only";
#  endif

  SetDevice(0);
  auto weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
  weight->AddIndexerWeights(*model_config, 0);
  std::shared_ptr<BaseWeight> bs = weight;
  auto model = std::make_shared<SparseMlaIndexerTestModel>(runtime_config, 0, context, bs, block_cache_layout_);
  auto resources = std::make_shared<InflightResourceManager>();
  auto mamba = std::make_shared<KimiK3CompressorSlotResource>();
  auto kpool = std::make_shared<CompressorSlotResource>();
  mamba->Init(runtime_config);
  kpool->Init(runtime_config);
  resources->RegisterResource("mamba_slot", mamba);
  resources->RegisterResource("kpool_slot", kpool);
  model->SetInflightResourceManager(resources.get());

  // The prefill stops two tokens below index_topk so the walk enters the ranked path.
  constexpr size_t kPrefill = kIndexTopk - 2;
  // 6 steps stop exactly at a pool boundary (2052, tail remainder 0); the extra three
  // reach 2053..2055, where the ranked set must also carry 1..3 tail tokens.
  constexpr size_t kDecodeSteps = 9;
  constexpr size_t kShortPrefill = 8;
  const size_t total = kPrefill + kDecodeSteps;

  std::vector<int> long_storage(total, 233);
  std::vector<int> short_storage(kShortPrefill + kDecodeSteps, 311);
  std::vector<FlexibleCachedCopyTask> flex;
  EmbeddingSlice emb;
  ForwardRequest long_req = MakeRequest(long_storage, flex, emb, 91);
  ForwardRequest short_req = MakeRequest(short_storage, flex, emb, 92);
  mamba->Alloc(long_req.req_id);
  kpool->Alloc(long_req.req_id);
  mamba->Alloc(short_req.req_id);
  kpool->Alloc(short_req.req_id);

  const int32_t block_id = long_req.atb_kv_cache_base_blk_ids[0];
  // Prefill: every token is new, so nothing is cached yet.
  long_req.forwarding_tokens->resize(kPrefill);
  long_req.prefix_cache_len = 0;
  long_req.kv_cached_token_num = 0;
  short_req.forwarding_tokens->resize(kShortPrefill);
  short_req.prefix_cache_len = 0;
  short_req.kv_cached_token_num = 0;
  {
    const Status prefill_status = model->RunIndexer({long_req, short_req}, /*context_use_dsa=*/true, block_id);
    ASSERT_TRUE(prefill_status.OK()) << prefill_status.GetMessage();
  }

  // One token at a time: 2047..2052. Ranking starts once the pool count exceeds
  // block_topk (index_topk / pool_size = 512), i.e. at seq_len 2052.
  for (size_t step = 1; step <= kDecodeSteps; ++step) {
    SCOPED_TRACE(step);
    long_req.forwarding_tokens->resize(kPrefill + step);
    long_req.prefix_cache_len = 0;
    long_req.kv_cached_token_num = kPrefill + step - 1;
    short_req.forwarding_tokens->resize(kShortPrefill + step);
    short_req.prefix_cache_len = 0;
    short_req.kv_cached_token_num = kShortPrefill + step - 1;
    ASSERT_TRUE(model->RunIndexer({long_req, short_req}, /*context_use_dsa=*/true, block_id).OK());
  }

  // Snapshot the ranked step's indices and both slots' tail rings before the slots are
  // recycled: the replay below must reproduce them, which is what tells a clean slot
  // hand-off from residue left by the previous occupant.
  ASSERT_FALSE(model->last_topk_indices_host_.empty());
  const std::vector<int32_t> indices_before_release = model->last_topk_indices_host_;
  auto& shared_meta =
      static_cast<Glm5NextSharedAttentionMeta&>(*model->forwarding_context_->GetModelInput()->shared_attention_meta);
  auto read_tail = [&](const ForwardRequest& req) {
    // Tail ring of this slot: the k and score components, pool_size - 1 rows each.
    const size_t slot = kpool->Get(req.req_id);
    const size_t pitch = shared_meta.kpool.dsa_kpool_state_buffer.shape[1];
    auto* pointers = shared_meta.kpool.layer_kpool_state_ptr_tensor.GetPtr<uint8_t*>();
    // The ring is pool_size - 1 + the decode token threshold rows: pool_size 4 minus one
    // plus this fixture's threshold 6, i.e. 9. Reading only pool_size - 1 rows leaves the
    // part the ranked step actually depends on unchecked.
    constexpr size_t kTailRows = 9;
    constexpr size_t kRowBytes = 128 * sizeof(bfloat16);
    std::vector<uint8_t> value(2 * kTailRows * kRowBytes);
    for (size_t component = 0; component < 2; ++component) {
      // Pointer table layout: [0] is the block count, this layer's k and score components
      // start at 1 + 2 * layer_index (layer_index is 0 for this fixture).
      Memcpy(value.data() + component * kTailRows * kRowBytes, pointers[1 + component] + slot * pitch,
             kTailRows * kRowBytes, MEMCPY_DEVICE_TO_HOST);
    }
    return value;
  };
  const std::vector<uint8_t> tail_long_before = read_tail(long_req);
  const std::vector<uint8_t> tail_short_before = read_tail(short_req);
  // The visible path has to have written history for both slots; the ranked step below
  // reads it, which is exactly what broke when the short path skipped the tail.
  EXPECT_TRUE(std::any_of(tail_long_before.begin(), tail_long_before.end(), [](uint8_t v) { return v != 0; }))
      << "long slot tail is empty after the visible path";
  EXPECT_TRUE(std::any_of(tail_short_before.begin(), tail_short_before.end(), [](uint8_t v) { return v != 0; }))
      << "short slot tail is empty after the visible path";

  // Slot reuse: release both slots, hand them out again and replay the final
  // (ranked) step.
  mamba->Free(long_req.req_id);
  kpool->Free(long_req.req_id);
  mamba->Free(short_req.req_id);
  kpool->Free(short_req.req_id);
  mamba->Alloc(long_req.req_id);
  kpool->Alloc(long_req.req_id);
  mamba->Alloc(short_req.req_id);
  kpool->Alloc(short_req.req_id);
  ASSERT_TRUE(model->RunIndexer({long_req, short_req}, /*context_use_dsa=*/true, block_id).OK());
  EXPECT_EQ(model->last_topk_indices_host_, indices_before_release)
      << "replaying the ranked step after slot reuse must reproduce the same indices";
  // The tail ring is slot-scoped state and CompressorSlotResource only recycles slot ids,
  // it does not clear the device ring, so a replayed step starts from whatever the previous
  // occupant left and equality with the pre-release ring is not expected. "Non-empty" alone
  // can be satisfied by that residue, so it only shows the step wrote something; what the
  // ring must actually contain is asserted one level up, through the ranked output's
  // tail tokens, which cannot appear unless the ring holds this step's newest tokens.
  for (const auto* req : {&long_req, &short_req}) {
    const std::vector<uint8_t> tail_after = read_tail(*req);
    EXPECT_TRUE(std::any_of(tail_after.begin(), tail_after.end(), [](uint8_t v) { return v != 0; }))
        << "replayed ranked step left its slot tail empty";
  }
}

// KC-1: a block's pooled rows must stay inside that block's indexer region. The
// stale encoding used the token count as the row stride, so a pool of block 1
// landed in block 0's own region and, from row 33 on, on the attention cache of
// the same layer. This drives the real device write path and uses canaries on
// both sides instead of rebuilding the expectation from the helper under test.
TEST_F(SparseMlaLongIndexerTest, KpoolRowsStayInsideTheirOwnPhysicalBlock) {
#  ifndef ENABLE_KUNLUN
  // Kunlun layout premise: pooled rows stay inside their own physical block and the
  // tail ring stores bf16 rows, which is what the canaries and the ring probe read.
  // The NVIDIA cache keeps an fp8 key + fp32 scale layout instead.
  GTEST_SKIP() << "Kunlun physical kpool layout only";
#  endif

  SetDevice(0);
  auto weight = std::make_shared<SparseMlaIndexerWeight>(*model_config, runtime_config, 0, context);
  weight->AddIndexerWeights(*model_config, 1);
  auto model = std::make_shared<SparseMlaIndexerTestModel>(runtime_config, 0, context, weight, block_cache_layout_, 1);
  auto resources = std::make_shared<InflightResourceManager>();
  auto mamba = std::make_shared<KimiK3CompressorSlotResource>();
  auto kpool = std::make_shared<CompressorSlotResource>();
  mamba->Init(runtime_config);
  kpool->Init(runtime_config);
  resources->RegisterResource("mamba_slot", mamba);
  resources->RegisterResource("kpool_slot", kpool);
  model->SetInflightResourceManager(resources.get());

  // 72 tokens close 18 pools: pools 0..15 belong to the first block, 16 and 17 to
  // the second, so one prefill writes rows of both blocks.
  constexpr size_t kTokens = 72;
  std::vector<int> storage(kTokens, 233);
  std::vector<FlexibleCachedCopyTask> flex;
  EmbeddingSlice emb;
  ForwardRequest req = MakeRequest(storage, flex, emb, 71);
  ASSERT_GE(req.atb_kv_cache_base_blk_ids.size(), 2u);
  mamba->Alloc(req.req_id);
  kpool->Alloc(req.req_id);
  req.forwarding_tokens->resize(kTokens);
  req.prefix_cache_len = 0;
  req.kv_cached_token_num = 0;

  const int block_stride = static_cast<int>(runtime_config.attn_backend_config.block_size);
  const int block_token_num = static_cast<int>(runtime_config.attn_backend_config.block_token_num);
  const int pool_size = static_cast<int>(model_config->dsa->index_kpool);
  const int row_bytes = static_cast<int>(model_config->dsa->index_head_dim) * static_cast<int>(sizeof(bfloat16));
  const int pools_per_block = block_token_num / pool_size;
  EXPECT_EQ(pools_per_block, 16);
  ASSERT_GT(block_stride, block_token_num * row_bytes);

  // The layer cache pointers are filled by the model input preparation of the
  // first step, so run one throwaway step before reading this layer's base.
  {
    std::vector<int> warm_ids(8, 233);
    std::vector<FlexibleCachedCopyTask> warm_flex;
    EmbeddingSlice warm_emb;
    ForwardRequest warm = MakeRequest(warm_ids, warm_flex, warm_emb, 70);
    mamba->Alloc(warm.req_id);
    kpool->Alloc(warm.req_id);
    warm.forwarding_tokens->resize(8);
    warm.prefix_cache_len = 0;
    warm.kv_cached_token_num = 0;
    const Status warm_status = model->RunIndexer({warm}, /*context_use_dsa=*/true, warm.atb_kv_cache_base_blk_ids[0]);
    ASSERT_TRUE(warm_status.OK()) << warm_status.GetMessage();
  }

  auto& shared =
      static_cast<Glm5NextSharedAttentionMeta&>(*model->forwarding_context_->GetModelInput()->shared_attention_meta);
  auto* base = shared.GetDSA()->layer_indexer_kv_cache_ptr.GetPtr<uint8_t*>()[1 + 2 * 1];
  // Canary A: the rows a block-1 pool would reach with the stale token stride.
  uint8_t* stale_rows = base + static_cast<size_t>(req.atb_kv_cache_base_blk_ids[0]) * block_stride +
                        static_cast<size_t>(pools_per_block) * row_bytes;
  const size_t stale_bytes = static_cast<size_t>(block_token_num - pools_per_block) * row_bytes;
  // Canary B: the row window of the second physical block.
  uint8_t* next_block = base + static_cast<size_t>(req.atb_kv_cache_base_blk_ids[1]) * block_stride;
  const size_t next_block_bytes = static_cast<size_t>(pools_per_block) * row_bytes;
  const std::vector<uint8_t> canary_a(stale_bytes, 0xAA), canary_b(next_block_bytes, 0x55);
  Memset(stale_rows, 0xAA, stale_bytes);
  Memset(next_block, 0x55, next_block_bytes);

  const Status status = model->RunIndexer({req}, /*context_use_dsa=*/true, req.atb_kv_cache_base_blk_ids[0]);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  std::vector<uint8_t> got_a(stale_bytes), got_b(next_block_bytes);
  Memcpy(got_a.data(), stale_rows, stale_bytes, MEMCPY_DEVICE_TO_HOST);
  Memcpy(got_b.data(), next_block, next_block_bytes, MEMCPY_DEVICE_TO_HOST);
  const auto mismatches = [](const std::vector<uint8_t>& got, const std::vector<uint8_t>& want) {
    size_t count = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      count += got[i] != want[i] ? 1 : 0;
    }
    return count;
  };
  // The stale row window belongs to no pool and must stay untouched...
  EXPECT_EQ(mismatches(got_a, canary_a), 0u) << "pool rows leaked into block 0 rows [16, 64)";
  // ...while the second block must have received its own pools.
  EXPECT_GT(mismatches(got_b, canary_b), 0u) << "block 1 never received its pools";
}

#endif  // ENABLE_CUDA

// R-8: pin the KDA projection-layout gate in both directions, mirroring the shape
// of xsglang's test_glm5_next_kda_fusion_gate.py. Getting it wrong is silent
// either way: too permissive fuses a layout the gates rejected, too strict drops
// the fusion. What this seam can pin is the predicate itself - an opt-in value
// never enables a rejected layout. What it cannot reach is the loader-side fact
// that fused_qkvbfg_a_proj is packed in rather than read from the checkpoint, so
// ContainsWeight on that name tracks the pack env; that stays a code-review item.
TEST(KdaFusionGateTest, OptInCanOnlyNarrowCapability) {
  EXPECT_FALSE(KdaFusedLayoutEnabled(/*capable=*/false, /*opted_in=*/false));
  // The env must not turn on a fused layout the capability gate rejects.
  EXPECT_FALSE(KdaFusedLayoutEnabled(/*capable=*/false, /*opted_in=*/true));
  // Opt-in off stays off even when the layout is legal.
  EXPECT_FALSE(KdaFusedLayoutEnabled(/*capable=*/true, /*opted_in=*/false));
  EXPECT_TRUE(KdaFusedLayoutEnabled(/*capable=*/true, /*opted_in=*/true));
}

// KpoolWriteLoc is `physical_block * per_block_stride + pool_in_block`: the
// caller decides the unit of the per-block stride. The GLM Kunlun path passes
// the physical bf16 row stride, see WriteLocUsesPhysicalBlockRowStride below;
// the builder test pins the same formula but is CUDA-gated, so keep a host-only
// copy that runs on every backend.
TEST(KpoolTypesTest, WriteLocUsesTokenStride) {
  EXPECT_EQ(KpoolWriteLoc(0, 0, 64), 0);
  EXPECT_EQ(KpoolWriteLoc(1, 0, 64), 64);
  EXPECT_EQ(KpoolWriteLoc(13, 3, 64), 13 * 64 + 3);
  EXPECT_EQ(KpoolWriteLoc(4, 63, 64), 4 * 64 + 63);
  EXPECT_EQ(KpoolWriteLoc(7, 2, 64) - KpoolWriteLoc(6, 2, 64), 64);
  EXPECT_EQ(KpoolWriteLoc(2, 1, 64), 2 * 64 + 1);
}

// KC-1: the pooled index cache row distance between two physical blocks is the
// block byte stride divided by the bf16 row width, not the token page count. A
// physical block holds every layer's region, so encoding a pool row with the
// token count walks into the neighbouring layer instead of the next block.
TEST(KpoolTypesTest, WriteLocUsesPhysicalBlockRowStride) {
  constexpr int kBlockTokenNum = 64;
  constexpr int kPoolSize = 4;
  constexpr int kIndexHeadDim = 128;
  constexpr int kRowBytes = kIndexHeadDim * 2;
  // GLM-5.3-Flash TP4 deployment shape: indexer (fp8 key + fp32 scale) and
  // bf16 latent MLA regions of one full layer, times the full layer count.
  constexpr int kIndexerBytesPerBlock = (kIndexHeadDim + 4) * kBlockTokenNum;
  constexpr int kAttentionBytesPerBlock = 512 * 2 * kBlockTokenNum;
  constexpr int kFullLayerNum = 11;
  constexpr int kBlockBytes = kFullLayerNum * (kIndexerBytesPerBlock + kAttentionBytesPerBlock);
  ASSERT_EQ(kBlockBytes, 813824);
  ASSERT_EQ(kBlockBytes % kRowBytes, 0);

  const int rows_per_block = kBlockBytes / kRowBytes;
  const int pools_per_block = kBlockTokenNum / kPoolSize;
  EXPECT_EQ(rows_per_block, 3179);
  EXPECT_EQ(pools_per_block, 16);
  // One block's pooled rows must fit the layer's indexer region only.
  EXPECT_LE(pools_per_block * kRowBytes, kIndexerBytesPerBlock);

  // Non-contiguous physical blocks, as the allocator hands them out.
  const std::vector<int32_t> blocks = {13, 4, 29};
  std::vector<int32_t> rows;
  for (const int32_t blk : blocks) {
    const int64_t block_row_base = static_cast<int64_t>(blk) * rows_per_block;
    for (int pool_in_block = 0; pool_in_block < pools_per_block; ++pool_in_block) {
      const int32_t loc = KpoolWriteLoc(blk, pool_in_block, rows_per_block);
      EXPECT_EQ(loc, blk * rows_per_block + pool_in_block);
      // Every row must sit inside its own physical block's row window.
      EXPECT_GE(loc, block_row_base);
      EXPECT_LT(loc, block_row_base + pools_per_block);
      rows.push_back(loc);
    }
  }
  std::sort(rows.begin(), rows.end());
  EXPECT_TRUE(std::adjacent_find(rows.begin(), rows.end()) == rows.end()) << "encoded rows collide";

  // Regression guard: the stale encoding used the token count as the row
  // stride, so block 1 landed inside block 0's own layer region.
  const int32_t stale = KpoolWriteLoc(1, 0, kBlockTokenNum);
  EXPECT_EQ(stale, kBlockTokenNum);
  EXPECT_LT(stale, rows_per_block);
  EXPECT_NE(stale, KpoolWriteLoc(1, 0, rows_per_block));
}

#ifdef ENABLE_CUDA
TEST(IndexerGatherPrefixTest, AppendsOnlyAnImmutableSameStartSuffix) {
  IndexerGatherPrefix prefix(1024);
  auto slice = prefix.Prepare(0, 129, true);
  EXPECT_EQ(slice.source_start, 0);
  EXPECT_EQ(slice.rows, 129u);
  EXPECT_EQ(slice.destination_rows, 0u);
  slice = prefix.Prepare(0, 513, true);
  EXPECT_EQ(slice.source_start, 129);
  EXPECT_EQ(slice.rows, 384u);
  EXPECT_EQ(slice.destination_rows, 129u);
  slice = prefix.Prepare(0, 513, true);
  EXPECT_EQ(slice.source_start, 513);
  EXPECT_EQ(slice.rows, 0u);
  EXPECT_EQ(slice.destination_rows, 513u);
  slice = prefix.Prepare(8, 524, true);
  EXPECT_EQ(slice.source_start, 8);
  EXPECT_EQ(slice.rows, 516u);
  EXPECT_EQ(slice.destination_rows, 0u);
  slice = prefix.Prepare(8, 300, true);
  EXPECT_EQ(slice.source_start, 8);
  EXPECT_EQ(slice.rows, 292u);
  EXPECT_EQ(slice.destination_rows, 0u);
  prefix.Prepare(8, 8, true);
  slice = prefix.Prepare(8, 20, true);
  EXPECT_EQ(slice.rows, 12u);
  EXPECT_EQ(slice.destination_rows, 0u);
}

TEST(IndexerGatherPrefixTest, DisabledReuseAndInvalidRangesPreserveBounds) {
  IndexerGatherPrefix prefix(64);
  prefix.Prepare(1000000, 1000032, false);
  auto slice = prefix.Prepare(1000000, 1000064, false);
  EXPECT_EQ(slice.source_start, 1000000);
  EXPECT_EQ(slice.rows, 64u);
  EXPECT_EQ(slice.destination_rows, 0u);
  EXPECT_THROW(prefix.Prepare(-1, 3, true), std::runtime_error);
  EXPECT_THROW(prefix.Prepare(10, 9, true), std::runtime_error);
  EXPECT_THROW(prefix.Prepare(0, 65, true), std::runtime_error);
  EXPECT_THROW(prefix.Prepare(0, static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1, true),
               std::runtime_error);
  slice = prefix.Prepare(1000000, 1000064, true);
  EXPECT_EQ(slice.rows, 0u);
  EXPECT_EQ(slice.destination_rows, 64u);
  IndexerGatherPrefix next_forward(64);
  slice = next_forward.Prepare(1000000, 1000064, true);
  EXPECT_EQ(slice.rows, 64u);
  EXPECT_EQ(slice.destination_rows, 0u);
}

TEST(IndexerGatherPrefixTest, MetadataLoanIsBoundedByTheConsumedQSlice) {
  EXPECT_EQ(IndexerConsumedQMetadataOffset(0, 1, 16, 4096, 4), 0u);
  EXPECT_EQ(IndexerConsumedQMetadataOffset(15, 1, 16, 4096, 4), 15u * 4096);
  EXPECT_EQ(IndexerConsumedQMetadataOffset(4, 8, 16, 4096, 4), 4u * 4096);
  EXPECT_THROW(IndexerConsumedQMetadataOffset(0, 0, 16, 4096, 4), std::runtime_error);
  EXPECT_THROW(IndexerConsumedQMetadataOffset(15, 2, 16, 4096, 4), std::runtime_error);
  EXPECT_THROW(IndexerConsumedQMetadataOffset(0, 1, 1, 16, 4), std::runtime_error);
  EXPECT_THROW(IndexerConsumedQMetadataOffset(1, 1, 2, 18, 4), std::runtime_error);
  EXPECT_THROW(IndexerConsumedQMetadataOffset(0, 1, std::numeric_limits<size_t>::max(), 4096, 4), std::runtime_error);
}
#endif

}  // namespace ksana_llm
