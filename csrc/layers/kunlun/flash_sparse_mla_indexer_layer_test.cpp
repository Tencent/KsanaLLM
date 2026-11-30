/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Contract tests for the Kunlun sparse-MLA indexer layer. The module always
// supplies a complete, valid parameter set, so the layer's own guards never run
// under any existing test; each case below starts from a valid set and breaks
// exactly one field. Every case fails before the first device kernel, so the
// assertions stay independent of the device state.

#include <algorithm>
#include <any>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "cache_manager/cache_layout/glm5_int8_kv.h"
#include "configure/context.h"
#include "configure/global_context.h"
#include "configure/model_structures.h"
#include "device/device_context.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/dsa_indexer_kernel_wrapper.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/flash_sparse_mla_indexer_layer.h"
#include "layers/kpool_types.h"
#include "layers/position_encoding.h"
#include "test.h"

namespace ksana_llm {
namespace {

constexpr int kHeads = 16;
constexpr int kHeadDim = 128;
constexpr int kIndexTopk = 512;
constexpr int kBlockSize = 64;
constexpr size_t kTokens = 2;

class FlashSparseMlaIndexerLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(/*tp=*/1, /*attn_dp=*/1, /*max_batch=*/1, /*env=*/nullptr);
    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.max_step_token_num = kTokens;
    runtime_config_.max_seq_len = 4096;
    runtime_config_.attn_backend_config.block_size = 1 << 20;
    layer_ = std::make_unique<FlashSparseMlaIndexerLayer>();
    ASSERT_TRUE(layer_->Init(Params(), runtime_config_, context_, 0).OK());
    workspace_ = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
                                          std::vector<size_t>{layer_->GetWorkspaceSize()});
    ASSERT_TRUE(layer_->SetWorkspaceBuffer(workspace_).OK());
  }

  // index_topk 512 with compress_ratio 1 keeps use_kpool_ false, so the layer
  // takes the dense path and no kpool side tensors are needed.
  std::vector<std::any> Params() const {
    return {std::any(kHeads),
            std::any(kHeadDim),
            std::any(0),  // rope_head_dim: NO_ROPE keeps the cos/sin cache out
            std::any(kIndexTopk),
            std::any(kBlockSize),
            std::any(128),  // quant_block_size
            std::any(NO_ROPE),
            std::any(0.0f),  // rope_theta, unused
            std::any(static_cast<void*>(nullptr)),
            std::any(RoPEScalingFactor{}),
            std::any(1),      // max_batch_size, unused
            std::any(0),      // rope_max_position
            std::any(0),      // layer_index
            std::any(1),      // layer_num
            std::any(false),  // is_neox (negated by Init)
            std::any(std::string("")),
            std::any(static_cast<uint32_t>(1)),  // compress_ratio
            std::any(0),                         // hierarchical_mode
            std::any(static_cast<uint32_t>(0)),
            std::any(static_cast<uint32_t>(0))};
  }

  Tensor MakeBf16(std::vector<size_t> shape) { return Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, shape); }

  // A parameter set that passes every guard ahead of the field each case breaks.
  FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams ValidParams() {
    q_ = MakeBf16({kTokens, static_cast<size_t>(kHeads), static_cast<size_t>(kHeadDim)});
    k_ = MakeBf16({kTokens, static_cast<size_t>(kHeadDim)});
    k_norm_weight_ = MakeBf16({static_cast<size_t>(kHeadDim)});
    output_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kTokens, static_cast<size_t>(kIndexTopk)});
    // An empty weights tensor means "store KV only"; the DSA checks need real
    // weights, so the default set carries a valid fp32 [tokens, heads] tensor.
    weights_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, static_cast<size_t>(kHeads)});

    FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams p{};
    p.q = &q_;
    p.k = &k_;
    p.k_norm_weight = &k_norm_weight_;
    p.k_norm_bias = nullptr;
    p.k_norm_eps = 1e-6f;
    p.weights = &weights_;
    p.quant_workspace = nullptr;
    p.rotary_embedding_pos = nullptr;
    p.seq_len_offset = nullptr;
    p.block_table = nullptr;
    p.cu_seq_len_end = nullptr;
    p.cu_seq_len_k_start = nullptr;
    p.cu_seq_len_k_end = nullptr;
    p.batch_indices = nullptr;
    p.layer_kv_cache_ptr = nullptr;
    p.chunk_token_starts_host = nullptr;
    p.chunk_kv_token_ranges_host = nullptr;
    p.chunk_max_compressed_kv_lens_host = nullptr;
    p.batch_size = 1;
    p.total_prefix_tokens = 0;
    return p;
  }

  RuntimeConfig runtime_config_;
  std::shared_ptr<Context> context_{nullptr};
  std::unique_ptr<FlashSparseMlaIndexerLayer> layer_{nullptr};
  std::shared_ptr<Tensor> workspace_{nullptr};
  Tensor q_;
  Tensor k_;
  Tensor k_norm_weight_;
  Tensor weights_;
  Tensor output_;
};

TEST_F(FlashSparseMlaIndexerLayerTest, RejectsMissingInputsAndShapes) {
  auto p = ValidParams();
  EXPECT_EQ(layer_->Forward(p, nullptr).GetCode(), RET_INVALID_ARGUMENT) << "null output";

  auto no_q = p;
  no_q.q = nullptr;
  EXPECT_EQ(layer_->Forward(no_q, &output_).GetCode(), RET_INVALID_ARGUMENT) << "null q";

  auto no_k = p;
  no_k.k = nullptr;
  EXPECT_EQ(layer_->Forward(no_k, &output_).GetCode(), RET_INVALID_ARGUMENT) << "null k";

  // A prefix history needs the kpool path; this configuration does not take it.
  auto prefix = p;
  prefix.total_prefix_tokens = 4;
  EXPECT_EQ(layer_->Forward(prefix, &output_).GetCode(), RET_INVALID_ARGUMENT) << "prefix history";

  // The token count must fit the workspace the layer was initialised with.
  Tensor long_q = MakeBf16({kTokens + 1, static_cast<size_t>(kHeads), static_cast<size_t>(kHeadDim)});
  Tensor long_k = MakeBf16({kTokens + 1, static_cast<size_t>(kHeadDim)});
  auto too_many = p;
  too_many.q = &long_q;
  too_many.k = &long_k;
  EXPECT_EQ(layer_->Forward(too_many, &output_).GetCode(), RET_INVALID_ARGUMENT) << "token count";

  // q and k must agree on the token count and on the declared geometry.
  Tensor bad_q = MakeBf16({kTokens, static_cast<size_t>(kHeads) + 1, static_cast<size_t>(kHeadDim)});
  auto bad_heads = p;
  bad_heads.q = &bad_q;
  EXPECT_EQ(layer_->Forward(bad_heads, &output_).GetCode(), RET_INVALID_ARGUMENT) << "head count";
}

TEST_F(FlashSparseMlaIndexerLayerTest, RejectsWrongDtypesAndWeightShapes) {
  auto p = ValidParams();

  Tensor fp32_k(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, static_cast<size_t>(kHeadDim)});
  auto wrong_k = p;
  wrong_k.k = &fp32_k;
  EXPECT_EQ(layer_->Forward(wrong_k, &output_).GetCode(), RET_INVALID_ARGUMENT) << "k dtype";

  Tensor bad_weights(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, static_cast<size_t>(kHeads) + 1});
  auto bad_w = p;
  bad_w.weights = &bad_weights;
  EXPECT_EQ(layer_->Forward(bad_w, &output_).GetCode(), RET_INVALID_ARGUMENT) << "weights shape";

  Tensor fp32_norm(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kHeadDim)});
  auto bad_norm = p;
  bad_norm.k_norm_weight = &fp32_norm;
  EXPECT_EQ(layer_->Forward(bad_norm, &output_).GetCode(), RET_INVALID_ARGUMENT) << "k norm weight dtype";

  Tensor short_norm = MakeBf16({static_cast<size_t>(kHeadDim) / 2});
  auto bad_norm_len = p;
  bad_norm_len.k_norm_weight = &short_norm;
  EXPECT_EQ(layer_->Forward(bad_norm_len, &output_).GetCode(), RET_INVALID_ARGUMENT) << "k norm weight length";

  Tensor bad_bias = MakeBf16({static_cast<size_t>(kHeadDim) / 2});
  auto with_bias = p;
  with_bias.k_norm_bias = &bad_bias;
  EXPECT_EQ(layer_->Forward(with_bias, &output_).GetCode(), RET_INVALID_ARGUMENT) << "k norm bias length";
}

TEST_F(FlashSparseMlaIndexerLayerTest, RejectsSmallOutputAndMissingWorkspace) {
  auto p = ValidParams();

  // The DSA path writes index_topk entries per token.
  Tensor small_out(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kTokens, static_cast<size_t>(kIndexTopk) / 2});
  EXPECT_EQ(layer_->Forward(p, &small_out).GetCode(), RET_INVALID_ARGUMENT) << "small output";

  // Drop the workspace the fixture installed; the check runs before any kernel.
  FlashSparseMlaIndexerLayer fresh;
  ASSERT_TRUE(fresh.Init(Params(), runtime_config_, context_, 0).OK());
  EXPECT_EQ(fresh.Forward(p, &output_).GetCode(), RET_INVALID_ARGUMENT) << "missing workspace";
}

TEST_F(FlashSparseMlaIndexerLayerTest, RejectsPackedBatchWithoutChunkStarts) {
  auto p = ValidParams();

  // A packed batch cannot infer its chunk boundaries from the token count alone.
  auto packed = p;
  packed.batch_size = 2;
  EXPECT_EQ(layer_->Forward(packed, &output_).GetCode(), RET_INVALID_ARGUMENT) << "missing chunk starts";

  // Starts must be a host int32 tensor and must cover every query token.
  Tensor device_starts(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {3});
  auto on_device = packed;
  on_device.chunk_token_starts_host = &device_starts;
  EXPECT_EQ(layer_->Forward(on_device, &output_).GetCode(), RET_INVALID_ARGUMENT) << "starts on device";

  std::vector<int32_t> host_values = {0, static_cast<int32_t>(kTokens) - 1};
  Tensor short_starts(MemoryLocation::LOCATION_HOST, TYPE_INT32, {host_values.size()}, host_values.data());
  auto not_covering = p;
  not_covering.chunk_token_starts_host = &short_starts;
  EXPECT_EQ(layer_->Forward(not_covering, &output_).GetCode(), RET_INVALID_ARGUMENT) << "starts do not cover";
}

TEST_F(FlashSparseMlaIndexerLayerTest, DsaMqaLogitsXbf16MatchesBf16AndBenchmarks) {
  constexpr int kQ = 2048;
  constexpr int kK = 16384;
  constexpr int kOutCols = 2048 + 4 - 1;
  const std::vector<int32_t> qlod_h = {0, kQ};
  const std::vector<int32_t> klod_h = {0, kK};
  const std::vector<int32_t> lens_h(kQ, kK);
  const std::vector<int32_t> tails_h(kQ, 0);
  std::vector<int32_t> pages_h(400);
  for (size_t i = 0; i < pages_h.size(); ++i) pages_h[i] = static_cast<int32_t>(i);

  std::vector<uint16_t> q_h(static_cast<size_t>(kQ) * kHeads * kHeadDim);
  std::vector<uint16_t> k_h(static_cast<size_t>(kK) * kHeadDim);
  std::vector<float> w_h(static_cast<size_t>(kQ) * kHeads);
  for (size_t i = 0; i < q_h.size(); ++i) {
    q_h[i] = kunlun_host::Fp32ToBf16Rounded(0.05f * std::sin(static_cast<float>(i)));
  }
  for (size_t i = 0; i < k_h.size(); ++i) {
    k_h[i] = kunlun_host::Fp32ToBf16Rounded(0.06f * std::cos(static_cast<float>(i)));
  }
  for (size_t i = 0; i < w_h.size(); ++i) w_h[i] = 0.25f + 0.01f * static_cast<float>(i % 7);

  Tensor q_dev(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kQ, kHeads, kHeadDim});
  Tensor xq_dev(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {kQ, kHeads, kHeadDim});
  Tensor k_dev(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kK, kHeadDim});
  Tensor xk_dev(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {kK, kHeadDim});
  Tensor w_dev(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kQ, kHeads});
  Tensor qlod_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor klod_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor lens_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kQ});
  Tensor tails_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kQ});
  Tensor pages_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {400});
  Tensor logits_bf(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kQ, kK});
  Tensor logits_xb(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kQ, kK});
  Tensor out_bf(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kQ, kOutCols});
  Tensor out_xb(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kQ, kOutCols});

  Stream& stream = context_->device->GetPrimaryComputeStream();
  MemcpyAsync(q_dev.GetPtr<void>(), q_h.data(), q_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(k_dev.GetPtr<void>(), k_h.data(), k_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(w_dev.GetPtr<void>(), w_h.data(), w_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(qlod_dev.GetPtr<void>(), qlod_h.data(), qlod_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(klod_dev.GetPtr<void>(), klod_h.data(), klod_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(lens_dev.GetPtr<void>(), lens_h.data(), lens_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(tails_dev.GetPtr<void>(), tails_h.data(), tails_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(pages_dev.GetPtr<void>(), pages_h.data(), pages_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);

  auto* xdnn_ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream.Get()));

  ASSERT_EQ(XpuDsaMqaLogits<bfloat16>(xdnn_ctx, q_dev.GetPtr<bfloat16>(), w_dev.GetPtr<float>(),
                                      k_dev.GetPtr<bfloat16>(), logits_bf.GetPtr<float>(), 1, kQ, kK, kHeads,
                                      kHeadDim, qlod_h.data(), qlod_dev.GetPtr<int32_t>(), klod_h.data(),
                                      klod_dev.GetPtr<int32_t>(), false),
            0);
  ASSERT_EQ((XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xdnn_ctx, q_dev.GetPtr<bfloat16>(),
                                                    reinterpret_cast<xbfloat16_t*>(xq_dev.GetPtr<void>()),
                                                    static_cast<int64_t>(kQ) * kHeads * kHeadDim)),
            0);
  ASSERT_EQ((XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xdnn_ctx, k_dev.GetPtr<bfloat16>(),
                                                    reinterpret_cast<xbfloat16_t*>(xk_dev.GetPtr<void>()),
                                                    static_cast<int64_t>(kK) * kHeadDim)),
            0);
  ASSERT_EQ(XpuDsaMqaLogitsXbf16(xdnn_ctx, xq_dev.GetPtr<void>(), w_dev.GetPtr<float>(), xk_dev.GetPtr<void>(),
                                 logits_xb.GetPtr<float>(), 1, kQ, kK, kHeads, kHeadDim, qlod_h.data(),
                                 qlod_dev.GetPtr<int32_t>(), klod_h.data(), klod_dev.GetPtr<int32_t>(), false),
            0);
  StreamSynchronize(stream);

  auto bench = [&](auto&& fn) -> double {
    for (int i = 0; i < 3; ++i) EXPECT_EQ(fn(), 0);
    StreamSynchronize(stream);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) EXPECT_EQ(fn(), 0);
    StreamSynchronize(stream);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / 10.0;
  };
  const double us_bf = bench([&]() {
    return XpuDsaMqaLogits<bfloat16>(xdnn_ctx, q_dev.GetPtr<bfloat16>(), w_dev.GetPtr<float>(),
                                     k_dev.GetPtr<bfloat16>(), logits_bf.GetPtr<float>(), 1, kQ, kK, kHeads,
                                     kHeadDim, qlod_h.data(), qlod_dev.GetPtr<int32_t>(), klod_h.data(),
                                     klod_dev.GetPtr<int32_t>(), false);
  });
  const double us_xb = bench([&]() {
    int rc = XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xdnn_ctx, q_dev.GetPtr<bfloat16>(),
                                                   reinterpret_cast<xbfloat16_t*>(xq_dev.GetPtr<void>()),
                                                   static_cast<int64_t>(kQ) * kHeads * kHeadDim);
    if (rc != 0) return rc;
    rc = XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xdnn_ctx, k_dev.GetPtr<bfloat16>(),
                                               reinterpret_cast<xbfloat16_t*>(xk_dev.GetPtr<void>()),
                                               static_cast<int64_t>(kK) * kHeadDim);
    if (rc != 0) return rc;
    return XpuDsaMqaLogitsXbf16(xdnn_ctx, xq_dev.GetPtr<void>(), w_dev.GetPtr<float>(), xk_dev.GetPtr<void>(),
                                logits_xb.GetPtr<float>(), 1, kQ, kK, kHeads, kHeadDim, qlod_h.data(),
                                qlod_dev.GetPtr<int32_t>(), klod_h.data(), klod_dev.GetPtr<int32_t>(), false);
  });
  KLLM_LOG_INFO << "DsaMqaLogits (2048x16384): bf16=" << us_bf << " us, xbf16(+cast)=" << us_xb << " us";

  ASSERT_EQ(XpuFastTopkTransformExpand(xdnn_ctx, logits_bf.GetPtr<float>(), lens_dev.GetPtr<int32_t>(),
                                       tails_dev.GetPtr<int32_t>(), pages_dev.GetPtr<int32_t>(),
                                       out_bf.GetPtr<int32_t>(), kQ, 1, kK, 400, kOutCols, qlod_h.data(),
                                       qlod_dev.GetPtr<int32_t>(), 512, 4, 64),
            0);
  ASSERT_EQ(XpuFastTopkTransformExpand(xdnn_ctx, logits_xb.GetPtr<float>(), lens_dev.GetPtr<int32_t>(),
                                       tails_dev.GetPtr<int32_t>(), pages_dev.GetPtr<int32_t>(),
                                       out_xb.GetPtr<int32_t>(), kQ, 1, kK, 400, kOutCols, qlod_h.data(),
                                       qlod_dev.GetPtr<int32_t>(), 512, 4, 64),
            0);
  StreamSynchronize(stream);

  std::vector<int32_t> a(static_cast<size_t>(kQ) * kOutCols), b(static_cast<size_t>(kQ) * kOutCols);
  Memcpy(a.data(), out_bf.GetPtr<void>(), out_bf.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  Memcpy(b.data(), out_xb.GetPtr<void>(), out_xb.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  double recall_sum = 0.0;
  for (int r = 0; r < 16; ++r) {
    std::set<int32_t> sa(a.begin() + r * kOutCols, a.begin() + r * kOutCols + 2048);
    int hit = 0;
    for (int c = 0; c < 2048; ++c) {
      if (sa.count(b[r * kOutCols + c])) ++hit;
    }
    recall_sum += static_cast<double>(hit) / 2048.0;
  }
  const double recall = recall_sum / 16.0;
  KLLM_LOG_INFO << "DsaMqaLogits xbf16 top-2048 recall vs bf16=" << recall;
  EXPECT_GT(recall, 0.99);
}

TEST_F(FlashSparseMlaIndexerLayerTest, DsaKpoolChunkedAndOverlapTopkMatchOneShot) {
  constexpr int kQ = 256;
  constexpr int kK = 8192;
  constexpr int kHeads = 32;
  constexpr int kHeadDim = 128;
  constexpr int kOutCols = 2051;
  constexpr int kPageStride = kK / 16 + 1;

  std::vector<bfloat16> q_h(static_cast<size_t>(kQ) * kHeads * kHeadDim);
  std::vector<bfloat16> k_h(static_cast<size_t>(kK) * kHeadDim);
  std::vector<float> w_h(static_cast<size_t>(kQ) * kHeads);
  for (size_t i = 0; i < q_h.size(); ++i) {
    q_h[i] = static_cast<bfloat16>(kunlun_host::Fp32ToBf16Rounded(0.05f * std::sin(static_cast<float>(i) * 0.0137f)));
  }
  for (size_t i = 0; i < k_h.size(); ++i) {
    k_h[i] = static_cast<bfloat16>(kunlun_host::Fp32ToBf16Rounded(0.05f * std::cos(static_cast<float>(i) * 0.0173f)));
  }
  for (size_t i = 0; i < w_h.size(); ++i) w_h[i] = 0.25f + 0.01f * static_cast<float>(i % 13);

  std::vector<int32_t> lens_h(kQ, kK), tails_h(kQ, 0), pages_h(kPageStride), klod_h{0, kK};
  for (int i = 0; i < kPageStride; ++i) pages_h[i] = i;

  Tensor q_dev(LOCATION_DEVICE, TYPE_BF16, {kQ, kHeads, kHeadDim});
  Tensor xq_dev(LOCATION_DEVICE, TYPE_FP16, {kQ, kHeads, kHeadDim});
  Tensor k_dev(LOCATION_DEVICE, TYPE_BF16, {kK, kHeadDim});
  Tensor xk_dev(LOCATION_DEVICE, TYPE_FP16, {kK, kHeadDim});
  Tensor w_dev(LOCATION_DEVICE, TYPE_FP32, {kQ, kHeads});
  Tensor lens_dev(LOCATION_DEVICE, TYPE_INT32, {kQ});
  Tensor tails_dev(LOCATION_DEVICE, TYPE_INT32, {kQ});
  Tensor pages_dev(LOCATION_DEVICE, TYPE_INT32, {kPageStride});
  Tensor klod_dev(LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor out_ref(LOCATION_DEVICE, TYPE_INT32, {kQ, kOutCols});
  Tensor out_cmp(LOCATION_DEVICE, TYPE_INT32, {kQ, kOutCols});

  Stream& stream = context_->device->GetPrimaryComputeStream();
  MemcpyAsync(q_dev.GetPtr<void>(), q_h.data(), q_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(k_dev.GetPtr<void>(), k_h.data(), k_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(w_dev.GetPtr<void>(), w_h.data(), w_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(lens_dev.GetPtr<void>(), lens_h.data(), lens_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(tails_dev.GetPtr<void>(), tails_h.data(), tails_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(pages_dev.GetPtr<void>(), pages_h.data(), pages_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(klod_dev.GetPtr<void>(), klod_h.data(), klod_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);

  auto* xdnn_ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream.Get()));
  ASSERT_EQ((XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xdnn_ctx, q_dev.GetPtr<bfloat16>(),
                                                    reinterpret_cast<xbfloat16_t*>(xq_dev.GetPtr<void>()),
                                                    static_cast<int64_t>(kQ) * kHeads * kHeadDim)),
            0);
  ASSERT_EQ((XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xdnn_ctx, k_dev.GetPtr<bfloat16>(),
                                                    reinterpret_cast<xbfloat16_t*>(xk_dev.GetPtr<void>()),
                                                    static_cast<int64_t>(kK) * kHeadDim)),
            0);

  Stream& topk_s = context_->device->GetSecondaryComputeStream();
  XPUStream topk_stream = static_cast<XPUStream>(topk_s.Get());
  auto* topk_xdnn = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(topk_stream));
  XPUEvent scored[2]{nullptr, nullptr}, idle[2]{nullptr, nullptr}, done{nullptr};
  ASSERT_EQ(xpu_event_create(&scored[0]), 0);
  ASSERT_EQ(xpu_event_create(&scored[1]), 0);
  ASSERT_EQ(xpu_event_create(&idle[0]), 0);
  ASSERT_EQ(xpu_event_create(&idle[1]), 0);
  ASSERT_EQ(xpu_event_create(&done), 0);

  int32_t* lod_dev[2]{nullptr, nullptr};
  ASSERT_EQ(xpu_malloc(reinterpret_cast<void**>(&lod_dev[0]), 2 * sizeof(int32_t)), 0);
  ASSERT_EQ(xpu_malloc(reinterpret_cast<void**>(&lod_dev[1]), 2 * sizeof(int32_t)), 0);
  Tensor slab(LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kQ) * kK});

  auto run_mode = [&](int block_rows, bool overlap, int32_t* out_ptr) {
    const size_t slot_cells = static_cast<size_t>(std::min(kQ, block_rows)) * kK;
    float* slots[2] = {slab.GetPtr<float>(), overlap ? slab.GetPtr<float>() + slot_cells : slab.GetPtr<float>()};
    bool slot_used[2] = {false, false};
    for (int row0 = 0, b = 0; row0 < kQ; row0 += block_rows, ++b) {
      const int n = std::min(block_rows, kQ - row0);
      const int slot_idx = overlap ? (b & 1) : 0;
      if (overlap && slot_used[slot_idx]) {
        EXPECT_EQ(xpu_stream_wait_event(static_cast<XPUStream>(stream.Get()), idle[slot_idx]), 0);
      }
      int32_t hlod[2] = {0, n};
      EXPECT_EQ(xdnn::constant<int32_t>(xdnn_ctx, lod_dev[slot_idx], 1, 0), 0);
      EXPECT_EQ(xdnn::constant<int32_t>(xdnn_ctx, lod_dev[slot_idx] + 1, 1, n), 0);
      EXPECT_EQ(XpuDsaMqaLogitsXbf16(
                    xdnn_ctx, reinterpret_cast<const xbfloat16_t*>(xq_dev.GetPtr<void>()) +
                                  static_cast<size_t>(row0) * kHeads * kHeadDim,
                    w_dev.GetPtr<float>() + static_cast<size_t>(row0) * kHeads, xk_dev.GetPtr<void>(), slots[slot_idx],
                    1, n, kK, kHeads, kHeadDim, hlod, lod_dev[slot_idx], klod_h.data(), klod_dev.GetPtr<int32_t>(),
                    false),
                0);
      if (overlap) {
        EXPECT_EQ(xpu_event_record(scored[slot_idx], static_cast<XPUStream>(stream.Get())), 0);
        EXPECT_EQ(xpu_stream_wait_event(topk_stream, scored[slot_idx]), 0);
        EXPECT_EQ(XpuFastTopkTransformExpand(
                      topk_xdnn, slots[slot_idx], lens_dev.GetPtr<int32_t>() + row0,
                      tails_dev.GetPtr<int32_t>() + row0, pages_dev.GetPtr<int32_t>(),
                      out_ptr + static_cast<size_t>(row0) * kOutCols, n, 1, kK, kPageStride, kOutCols, hlod,
                      lod_dev[slot_idx], 512, 4, 64),
                  0);
        EXPECT_EQ(xpu_event_record(idle[slot_idx], topk_stream), 0);
        slot_used[slot_idx] = true;
      } else {
        EXPECT_EQ(XpuFastTopkTransformExpand(
                      xdnn_ctx, slots[slot_idx], lens_dev.GetPtr<int32_t>() + row0,
                      tails_dev.GetPtr<int32_t>() + row0, pages_dev.GetPtr<int32_t>(),
                      out_ptr + static_cast<size_t>(row0) * kOutCols, n, 1, kK, kPageStride, kOutCols, hlod,
                      lod_dev[slot_idx], 512, 4, 64),
                  0);
      }
    }
    if (overlap) {
      EXPECT_EQ(xpu_event_record(done, topk_stream), 0);
      EXPECT_EQ(xpu_stream_wait_event(static_cast<XPUStream>(stream.Get()), done), 0);
    }
    StreamSynchronize(stream);
  };

  run_mode(kQ, false, out_ref.GetPtr<int32_t>());
  std::vector<int32_t> h_ref(static_cast<size_t>(kQ) * kOutCols);
  Memcpy(h_ref.data(), out_ref.GetPtr<void>(), out_ref.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);

  auto topk_recall = [&](const std::vector<int32_t>& got) -> double {
    size_t hits = 0, total = 0;
    for (int r = 0; r < kQ; ++r) {
      std::unordered_set<int32_t> ref_set;
      for (int c = 0; c < 2048; ++c) ref_set.insert(h_ref[static_cast<size_t>(r) * kOutCols + c]);
      for (int c = 0; c < 2048; ++c) {
        if (ref_set.count(got[static_cast<size_t>(r) * kOutCols + c])) ++hits;
        ++total;
      }
    }
    return static_cast<double>(hits) / static_cast<double>(total);
  };

  for (int rows_per_slice : {64, 128}) {
    run_mode(rows_per_slice, false, out_ref.GetPtr<int32_t>());
    std::vector<int32_t> h_ser(static_cast<size_t>(kQ) * kOutCols);
    Memcpy(h_ser.data(), out_ref.GetPtr<void>(), out_ref.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    run_mode(rows_per_slice, true, out_cmp.GetPtr<int32_t>());
    std::vector<int32_t> h_ovl(static_cast<size_t>(kQ) * kOutCols);
    Memcpy(h_ovl.data(), out_cmp.GetPtr<void>(), out_cmp.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(h_ser, h_ovl) << "slice=" << rows_per_slice;
    EXPECT_GE(topk_recall(h_ser), 0.99) << "slice=" << rows_per_slice;
  }

  // Deterministic strict-order scores verify chunked XpuFastTopkTransformExpand is bit-identical to one-shot.
  {
    std::vector<float> det_scores(static_cast<size_t>(kQ) * kK);
    for (int r = 0; r < kQ; ++r) {
      for (int c = 0; c < kK; ++c) {
        det_scores[static_cast<size_t>(r) * kK + c] = static_cast<float>((c + r * 7) % kK);
      }
    }
    MemcpyAsync(slab.GetPtr<void>(), det_scores.data(), det_scores.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
                stream);
    int32_t hlod_full[2] = {0, kQ};
    EXPECT_EQ(xdnn::constant<int32_t>(xdnn_ctx, lod_dev[0], 1, 0), 0);
    EXPECT_EQ(xdnn::constant<int32_t>(xdnn_ctx, lod_dev[0] + 1, 1, kQ), 0);
    EXPECT_EQ(XpuFastTopkTransformExpand(xdnn_ctx, slab.GetPtr<float>(), lens_dev.GetPtr<int32_t>(),
                                         tails_dev.GetPtr<int32_t>(), pages_dev.GetPtr<int32_t>(),
                                         out_ref.GetPtr<int32_t>(), kQ, 1, kK, kPageStride, kOutCols, hlod_full,
                                         lod_dev[0], 512, 4, 64),
              0);
    for (int row0 = 0; row0 < kQ; row0 += 37) {
      const int n = std::min(37, kQ - row0);
      int32_t hlod[2] = {0, n};
      EXPECT_EQ(xdnn::constant<int32_t>(xdnn_ctx, lod_dev[1], 1, 0), 0);
      EXPECT_EQ(xdnn::constant<int32_t>(xdnn_ctx, lod_dev[1] + 1, 1, n), 0);
      EXPECT_EQ(XpuFastTopkTransformExpand(
                    xdnn_ctx, slab.GetPtr<float>() + static_cast<size_t>(row0) * kK,
                    lens_dev.GetPtr<int32_t>() + row0, tails_dev.GetPtr<int32_t>() + row0,
                    pages_dev.GetPtr<int32_t>(), out_cmp.GetPtr<int32_t>() + static_cast<size_t>(row0) * kOutCols, n,
                    1, kK, kPageStride, kOutCols, hlod, lod_dev[1], 512, 4, 64),
                0);
    }
    StreamSynchronize(stream);
    std::vector<int32_t> det_ref(static_cast<size_t>(kQ) * kOutCols), det_got(static_cast<size_t>(kQ) * kOutCols);
    Memcpy(det_ref.data(), out_ref.GetPtr<void>(), out_ref.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    Memcpy(det_got.data(), out_cmp.GetPtr<void>(), out_cmp.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    for (int r = 0; r < kQ; ++r) {
      auto rb = det_ref.begin() + static_cast<size_t>(r) * kOutCols;
      auto gb = det_got.begin() + static_cast<size_t>(r) * kOutCols;
      std::sort(rb, rb + 2048);
      std::sort(gb, gb + 2048);
    }
    EXPECT_EQ(det_ref, det_got);
  }

  xpu_free(lod_dev[0]);
  xpu_free(lod_dev[1]);
  xpu_event_destroy(scored[0]);
  xpu_event_destroy(scored[1]);
  xpu_event_destroy(idle[0]);
  xpu_event_destroy(idle[1]);
  xpu_event_destroy(done);
}

TEST_F(FlashSparseMlaIndexerLayerTest, DISABLED_DsaKpoolSlabAndOverlapTopkBench) {
  constexpr int kQ = 8192;
  constexpr int kK = 24576;
  constexpr int kHeads = 32;
  constexpr int kHeadDim = 128;
  constexpr int kOutCols = 2051;
  constexpr int kPageStride = kK / 16 + 1;

  std::vector<bfloat16> q_h(static_cast<size_t>(kQ) * kHeads * kHeadDim);
  std::vector<bfloat16> k_h(static_cast<size_t>(kK) * kHeadDim);
  std::vector<float> w_h(static_cast<size_t>(kQ) * kHeads);
  for (size_t i = 0; i < q_h.size(); ++i)
    q_h[i] = static_cast<bfloat16>(kunlun_host::Fp32ToBf16Rounded(0.05f * std::sin(static_cast<float>(i) * 0.0137f)));
  for (size_t i = 0; i < k_h.size(); ++i)
    k_h[i] = static_cast<bfloat16>(kunlun_host::Fp32ToBf16Rounded(0.05f * std::cos(static_cast<float>(i) * 0.0173f)));
  for (size_t i = 0; i < w_h.size(); ++i) w_h[i] = 0.25f + 0.01f * static_cast<float>(i % 13);

  std::vector<int32_t> lens_h(kQ, kK), tails_h(kQ, 0), pages_h(kPageStride), klod_h{0, kK};
  for (int i = 0; i < kPageStride; ++i) pages_h[i] = i;

  Tensor q_dev(LOCATION_DEVICE, TYPE_BF16, {kQ, kHeads, kHeadDim});
  Tensor xq_dev(LOCATION_DEVICE, TYPE_FP16, {kQ, kHeads, kHeadDim});
  Tensor k_dev(LOCATION_DEVICE, TYPE_BF16, {kK, kHeadDim});
  Tensor xk_dev(LOCATION_DEVICE, TYPE_FP16, {kK, kHeadDim});
  Tensor w_dev(LOCATION_DEVICE, TYPE_FP32, {kQ, kHeads});
  Tensor lens_dev(LOCATION_DEVICE, TYPE_INT32, {kQ});
  Tensor tails_dev(LOCATION_DEVICE, TYPE_INT32, {kQ});
  Tensor pages_dev(LOCATION_DEVICE, TYPE_INT32, {kPageStride});
  Tensor klod_dev(LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor out_ref(LOCATION_DEVICE, TYPE_INT32, {kQ, kOutCols});
  Tensor out_ovl(LOCATION_DEVICE, TYPE_INT32, {kQ, kOutCols});

  Stream& stream = context_->device->GetPrimaryComputeStream();
  MemcpyAsync(q_dev.GetPtr<void>(), q_h.data(), q_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(k_dev.GetPtr<void>(), k_h.data(), k_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(w_dev.GetPtr<void>(), w_h.data(), w_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(lens_dev.GetPtr<void>(), lens_h.data(), lens_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(tails_dev.GetPtr<void>(), tails_h.data(), tails_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(pages_dev.GetPtr<void>(), pages_h.data(), pages_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(klod_dev.GetPtr<void>(), klod_h.data(), klod_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);

  auto* xdnn_ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream.Get()));
  ASSERT_EQ((XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xdnn_ctx, q_dev.GetPtr<bfloat16>(),
                                                    reinterpret_cast<xbfloat16_t*>(xq_dev.GetPtr<void>()),
                                                    static_cast<int64_t>(kQ) * kHeads * kHeadDim)),
            0);
  ASSERT_EQ((XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xdnn_ctx, k_dev.GetPtr<bfloat16>(),
                                                    reinterpret_cast<xbfloat16_t*>(xk_dev.GetPtr<void>()),
                                                    static_cast<int64_t>(kK) * kHeadDim)),
            0);

  Stream& topk_s = context_->device->GetSecondaryComputeStream();
  XPUStream topk_stream = static_cast<XPUStream>(topk_s.Get());
  auto* topk_xdnn = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(topk_stream));
  XPUEvent scored[2]{nullptr, nullptr}, idle[2]{nullptr, nullptr}, done{nullptr};
  ASSERT_EQ(xpu_event_create(&scored[0]), 0);
  ASSERT_EQ(xpu_event_create(&scored[1]), 0);
  ASSERT_EQ(xpu_event_create(&idle[0]), 0);
  ASSERT_EQ(xpu_event_create(&idle[1]), 0);
  ASSERT_EQ(xpu_event_create(&done), 0);

  int32_t* lod_dev[2]{nullptr, nullptr};
  ASSERT_EQ(xpu_malloc(reinterpret_cast<void**>(&lod_dev[0]), 2 * sizeof(int32_t)), 0);
  ASSERT_EQ(xpu_malloc(reinterpret_cast<void**>(&lod_dev[1]), 2 * sizeof(int32_t)), 0);

  Tensor slab(LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kQ) * kK});  // 768 MiB

  auto run_mode = [&](size_t budget_cells, bool overlap, int32_t* out_ptr) -> double {
    const int block_rows = std::max(1, static_cast<int>(budget_cells / kK));
    const size_t slot_cells = static_cast<size_t>(std::min(kQ, block_rows)) * kK;
    float* slots[2] = {slab.GetPtr<float>(), overlap ? slab.GetPtr<float>() + slot_cells : slab.GetPtr<float>()};
    auto exec_once = [&]() {
      int slot_idx = 0;
      bool slot_used[2] = {false, false};
      for (int row0 = 0, b = 0; row0 < kQ; row0 += block_rows, ++b) {
        const int n = std::min(block_rows, kQ - row0);
        slot_idx = overlap ? (b & 1) : 0;
        if (overlap && slot_used[slot_idx]) {
          EXPECT_EQ(xpu_stream_wait_event(static_cast<XPUStream>(stream.Get()), idle[slot_idx]), 0);
        }
        int32_t hlod[2] = {0, n};
        EXPECT_EQ(xdnn::constant<int32_t>(xdnn_ctx, lod_dev[slot_idx], 1, 0), 0);
        EXPECT_EQ(xdnn::constant<int32_t>(xdnn_ctx, lod_dev[slot_idx] + 1, 1, n), 0);
        EXPECT_EQ(XpuDsaMqaLogitsXbf16(
                      xdnn_ctx, reinterpret_cast<const xbfloat16_t*>(xq_dev.GetPtr<void>()) +
                                    static_cast<size_t>(row0) * kHeads * kHeadDim,
                      w_dev.GetPtr<float>() + static_cast<size_t>(row0) * kHeads, xk_dev.GetPtr<void>(),
                      slots[slot_idx], 1, n, kK, kHeads, kHeadDim, hlod, lod_dev[slot_idx], klod_h.data(),
                      klod_dev.GetPtr<int32_t>(), false),
                  0);
        if (overlap) {
          EXPECT_EQ(xpu_event_record(scored[slot_idx], static_cast<XPUStream>(stream.Get())), 0);
          EXPECT_EQ(xpu_stream_wait_event(topk_stream, scored[slot_idx]), 0);
          EXPECT_EQ(XpuFastTopkTransformExpand(
                        topk_xdnn, slots[slot_idx], lens_dev.GetPtr<int32_t>() + row0,
                        tails_dev.GetPtr<int32_t>() + row0, pages_dev.GetPtr<int32_t>(),
                        out_ptr + static_cast<size_t>(row0) * kOutCols, n, 1, kK, kPageStride, kOutCols, hlod,
                        lod_dev[slot_idx], 512, 4, 64),
                    0);
          EXPECT_EQ(xpu_event_record(idle[slot_idx], topk_stream), 0);
          slot_used[slot_idx] = true;
        } else {
          EXPECT_EQ(XpuFastTopkTransformExpand(
                        xdnn_ctx, slots[slot_idx], lens_dev.GetPtr<int32_t>() + row0,
                        tails_dev.GetPtr<int32_t>() + row0, pages_dev.GetPtr<int32_t>(),
                        out_ptr + static_cast<size_t>(row0) * kOutCols, n, 1, kK, kPageStride, kOutCols, hlod,
                        lod_dev[slot_idx], 512, 4, 64),
                    0);
        }
      }
      if (overlap) {
        EXPECT_EQ(xpu_event_record(done, topk_stream), 0);
        EXPECT_EQ(xpu_stream_wait_event(static_cast<XPUStream>(stream.Get()), done), 0);
      }
    };
    exec_once();
    StreamSynchronize(stream);
    auto t0 = std::chrono::steady_clock::now();
    exec_once();
    StreamSynchronize(stream);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
  };

  auto check_matches = [&](const std::vector<int32_t>& ref, const Tensor& got_dev, const char* label) {
    std::vector<int32_t> got(static_cast<size_t>(kQ) * kOutCols);
    Memcpy(got.data(), got_dev.GetPtr<void>(), got_dev.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(ref, got) << label;
  };

  const double us_128m_ser = run_mode(1u << 25, false, out_ref.GetPtr<int32_t>());
  std::vector<int32_t> h_ref(static_cast<size_t>(kQ) * kOutCols);
  Memcpy(h_ref.data(), out_ref.GetPtr<void>(), out_ref.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);

  const double us_128m_ovl = run_mode(1u << 25, true, out_ovl.GetPtr<int32_t>());
  check_matches(h_ref, out_ovl, "2x128M_ovl");
  const double us_256m_ser = run_mode(1u << 26, false, out_ovl.GetPtr<int32_t>());
  std::vector<int32_t> h_256(static_cast<size_t>(kQ) * kOutCols);
  Memcpy(h_256.data(), out_ovl.GetPtr<void>(), out_ovl.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  const double us_256m_ovl = run_mode(1u << 26, true, out_ovl.GetPtr<int32_t>());
  check_matches(h_256, out_ovl, "2x256M_ovl");
  const double us_768m_1shot = run_mode(static_cast<size_t>(kQ) * kK, false, out_ovl.GetPtr<int32_t>());
  check_matches(h_ref, out_ovl, "768M_1shot");

  KLLM_LOG_INFO << "KPool 8192x24576: 128M_ser=" << us_128m_ser << " us, 2x128M_ovl=" << us_128m_ovl
                << " us, 256M_ser=" << us_256m_ser << " us, 2x256M_ovl=" << us_256m_ovl
                << " us, 768M_1shot=" << us_768m_1shot << " us";

  xpu_free(lod_dev[0]);
  xpu_free(lod_dev[1]);
  xpu_event_destroy(scored[0]);
  xpu_event_destroy(scored[1]);
  xpu_event_destroy(idle[0]);
  xpu_event_destroy(idle[1]);
  xpu_event_destroy(done);
}

TEST_F(FlashSparseMlaIndexerLayerTest, RunKpoolVisibleAndRankedForward) {
  constexpr int kPoolHeads = 32;
  constexpr int kTopk = 2048;
  constexpr uint32_t kRatio = 4;
  constexpr int kQTokens = 4;
  constexpr int kSlots = 2;
  constexpr int kBlocks = 40;
  constexpr int kBlockBytes = 1 << 16;  // 256 rows/block
  constexpr int kTailSize = 4;
  constexpr int kTailElems = kTailSize * kHeadDim;
  constexpr int kOutCols = kTopk + kRatio - 1;  // 2051
  constexpr int kWideCols = 2052;

  RuntimeConfig rt = runtime_config_;
  rt.max_step_token_num = 16;
  rt.max_seq_len = 8192;
  rt.attn_backend_config.block_size = kBlockBytes;

  std::vector<std::any> params = {
      std::any(kPoolHeads), std::any(kHeadDim), std::any(0), std::any(kTopk), std::any(kBlockSize), std::any(128),
      std::any(NO_ROPE), std::any(0.0f), std::any(static_cast<void*>(nullptr)), std::any(RoPEScalingFactor{}),
      std::any(1), std::any(0), std::any(0), std::any(1), std::any(false), std::any(std::string("")),
      std::any(kRatio), std::any(0), std::any(uint32_t{0}), std::any(uint32_t{0})};

  FlashSparseMlaIndexerLayer layer;
  ASSERT_TRUE(layer.Init(params, rt, context_, 0).OK());
  EXPECT_EQ(layer.GetWorkspaceSize(), 0u);
  auto ws = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, std::vector<size_t>{1});
  ASSERT_TRUE(layer.SetWorkspaceBuffer(ws).OK());

  Tensor q = MakeBf16({kQTokens, kPoolHeads, kHeadDim});
  Tensor k = MakeBf16({kQTokens, kHeadDim});
  Tensor norm_w = MakeBf16({kHeadDim});
  Tensor gate = MakeBf16({kQTokens, kHeadDim});
  Tensor w(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kQTokens, kPoolHeads});
  Tensor ape(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kRatio, kHeadDim});
  Tensor cache(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
               {static_cast<size_t>(kBlocks) * (kBlockBytes / (kHeadDim * 2)), kHeadDim});
  Tensor tail_k(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kSlots, kTailElems});
  Tensor tail_s(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kSlots, kTailElems});
  Tensor kpool_state(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
                     {kSlots, static_cast<size_t>(kTailElems * sizeof(bfloat16))});
  Tensor kv_ptrs(MemoryLocation::LOCATION_HOST, TYPE_INT64, {2});
  kv_ptrs.GetPtr<int64_t>()[0] = kBlocks;
  kv_ptrs.GetPtr<int64_t>()[1] = reinterpret_cast<int64_t>(cache.GetPtr<void>());
  Tensor state_ptrs(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
  state_ptrs.GetPtr<int64_t>()[0] = kSlots;
  state_ptrs.GetPtr<int64_t>()[1] = reinterpret_cast<int64_t>(tail_k.GetPtr<void>());
  state_ptrs.GetPtr<int64_t>()[2] = reinterpret_cast<int64_t>(tail_s.GetPtr<void>());

  Stream& stream = context_->device->GetPrimaryComputeStream();
  MemsetAsync(q.GetPtr<void>(), 0, q.GetTotalBytes(), stream);
  MemsetAsync(k.GetPtr<void>(), 0, k.GetTotalBytes(), stream);
  MemsetAsync(norm_w.GetPtr<void>(), 0, norm_w.GetTotalBytes(), stream);
  MemsetAsync(gate.GetPtr<void>(), 0, gate.GetTotalBytes(), stream);
  MemsetAsync(w.GetPtr<void>(), 0, w.GetTotalBytes(), stream);
  MemsetAsync(ape.GetPtr<void>(), 0, ape.GetTotalBytes(), stream);
  MemsetAsync(cache.GetPtr<void>(), 0, cache.GetTotalBytes(), stream);
  MemsetAsync(tail_k.GetPtr<void>(), 0, tail_k.GetTotalBytes(), stream);
  MemsetAsync(tail_s.GetPtr<void>(), 0, tail_s.GetTotalBytes(), stream);

  KpoolAssemblePlan assemble;
  assemble.req = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {0});
  assemble.n_from_tail = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {0});
  assemble.chunk_src_start = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {0});
  assemble.tail_logical_base = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {0});
  assemble.write_loc = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {0});
  KpoolTailScatterPlan tail_plan;
  tail_plan.req = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1});
  tail_plan.dst_logical_start = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1});
  tail_plan.chunk_src_start = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1});
  tail_plan.n_write = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1});
  std::vector<int32_t> z1{0}, one1{1};
  MemcpyAsync(tail_plan.req.GetPtr<void>(), z1.data(), 4, MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(tail_plan.dst_logical_start.GetPtr<void>(), z1.data(), 4, MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(tail_plan.chunk_src_start.GetPtr<void>(), z1.data(), 4, MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(tail_plan.n_write.GetPtr<void>(), one1.data(), 4, MEMCPY_HOST_TO_DEVICE, stream);

  std::vector<int32_t> q_starts_h{0, kQTokens};
  Tensor q_starts_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  MemcpyAsync(q_starts_dev.GetPtr<void>(), q_starts_h.data(), 8, MEMCPY_HOST_TO_DEVICE, stream);

  // 1. Visible path (BF16 WriteVisibleIndices)
  std::vector<int32_t> seq_vis{1, 2, 3, 3};
  Tensor seq_vis_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kQTokens});
  MemcpyAsync(seq_vis_dev.GetPtr<void>(), seq_vis.data(), seq_vis.size() * 4, MEMCPY_HOST_TO_DEVICE, stream);
  std::vector<int32_t> vis_row_h(KpoolVisibleRowDataElements(kQTokens));
  for (int i = 0; i < kQTokens; ++i) vis_row_h[i] = seq_vis[i];
  PackKpoolVisibleRowData(&vis_row_h);
  Tensor vis_row_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {vis_row_h.size()});
  MemcpyAsync(vis_row_dev.GetPtr<void>(), vis_row_h.data(), vis_row_h.size() * 4, MEMCPY_HOST_TO_DEVICE, stream);
  Tensor gather_empty(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {0});
  Tensor out_vis(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kQTokens, kOutCols});

  FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams p{};
  p.q = &q;
  p.k = &k;
  p.k_norm_weight = &norm_w;
  p.k_norm_eps = 1e-6f;
  p.weights = &w;
  p.layer_kv_cache_ptr = &kv_ptrs;
  p.batch_size = 1;
  p.gate_score = &gate;
  p.index_kpool_compress_ape = &ape;
  p.layer_kpool_state_ptr = &state_ptrs;
  p.kpool_state_buffer = &kpool_state;
  p.kpool_assemble_plan = &assemble;
  p.kpool_tail_scatter_plan = &tail_plan;
  p.kpool_seq_lens = &seq_vis_dev;
  p.kpool_seq_lens_host = &seq_vis;
  p.kpool_gather_loc = &gather_empty;
  p.kpool_gather_pool_num = 0;
  p.kpool_visible_row_data = &vis_row_dev;
  p.kpool_query_starts_host = &q_starts_h;
  p.kpool_query_starts = &q_starts_dev;
  auto st1 = layer.Forward(p, &out_vis); ASSERT_TRUE(st1.OK()) << st1.GetMessage();

  // 2. Ranked path + INT8 FoldSlots (seq_lens > 2051, wide output row 2052)
  struct Int8KvGuard {
    explicit Int8KvGuard(bool enabled) : saved(Glm5Int8KvEnabled()) { Glm5Int8KvResolve(enabled); }
    ~Int8KvGuard() { Glm5Int8KvResolve(saved); }
    bool saved;
  } int8_guard(true);

  constexpr int kRankedPools = 514;
  std::vector<int32_t> seq_ranked{2053, 2054, 2055, 2056};
  Tensor seq_ranked_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kQTokens});
  MemcpyAsync(seq_ranked_dev.GetPtr<void>(), seq_ranked.data(), seq_ranked.size() * 4, MEMCPY_HOST_TO_DEVICE, stream);
  std::vector<int32_t> gather_h(kRankedPools, 0);
  std::iota(gather_h.begin(), gather_h.end(), 0);
  Tensor gather_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kRankedPools});
  MemcpyAsync(gather_dev.GetPtr<void>(), gather_h.data(), gather_h.size() * 4, MEMCPY_HOST_TO_DEVICE, stream);
  std::vector<int32_t> vis_len_h(kQTokens, kRankedPools), tail_len_h{1, 2, 3, 0};
  Tensor vis_len_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kQTokens});
  Tensor tail_len_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kQTokens});
  MemcpyAsync(vis_len_dev.GetPtr<void>(), vis_len_h.data(), vis_len_h.size() * 4, MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(tail_len_dev.GetPtr<void>(), tail_len_h.data(), tail_len_h.size() * 4, MEMCPY_HOST_TO_DEVICE, stream);
  std::vector<int32_t> kvlod_h{0, kRankedPools};
  Tensor kvlod_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  MemcpyAsync(kvlod_dev.GetPtr<void>(), kvlod_h.data(), 8, MEMCPY_HOST_TO_DEVICE, stream);
  constexpr int kPageStride = (2056 + 63) / 64;
  std::vector<int32_t> pages_h(kPageStride);
  std::iota(pages_h.begin(), pages_h.end(), 1);
  Tensor pages_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kPageStride});
  MemcpyAsync(pages_dev.GetPtr<void>(), pages_h.data(), pages_h.size() * 4, MEMCPY_HOST_TO_DEVICE, stream);
  Tensor out_wide(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kQTokens, kWideCols});

  p.kpool_seq_lens = &seq_ranked_dev;
  p.kpool_seq_lens_host = &seq_ranked;
  p.kpool_gather_loc = &gather_dev;
  p.kpool_gather_pool_num = kRankedPools;
  p.kpool_visible_lengths = &vis_len_dev;
  p.kpool_tail_lengths = &tail_len_dev;
  p.kpool_kvlod_host = &kvlod_h;
  p.kpool_kvlod = &kvlod_dev;
  p.kpool_pages = &pages_dev;
  p.fold_int8_slots = true;
  auto st2 = layer.Forward(p, &out_wide);
  ASSERT_TRUE(st2.OK()) << st2.GetMessage();
  EXPECT_EQ(out_wide.shape, (std::vector<size_t>{kQTokens, kWideCols}));

  // 3. INT8 visible path (seq_lens <= 2051 with Glm5Int8KvEnabled() + fold_int8_slots=true)
  p.kpool_seq_lens = &seq_vis_dev;
  p.kpool_seq_lens_host = &seq_vis;
  p.kpool_gather_loc = &gather_empty;
  p.kpool_gather_pool_num = 0;
  std::vector<int32_t> vis_p_h{0, 0, 0, 0}, tail_v_h{1, 2, 3, 3};
  MemcpyAsync(vis_len_dev.GetPtr<void>(), vis_p_h.data(), vis_p_h.size() * 4, MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(tail_len_dev.GetPtr<void>(), tail_v_h.data(), tail_v_h.size() * 4, MEMCPY_HOST_TO_DEVICE, stream);
  out_wide.shape = {kQTokens, kWideCols};
  auto st3 = layer.Forward(p, &out_wide);
  ASSERT_TRUE(st3.OK()) << st3.GetMessage();
  StreamSynchronize(stream);
}

}  // namespace
}  // namespace ksana_llm
