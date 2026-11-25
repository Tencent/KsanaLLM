/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU layer-level gtest. Companion to csrc/kernels/hygon/hygon_kernels_test.cpp:
that file covers the bare kernel entry points; this file covers the BaseLayer
wrappers (Init / Forward / DISPATCH_BY_3_DTYPE) that are exercised in
production. Shares numerical helpers via test_dtype_helpers.h.

Run as:
  LD_PRELOAD=/path/to/libpython3.10.so.1.0 \
    ./bin/hygon_layers_test --gtest_filter='HygonLayerTest.*'
==============================================================================*/

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "configure/environment.h"
#include "device/common_device.h"
#include "device/device_utils.h"
#include "device/hygon/rccl_utils.h"
#include "layers/activation_layer.h"
#include "layers/add_layer.h"
#include "layers/add_norm_layer.h"
#include "layers/all_reduce_residual_add_norm_layer.h"
#include "layers/assemble_tokens_hidden_layer.h"
#include "layers/cast_layer.h"
#include "layers/concat_layer.h"
#include "layers/emb_lookup_layer.h"
#include "layers/flash_attention_layer.h"
#include "layers/gather_first_dim_layer.h"
#include "layers/hygon/test_dtype_helpers.h"
#include "layers/input_refit_layer.h"
#include "layers/layernorm_layer.h"
#include "layers/matmul_layer.h"
#include "layers/moe_layer.h"
#include "layers/moe_layer_factory.h"
#include "layers/mul_layer.h"
#include "layers/paged_attention_layer.h"
#include "layers/rccl_all_reduce_sum_layer.h"
#include "layers/silu_mul_layer.h"
#include "models/base/base_model_config.h"
#include "test.h"
#include "utils/singleton.h"

namespace ksana_llm {

namespace {

using ksana_llm::hygon_test::AbsTol;
using ksana_llm::hygon_test::AddHost;
using ksana_llm::hygon_test::Compare;
using ksana_llm::hygon_test::DiffStats;
using ksana_llm::hygon_test::FillRandom;
using ksana_llm::hygon_test::FromFloat;
using ksana_llm::hygon_test::RelTol;
using ksana_llm::hygon_test::RmsNormHost;
using ksana_llm::hygon_test::SiluMulHost;
using ksana_llm::hygon_test::ToFloat;

constexpr int kDev = DEVICE_TYPE_HYGON;
constexpr int kDeviceRank = 0;

}  // namespace

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

class HygonLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    int dev_count = 0;
    GetDeviceCountT<kDev>(&dev_count);
    if (dev_count <= 0) {
      GTEST_SKIP() << "no HYGON DCU device visible, skipping";
    }
    SetDeviceT<kDev>(0);

    // Mirrors LayerTest::SetUp in csrc/layers/layer_test.cpp but trimmed to
    // what hygon layers need.
    model_config_.path = "/model/qwen2-7b/";
    model_config_.weight_data_type = TYPE_BF16;
    model_config_.head_num = 28;
    model_config_.size_per_head = 128;
    model_config_.inter_size = 18944;
    model_config_.num_layer = 28;
    model_config_.vocab_size = 152064;
    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    model_config_.layernorm_eps = 1e-6f;
    runtime_config_.max_batch_size = 32;
    runtime_config_.max_seq_len = 2048;
    model_config_.rotary_embedding = 128;
    model_config_.max_position_embeddings = 32768;
    model_config_.rope_theta = 1000000.0f;
    model_config_.num_key_value_heads = 4;  // GQA

    BlockManagerConfig block_manager_config;
    block_manager_config.host_allocator_config.blocks_num = 2;
    block_manager_config.host_allocator_config.block_token_num = 16;
    block_manager_config.host_allocator_config.block_size =
        16 * 2 * model_config_.num_key_value_heads * model_config_.size_per_head * model_config_.num_layer * 2;
    block_manager_config.host_allocator_config.device = MEMORY_HOST;
    block_manager_config.device_allocator_config = block_manager_config.host_allocator_config;
    block_manager_config.device_allocator_config.device = MEMORY_DEVICE;

    runtime_config_.attn_backend_config.block_token_num = block_manager_config.device_allocator_config.block_token_num;
    runtime_config_.attn_backend_config.block_size = block_manager_config.device_allocator_config.block_size;
    runtime_config_.inter_data_type = model_config_.weight_data_type;

    const auto& env = Singleton<Environment>::GetInstance();
    env->SetBlockManagerConfig(block_manager_config);

    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env));
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);

    // RCCL needs an init even at TP=1 so any layer that consults the comm
    // (e.g. RcclAllReduceSum's short-circuit memcpy) goes through a valid
    // context. GenerateNCCLUniqueID is a no-op for TP=1.
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context_->device->ext->InitNcclParam(nccl_uid);
  }

 public:
  // Helper: copy host -> device tensor + sync.
  template <typename T>
  void H2D(Tensor& t, const std::vector<T>& src) {
    ASSERT_EQ(t.GetTotalBytes(), src.size() * sizeof(T));
    Memcpy(t.GetPtr<void>(), src.data(), t.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  }
  template <typename T>
  void D2H(const Tensor& t, std::vector<T>& dst) {
    ASSERT_EQ(t.GetTotalBytes(), dst.size() * sizeof(T));
    Memcpy(dst.data(), t.GetPtr<void>(), t.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  }

  template <typename T>
  Tensor MakeTensor(const std::vector<size_t>& shape, DataType dtype) {
    return Tensor(MemoryLocation::LOCATION_DEVICE, dtype, shape);
  }

 protected:
  BaseModelConfig model_config_;
  RuntimeConfig runtime_config_;
  std::shared_ptr<Context> context_;
};

// ---------------------------------------------------------------------------
// LayernormLayer RMSNorm path.
// ---------------------------------------------------------------------------

template <typename T>
static void RunLayernormLayer(HygonLayerTest* self, std::shared_ptr<Context> context, RuntimeConfig runtime_config,
                              DataType dtype, int M, int N) {
  runtime_config.inter_data_type = dtype;

  std::vector<T> h_x(static_cast<size_t>(M) * N);
  std::vector<T> h_w(N);
  std::vector<T> h_ref(static_cast<size_t>(M) * N);
  std::vector<T> h_out(static_cast<size_t>(M) * N);
  FillRandom<T>(h_x.data(), h_x.size(), -1.0f, 1.0f, 0xC0FFEEu + M * 31 + N + static_cast<uint32_t>(dtype));
  FillRandom<T>(h_w.data(), h_w.size(), 0.5f, 1.5f, 0xBADF00Du + N);
  RmsNormHost<T>(h_x.data(), h_w.data(), h_ref.data(), M, N, 1e-6f);

  Tensor x = self->MakeTensor<T>({static_cast<size_t>(M), static_cast<size_t>(N)}, dtype);
  Tensor w = self->MakeTensor<T>({static_cast<size_t>(N)}, dtype);
  Tensor out = self->MakeTensor<T>({static_cast<size_t>(M), static_cast<size_t>(N)}, dtype);
  self->H2D<T>(x, h_x);
  self->H2D<T>(w, h_w);

  LayernormLayer layer;
  const float eps = 1e-6f;
  ASSERT_TRUE(layer.Init({eps}, runtime_config, context, kDeviceRank).OK());
  std::vector<Tensor> outputs{out};
  ASSERT_TRUE(layer.Forward(&x, &w, &out).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  self->D2H<T>(outputs[0], h_out);
  const auto stats = Compare<T>(h_out.data(), h_ref.data(), h_out.size());
  EXPECT_LE(stats.max_abs, AbsTol<T>()) << "M=" << M << " N=" << N;
  EXPECT_LE(stats.max_rel, RelTol<T>()) << "M=" << M << " N=" << N;
}

TEST_F(HygonLayerTest, LayernormLayerTest) {
  RunLayernormLayer<uint16_t>(this, context_, runtime_config_, TYPE_FP16, 8, 3584);
  RunLayernormLayer<uint16_t>(this, context_, runtime_config_, TYPE_FP16, 2048, 3584);
  RunLayernormLayer<hip_bfloat16>(this, context_, runtime_config_, TYPE_BF16, 8, 3584);
  RunLayernormLayer<hip_bfloat16>(this, context_, runtime_config_, TYPE_BF16, 2048, 3584);
}

// ---------------------------------------------------------------------------
// SiluMulLayer (fused [m, 2n] -> [m, n] path).
// ---------------------------------------------------------------------------

template <typename T>
static void RunSiluMulLayer(HygonLayerTest* self, std::shared_ptr<Context> context, RuntimeConfig runtime_config,
                            DataType dtype, int M, int N) {
  runtime_config.inter_data_type = dtype;

  const size_t in_n = static_cast<size_t>(M) * 2 * N;
  const size_t out_n = static_cast<size_t>(M) * N;
  std::vector<T> h_in(in_n);
  std::vector<T> h_ref(out_n);
  std::vector<T> h_out(out_n);
  FillRandom<T>(h_in.data(), in_n, -2.0f, 2.0f, 0xBADBEEFu + M + N + static_cast<uint32_t>(dtype));
  SiluMulHost<T>(h_in.data(), h_ref.data(), M, N);

  Tensor in = self->MakeTensor<T>({static_cast<size_t>(M), static_cast<size_t>(2 * N)}, dtype);
  Tensor out = self->MakeTensor<T>({static_cast<size_t>(M), static_cast<size_t>(N)}, dtype);
  self->H2D<T>(in, h_in);

  SiluMulLayer layer;
  ASSERT_TRUE(layer.Init({}, runtime_config, context, kDeviceRank).OK());
  std::vector<Tensor> outputs{out};
  ASSERT_TRUE(layer.Forward(&in, &out).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  self->D2H<T>(outputs[0], h_out);
  const auto stats = Compare<T>(h_out.data(), h_ref.data(), out_n);
  EXPECT_LE(stats.max_abs, AbsTol<T>()) << "M=" << M << " N=" << N;
  EXPECT_LE(stats.max_rel, RelTol<T>()) << "M=" << M << " N=" << N;
}

TEST_F(HygonLayerTest, SiluMulLayerTest) {
  RunSiluMulLayer<uint16_t>(this, context_, runtime_config_, TYPE_FP16, 1, 18944);
  RunSiluMulLayer<uint16_t>(this, context_, runtime_config_, TYPE_FP16, 2048, 11008);
  RunSiluMulLayer<hip_bfloat16>(this, context_, runtime_config_, TYPE_BF16, 1, 18944);
  RunSiluMulLayer<hip_bfloat16>(this, context_, runtime_config_, TYPE_BF16, 2048, 11008);
}

// ---------------------------------------------------------------------------
// AddLayer (residual path: input[0].shape == input[1].shape).
// ---------------------------------------------------------------------------

template <typename T>
static void RunAddLayer(HygonLayerTest* self, std::shared_ptr<Context> context, RuntimeConfig runtime_config,
                        DataType dtype, int M, int N) {
  runtime_config.inter_data_type = dtype;

  const size_t n = static_cast<size_t>(M) * N;
  std::vector<T> h_a(n), h_b(n), h_ref(n), h_out(n);
  FillRandom<T>(h_a.data(), n, -1.0f, 1.0f, 0xDECAFu + M);
  FillRandom<T>(h_b.data(), n, -1.0f, 1.0f, 0xFADEDu + N);
  AddHost<T>(h_a.data(), h_b.data(), h_ref.data(), n);

  Tensor a = self->MakeTensor<T>({static_cast<size_t>(M), static_cast<size_t>(N)}, dtype);
  Tensor b = self->MakeTensor<T>({static_cast<size_t>(M), static_cast<size_t>(N)}, dtype);
  Tensor out = self->MakeTensor<T>({static_cast<size_t>(M), static_cast<size_t>(N)}, dtype);
  self->H2D<T>(a, h_a);
  self->H2D<T>(b, h_b);

  AddLayer layer;
  ASSERT_TRUE(layer.Init({}, runtime_config, context, kDeviceRank).OK());
  std::vector<Tensor> outputs{out};
  ASSERT_TRUE(layer.Forward(&a, &b, &out).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  self->D2H<T>(outputs[0], h_out);
  const auto stats = Compare<T>(h_out.data(), h_ref.data(), n);
  EXPECT_LE(stats.max_abs, AbsTol<T>()) << "M=" << M << " N=" << N;
  EXPECT_LE(stats.max_rel, RelTol<T>()) << "M=" << M << " N=" << N;
}

TEST_F(HygonLayerTest, AddLayerTest) {
  RunAddLayer<uint16_t>(this, context_, runtime_config_, TYPE_FP16, 2048, 3584);
  RunAddLayer<hip_bfloat16>(this, context_, runtime_config_, TYPE_BF16, 2048, 3584);
}

// ---------------------------------------------------------------------------
// MatMulLayer — Qwen2 o-projection shape. Uses norm-based relative error
// because element-wise relative error is unstable near zero outputs.
// ---------------------------------------------------------------------------

template <typename T>
static void RunMatMulLayer(HygonLayerTest* self, std::shared_ptr<Context> context, RuntimeConfig runtime_config,
                           DataType dtype, int M, int N, int K, float abs_tol, float rel_to_norm_tol) {
  runtime_config.inter_data_type = dtype;

  std::vector<T> h_a(static_cast<size_t>(M) * K);
  std::vector<T> h_b(static_cast<size_t>(K) * N);
  std::vector<T> h_out(static_cast<size_t>(M) * N);
  FillRandom<T>(h_a.data(), h_a.size(), -1.0f, 1.0f, 0xDEADBEEFu + M * 31 + N + K);
  FillRandom<T>(h_b.data(), h_b.size(), -1.0f, 1.0f, 0xBADF00Du + K + N);

  // Host fp32 reference.
  std::vector<float> ref_f32(static_cast<size_t>(M) * N, 0.0f);
  for (int i = 0; i < M; ++i) {
    for (int p = 0; p < K; ++p) {
      const float ai = ToFloat<T>(h_a[i * K + p]);
      for (int j = 0; j < N; ++j) {
        ref_f32[i * N + j] += ai * ToFloat<T>(h_b[p * N + j]);
      }
    }
  }

  Tensor a = self->MakeTensor<T>({static_cast<size_t>(M), static_cast<size_t>(K)}, dtype);
  Tensor b = self->MakeTensor<T>({static_cast<size_t>(K), static_cast<size_t>(N)}, dtype);
  Tensor out = self->MakeTensor<T>({static_cast<size_t>(M), static_cast<size_t>(N)}, dtype);
  self->H2D<T>(a, h_a);
  self->H2D<T>(b, h_b);

  MatMulLayer layer;
  ASSERT_TRUE(layer.Init({}, runtime_config, context, kDeviceRank).OK());
  const size_t workspace_size = layer.GetWorkspaceSize();
  if (workspace_size > 0) {
    auto workspace =
        std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{workspace_size});
    ASSERT_TRUE(layer.SetWorkspaceBuffer(workspace).OK());
  }
  std::vector<Tensor> outputs{out};
  ASSERT_TRUE(layer.Forward(&a, &b, &out).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  self->D2H<T>(outputs[0], h_out);
  float max_abs = 0.0f;
  float max_ref = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) {
    const float actual = ToFloat<T>(h_out[i]);
    ASSERT_TRUE(std::isfinite(actual)) << "index=" << i;
    ASSERT_TRUE(std::isfinite(ref_f32[i])) << "index=" << i;
    const float diff = std::fabs(actual - ref_f32[i]);
    if (diff > max_abs) max_abs = diff;
    const float ref_abs = std::fabs(ref_f32[i]);
    if (ref_abs > max_ref) max_ref = ref_abs;
  }
  const float rel_to_norm = max_abs / std::max(max_ref, 1e-6f);
  EXPECT_LE(max_abs, abs_tol) << "M=" << M << " N=" << N << " K=" << K;
  EXPECT_LE(rel_to_norm, rel_to_norm_tol) << "M=" << M << " N=" << N << " K=" << K;
}

TEST_F(HygonLayerTest, MatMulLayerTest) {
  RunMatMulLayer<uint16_t>(this, context_, runtime_config_, TYPE_FP16, 1, 4608, 3584, 0.3f, 5e-3f);
  RunMatMulLayer<hip_bfloat16>(this, context_, runtime_config_, TYPE_BF16, 1, 4608, 3584, 2.5f, 1e-2f);
  // Qwen2 o-proj shape; fp16 ULP at output magnitude ~sqrt(K)*sigma ≈ 60 is ~0.06.
  RunMatMulLayer<uint16_t>(this, context_, runtime_config_, TYPE_FP16, 8, 3584, 3584, 0.3f, 5e-3f);
  // bf16 has ~10x larger ULP; norm-based tolerance is what actually matters.
  RunMatMulLayer<hip_bfloat16>(this, context_, runtime_config_, TYPE_BF16, 8, 3584, 3584, 2.5f, 1e-2f);
}

// ---------------------------------------------------------------------------
// EmbLookupLayer (single-batch gather; ignore offsets / steps).
// ---------------------------------------------------------------------------

template <typename T>
static void RunEmbLookupLayer(HygonLayerTest* self, std::shared_ptr<Context> context, RuntimeConfig runtime_config,
                              DataType dtype, int bs, int hidden, int vocab) {
  runtime_config.inter_data_type = dtype;

  std::vector<int32_t> h_ids(bs);
  std::mt19937 rng(0xFADEDu + bs + hidden + vocab);
  std::uniform_int_distribution<int32_t> id_dist(0, vocab - 1);
  for (int i = 0; i < bs; ++i) h_ids[i] = id_dist(rng);

  std::vector<T> h_emb(static_cast<size_t>(vocab) * hidden);
  FillRandom<T>(h_emb.data(), h_emb.size(), -1.0f, 1.0f, 0xFADEEu + vocab);

  std::vector<T> h_ref(static_cast<size_t>(bs) * hidden);
  for (int i = 0; i < bs; ++i) {
    std::memcpy(&h_ref[static_cast<size_t>(i) * hidden], &h_emb[static_cast<size_t>(h_ids[i]) * hidden],
                hidden * sizeof(T));
  }

  // Layer expects:
  //   0: input_ids [token_num]  (int32)
  //   1: ids_offsets [batch_size + 1] (uint64) — not used on DCU path
  //   2: prefix_offsets [batch_size + 1] (uint64) — not used on DCU path
  //   3: emb_weight [vocab_size, hidden_units]
  Tensor input_ids(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(bs)});
  Tensor ids_offsets(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {2});
  Tensor prefix_offsets(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {2});
  Tensor emb = self->MakeTensor<T>({static_cast<size_t>(vocab), static_cast<size_t>(hidden)}, dtype);
  Tensor out = self->MakeTensor<T>({static_cast<size_t>(bs), static_cast<size_t>(hidden)}, dtype);

  Memcpy(input_ids.GetPtr<void>(), h_ids.data(), bs * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);
  // ids_offsets / prefix_offsets aren't read on DCU; safe to leave uninitialised.
  Memcpy(emb.GetPtr<void>(), h_emb.data(), h_emb.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE);

  EmbLookupLayer layer;
  ASSERT_TRUE(layer.Init({}, runtime_config, context, kDeviceRank).OK());
  std::vector<Tensor> outputs{out};
  ASSERT_TRUE(layer.Forward(&input_ids, &ids_offsets, &prefix_offsets, &emb, &out).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  std::vector<T> h_out(h_ref.size());
  self->D2H<T>(outputs[0], h_out);
  // Embedding is a gather — bit-exact expected.
  EXPECT_EQ(0, std::memcmp(h_out.data(), h_ref.data(), h_out.size() * sizeof(T)))
      << "bs=" << bs << " hidden=" << hidden << " vocab=" << vocab;
}

TEST_F(HygonLayerTest, EmbLookupLayerTest) {
  RunEmbLookupLayer<uint16_t>(this, context_, runtime_config_, TYPE_FP16, 8, 3584, 4096);
  RunEmbLookupLayer<hip_bfloat16>(this, context_, runtime_config_, TYPE_BF16, 8, 3584, 4096);
}

// ---------------------------------------------------------------------------
// AssembleTokensHiddenLayer: gather last-token-hidden per request.
// inputs:
//   0: full hidden [total_tokens, hidden]
//   1: logits_idx  [accepted_tokens, ...] (uint64 indices into dim 0)
// output:
//   0: [accepted_tokens, hidden]
// ---------------------------------------------------------------------------

template <typename T>
static void RunAssembleTokens(HygonLayerTest* self, std::shared_ptr<Context> context, RuntimeConfig runtime_config,
                              DataType dtype, int total_tokens, int hidden, int picks) {
  runtime_config.inter_data_type = dtype;

  std::vector<T> h_hidden(static_cast<size_t>(total_tokens) * hidden);
  FillRandom<T>(h_hidden.data(), h_hidden.size(), -1.0f, 1.0f, 0xABCDEu + total_tokens);

  std::vector<uint64_t> h_idx(picks);
  std::mt19937 rng(0x1234u + picks);
  std::uniform_int_distribution<int> idx_dist(0, total_tokens - 1);
  for (int i = 0; i < picks; ++i) h_idx[i] = static_cast<uint64_t>(idx_dist(rng));

  std::vector<T> h_ref(static_cast<size_t>(picks) * hidden);
  for (int i = 0; i < picks; ++i) {
    const size_t src = static_cast<size_t>(h_idx[i]) * hidden;
    std::memcpy(&h_ref[static_cast<size_t>(i) * hidden], &h_hidden[src], hidden * sizeof(T));
  }

  Tensor hidden_t = self->MakeTensor<T>({static_cast<size_t>(total_tokens), static_cast<size_t>(hidden)}, dtype);
  Tensor idx_t(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {static_cast<size_t>(picks)});
  Tensor out_t = self->MakeTensor<T>({static_cast<size_t>(picks), static_cast<size_t>(hidden)}, dtype);
  self->H2D<T>(hidden_t, h_hidden);
  Memcpy(idx_t.GetPtr<void>(), h_idx.data(), picks * sizeof(uint64_t), MEMCPY_HOST_TO_DEVICE);

  AssembleTokensHiddenLayer layer;
  ASSERT_TRUE(layer.Init({}, runtime_config, context, kDeviceRank).OK());
  std::vector<Tensor> outputs{out_t};
  ASSERT_TRUE(layer.Forward(&hidden_t, &idx_t, &out_t).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  std::vector<T> h_out(h_ref.size());
  self->D2H<T>(outputs[0], h_out);
  EXPECT_EQ(0, std::memcmp(h_out.data(), h_ref.data(), h_out.size() * sizeof(T)))
      << "total=" << total_tokens << " picks=" << picks << " hidden=" << hidden;
}

TEST_F(HygonLayerTest, AssembleTokensHiddenLayerTest) {
  RunAssembleTokens<uint16_t>(this, context_, runtime_config_, TYPE_FP16, 128, 3584, 8);
  RunAssembleTokens<hip_bfloat16>(this, context_, runtime_config_, TYPE_BF16, 128, 3584, 8);
}

// ---------------------------------------------------------------------------
// RcclAllReduceSumLayer at TP=1: the layer should fast-path to a D2D memcpy.
// We don't exercise the multi-rank reduce here — that's gated on >=2 devices
// (see existing LayerTest.AllReduceResidualAddNormLayerTest skip).
// ---------------------------------------------------------------------------

TEST_F(HygonLayerTest, RcclAllReduceSumLayerTP1Test) {
  RuntimeConfig rc = runtime_config_;
  rc.inter_data_type = TYPE_FP16;

  constexpr int M = 8;
  constexpr int N = 3584;
  std::vector<uint16_t> h_in(static_cast<size_t>(M) * N);
  std::vector<uint16_t> h_out(static_cast<size_t>(M) * N, 0);
  FillRandom<uint16_t>(h_in.data(), h_in.size(), -1.0f, 1.0f, 0xC001Au);

  Tensor in = MakeTensor<uint16_t>({M, N}, TYPE_FP16);
  Tensor out = MakeTensor<uint16_t>({M, N}, TYPE_FP16);
  H2D<uint16_t>(in, h_in);

  RcclAllReduceSumLayer layer;
  ASSERT_TRUE(layer.Init({}, rc, context_, kDeviceRank).OK());
  std::vector<Tensor> outputs{out};
  ASSERT_TRUE(layer.Forward({in}, outputs).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  D2H<uint16_t>(outputs[0], h_out);
  // TP=1 short-circuit: output must equal input bit-for-bit.
  EXPECT_EQ(0, std::memcmp(h_out.data(), h_in.data(), h_in.size() * sizeof(uint16_t)));
}

TEST_F(HygonLayerTest, AddBroadcastAndInplace) {
  RuntimeConfig rc = runtime_config_;
  rc.inter_data_type = TYPE_FP16;
  AddLayer layer;
  ASSERT_TRUE(layer.Init({}, rc, context_, 0).OK());
  Tensor a(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {3, 5});
  Tensor b(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {3, 5});
  Tensor bias(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {5});
  std::vector<uint16_t> x(15), y(15), z(5), actual(15), expected(15);
  FillRandom(x.data(), x.size(), -1.0f, 1.0f, 101);
  FillRandom(y.data(), y.size(), -1.0f, 1.0f, 102);
  FillRandom(z.data(), z.size(), -1.0f, 1.0f, 103);
  H2D(a, x);
  H2D(b, y);
  AddHost(x.data(), y.data(), expected.data(), expected.size());
  ASSERT_TRUE(layer.Forward(&a, &b, &b).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  D2H(b, actual);
  EXPECT_EQ(actual, expected);
  for (const bool matrix_bias : {false, true}) {
    H2D(a, x);
    H2D(bias, z);
    bias.shape = matrix_bias ? std::vector<size_t>{1, 5} : std::vector<size_t>{5};
    for (size_t i = 0; i < x.size(); ++i) expected[i] = FromFloat<uint16_t>(ToFloat(x[i]) + ToFloat(z[i % 5]));
    ASSERT_TRUE(layer.Forward(&a, &bias, &a).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    D2H(a, actual);
    EXPECT_EQ(actual, expected);
  }
  Tensor invalid(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {2, 5});
  EXPECT_FALSE(layer.Forward(&a, &invalid, &a).OK());
  EXPECT_FALSE(layer.Forward(&a, &bias, &bias).OK());
  bias.shape = {1, 1, 5};
  EXPECT_EQ(layer.Forward(&a, &bias, &a).GetCode(), RET_INVALID_ARGUMENT);
}

template <typename T>
static void CheckActivationLayouts(HygonLayerTest* self, std::shared_ptr<Context> context, RuntimeConfig rc,
                                   DataType dtype) {
  rc.inter_data_type = dtype;
  constexpr size_t rows = 3, width = 17;
  Tensor fused(MemoryLocation::LOCATION_DEVICE, dtype, {rows, width * 2});
  Tensor gate(MemoryLocation::LOCATION_DEVICE, dtype, {rows, width});
  Tensor up(MemoryLocation::LOCATION_DEVICE, dtype, {rows, width});
  Tensor out(MemoryLocation::LOCATION_DEVICE, dtype, {rows, width});
  std::vector<T> x(rows * width * 2), g(rows * width), u(rows * width), ref(rows * width), actual(rows * width);
  FillRandom(x.data(), x.size(), -2.0f, 2.0f, 120);
  SiluMulHost(x.data(), ref.data(), rows, width);
  for (size_t r = 0; r < rows; ++r) {
    std::copy_n(x.begin() + r * width * 2, width, g.begin() + r * width);
    std::copy_n(x.begin() + r * width * 2 + width, width, u.begin() + r * width);
  }
  self->H2D(fused, x);
  self->H2D(gate, g);
  self->H2D(up, u);
  ActivationLayer layer;
  ASSERT_TRUE(layer.Init({ActivationType::Swiglu}, rc, context, 0).OK());
  for (const Tensor* separate : {static_cast<const Tensor*>(nullptr), static_cast<const Tensor*>(&up)}) {
    ASSERT_TRUE(layer.Forward(separate ? &gate : &fused, &out, separate).OK());
    EXPECT_EQ(out.shape, (std::vector<size_t>{rows, width}));
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    self->D2H(out, actual);
    for (size_t i = 0; i < actual.size(); ++i) {
      EXPECT_NEAR(ToFloat(actual[i]), ToFloat(ref[i]), AbsTol<T>() + RelTol<T>() * std::abs(ToFloat(ref[i])));
    }
  }
  EXPECT_FALSE(layer.Forward(&fused, &fused).OK());  // merged compaction is not alias-safe
  EXPECT_FALSE(layer.Forward(&gate, &gate, &up).OK());
  EXPECT_FALSE(layer.Forward(&gate, &out).OK());              // odd merged width
  EXPECT_FALSE(layer.Forward(&gate, &out, &up, &gate).OK());  // bias is unsupported
  Tensor empty;
  empty.dtype = dtype;
  empty.shape = {0, width * 2};
  ASSERT_TRUE(layer.Forward(&empty, &out).OK());
  EXPECT_EQ(out.shape, (std::vector<size_t>{0, width}));
}

TEST_F(HygonLayerTest, ActivationMergedAndSplitLayouts) {
  CheckActivationLayouts<uint16_t>(this, context_, runtime_config_, TYPE_FP16);
  CheckActivationLayouts<hip_bfloat16>(this, context_, runtime_config_, TYPE_BF16);
  CheckActivationLayouts<float>(this, context_, runtime_config_, TYPE_FP32);
}

TEST_F(HygonLayerTest, CastCompactsPaddedRowsAndRejectsInvalidGeometry) {
  RuntimeConfig rc = runtime_config_;
  rc.inter_data_type = TYPE_FP16;
  CastLayer layer;
  ASSERT_TRUE(layer.Init({}, rc, context_, 0).OK());
  Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {2, 5});
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {2, 3});
  std::vector<uint16_t> values(10);
  for (size_t i = 0; i < values.size(); ++i) values[i] = FromFloat<uint16_t>(static_cast<float>(i) / 4);
  H2D(input, values);
  ASSERT_TRUE(layer.Forward(&input, 0, 3, 5, &output).OK());
  EXPECT_EQ(output.shape, (std::vector<size_t>{2, 3}));
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  std::vector<float> actual(6);
  D2H(output, actual);
  for (size_t i = 0; i < actual.size(); ++i) EXPECT_EQ(actual[i], ToFloat(values[(i / 3) * 5 + i % 3]));
  EXPECT_FALSE(layer.Forward(&input, 0, 6, 5, &output).OK());
  EXPECT_FALSE(layer.Forward(&input, 1, 3, 5, &output).OK());
  input.shape = {11};
  EXPECT_FALSE(layer.Forward(&input, 0, 3, 5, &output).OK());
  input.shape = {static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1};
  EXPECT_FALSE(layer.Forward(&input, 0, 1, 1, &output).OK());
  input.shape = {0, 5};
  EXPECT_TRUE(layer.Forward(&input, 0, 3, 5, &output).OK());
  EXPECT_EQ(output.shape, (std::vector<size_t>{0, 3}));
}

TEST_F(HygonLayerTest, CastRejectsPartialOverlapAndAllowsAdjacentBuffers) {
  RuntimeConfig rc = runtime_config_;
  rc.inter_data_type = TYPE_FP16;
  CastLayer layer;
  ASSERT_TRUE(layer.Init({}, rc, context_, 0).OK());
  Tensor storage(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {32});
  auto* base = storage.GetPtr<uint8_t>();
  Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {2, 5}, base + 8);
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {2, 3}, base);
  // Different starting addresses can still alias in either direction.
  EXPECT_FALSE(layer.Forward(&input, 12, 3, 5, &output).OK());
  EXPECT_FALSE(layer.Forward(&input, 0, 3, 5, &output).OK());
  EXPECT_EQ(output.shape, (std::vector<size_t>{2, 3}));
  std::vector<uint16_t> values(10);
  for (size_t i = 0; i < values.size(); ++i) values[i] = FromFloat<uint16_t>(static_cast<float>(i));
  H2D(input, values);
  ASSERT_TRUE(layer.Forward(&input, 28, 3, 5, &output).OK());  // adjacent ranges do not overlap
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  Tensor result(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {2, 3}, base + 28);
  std::vector<float> actual(6);
  D2H(result, actual);
  for (size_t i = 0; i < actual.size(); ++i) EXPECT_EQ(actual[i], ToFloat(values[(i / 3) * 5 + i % 3]));

  rc.inter_data_type = TYPE_FP32;
  CastLayer fp32_layer;
  ASSERT_TRUE(fp32_layer.Init({}, rc, context_, 0).OK());
  Tensor fp32(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {2, 3}, base);
  ASSERT_TRUE(fp32_layer.Forward(&fp32, 0, 3, 3, &fp32).OK());
  EXPECT_FALSE(fp32_layer.Forward(&fp32, 4, 3, 3, &fp32).OK());
}

TEST_F(HygonLayerTest, GatherBoundaryRowsAndMetadata) {
  RuntimeConfig rc = runtime_config_;
  rc.inter_data_type = TYPE_FP32;
  Tensor data(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {4, 7});
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {4, 7});
  std::vector<float> values(28), expected(28), actual(28);
  std::iota(values.begin(), values.end(), 0.0f);
  H2D(data, values);
  std::vector<uint64_t> picks{3, 0, 3, 1};
  for (size_t r = 0; r < picks.size(); ++r) std::copy_n(values.begin() + picks[r] * 7, 7, expected.begin() + r * 7);
  AssembleTokensHiddenLayer assemble;
  GatherFirstDimLayer gather;
  ASSERT_TRUE(assemble.Init({}, rc, context_, 0).OK());
  ASSERT_TRUE(gather.Init({}, rc, context_, 0).OK());
  Tensor idx64(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {4});
  Tensor idx32(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {4});
  H2D(idx64, picks);
  H2D(idx32, std::vector<int32_t>{3, 0, 3, 1});
  for (const bool use_assemble : {false, true}) {
    ASSERT_TRUE(
        (use_assemble ? assemble.Forward(&data, &idx64, &output) : gather.Forward(&data, &idx32, &output)).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    D2H(output, actual);
    EXPECT_EQ(actual, expected);
  }
  idx64.shape = {1};
  ASSERT_TRUE(assemble.Forward(&data, &idx64, &output).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  actual.resize(7);
  D2H(output, actual);
  EXPECT_TRUE(std::equal(actual.begin(), actual.end(), values.begin() + 21));
  EXPECT_FALSE(assemble.Forward(&data, &idx32, &output).OK());
  EXPECT_FALSE(gather.Forward(&data, &idx64, &output).OK());
  idx32.shape = {2, 2};
  EXPECT_FALSE(gather.Forward(&data, &idx32, &output).OK());
  idx32.shape = {0};
  idx64.shape = {0};
  EXPECT_TRUE(gather.Forward(&data, &idx32, &output).OK());
  EXPECT_TRUE(assemble.Forward(&data, &idx64, &output).OK());
  EXPECT_EQ(output.shape, (std::vector<size_t>{0, 7}));
}

TEST_F(HygonLayerTest, RejectUnsupportedLayerContracts) {
  RuntimeConfig rc = runtime_config_;
  rc.inter_data_type = TYPE_FP16;
  SiluMulLayer silu;
  EXPECT_FALSE(silu.Init({7.0f}, rc, context_, 0).OK());
  AllReduceResidualAddNormLayer ar_norm;
  Tensor input, output;
  EXPECT_FALSE(ar_norm.Forward(&input, &output).OK());
  MatMulLayer matmul;
  ASSERT_TRUE(matmul.Init({}, rc, context_, 0).OK());
  input.dtype = TYPE_FP16;
  input.shape = {2, 3};
  Tensor weight;
  weight.dtype = TYPE_FP16;
  weight.shape = {3, 4};
  output.dtype = TYPE_FP32;
  EXPECT_FALSE(matmul.Forward(&input, &weight, &output).OK());
}

TEST_F(HygonLayerTest, EmbeddingScaleWithoutPosition) {
  RuntimeConfig rc = runtime_config_;
  rc.inter_data_type = TYPE_FP32;
  EmbLookupLayer layer;
  ASSERT_TRUE(layer.Init({true, 2.5f}, rc, context_, 0).OK());
  Tensor ids(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor offsets(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {2});
  Tensor table(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {3, 7});
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {2, 7});
  H2D(ids, std::vector<int32_t>{2, 0});
  H2D(offsets, std::vector<uint64_t>{0, 2});
  std::vector<float> weights(21), actual(14);
  std::iota(weights.begin(), weights.end(), 0.25f);
  H2D(table, weights);
  ASSERT_TRUE(layer.Forward(&ids, &offsets, &offsets, &table, &output).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  D2H(output, actual);
  for (size_t i = 0; i < actual.size(); ++i) EXPECT_EQ(actual[i], weights[(i / 7 == 0 ? 2 : 0) * 7 + i % 7] * 2.5f);
}

template <typename T>
static void CheckMeanLayerNorm(HygonLayerTest* self, std::shared_ptr<Context> context, RuntimeConfig rc,
                               DataType dtype) {
  rc.inter_data_type = dtype;
  LayernormLayer norm;
  AddNormLayer add_norm;
  ASSERT_TRUE(norm.Init({1e-5f, NormType::LAYERNORM}, rc, context, 0).OK());
  ASSERT_TRUE(add_norm.Init({1e-5f, NormType::LAYERNORM}, rc, context, 0).OK());
  for (size_t n : {512, 768, 769}) {
    Tensor input(MemoryLocation::LOCATION_DEVICE, dtype, {3, n});
    Tensor residual(MemoryLocation::LOCATION_DEVICE, dtype, {3, n});
    Tensor output(MemoryLocation::LOCATION_DEVICE, dtype, {3, n});
    Tensor weight(MemoryLocation::LOCATION_DEVICE, dtype, {n});
    std::vector<T> x(3 * n), r(3 * n), w(n), reference(3 * n), actual(3 * n), residual_actual(3 * n);
    FillRandom(w.data(), n, 0.5f, 1.5f, 401);
    self->H2D(weight, w);
    for (bool fused_add : {false, true}) {
      // Repeat to exercise reuse of AITER's cached zero-bias tensor for this width.
      for (uint32_t repeat = 0; repeat < 2; ++repeat) {
        FillRandom(x.data(), x.size(), -2.0f, 2.0f, 402 + repeat);
        FillRandom(r.data(), r.size(), -1.0f, 1.0f, 404 + repeat);
        self->H2D(input, x);
        self->H2D(residual, r);
        if (fused_add) {
          for (size_t i = 0; i < x.size(); ++i) {
            x[i] = FromFloat<T>(ToFloat(x[i]) + ToFloat(r[i]));
          }
        }
        for (size_t row = 0; row < 3; ++row) {
          double mean = 0, variance = 0;
          for (size_t col = 0; col < n; ++col) mean += ToFloat(x[row * n + col]);
          mean /= n;
          for (size_t col = 0; col < n; ++col) {
            const double centered = ToFloat(x[row * n + col]) - mean;
            variance += centered * centered;
          }
          variance = variance / n + 1e-5;
          for (size_t col = 0; col < n; ++col)
            reference[row * n + col] = FromFloat<T>(
                static_cast<float>((ToFloat(x[row * n + col]) - mean) / std::sqrt(variance) * ToFloat(w[col])));
        }
        if (fused_add)
          ASSERT_TRUE(add_norm.Forward(&input, &residual, &weight, &input).OK());
        else
          ASSERT_TRUE(norm.Forward(&input, &weight, &output).OK());
        StreamSynchronize(context->device->GetPrimaryComputeStream());
        self->D2H(fused_add ? input : output, actual);
        const float tolerance = dtype == TYPE_FP32 ? 3e-5f : (dtype == TYPE_FP16 ? 0.004f : 0.04f);
        for (size_t i = 0; i < actual.size(); ++i) {
          EXPECT_NEAR(ToFloat(actual[i]), ToFloat(reference[i]), tolerance) << "width=" << n << " element=" << i;
        }
        if (fused_add) {
          self->D2H(residual, residual_actual);
          EXPECT_EQ(std::memcmp(residual_actual.data(), x.data(), x.size() * sizeof(T)), 0);
        }
      }
    }
  }
  Tensor empty, weight, output;
  empty.dtype = weight.dtype = dtype;
  empty.shape = {0, 512};
  weight.shape = {512};
  EXPECT_TRUE(norm.Forward(&empty, &weight, &output).OK());
  EXPECT_EQ(output.shape, empty.shape);
}

TEST_F(HygonLayerTest, Gpt2MeanLayerNormAndInplaceAddNorm) {
  CheckMeanLayerNorm<uint16_t>(this, context_, runtime_config_, TYPE_FP16);
  CheckMeanLayerNorm<hip_bfloat16>(this, context_, runtime_config_, TYPE_BF16);
  CheckMeanLayerNorm<float>(this, context_, runtime_config_, TYPE_FP32);
}

TEST_F(HygonLayerTest, InputRefitEmptyIsNoOpAndNonEmptyFails) {
  InputRefitLayer layer;
  Tensor input, pos, output;
  EXPECT_TRUE(layer.Forward({}, &pos, &output).OK());
  EXPECT_FALSE(layer.Forward({&input}, &pos, &output).OK());
}

TEST_F(HygonLayerTest, MoeFactoryRejectsInitializationFailures) {
  RuntimeConfig rc = runtime_config_;
  rc.inter_data_type = TYPE_FP16;
  MoeLayerParameters valid;
  valid.activation_function = "gelu";
  valid.expert_num_per_node = 8;
  valid.expert_topk = 2;
  valid.expert_hidden_size = 512;
  valid.expert_inter_size = 1024;
  valid.tp_size = 1;
  MoeLayerFactory factory(rc, 0, context_);
  ASSERT_NE(factory.CreateLayer(TYPE_FP16, TYPE_FP16, TYPE_FP16, {valid}, MOE_QUANT_NONE, DEFAULT_MOE_BACKEND),
            nullptr);
  for (const int bad_option : {0, 1, 2, 3, 4}) {
    auto params = valid;
    if (bad_option == 0) params.activation_function = "swiglu";
    if (bad_option == 1) params.scoring_func = "sigmoid";
    if (bad_option == 2) params.topk_method = "noaux_tc";
    if (bad_option == 3) params.fp8_weight_dtype = TYPE_FP8_E4M3;
    if (bad_option == 4) params.num_expert_group = 2;
    EXPECT_ANY_THROW(
        factory.CreateLayer(TYPE_FP16, TYPE_FP16, TYPE_FP16, {params}, MOE_QUANT_NONE, DEFAULT_MOE_BACKEND));
  }
  rc.inter_data_type = TYPE_BF16;
  MoeLayer unsupported_dtype;
  EXPECT_FALSE(unsupported_dtype.Init({valid}, rc, context_, 0).OK());
}

static std::vector<std::any> DcuAttentionParams(DataType dtype, int heads = 1, uint32_t head_size = 4) {
  return {QUANT_NONE,
          1e-6f,
          false,
          0,
          1,
          64,
          heads,
          heads,
          head_size,
          static_cast<int>(heads * head_size * 3),
          size_t{1},
          dtype,
          1.0f,
          1.0f,
          head_size,
          10000.0f,
          uint32_t{0},
          uint32_t{0},
          uint32_t{0},
          uint32_t{0},
          uint32_t{0},
          true,
          PositionEncoding::LEARNED_ABSOLUTE,
          static_cast<void*>(nullptr),
          RoPEScalingFactor{},
          size_t{2},
          size_t{0},
          0.0f,
          size_t{0},
          true,
          nullptr,
          false};
}

TEST_F(HygonLayerTest, AttentionInitializationRejectsUnsupportedSemantics) {
  RuntimeConfig rc = runtime_config_;
  rc.inter_data_type = TYPE_FP16;
  rc.attn_backend_config.prefill_attention_mode = PrefillAttentionMode::DENSE_VARLEN;
  rc.attn_backend_config.enable_blocked_multi_token_forwarding_kv = false;
  auto valid = DcuAttentionParams(TYPE_FP16);
  FlashAttentionLayer flash;
  PagedAttentionLayer paged;
  EXPECT_TRUE(flash.Init(valid, rc, context_, 0).OK());
  EXPECT_TRUE(paged.Init(valid, rc, context_, 0).OK());  // valid prefill-only construction
  PagedAttentionInputs inputs{};
  std::vector<Tensor> outputs;
  EXPECT_FALSE(paged.Forward(inputs, outputs).OK());  // decode itself is unsupported in this configuration
  for (const auto dtype : {TYPE_FP8_E4M3, TYPE_FP8_E5M2}) {
    auto params = valid;
    params[11] = dtype;
    EXPECT_FALSE(flash.Init(params, rc, context_, 0).OK());
  }
  for (const size_t index : {size_t{26}, size_t{27}, size_t{28}}) {
    auto params = valid;
    if (index == 26 || index == 28) params[index] = size_t{1};
    if (index == 27) params[index] = 0.75f;
    EXPECT_FALSE(flash.Init(params, rc, context_, 0).OK());
  }
  auto qk_norm = valid;
  qk_norm[31] = true;
  EXPECT_TRUE(flash.Init(qk_norm, rc, context_, 0).OK());
  auto rope = valid;
  rope[22] = PositionEncoding::ROPE;
  RoPEScalingFactor scaling;
  scaling.type = "linear";
  rope[24] = scaling;
  EXPECT_FALSE(flash.Init(rope, rc, context_, 0).OK());
  rc.enable_flexible_caching = true;
  EXPECT_FALSE(flash.Init(valid, rc, context_, 0).OK());
  rc.enable_flexible_caching = false;
  rc.attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
  ASSERT_TRUE(paged.Init(valid, rc, context_, 0).OK());
  inputs.bucket_batch_size = 1;
  EXPECT_EQ(paged.Forward(inputs, outputs).GetCode(), RET_INVALID_ARGUMENT);  // missing metadata, before dereference
}

TEST_F(HygonLayerTest, CacheFreeAttentionMatchesCausalReferenceForUnequalSequenceLengths) {
  RuntimeConfig rc = runtime_config_;
  rc.inter_data_type = TYPE_FP32;
  rc.attn_backend_config.prefill_attention_mode = PrefillAttentionMode::DENSE_VARLEN;
  rc.attn_backend_config.enable_blocked_multi_token_forwarding_kv = false;
  FlashAttentionLayer layer;
  ASSERT_TRUE(layer.Init(DcuAttentionParams(TYPE_FP32), rc, context_, 0).OK());
  Tensor qkv(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {4, 12});
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {4, 4});
  Tensor offsets(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {3});
  Tensor prefix(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {3});
  Tensor positions(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {4});
  Tensor mask(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {4});
  Tensor weight(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {4});
  std::vector<float> data(48), actual(16), reference(16);
  for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<float>(static_cast<int>(i % 19) - 9) / 7;
  H2D(qkv, data);
  H2D(offsets, std::vector<uint64_t>{0, 1, 4});
  H2D(prefix, std::vector<uint64_t>{0, 0, 0});
  H2D(positions, std::vector<int64_t>{0, 0, 1, 2});
  H2D(mask, std::vector<int64_t>{1, 1, 1, 1});
  H2D(weight, std::vector<float>{1, 1, 1, 1});
  FlashAttentionLayer::CudaForwardParams params{};
  params.qkv = &qkv;
  params.token_offset = params.input_without_prefix_offset = &offsets;
  params.prefix_offset = &prefix;
  params.kv_cache_offset = &prefix;
  params.rotary_embedding_pos = &positions;
  params.rotary_embedding_mask = &mask;
  params.query_layernorm_weight = params.key_layernorm_weight = &weight;
  params.batch_size = 2;
  params.max_tokens = params.max_forwarding_tokens = 3;
  params.use_cache = false;
  ASSERT_TRUE(layer.Forward(params, &output).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  D2H(output, actual);
  for (size_t row = 0; row < 4; ++row) {
    const size_t begin = row == 0 ? 0 : 1;
    std::vector<double> scores;
    for (size_t key = begin; key <= row; ++key) {
      double score = 0;
      for (size_t h = 0; h < 4; ++h) score += data[row * 12 + h] * data[key * 12 + 4 + h] * 0.5;
      scores.push_back(score);
    }
    const double maximum = *std::max_element(scores.begin(), scores.end());
    double denominator = 0;
    for (auto& score : scores) {
      score = std::exp(score - maximum);
      denominator += score;
    }
    for (size_t h = 0; h < 4; ++h) {
      double value = 0;
      for (size_t key = begin; key <= row; ++key) value += scores[key - begin] / denominator * data[key * 12 + 8 + h];
      reference[row * 4 + h] = static_cast<float>(value);
    }
  }
  for (size_t i = 0; i < actual.size(); ++i) EXPECT_NEAR(actual[i], reference[i], 2e-5f) << i;
}

TEST_F(HygonLayerTest, MtpParallelRmsNormAndConcatBf16) {
  constexpr size_t rows = 3, width = 2048;
  runtime_config_.inter_data_type = TYPE_BF16;
  std::vector<hip_bfloat16> x(rows * width), hidden(rows * width), w1(width), w2(width);
  std::vector<hip_bfloat16> expected_x(x.size()), expected_hidden(hidden.size());
  FillRandom(x.data(), x.size(), -1.0f, 1.0f, 17);
  FillRandom(hidden.data(), hidden.size(), -1.0f, 1.0f, 19);
  FillRandom(w1.data(), w1.size(), 0.5f, 1.5f, 23);
  FillRandom(w2.data(), w2.size(), 0.5f, 1.5f, 29);
  RmsNormHost(x.data(), w1.data(), expected_x.data(), rows, width, 1e-6f);
  RmsNormHost(hidden.data(), w2.data(), expected_hidden.data(), rows, width, 1e-6f);
  Tensor dx = MakeTensor<hip_bfloat16>({rows, width}, TYPE_BF16);
  Tensor dh = MakeTensor<hip_bfloat16>({rows, width}, TYPE_BF16);
  Tensor dw1 = MakeTensor<hip_bfloat16>({width}, TYPE_BF16);
  Tensor dw2 = MakeTensor<hip_bfloat16>({width}, TYPE_BF16);
  Tensor norm_hidden = MakeTensor<hip_bfloat16>({rows, width}, TYPE_BF16);
  Tensor joined = MakeTensor<hip_bfloat16>({rows, width * 2}, TYPE_BF16);
  H2D(dx, x);
  H2D(dh, hidden);
  H2D(dw1, w1);
  H2D(dw2, w2);
  LayernormLayer norm;
  ASSERT_TRUE(norm.Init({1e-6f}, runtime_config_, context_, 0).OK());
  ASSERT_TRUE(norm.Forward(&dx, &dw1, &dh, &dw2, &dx, &norm_hidden).OK());
  ConcatLayer concat;
  ASSERT_TRUE(concat.Init({size_t{1}}, runtime_config_, context_, 0).OK());
  ASSERT_TRUE(concat.Forward(&dx, &norm_hidden, &joined).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  std::vector<hip_bfloat16> actual(rows * width * 2), expected(actual.size());
  for (size_t row = 0; row < rows; ++row) {
    std::copy_n(expected_x.data() + row * width, width, expected.data() + row * width * 2);
    std::copy_n(expected_hidden.data() + row * width, width, expected.data() + row * width * 2 + width);
  }
  D2H(joined, actual);
  EXPECT_EQ(joined.shape, (std::vector<size_t>{rows, width * 2}));
  EXPECT_EQ(joined.dtype, TYPE_BF16);
  const auto stats = Compare(actual.data(), expected.data(), expected.size());
  EXPECT_LE(stats.max_abs, 0.03125f);
  EXPECT_LE(stats.max_rel, RelTol<hip_bfloat16>());
}

TEST_F(HygonLayerTest, SharedExpertGateBroadcastBf16) {
  constexpr size_t rows = 3, width = 2048;
  runtime_config_.inter_data_type = TYPE_BF16;
  std::vector<hip_bfloat16> gate(rows), values(rows * width), expected(values.size()), actual(values.size());
  FillRandom(gate.data(), gate.size(), 0.0f, 1.0f, 31);
  FillRandom(values.data(), values.size(), -2.0f, 2.0f, 37);
  for (size_t i = 0; i < values.size(); ++i)
    expected[i] = FromFloat<hip_bfloat16>(ToFloat(values[i]) * ToFloat(gate[i / width]));
  Tensor dg = MakeTensor<hip_bfloat16>({rows, 1}, TYPE_BF16);
  Tensor dx = MakeTensor<hip_bfloat16>({rows, width}, TYPE_BF16);
  Tensor output = MakeTensor<hip_bfloat16>({rows, width}, TYPE_BF16);
  H2D(dg, gate);
  H2D(dx, values);
  MulLayer mul;
  ASSERT_TRUE(mul.Init({}, runtime_config_, context_, 0).OK());
  for (bool inplace : {false, true}) {
    Tensor* result = inplace ? &dx : &output;
    ASSERT_TRUE(mul.Forward(&dg, &dx, result).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    D2H(*result, actual);
    EXPECT_EQ(result->shape, (std::vector<size_t>{rows, width}));
    EXPECT_EQ(result->dtype, TYPE_BF16);
    EXPECT_EQ(Compare(actual.data(), expected.data(), expected.size()).max_abs, 0.0f);
  }
  dg.shape = {2, 1};
  EXPECT_EQ(mul.Forward(&dg, &dx, &output).GetCode(), RET_INVALID_ARGUMENT);
}

}  // namespace ksana_llm
