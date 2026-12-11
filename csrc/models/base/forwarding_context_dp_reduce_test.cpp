/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Unit tests for the attention-DP (ADP) reduce buffer geometry:
//   - AttentionDpGroupCount()          (pure function)
//   - ComputeDpReduceBufferElements()  (pure function)
//
// Why these exist: the predicate that decides whether `dp_reduce_buffer` is allocated and
// the predicate that decides whether it is used used to live in two different files with two
// different expressions (`parallel_basic_config.attn_data_parallel_size > 1` vs
// `ModelInput::attn_dp_group_size_ > 1`). They agree for plain ADP but diverge under add-card
// CP, where attn_data_parallel_size is pinned to 1 while the routing group count is cp_size.
// The divergence dereferenced a null TensorBuffer, so both sites now go through these helpers
// and these tests pin the contract.

#include <gtest/gtest.h>

#include <algorithm>

#include "models/base/forwarding_context.h"
#include "models/base/model_communicator.h"
#ifdef ENABLE_CUDA
#  include <cuda_runtime.h>

#  include "layers/trt_all_reduce_sum_layer.h"
#endif

namespace ksana_llm {

#ifdef ENABLE_CUDA
// The TRT reduction derives its dtype/shape contract from the layer's own inter dtype, which only Init
// sets; a routing test needs to drive it explicitly.
struct TrtAllReduceTestPeer {
  static void SetInterDtype(TrtAllReduceSumLayer& layer, DataType dtype) { layer.inter_data_type_ = dtype; }
};
#endif
namespace {

// Typical node: 8 GPUs, H20/H800-class.
constexpr size_t kTp8 = 8;
constexpr size_t kHidden = 5120;
constexpr size_t kMaxStepTokens = 12288;

}  // namespace

// -----------------------------------------------------------------------------
// AttentionDpGroupCount：tp / attn_tp，下限 1
// -----------------------------------------------------------------------------

TEST(AttentionDpReduceBufferTest, GroupCount_AdpDisabled_IsOne) {
  // 纯 TP8：attn_tp == tp，没有数据并行。
  EXPECT_EQ(AttentionDpGroupCount(kTp8, kTp8), 1u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_Adp2_IsTwo) {
  // attn_data_para_size = 2 → attn_tp = 4 → 2 个路由组。
  EXPECT_EQ(AttentionDpGroupCount(kTp8, 4), 2u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_Adp4_IsFour) {
  EXPECT_EQ(AttentionDpGroupCount(8, 2), 4u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_Adp8_FullDataParallel) {
  EXPECT_EQ(AttentionDpGroupCount(8, 1), 8u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_Tp1_IsOne) {
  // 单卡退化：绝不能 floor-divide 成 0（历史 bug：tp < attn_tp 时清空 offsets）。
  EXPECT_EQ(AttentionDpGroupCount(1, 1), 1u);
  EXPECT_EQ(AttentionDpGroupCount(1, 8), 1u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_ZeroAttnTp_DoesNotDivideByZero) {
  EXPECT_EQ(AttentionDpGroupCount(kTp8, 0), 1u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_NonDivisibleTpAndAttnTp_FloorsWithMinOne) {
  // 不整除时安全整除并下限为 1（运行期会打告警）。
  EXPECT_EQ(AttentionDpGroupCount(8, 3), 2u);
  EXPECT_EQ(AttentionDpGroupCount(8, 6), 1u);
  EXPECT_EQ(AttentionDpGroupCount(4, 3), 1u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_AddCardCp_MatchesRoutingGroups) {
  // add-card CP2, tp=8：attn_tp 仍是 tp（KV block allocator 保持节点级单组），
  // 但请求路由组数实际是 cp=2，因为 route_group_width = tp/cp = 4。
  // 用 attn_data_parallel_size(=1) 反推会得到 1，与这里不一致 —— 正是崩溃的根因。
  const size_t cp = 2;
  const size_t route_group_width = kTp8 / cp;
  EXPECT_EQ(AttentionDpGroupCount(kTp8, route_group_width), cp);
  EXPECT_EQ(AttentionDpGroupCount(kTp8, kTp8), 1u) << "attn_data_para_size=1 口径下会算成 1";
}

// -----------------------------------------------------------------------------
// ComputeDpReduceBufferElements：ADP 未开启必须返回 0（不分配）
// -----------------------------------------------------------------------------

TEST(AttentionDpReduceBufferTest, BufferSize_ZeroWhenAdpDisabled) {
  EXPECT_EQ(ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, kTp8, kTp8), 0u);
  EXPECT_EQ(ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, 1, 1), 0u);
}

TEST(AttentionDpReduceBufferTest, BufferSize_Adp2_CoversFullBatchPlusTpSlack) {
  const size_t expected = (kMaxStepTokens + kTp8) * kHidden;
  EXPECT_EQ(ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, kTp8, 4), expected);
}

TEST(AttentionDpReduceBufferTest, BufferSize_AlwaysExceedsAttentionRowBytes) {
  // Dsv41Mqa 会往这块 buffer 里写 [total_tokens, hidden_units]（全 packed batch，
  // 两个 DP 组加起来），所以容量必须 >= max_token_num * hidden_units。
  for (size_t attn_tp : {size_t{1}, size_t{2}, size_t{4}}) {
    const size_t elems = ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, kTp8, attn_tp);
    ASSERT_GT(elems, 0u) << "attn_tp=" << attn_tp;
    EXPECT_GE(elems, kMaxStepTokens * kHidden) << "attn_tp=" << attn_tp;
  }
}

TEST(AttentionDpReduceBufferTest, BufferSize_CoversTokenParallelGatherRounding) {
  // TokenParallelAllGather 需要 ceil(N/tp)*tp 行；最坏 N = max_token_num 时是
  // (max_token_num + tp - 1) 行，`+ tp` 的余量必须覆盖它。
  const size_t groups = AttentionDpGroupCount(kTp8, 4);
  ASSERT_GT(groups, 1u);
  const size_t elems = ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, kTp8, 4);
  const size_t gather_rows = ((kMaxStepTokens + kTp8 - 1) / kTp8) * kTp8;
  EXPECT_GE(elems, gather_rows * kHidden);
}

TEST(AttentionDpReduceBufferTest, BufferSize_IsSmallerThanSharedBufferUnitSized) {
  // 回归保护：dp_reduce_buffer 曾经直接复用 shared_buffer_size，
  // 而 shared_buffer_unit_size 被 hidden_units * hc_mult（mHC 多分支宽度）撑大。
  // ComputeDpReduceBufferElements 不含 hc_mult：只要 hc_mult >= 2，必须严格小于它。
  const size_t dp_reduce = ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, kTp8, 4);
  for (size_t hc_mult : {size_t{2}, size_t{4}, size_t{8}}) {
    const size_t shared_buffer_like = (kMaxStepTokens + kTp8) * (kHidden * hc_mult);
    EXPECT_LT(dp_reduce, shared_buffer_like) << "hc_mult=" << hc_mult;
    EXPECT_NE(dp_reduce, shared_buffer_like) << "hc_mult=" << hc_mult;
  }
}

// -----------------------------------------------------------------------------
// 两个函数的一致性契约：分配判据 ⇔ 非零尺寸
// -----------------------------------------------------------------------------

TEST(AttentionDpReduceBufferTest, AllocationPredicateMatchesGroupCount) {
  for (size_t tp : {size_t{1}, size_t{2}, size_t{4}, size_t{8}, size_t{16}}) {
    for (size_t attn_tp : {size_t{1}, size_t{2}, size_t{3}, size_t{4}, size_t{6}, size_t{8}, size_t{12}, size_t{16}}) {
      const bool adp_active = AttentionDpGroupCount(tp, attn_tp) > 1;
      const bool buffer_allocated = ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, tp, attn_tp) > 0;
      EXPECT_EQ(adp_active, buffer_allocated) << "tp=" << tp << " attn_tp=" << attn_tp;
    }
  }
}

TEST(AttentionDpReduceBufferTest, GroupCountMatchesModelInputFormula) {
  // ModelInput::attn_dp_group_size_ = max(1, tp / attn_tensor_parallel_size)，
  // 其中 attn_tensor_parallel_size = tp / attn_data_parallel_size（非 add-card）。
  // 对 dp ∈ {1,2,4,8} 且 tp % dp == 0 的组合，两者必须给出同一个组数。
  for (size_t tp : {size_t{2}, size_t{4}, size_t{8}}) {
    for (size_t dp : {size_t{1}, size_t{2}, size_t{4}, size_t{8}}) {
      if (tp % dp != 0) continue;
      const size_t attn_tp = tp / dp;
      const size_t model_input_route_dp_size = std::max<size_t>(1, tp / attn_tp);
      EXPECT_EQ(AttentionDpGroupCount(tp, attn_tp), model_input_route_dp_size)
          << "tp=" << tp << " dp=" << dp;
    }
  }
}

// -----------------------------------------------------------------------------
// CP decode-TP reduce routing (ModelCommunicator::ReduceCpSum)
//
// These are pure decisions too, and they live next to the ADP geometry because both choose which
// collective the attention output path takes. The risk they guard against is a silently wrong sum: the
// TRT layer is bound to the node-wide TP topology, so borrowing it for the CP communicator is only
// valid when the attention weight shard is 1 (attn_tp == 1, which makes cp_rank == node rank for
// every member of the group).
// -----------------------------------------------------------------------------

// ReduceCpSum and its routing predicate are CUDA-only (they borrow the NVIDIA TRT reduction for a
// cp_comm that only CUDA's NCCLParam publishes), so this whole section is compiled there only.
#ifdef ENABLE_CUDA
namespace {

// Both CUDA tensor kinds below go through the CUDA runtime -- LOCATION_DEVICE allocates device memory
// and LOCATION_HOST allocates PINNED host memory (cudaHostAlloc) -- so a CI worker granted no GPU
// aborts inside Tensor() before any EXPECT can run. Report that as a skip of the case instead.
bool HasVisibleCudaDevice() {
  int device_count = 0;
  return cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0;
}

}  // namespace
// 4-rank PCP: tp == cp == 4, attn_tp == 1 -> cp_comm and the TP group are the same four ranks in the
// same order, and a decode-TP message of 32 x 5120 bf16 rows sits below the 1 MiB tier.
constexpr int kPcpCpWorld = 4;
constexpr size_t kPcpTp = 4;
constexpr size_t kDecodeMsgBytes = 32 * kHidden * sizeof(uint16_t);
constexpr size_t kTrtThreshold1MiB = 1 * 1024 * 1024;

TEST(CpReduceSumRoutingTest, ReusesTrtForMatchingTopology) {
  for (int rank = 0; rank < kPcpCpWorld; ++rank) {
    EXPECT_TRUE(ModelCommunicator::ShouldReuseTrtReduceForCpSum(true, false, true, true, kPcpCpWorld, rank,
                                                                kPcpTp, rank,
                                                               kDecodeMsgBytes, kTrtThreshold1MiB))
        << "rank " << rank;
  }
}

TEST(CpReduceSumRoutingTest, RejectsRankOrWidthMismatch) {
  // Add-card CP: 8 devices, two CP groups of 4. cp_comm is narrower than the TP group, so the TP
  // reduction would also sum the other request group's partials.
  EXPECT_FALSE(ModelCommunicator::ShouldReuseTrtReduceForCpSum(true, false, true, true, 4, 0, 8, 0, kDecodeMsgBytes,
                                                               kTrtThreshold1MiB));
  EXPECT_FALSE(ModelCommunicator::ShouldReuseTrtReduceForCpSum(true, false, true, true, 4, 4, 8, 4, kDecodeMsgBytes,
                                                               kTrtThreshold1MiB));
  // Same width, different rank order: the TP workspaces would reduce in the wrong order.
  EXPECT_FALSE(ModelCommunicator::ShouldReuseTrtReduceForCpSum(true, false, true, true, 4, 3, 4, 0, kDecodeMsgBytes,
                                                               kTrtThreshold1MiB));
  // A single-rank CP group has nothing to reduce.
  EXPECT_FALSE(ModelCommunicator::ShouldReuseTrtReduceForCpSum(true, false, true, true, 1, 0, 4, 0, kDecodeMsgBytes,
                                                               kTrtThreshold1MiB));
}

TEST(CpReduceSumRoutingTest, RejectsUnusableTrtLayerOrMessage) {
  // No TRT layer (tp outside {2,4}, no P2P access, or an MLA model).
  EXPECT_FALSE(ModelCommunicator::ShouldReuseTrtReduceForCpSum(false, false, true, true, kPcpCpWorld, 0, kPcpTp, 0,
                                                               kDecodeMsgBytes, kTrtThreshold1MiB));
  // The layer's workspaces were never IPC-exchanged with the peer ranks (IPC bootstrap skipped), so
  // a reduction would dereference a null peer pointer.
  EXPECT_FALSE(ModelCommunicator::ShouldReuseTrtReduceForCpSum(true, false, false, true, kPcpCpWorld, 0, kPcpTp, 0,
                                                               kDecodeMsgBytes, kTrtThreshold1MiB));
  // The layer would cudaStreamSynchronize after every call: 40+ full-step serializations per step.
  EXPECT_FALSE(ModelCommunicator::ShouldReuseTrtReduceForCpSum(true, true, true, true, kPcpCpWorld, 0, kPcpTp, 0,
                                                               kDecodeMsgBytes, kTrtThreshold1MiB));
  // Message above the TRT workspace tier (a large mixed-step decode batch).
  EXPECT_FALSE(ModelCommunicator::ShouldReuseTrtReduceForCpSum(true, false, true, true, kPcpCpWorld, 0, kPcpTp, 0,
                                                               kTrtThreshold1MiB + 16, kTrtThreshold1MiB));
  // Empty message.
  EXPECT_FALSE(ModelCommunicator::ShouldReuseTrtReduceForCpSum(true, false, true, true, kPcpCpWorld, 0, kPcpTp, 0, 0,
                                                               kTrtThreshold1MiB));
  // Dtype/shape contract of the reduction itself.
  EXPECT_FALSE(ModelCommunicator::ShouldReuseTrtReduceForCpSum(true, false, true, false, kPcpCpWorld, 0, kPcpTp, 0,
                                                               kDecodeMsgBytes, kTrtThreshold1MiB));
}

TEST(CpReduceSumRoutingTest, TrtTensorContractChecksRowWidthNotElementCount) {
  if (!HasVisibleCudaDevice()) {
    GTEST_SKIP() << "This case builds CUDA tensors (pinned host memory) and needs one visible device";
  }
  TrtAllReduceSumLayer layer;
  TrtAllReduceTestPeer::SetInterDtype(layer, TYPE_BF16);

  // The decode-TP message shape: [tokens, hidden_units], 5120 bf16 per row.
  EXPECT_TRUE(layer.CanReduceOnStream(Tensor(MemoryLocation::LOCATION_HOST, TYPE_BF16, {32, kHidden})));
  EXPECT_TRUE(layer.CanReduceOnStream(Tensor(MemoryLocation::LOCATION_HOST, TYPE_BF16, {1, 8})));

  // A 12-wide bf16 tile has 24 elements (24 % 8 == 0) while the kernel asserts on hidden_dim, not on
  // the element count: 12 % 8 != 0. This is exactly what an element-count-only guard would let through.
  EXPECT_FALSE(layer.CanReduceOnStream(Tensor(MemoryLocation::LOCATION_HOST, TYPE_BF16, {2, 12})));
  // Not a 2D tile, or an empty one.
  EXPECT_FALSE(layer.CanReduceOnStream(Tensor(MemoryLocation::LOCATION_HOST, TYPE_BF16, {64})));
  EXPECT_FALSE(layer.CanReduceOnStream(Tensor(MemoryLocation::LOCATION_HOST, TYPE_BF16, {4, 8, 8})));
  EXPECT_FALSE(layer.CanReduceOnStream(Tensor(MemoryLocation::LOCATION_HOST, TYPE_BF16, {0, 8})));
  EXPECT_FALSE(layer.CanReduceOnStream(Tensor(MemoryLocation::LOCATION_HOST, TYPE_BF16, {4, 0})));
  // The layer dispatches on its own inter dtype, so another type would be reinterpreted.
  EXPECT_FALSE(layer.CanReduceOnStream(Tensor(MemoryLocation::LOCATION_HOST, TYPE_FP32, {32, kHidden})));

  // The sync flag is exposed so the routing guard can reject the layer (tests above).
  EXPECT_FALSE(layer.NeedSync());
  // A stack-constructed layer has no device ext, i.e. no IPC-exchanged workspaces: never "ready".
  EXPECT_FALSE(layer.PeersReady());
}

// ReduceCpSum only reaches ForwardOnStream. A single-rank layer has no collective at all -- every
// entry point degrades to one device-to-device copy -- so the layer's own Forward/ForwardT dispatch and
// the alignment predicate's accepting branch are cheap to pin here.
TEST(CpReduceSumRoutingTest, SingleRankForwardEntryPointsArePlainCopies) {
  if (!HasVisibleCudaDevice()) {
    GTEST_SKIP() << "This case runs a device copy and needs one visible device";
  }
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(/*tp=*/1, /*attn_dp=*/1, /*max_batch=*/1, nullptr);
  context->device = std::make_shared<DeviceContext>(/*node_device_num=*/1);
  RuntimeConfig rt{};
  rt.inter_data_type = TYPE_BF16;
  rt.parallel_basic_config.tensor_parallel_size = 1;

  TrtAllReduceSumLayer layer;
  ASSERT_TRUE(layer.Init({}, rt, context, 0).OK());

  Tensor tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {4, 16});
  std::vector<uint16_t> host_in(64, 0x3c00);  // bf16 1.0
  Memcpy(tensor.GetPtr<void>(), host_in.data(), host_in.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  auto& stream = context->device->GetPrimaryComputeStream();

  ASSERT_TRUE(layer.Forward(&tensor, &tensor).OK());
  ASSERT_TRUE(layer.ForwardOnStream(&tensor, &tensor, stream.Get()).OK());
  StreamSynchronize(stream);
  EXPECT_EQ(tensor.shape, (std::vector<size_t>{4, 16}));
  EXPECT_EQ(tensor.dtype, TYPE_BF16);

  // 16 bf16 columns is a 32-byte row, i.e. a 16-byte multiple: the predicate's accepting branch.
  EXPECT_TRUE(layer.CanReduceOnStream(tensor));
  std::vector<uint16_t> host_out(64, 0);
  Memcpy(host_out.data(), tensor.GetPtr<void>(), host_out.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(host_out, host_in);
}

TEST(CpReduceSumRoutingTest, ReduceCpSumSingleRankPreservesShapeAndValues) {
  if (!HasVisibleCudaDevice()) {
    GTEST_SKIP() << "This case runs a device reduction and needs one visible device";
  }
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(/*tp=*/1, /*attn_dp=*/1, /*max_batch=*/1, nullptr);
  context->device = std::make_shared<DeviceContext>(/*node_device_num=*/1);
  RuntimeConfig rt{};
  rt.inter_data_type = TYPE_BF16;
  rt.parallel_basic_config.tensor_parallel_size = 1;

  TrtAllReduceSumLayer layer;
  ASSERT_TRUE(layer.Init({}, rt, context, 0).OK());

  Tensor tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {4, 16});
  const void* orig_ptr = tensor.GetPtr<void>();
  const std::vector<size_t> orig_shape = tensor.shape;
  const size_t orig_stride = tensor.outer_stride;

  std::vector<uint16_t> host_in(64, 0x3c00);  // bf16 1.0
  Memcpy(tensor.GetPtr<void>(), host_in.data(), host_in.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);

  auto& stream = context->device->GetPrimaryComputeStream();
  ASSERT_TRUE(layer.ForwardOnStream(&tensor, &tensor, stream.Get()).OK());
  StreamSynchronize(stream);

  EXPECT_EQ(tensor.GetPtr<void>(), orig_ptr);
  EXPECT_EQ(tensor.shape, orig_shape);
  EXPECT_EQ(tensor.outer_stride, orig_stride);
  std::vector<uint16_t> host_out(64, 0);
  Memcpy(host_out.data(), tensor.GetPtr<void>(), host_out.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(host_out, host_in);
}
#endif  // ENABLE_CUDA

}  // namespace ksana_llm
