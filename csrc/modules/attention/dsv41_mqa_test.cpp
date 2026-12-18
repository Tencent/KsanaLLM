/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "modules/attention/dsv41_mqa_test_helper.h"

namespace ksana_llm {
namespace {

using namespace dsv41_test;

class Dsv41MqaTest : public Dsv41MqaTestBase {
 protected:
  void CheckPrefillDecode(uint32_t ratio, DataType state_dtype = kCompressorStateType, bool int8_queries = false);
};

TEST(Dsv41InputLayoutTest, MixedDtypesAndOptionalFields) {
  std::vector<size_t> offsets, widths;
  std::vector<DataType> types;
  const auto record = [&](auto, DataType dtype, size_t width, size_t offset, size_t) {
    offsets.push_back(offset);
    widths.push_back(width);
    types.push_back(dtype);
  };
  EXPECT_EQ(LayoutDsv41InputFields(1, TYPE_BF16, 17, 19, 3, record), 140u);
  EXPECT_EQ(offsets, (std::vector<size_t>{0, 64, 128}));
  EXPECT_EQ(widths, (std::vector<size_t>{17, 19, 3}));
  EXPECT_EQ(types, (std::vector<DataType>{TYPE_BF16, TYPE_BF16, TYPE_FP32}));
  offsets.clear();
  EXPECT_EQ(LayoutDsv41InputFields(1, TYPE_FP32, 17, 19, 3, record), 268u);
  EXPECT_EQ(offsets, (std::vector<size_t>{0, 128, 256}));
  offsets.clear();
  EXPECT_EQ(LayoutDsv41InputFields(1, TYPE_BF16, 17, 0, 3, record), 76u);
  EXPECT_EQ(offsets, (std::vector<size_t>{0, 64}));
  EXPECT_EQ(LayoutDsv41InputFields(1, TYPE_BF16, 17, 19, 0, record), 102u);
  EXPECT_EQ(LayoutDsv41InputFields(0, TYPE_BF16, 17, 19, 3, record), 0u);
}

TEST(Dsv41InputLayoutTest, CapacityCoversAllReservedRowsAndProjectionWidths) {
  for (size_t rows : {size_t{1}, size_t{3}, size_t{33}}) {
    // The fixed C2 reservation covers every supported compression ratio.
    const size_t capacity =
        LayoutDsv41InputFields(rows, TYPE_BF16, 17, 2 * 19, 3, [](auto, DataType, size_t, size_t, size_t) {});
    for (size_t ratio : {size_t{0}, size_t{1}, size_t{2}}) {
      for (size_t index_width : {size_t{0}, size_t{3}}) {
        const size_t used = LayoutDsv41InputFields(rows, TYPE_BF16, 17, ratio * 19, index_width,
                                                   [&](auto, DataType, size_t, size_t offset, size_t bytes) {
                                                     EXPECT_EQ(offset % 64, 0u);
                                                     EXPECT_LE(offset + bytes, capacity);
                                                   });
        EXPECT_LE(used, capacity);
      }
    }
  }
}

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

void Dsv41MqaTest::CheckPrefillDecode(uint32_t ratio, DataType state_dtype, bool int8_queries) {
  InitWithRatio(ratio, state_dtype);
  ASSERT_FALSE(HasFatalFailure());
  InitTestModel(ratio, /*zero_query=*/false, int8_queries);
  ASSERT_FALSE(HasFatalFailure());
  if (int8_queries) {
    ASSERT_NE(model->attn_buffers_.q_quant_workspace_mgr, nullptr);
    const auto& workspace = model->attn_buffers_.q_quant_workspace_mgr->GetWorkspace(0);
    ASSERT_NE(workspace, nullptr);
    EXPECT_EQ(workspace->GetTotalBytes(), RoundUp(runtime_config.max_step_token_num * size_t{128}, size_t{64}) +
                                              runtime_config.max_step_token_num * sizeof(float));
    EXPECT_NE(workspace->GetPtr<void>(), model->query_creation_.workspace_mgr->GetWorkspace(0)->GetPtr<void>());
  }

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

#if defined(HAS_SM120) || defined(HAS_SM120A)
TEST_F(Dsv41MqaTest, Sm120FlashAndPagedReserveDraftSwaWidth) {
  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  if (device_count == 0) GTEST_SKIP() << "SM120 capacity test needs a visible device";
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, 0), cudaSuccess);
  if (properties.major != 12 || properties.minor != 0) GTEST_SKIP() << "requires an SM120 device";

  InitWithRatio(0);
  ASSERT_FALSE(HasFatalFailure());
  model_config->dspark_config.dspark_block_size = 5;
  auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
  weight->Init(0);
  Dsv41MqaTestModel model(runtime_config, context, weight, block_cache_layout_);

  const auto& mqa = *model.mqa_;
  EXPECT_EQ(mqa.flash_dsv4_attention_layer_->sm120_capacity_.swa_topk, 192u);
  EXPECT_EQ(mqa.paged_dsv4_attention_layer_->sm120_capacity_.swa_topk, 192u);
}
#endif

TEST_F(Dsv41MqaTest, ForwardSwa) { CheckPrefillDecode(0); }
TEST_F(Dsv41MqaTest, ForwardC1) { CheckPrefillDecode(1); }
TEST_F(Dsv41MqaTest, ForwardC2) { CheckPrefillDecode(2); }
#ifdef ENABLE_KUNLUN
TEST_F(Dsv41MqaTest, ForwardC1WithSharedQueryQuantization) { CheckPrefillDecode(1, kCompressorStateType, true); }
TEST_F(Dsv41MqaTest, ForwardC2WithSharedQueryQuantization) { CheckPrefillDecode(2, kCompressorStateType, true); }

TEST_F(Dsv41MqaTest, SharedQueryQuantizationSurvivesOtherWorkspaceWriters) {
  InitWithRatio(1);
  ASSERT_FALSE(HasFatalFailure());
  InitTestModel(1, /*zero_query=*/false, /*int8_queries=*/true);
  ASSERT_FALSE(HasFatalFailure());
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

#endif
#ifdef ENABLE_CUDA
TEST_F(Dsv41MqaTest, ForwardC2Fp32State) { CheckPrefillDecode(2, TYPE_FP32); }
#endif

TEST_F(Dsv41MqaTest, SingleTokenSwaMatchesCpuReference) {
  InitWithRatio(0);
  ASSERT_FALSE(HasFatalFailure());
  InitTestModel(0, /*zero_query=*/true);
  ASSERT_FALSE(HasFatalFailure());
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
  InitTestModel(0);
  ASSERT_FALSE(HasFatalFailure());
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
  InitTestModel(0);
  ASSERT_FALSE(HasFatalFailure());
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

}  // namespace
}  // namespace ksana_llm
