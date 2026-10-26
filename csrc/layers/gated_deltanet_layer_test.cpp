/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <cstdint>
#include <vector>

#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "layers/gated_deltanet_layer.h"
#include "layers/layer_test_base.h"
#include "models/qwen3_5/qwen3_5_config.h"

namespace ksana_llm {

namespace {
// 两个 GDN 层测试共用的几何（与 Qwen3.5 0.8B 配置一致，默认 cubins 也按它生成）。
constexpr int kGdnTestNumHeads = 16;
constexpr int kGdnTestNumValHeads = 16;
constexpr int kGdnTestHeadK = 128;
constexpr int kGdnTestHeadV = 128;
constexpr int kGdnTestConvKernel = 4;
constexpr int kGdnTestChunkSize = 64;
constexpr int kGdnTestKeyDim = kGdnTestNumHeads * kGdnTestHeadK;        // 2048
constexpr int kGdnTestValueDim = kGdnTestNumValHeads * kGdnTestHeadV;   // 2048
constexpr int kGdnTestConvDim = kGdnTestKeyDim * 2 + kGdnTestValueDim;  // 6144
constexpr size_t kGdnTestSL = kGdnTestConvKernel - 1;                   // conv 历史列数（cubin 烘死 = KW-1）

struct GdnLayerTestEnv {
  size_t conv_slot_bytes = 0;
  size_t rec_slot_bytes = 0;
  GatedDeltaNetLayer layer;
  cudaStream_t stream = nullptr;
};

// 权重/init_params/层初始化/workspace/stream。
void InitGdnLayerTestEnv(const std::shared_ptr<Context>& context, RuntimeConfig& runtime_config, GdnLayerTestEnv& env) {
  runtime_config.max_step_token_num = 1024;
  runtime_config.max_batch_size = 4;
  // BF16 对齐生产（gen_gdn_cubins.py 只生成 BF16，GDN 无 FP16 调用方）。
  runtime_config.inter_data_type = TYPE_BF16;

  // 非投影权重（投影由 GatedDeltaNetAttention module 持有）。
  Tensor conv1d_w = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                           {static_cast<size_t>(kGdnTestConvDim), 1, static_cast<size_t>(kGdnTestConvKernel)});
  Tensor a_log =
      Tensor(MemoryLocation::LOCATION_DEVICE, GetDataType<float>(), {static_cast<size_t>(kGdnTestNumValHeads)});
  Tensor dt_bias =
      Tensor(MemoryLocation::LOCATION_DEVICE, GetDataType<float>(), {static_cast<size_t>(kGdnTestNumValHeads)});
  Tensor norm_w = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kGdnTestHeadV)});

  env.conv_slot_bytes = static_cast<size_t>(kGdnTestConvDim) * kGdnTestSL * sizeof(uint16_t);
  env.rec_slot_bytes = static_cast<size_t>(kGdnTestNumValHeads) * static_cast<size_t>(kGdnTestHeadV) *
                       static_cast<size_t>(kGdnTestHeadK) * sizeof(uint16_t);

  GdnAttentionLayerParameters init_params;
  init_params.layer_idx = 0;
  init_params.hidden_size = 1024;
  init_params.num_key_heads = kGdnTestNumHeads;
  init_params.num_value_heads = kGdnTestNumValHeads;
  init_params.head_k = kGdnTestHeadK;
  init_params.head_v = kGdnTestHeadV;
  init_params.conv_kernel_size = kGdnTestConvKernel;
  init_params.chunk_size = kGdnTestChunkSize;
  init_params.conv1d_weight = conv1d_w;
  init_params.A_log = a_log;
  init_params.dt_bias = dt_bias;
  init_params.norm_weight = norm_w;
  init_params.gdn_layer_idx = 0;
  init_params.num_slots = 5;  // N=4 + NULL
  init_params.conv_state_len = static_cast<int>(kGdnTestSL);
  init_params.state_versions = 1;
  init_params.num_cache_lines = 5;
  init_params.layer_stride = static_cast<int>(env.conv_slot_bytes + env.rec_slot_bytes);
  init_params.conv_slot_bytes = static_cast<int>(env.conv_slot_bytes);
  init_params.conv_slot_stride_elems = init_params.layer_stride / 2;  // 非 MTP: conv 行距 = slot_stride(bf16)
  init_params.rec_row_stride_elems = init_params.layer_stride / 2;    // 非 MTP: rec 行距 = slot_stride(bf16)

  std::vector<std::any> init_any{init_params};
  ASSERT_TRUE(env.layer.Init(init_any, runtime_config, context, 0).OK());
  std::shared_ptr<LayerWorkspaceManager> workspace_mgr = std::make_shared<LayerWorkspaceManager>(/*rank=*/0);
  env.layer.SetWorkspaceBuffer(workspace_mgr->GetWorkspace(env.layer.GetWorkspaceSize()));
  env.stream = context->device->GetPrimaryComputeStream().Get();
}
}  // namespace

// GatedDeltaNet (linear-attention) layer smoke test. Mirrors moe_layer_test: build small device tensors as
// weights/input, run Init + Forward on GPU, and assert the forward completes without crashing. GDN cubins come from
// the cmake build-time gdn target.
TEST_F(LayerTest, GatedDeltaNetLayerPrefillTest) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif

#ifdef ENABLE_CUDA
  GdnLayerTestEnv env;
  InitGdnLayerTestEnv(context_, runtime_config, env);

  // 状态池：N = 4 usable blocks + NULL slot（ForwardT 走 slot 1），ForwardPrefill 经 meta.state_base 取 base。
  const size_t state_bytes = 5 * (env.conv_slot_bytes + env.rec_slot_bytes);
  void* state_buf = nullptr;
  ASSERT_EQ(cudaMalloc(&state_buf, state_bytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(state_buf, 0, state_bytes), cudaSuccess);

  // Single-sequence prefill: mixed_qkv/z/ba 为投影输出（随机数据，本测试不验证 GEMM）。
  const int num_tokens = 8;
  Tensor mixed_qkv = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                            {static_cast<size_t>(num_tokens), static_cast<size_t>(kGdnTestConvDim)});
  Tensor z = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                    {static_cast<size_t>(num_tokens), static_cast<size_t>(kGdnTestValueDim)});
  Tensor ba = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                     {static_cast<size_t>(num_tokens), static_cast<size_t>(2 * kGdnTestNumValHeads)});

  // prefill kernel 元数据（单 seq、slot 1）：生产由 Qwen35FlashAttentionMetaBuilder 构建，此处自建等价缓冲。
  cudaStream_t stream = env.stream;
  int32_t cu_seqlens_host[] = {0, num_tokens};
  int32_t chunk_offsets_host[] = {0, 1};
  int32_t chunk_indices_host[] = {0, 0};  // [seq_idx, chunk_id]
  int64_t h0_offsets_host[] = {0};        // 0 = 跳过池行读写（本测试不验证 state）
  uint8_t conv_has_initial_host[] = {0};
  int32_t conv_cache_indices_host[] = {1, 0, 0, 0, 0, 0, 0, 0};  // [s,0]=slot 1
  auto h2d = [&](void* dst, const void* src, size_t bytes) {
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
    ASSERT_EQ(e, cudaSuccess) << cudaGetErrorString(e);
  };
  auto alloc_dev = [&](Tensor& t, size_t bytes) {
    t = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {bytes / sizeof(int32_t)});
    return t.GetPtr<void>();
  };
  Tensor cu_seqlens_dev, chunk_offsets_dev, chunk_indices_dev, h0_offsets_dev;
  Tensor conv_has_initial_dev, conv_cache_indices_dev;
  h2d(alloc_dev(cu_seqlens_dev, sizeof(cu_seqlens_host)), cu_seqlens_host, sizeof(cu_seqlens_host));
  h2d(alloc_dev(chunk_offsets_dev, sizeof(chunk_offsets_host)), chunk_offsets_host, sizeof(chunk_offsets_host));
  h2d(alloc_dev(chunk_indices_dev, sizeof(chunk_indices_host)), chunk_indices_host, sizeof(chunk_indices_host));
  h2d(alloc_dev(h0_offsets_dev, sizeof(h0_offsets_host)), h0_offsets_host, sizeof(h0_offsets_host));
  conv_has_initial_dev = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1});  // ≥1 字节（uint8 数据）
  h2d(conv_has_initial_dev.GetPtr<void>(), conv_has_initial_host, sizeof(conv_has_initial_host));
  h2d(alloc_dev(conv_cache_indices_dev, sizeof(conv_cache_indices_host)), conv_cache_indices_host,
      sizeof(conv_cache_indices_host));

  // 组装 GdnPrefillInputs（每调用显式传参，layer 无跨调用状态）。
  GdnPrefillInputs inputs;
  inputs.common.mixed_qkv = &mixed_qkv;
  inputs.common.z = &z;
  inputs.common.ba = &ba;
  inputs.common.state_base = state_buf;
  inputs.num_tokens = num_tokens;
  inputs.num_seqs = 1;
  inputs.num_chunks = 1;
  inputs.cu_seqlens = cu_seqlens_dev.GetPtr<int32_t>();
  inputs.cu_seqlens_host = cu_seqlens_host;
  inputs.chunk_offsets = chunk_offsets_dev.GetPtr<int32_t>();
  inputs.chunk_indices = chunk_indices_dev.GetPtr<int32_t>();
  inputs.h0_offsets = h0_offsets_dev.GetPtr<int64_t>();
  inputs.conv_has_initial = conv_has_initial_dev.GetPtr<uint8_t>();
  inputs.conv_cache_indices = conv_cache_indices_dev.GetPtr<int32_t>();

  Tensor output;
  EXPECT_TRUE(env.layer.ForwardPrefill(inputs, &output).OK());
  EXPECT_EQ(output.shape,
            (std::vector<size_t>{static_cast<size_t>(num_tokens), static_cast<size_t>(kGdnTestValueDim)}));
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  cudaFree(state_buf);
#endif
}

// 短续块（< KW-1 token）的 conv 写回：boundary kernel 只从本段取最后 KW-1 列、不足补 0，会抹掉续块要的历史列。
// 对拍一次 66 token 与 64+2 续块的池内容，并直接对照输入（池里恒存 pre-conv 输入的最后 KW-1 个 token）。
TEST_F(LayerTest, GatedDeltaNetShortContinuationKeepsConvState) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif

#ifdef ENABLE_CUDA
  const size_t SL = kGdnTestSL;
  const size_t total_tokens = 66;  // 64 + 2：尾部短段
  const size_t first_chunk = 64;
  const int slot = 1;  // N=4 + NULL 哨兵

  GdnLayerTestEnv env;
  InitGdnLayerTestEnv(context_, runtime_config, env);
  const size_t conv_slot_bytes = env.conv_slot_bytes;
  const size_t rec_slot_bytes = env.rec_slot_bytes;
  GatedDeltaNetLayer& gdn_layer = env.layer;
  cudaStream_t stream = env.stream;

  // 输入：66 token 确定性数据（两种走法共用同一份，切片使用）。
  std::vector<uint16_t> x_host(total_tokens * static_cast<size_t>(kGdnTestConvDim));
  for (size_t i = 0; i < x_host.size(); ++i) {
    x_host[i] = static_cast<uint16_t>(0x3C00u | ((i * 37u) & 0x3FFu));  // bf16 ≈ [1,2)，无 NaN/Inf
  }
  Tensor mixed_qkv, z, ba;
  CreateHalfDataTypeTensor(mixed_qkv, {total_tokens, static_cast<size_t>(kGdnTestConvDim)}, TYPE_BF16);
  CreateHalfDataTypeTensor(z, {total_tokens, static_cast<size_t>(kGdnTestValueDim)}, TYPE_BF16);
  CreateHalfDataTypeTensor(ba, {total_tokens, static_cast<size_t>(2 * kGdnTestNumValHeads)}, TYPE_BF16);
  EXPECT_EQ(cudaMemcpyAsync(mixed_qkv.GetPtr<void>(), x_host.data(), x_host.size() * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  EXPECT_EQ(cudaMemsetAsync(z.GetPtr<void>(), 0, z.GetElementNumber() * z.GetDTypeSize(), stream), cudaSuccess);
  EXPECT_EQ(cudaMemsetAsync(ba.GetPtr<void>(), 0, ba.GetElementNumber() * ba.GetDTypeSize(), stream), cudaSuccess);

  // 元数据 device 缓冲常驻，两次调用只换 H2D 内容。
  Tensor cu_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor co_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor ci_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor h0_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});
  Tensor hi_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1});  // ≥1 字节，按 uint8 读
  Tensor cidx_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {8});

  auto run_prefill = [&](void* state_buf, size_t tok_off, size_t ntok, uint8_t has_initial) {
    const int32_t cu_seqlens[] = {0, static_cast<int32_t>(ntok)};
    const int32_t chunk_offsets[] = {0, 1};
    const int32_t chunk_indices[] = {0, 0};  // [seq_idx, chunk_id]
    const int64_t h0_offsets[] = {0};        // 0 = 跳过池行读写（本测试只看 conv 段）
    const uint8_t has_init_host[] = {has_initial};
    const int32_t cidx[] = {slot, 0, 0, 0, 0, 0, 0, 0};
    auto h2d = [&](Tensor& t, const void* src, size_t bytes) {
      EXPECT_EQ(cudaMemcpyAsync(t.GetPtr<void>(), src, bytes, cudaMemcpyHostToDevice, stream), cudaSuccess);
    };
    h2d(cu_dev, cu_seqlens, sizeof(cu_seqlens));
    h2d(co_dev, chunk_offsets, sizeof(chunk_offsets));
    h2d(ci_dev, chunk_indices, sizeof(chunk_indices));
    h2d(h0_dev, h0_offsets, sizeof(h0_offsets));
    h2d(hi_dev, has_init_host, sizeof(has_init_host));
    h2d(cidx_dev, cidx, sizeof(cidx));

    Tensor mq =
        mixed_qkv.GetView({ntok, static_cast<size_t>(kGdnTestConvDim)}, tok_off * static_cast<size_t>(kGdnTestConvDim));
    Tensor zz =
        z.GetView({ntok, static_cast<size_t>(kGdnTestValueDim)}, tok_off * static_cast<size_t>(kGdnTestValueDim));
    Tensor baa = ba.GetView({ntok, static_cast<size_t>(2 * kGdnTestNumValHeads)},
                            tok_off * static_cast<size_t>(2 * kGdnTestNumValHeads));
    GdnPrefillInputs inputs;
    inputs.common.mixed_qkv = &mq;
    inputs.common.z = &zz;
    inputs.common.ba = &baa;
    inputs.common.state_base = state_buf;
    inputs.num_tokens = static_cast<int>(ntok);
    inputs.num_seqs = 1;
    inputs.num_chunks = 1;
    inputs.cu_seqlens = cu_dev.GetPtr<int32_t>();
    inputs.cu_seqlens_host = cu_seqlens;
    inputs.chunk_offsets = co_dev.GetPtr<int32_t>();
    inputs.chunk_indices = ci_dev.GetPtr<int32_t>();
    inputs.h0_offsets = h0_dev.GetPtr<int64_t>();
    inputs.conv_has_initial = hi_dev.GetPtr<uint8_t>();
    inputs.conv_cache_indices = cidx_dev.GetPtr<int32_t>();
    Tensor output;
    EXPECT_TRUE(gdn_layer.ForwardPrefill(inputs, &output).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  };

  auto read_conv = [&](void* state_buf) {
    std::vector<uint16_t> got(SL * static_cast<size_t>(kGdnTestConvDim));
    EXPECT_EQ(cudaMemcpyAsync(
                  got.data(),
                  static_cast<uint8_t*>(state_buf) + static_cast<size_t>(slot) * (conv_slot_bytes + rec_slot_bytes),
                  conv_slot_bytes, cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    return got;
  };

  const size_t state_bytes = 5 * (conv_slot_bytes + rec_slot_bytes);  // N = 4 blocks + NULL slot
  auto make_state = [&]() {
    void* buf = nullptr;
    EXPECT_EQ(cudaMalloc(&buf, state_bytes), cudaSuccess);
    EXPECT_EQ(cudaMemset(buf, 0, state_bytes), cudaSuccess);
    return buf;
  };

  // A：一次 66 token（fresh）。B：先 64（fresh），再 2（has_initial=1，续块）。
  void* state_a = make_state();
  void* state_b = make_state();
  run_prefill(state_a, 0, total_tokens, /*has_initial=*/0);
  run_prefill(state_b, 0, first_chunk, /*has_initial=*/0);
  run_prefill(state_b, first_chunk, total_tokens - first_chunk, /*has_initial=*/1);

  // 期望：池 [dim][col]（内存序 dim*SL + col，列 0 = 最旧）= 输入最后 SL 个 token。
  auto check_against_input = [&](void* state_buf, const char* tag) {
    const std::vector<uint16_t> got = read_conv(state_buf);
    for (size_t i = 0; i < got.size(); ++i) {
      const size_t dim = i / SL;
      const size_t col = i % SL;
      const uint16_t want = x_host[(total_tokens - SL + col) * static_cast<size_t>(kGdnTestConvDim) + dim];
      if (got[i] != want) {
        ADD_FAILURE() << tag << ": conv state mismatch at dim=" << dim << " col=" << col << " got=" << std::hex
                      << got[i] << " want=" << want << std::dec;
        return;
      }
    }
  };
  check_against_input(state_a, "one-shot 66-token prefill");
  check_against_input(state_b, "64+2 chunked prefill");

  cudaFree(state_a);
  cudaFree(state_b);
#endif
}

// Init 拦截：编译期只为 gen_gdn_cubins.py CONFIGS 内的几何生成 cubin（各 tp 档
// H_key 只有 16/8/4/2）。给一个范围外几何（H_key=HV=32），验证 Init 立刻报错退出，
// 而不是拖到首次 forward 才在 InvokeTritonKernel 内抛错。
TEST_F(LayerTest, GatedDeltaNetLayerInitRejectsGeometryOutsideConfigs) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif

#ifdef ENABLE_CUDA
  constexpr int kBadNumHeads = 32;     // CONFIGS 各 tp 档只有 16/8/4/2
  constexpr int kBadNumValHeads = 32;  // HV 同样越界
  constexpr int kBadConvDim = kBadNumHeads * kGdnTestHeadK * 2 + kBadNumValHeads * kGdnTestHeadV;

  Tensor conv1d_w = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                           {static_cast<size_t>(kBadConvDim), 1, static_cast<size_t>(kGdnTestConvKernel)});
  Tensor a_log =
      Tensor(MemoryLocation::LOCATION_DEVICE, GetDataType<float>(), {static_cast<size_t>(kBadNumValHeads)});
  Tensor dt_bias =
      Tensor(MemoryLocation::LOCATION_DEVICE, GetDataType<float>(), {static_cast<size_t>(kBadNumValHeads)});
  Tensor norm_w = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kGdnTestHeadV)});

  GdnAttentionLayerParameters init_params;
  init_params.layer_idx = 0;
  init_params.hidden_size = 1024;
  init_params.num_key_heads = kBadNumHeads;
  init_params.num_value_heads = kBadNumValHeads;
  init_params.head_k = kGdnTestHeadK;
  init_params.head_v = kGdnTestHeadV;
  init_params.conv_kernel_size = kGdnTestConvKernel;
  init_params.chunk_size = kGdnTestChunkSize;
  init_params.conv1d_weight = conv1d_w;
  init_params.A_log = a_log;
  init_params.dt_bias = dt_bias;
  init_params.norm_weight = norm_w;
  init_params.gdn_layer_idx = 0;
  init_params.num_slots = 5;
  init_params.conv_state_len = static_cast<int>(kGdnTestSL);
  init_params.state_versions = 1;
  init_params.num_cache_lines = 5;
  // 拦截发生在布局参数被消费之前，stride 取任意非零值即可。
  init_params.layer_stride = 1024;
  init_params.conv_slot_bytes = 512;
  init_params.conv_slot_stride_elems = 256;
  init_params.rec_row_stride_elems = 256;

  GatedDeltaNetLayer layer;
  const Status status = layer.Init(std::vector<std::any>{init_params}, runtime_config, context_, 0);
  ASSERT_FALSE(status.OK());
  // 首个探针即 fused_conv_post_c1_kernel；报错须点名缺失 kernel 与越界几何。
  EXPECT_NE(status.GetMessage().find("fused_conv_post_c1_kernel"), std::string::npos) << status.GetMessage();
  EXPECT_NE(status.GetMessage().find("H=32"), std::string::npos) << status.GetMessage();
#endif
}

}  // namespace ksana_llm
