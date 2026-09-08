/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <cstdlib>
#include <filesystem>

#include "layers/gated_deltanet_layer.h"
#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "layers/layer_test_base.h"
#include "models/qwen3_5/qwen3_5_config.h"

namespace ksana_llm {

// GatedDeltaNet (linear-attention) layer smoke test. Mirrors moe_layer_test:
// build small device tensors as weights/input, run Init + Forward on GPU, and
// assert the forward completes without crashing. GDN cubins are JIT-compiled
// for the running SM at forward time (wrapper-side `ensure` preflight),
// so this runs on any CUDA host (incl. the A10 coverage runner). The layer no
// longer owns SSM state, so the test installs a small mamba-backed
// GdnBlockLayout state buffer (the production Qwen3.5 path does the same via SetBlockLayout).
TEST_F(LayerTest, GatedDeltaNetLayerPrefillTest) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif

#ifdef ENABLE_CUDA
  // Dims match the Qwen3.5 0.8B config the default cubins are generated for.
  const int layer_idx = 0;
  const int hidden_size = 1024;
  const int num_heads = 16;      // linear_num_key_heads
  const int num_val_heads = 16;  // linear_num_value_heads
  const int head_k = 128;
  const int head_v = 128;
  const int conv_kernel_size = 4;
  const int chunk_size = 64;

  const int key_dim = num_heads * head_k;        // 2048
  const int value_dim = num_val_heads * head_v;  // 2048
  const int conv_dim = key_dim * 2 + value_dim;  // 6144

  runtime_config.max_step_token_num = 1024;
  runtime_config.max_batch_size = 4;
  // BF16 对齐生产（gen_gdn_cubins.py 只生成 BF16，GDN 无 FP16 调用方）。
  runtime_config.inter_data_type = TYPE_BF16;

  // 非投影权重（投影由 GatedDeltaNetAttention module 持有）。
  Tensor conv1d_w, a_log, dt_bias, norm_w;
  CreateHalfDataTypeTensor(conv1d_w, {static_cast<size_t>(conv_dim), 1, static_cast<size_t>(conv_kernel_size)},
                           TYPE_BF16);
  CreateHalfDataTypeTensor(a_log, {static_cast<size_t>(num_val_heads)}, GetDataType<float>(), sizeof(float));
  CreateHalfDataTypeTensor(dt_bias, {static_cast<size_t>(num_val_heads)}, GetDataType<float>(), sizeof(float));
  CreateHalfDataTypeTensor(norm_w, {static_cast<size_t>(head_v)}, TYPE_BF16);

  // Init 参数：struct 收齐（几何 + layout 派生缓存）。
  GdnAttentionLayerParameters init_params;
  init_params.layer_idx = layer_idx;
  init_params.hidden_size = hidden_size;
  init_params.num_key_heads = num_heads;
  init_params.num_value_heads = num_val_heads;
  init_params.head_k = head_k;
  init_params.head_v = head_v;
  init_params.conv_kernel_size = conv_kernel_size;
  init_params.chunk_size = chunk_size;
  init_params.conv1d_weight = conv1d_w;
  init_params.A_log = a_log;
  init_params.dt_bias = dt_bias;
  init_params.norm_weight = norm_w;
  // layout 派生几何（state_versions=1、N=4+NULL、单层窗口）在下方 layout
  // Initialize 后补齐；先填与 layout 无关的几何。
  init_params.num_gdn_layers = 1;
  init_params.gdn_layer_idx = 0;
  init_params.num_slots = 5;  // N=4 + NULL
  init_params.conv_state_len = conv_kernel_size - 1;
  init_params.state_versions = 1;
  init_params.num_cache_lines = 5;
  init_params.layer_stride =
      static_cast<int>((static_cast<size_t>(conv_dim) * static_cast<size_t>(conv_kernel_size - 1) * 2) +
                       (static_cast<size_t>(num_val_heads) * static_cast<size_t>(head_v) *
                        static_cast<size_t>(head_k) * 4));  // conv_slot + rec_slot
  init_params.conv_slot_bytes =
      static_cast<int>(static_cast<size_t>(conv_dim) * static_cast<size_t>(conv_kernel_size - 1) * 2);
  init_params.conv_slot_stride_elems = init_params.layer_stride / 2;  // 非 MTP: conv 行距 = slot_stride(bf16)
  init_params.rec_row_stride_elems = init_params.layer_stride / 4;    // 非 MTP: rec 行距 = slot_stride(fp32)

  GatedDeltaNetLayer gdn_layer;
  std::vector<std::any> init_any;
  init_any.push_back(init_params);
  EXPECT_TRUE(gdn_layer.Init(init_any, runtime_config, context_, 0).OK());

  // The layer test calls GatedDeltaNetLayer::Forward directly, bypassing the
  // GdnForwardDriver's cubin `ensure` preflight. Generate the required cubins
  // here so the test is self-contained. Conv cubins are deployment-independent
  // (runtime ABI for NCL / slot stride), matching the production ensure call.
  {
    std::filesystem::path src_path = __FILE__;
    // csrc/layers/gated_deltanet_layer_test.cpp -> repo root is 3 levels up.
    std::filesystem::path repo_root = src_path.parent_path().parent_path().parent_path();
    std::string script =
        (repo_root / "3rdparty/LLM_kernels/csrc/kernels/nvidia/others/vllm/main/gdn/tools/gen_gdn_cubins.py").string();
    std::string cmd = fmt::format("python3 {} ensure --H_key {} --HV {} --D {}",
                                  script, num_heads, num_val_heads, conv_dim);
    KLLM_LOG_INFO << "GDN test cubin ensure: " << cmd;
    int rc = std::system(cmd.c_str());
    if (rc != 0) {
      GTEST_SKIP() << "GDN cubin generation failed (rc=" << rc
                   << "); triton version must be in [3.2, 3.6). cmd: " << cmd;
    }
    // wrapper 侧 EnsureGdnCubins 惰性再触发时按 env 找生成器（CI cwd 非仓库根，
    // 相对路径找不到）。产物已齐全，ensure 幂等静默。
    setenv("KSANA_GDN_CUBIN_GENERATOR", script.c_str(), 1);
  }

  // Single-sequence prefill: mixed_qkv/z/ba 为投影输出（随机数据，本测试不验证 GEMM）。
  const int num_tokens = 8;
  Tensor mixed_qkv, z, ba;
  CreateHalfDataTypeTensor(mixed_qkv, {static_cast<size_t>(num_tokens), static_cast<size_t>(conv_dim)}, TYPE_BF16);
  CreateHalfDataTypeTensor(z, {static_cast<size_t>(num_tokens), static_cast<size_t>(value_dim)}, TYPE_BF16);
  CreateHalfDataTypeTensor(ba, {static_cast<size_t>(num_tokens), static_cast<size_t>(2 * num_val_heads)}, TYPE_BF16);

  std::shared_ptr<LayerWorkspaceManager> workspace_mgr = std::make_shared<LayerWorkspaceManager>(/*rank=*/0);
  gdn_layer.SetWorkspaceBuffer(workspace_mgr->GetWorkspace(gdn_layer.GetWorkspaceSize()));

  // Install a GdnBlockLayout sized by the test dims. ForwardT uses slot 1
  // (single seq), so N = 4 usable blocks + NULL slot suffice. Layout is pure
  // geometry (KDAStateLayout 模式)：base 走 meta.state_base。
  // 几何经 Qwen3_5Config::gdn_config 持有并绑到 BaseModelConfig::gdn（与 parser 同构）。
  auto model_cfg = std::make_shared<Qwen3_5Config>();
  model_cfg->num_layer = 1;
  model_cfg->gdn_config.num_key_heads = num_heads;
  model_cfg->gdn_config.num_value_heads = num_val_heads;
  model_cfg->gdn_config.head_k_dim = head_k;
  model_cfg->gdn_config.head_v_dim = head_v;
  model_cfg->gdn_config.conv_kernel_dim = conv_kernel_size;
  model_cfg->gdn = &model_cfg->gdn_config;
  RuntimeConfig runtime_config;
  runtime_config.max_batch_size = 4;
  runtime_config.max_pp_batch_num = 1;
  runtime_config.parallel_basic_config.attn_tensor_parallel_size = 1;
  runtime_config.mtp_step_num = 0;
  GdnBlockLayout block_layout;
  PipelineConfig pipeline_config;
  pipeline_config.lower_layer_idx = 0;
  pipeline_config.upper_layer_idx = 0;
  block_layout.Initialize(*model_cfg, pipeline_config, runtime_config);
  const size_t conv_slot_bytes =
      static_cast<size_t>(conv_dim) * static_cast<size_t>(conv_kernel_size - 1) * sizeof(uint16_t);
  const size_t rec_slot_bytes =
      static_cast<size_t>(num_val_heads) * static_cast<size_t>(head_v) * static_cast<size_t>(head_k) *
      sizeof(float);
  const size_t state_bytes = 5 * (conv_slot_bytes + rec_slot_bytes);  // N = 4 blocks + NULL slot
  void* state_buf = nullptr;
  cudaError_t alloc_err = cudaMalloc(&state_buf, state_bytes);
  ASSERT_EQ(alloc_err, cudaSuccess) << cudaGetErrorString(alloc_err);
  cudaError_t memset_err = cudaMemset(state_buf, 0, state_bytes);
  ASSERT_EQ(memset_err, cudaSuccess) << cudaGetErrorString(memset_err);

  // prefill kernel 元数据（单 seq、slot 1）：生产由 Qwen3_5FlashAttentionMetaBuilder
  // 构建，此处自建等价缓冲。
  cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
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
  EXPECT_TRUE(gdn_layer.ForwardPrefill(inputs, &output).OK());
  EXPECT_EQ(output.shape, (std::vector<size_t>{static_cast<size_t>(num_tokens), static_cast<size_t>(value_dim)}));
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  cudaFree(state_buf);
#endif
}

}  // namespace ksana_llm
