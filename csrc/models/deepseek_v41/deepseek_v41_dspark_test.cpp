/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_dspark.h"

#if defined(ENABLE_KUNLUN) || defined(ENABLE_CUDA)
#  include <c10/util/BFloat16.h>

#  include <algorithm>
#  include <cmath>
#  include <functional>
#  include <vector>

#  include "configure/environment.h"
#  include "configure/global_context.h"
#  include "device/device_context.h"
#  include "helpers/block_cache_layout_helper.h"
#  include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#  include "models/deepseek_v41/deepseek_v41_config.h"
#  include "tests/test.h"

#  ifdef ENABLE_KUNLUN
#    include "kernels/kunlun/quant_gemm_wrapper.h"
#    include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#  endif

namespace ksana_llm {
namespace {

constexpr size_t kHeadDim = 512;
constexpr size_t kMaxRows = 257;
constexpr size_t kCacheSlots = 512;
#  ifdef ENABLE_KUNLUN
constexpr DataType kCacheDtype = TYPE_BF16;
#  else
constexpr DataType kCacheDtype = TYPE_FP8_DS_MLA;
#  endif

class DSparkTestWeight : public BaseWeight {
 public:
  Tensor GetModelWeights(const std::string& name) override { return weights_map_.at(name); }

  void AddBf16(const std::string& name, size_t width, const std::function<float(size_t)>& value) {
    Tensor tensor(LOCATION_DEVICE, TYPE_BF16, {width});
    std::vector<c10::BFloat16> host(width);
    for (size_t i = 0; i < width; ++i) host[i] = c10::BFloat16(value(i));
    Memcpy(tensor.GetPtr<void>(), host.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    weights_map_[name] = tensor;
  }

  // Sparse selection matrices make each stage read different hidden columns.
  void AddProjection(const std::string& name, size_t n, size_t k, size_t shift) {
#  ifdef ENABLE_KUNLUN
    Tensor tensor(LOCATION_DEVICE, TYPE_INT8, {n, k});
    std::vector<int8_t> host(n * k, 0);
    for (size_t j = 0; j < n; ++j) host[j * k + (j + shift) % k] = 127;
    Memcpy(tensor.GetPtr<void>(), host.data(), host.size(), MEMCPY_HOST_TO_DEVICE);
    Tensor scale(LOCATION_DEVICE, TYPE_FP32, {n});
    const std::vector<float> scales(n, 1.f);  // Weight absmax; the GEMM divides by 127.
    Memcpy(scale.GetPtr<void>(), scales.data(), scale.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    weights_map_[name + ".scale"] = scale;
    tensor.weight_scales = &weights_map_.at(name + ".scale");
    weights_map_[name] = tensor;
#  else
    // CUDA's unquantized Linear consumes the loader's transposed [K, N] layout.
    Tensor tensor(LOCATION_DEVICE, TYPE_BF16, {k, n});
    std::vector<c10::BFloat16> host(k * n, c10::BFloat16(0.f));
    for (size_t j = 0; j < n; ++j) host[((j + shift) % k) * n + j] = c10::BFloat16(1.f);
    Memcpy(tensor.GetPtr<void>(), host.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    weights_map_[name] = tensor;
#  endif
  }
};

class DeepSeekV41DSparkTest : public testing::Test {
 protected:
  void SetUp() override {
#  ifdef ENABLE_CUDA
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
      GTEST_SKIP() << "DSpark injection requires a CUDA device";
    }
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 8) {
      GTEST_SKIP() << "DSpark injection requires BF16 support (SM80+)";
    }
#  endif
    env_ = Singleton<Environment>::GetInstance();
    previous_config_ = env_->GetBaseModelConfig();
    env_->GetRuntimeConfig(previous_runtime_);
    env_->GetPipelineConfig(previous_pipeline_);
    env_->GetBlockManagerConfig(previous_block_manager_);
  }

  void TearDown() override {
    if (!env_) return;
    env_->SetBaseModelConfig(previous_config_);
    env_->SetRuntimeConfig(previous_runtime_);
    env_->SetPipelineConfig(previous_pipeline_);
    env_->SetBlockManagerConfig(previous_block_manager_);
  }

  void Run(size_t width, bool dp_slice, int page_bits = 6, DataType cache_dtype = kCacheDtype) {
    SCOPED_TRACE(testing::Message() << "width=" << width << " page_bits=" << page_bits
                                    << " cache_dtype=" << GetTypeString(cache_dtype));
    auto config = std::make_shared<DeepSeekV41Config>();
    // Only injection runs; a standard layout supplies ModelInput's allocation geometry.
    config->type = "llama";
    config->hidden_units = config->inter_size = width;
    config->head_num = config->num_key_value_heads = 1;
    config->size_per_head = kHeadDim;
    config->num_layer = 4;
    config->num_nextn_predict_layers = 3;
    config->weight_data_type = TYPE_BF16;
    config->max_position_embeddings = 1024;
    config->layernorm_eps = 1e-5f;
    config->quant = &config->quant_config;
#  ifdef ENABLE_KUNLUN
    config->quant_config.method = QUANT_W8A8_KLX;
#  else
    config->quant_config.method = QUANT_NONE;
#  endif
    config->quant_config.backend = DEFAULT_LINEAR_BACKEND;
    config->dspark = &config->dspark_config;
    config->dspark_config.dspark_target_layer_ids = {0, 1};
    env_->SetBaseModelConfig(config);
    // The three global draft layers (4, 5, 6) use local cache indices (2, 3, 4).
    PipelineConfig pipeline;
    pipeline.lower_layer_idx = 2;
    pipeline.upper_layer_idx = 3;
    pipeline.lower_nextn_layer_idx = 4;
    pipeline.upper_nextn_layer_idx = 6;
    env_->SetPipelineConfig(pipeline);
    RuntimeConfig runtime;
    runtime.inter_data_type = TYPE_BF16;
    runtime.max_step_token_num = kMaxRows;
    runtime.max_seq_len = 1024;
    runtime.max_batch_size = 4;
    runtime.enable_prefix_caching = true;
    runtime.attn_backend_config.block_token_num = size_t{1} << page_bits;
    // ModelInput uses the synthetic standard BF16 allocation layout; injection's actual
    // cache dtype and page geometry are supplied independently below.
    runtime.attn_backend_config.kv_cache_dtype = TYPE_BF16;
    runtime.parallel_basic_config.tensor_parallel_size = 1;
    runtime.parallel_basic_config.attn_tensor_parallel_size = 1;
    runtime.parallel_basic_config.attn_data_parallel_size = 1;
    env_->SetRuntimeConfig(runtime);
    auto layout = GetTestModelCacheLayout(env_);
    ASSERT_TRUE(env_->InitializeBlockManagerConfig(layout).OK());
#  ifdef ENABLE_KUNLUN
    config->dsv41_attn = &config->dsv41_attn_config;
#  endif
    auto context = std::make_shared<Context>();
    context->device = std::make_shared<DeviceContext>(1);
    context->global = std::make_shared<GlobalContext>(1, 1, 1, env_);
    context->global->InitDistributedConfig();
    auto weights = std::make_shared<DSparkTestWeight>();
    weights->AddProjection("model.layers.4.main_proj.weight", width, 2 * width, 0);
    weights->AddBf16("model.layers.4.main_norm.weight", width, [](size_t j) { return 0.75f + (j % 17) / 64.f; });
    for (int stage = 0; stage < 3; ++stage) {
      const std::string prefix = fmt::format("model.layers.{}.self_attn", stage + 4);
      weights->AddProjection(prefix + ".wkv.weight", kHeadDim, width, (stage + 1) * 17);
      weights->AddBf16(prefix + ".kv_norm.weight", kHeadDim,
                       [stage](size_t j) { return 0.5f + (j % 13) / 32.f + stage / 16.f; });
    }
    LayerCreationContext creation;
    creation.base_weight = weights;
    creation.base_cfg = config.get();
    creation.context = context;
    creation.runtime_config = runtime;
    creation.pipeline_config = pipeline;
    creation.rank = 0;
    creation.buffer_mgr_ = nullptr;
    creation.weight_type = creation.input_type = creation.output_type = TYPE_BF16;
    creation.workspace_mgr = std::make_shared<LayerWorkspaceManager>(0);
    creation.matmul_layer_factory = std::make_shared<MatMulLayerFactory>(runtime, 0, context);
#  ifdef ENABLE_KUNLUN
    Tensor cos_sin(LOCATION_DEVICE, TYPE_FP32, {1024, 64});
#  else
    Tensor cos_sin(LOCATION_DEVICE, TYPE_BF16, {1024, 64});
#  endif
    std::vector<float> cos_sin_host(cos_sin.GetElementNumber());
    for (size_t j = 0; j < cos_sin_host.size(); ++j) {
      const float angle = (j / 64) * 0.013f + (j % 32) * 0.021f;
      cos_sin_host[j] = j % 64 < 32 ? std::cos(angle) : std::sin(angle);
    }
#  ifdef ENABLE_KUNLUN
    Memcpy(cos_sin.GetPtr<void>(), cos_sin_host.data(), cos_sin.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
#  else
    std::vector<c10::BFloat16> cos_sin_bf16(cos_sin_host.begin(), cos_sin_host.end());
    Memcpy(cos_sin.GetPtr<void>(), cos_sin_bf16.data(), cos_sin.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
#  endif
    ModelCreationConfig model_config;
    model_config.attn_config.layer_info.base_cfg = config.get();
    model_config.attn_config.layer_info.quant_backend = DEFAULT_LINEAR_BACKEND;
    model_config.attn_config.layer_info.kv_cache_dtype = cache_dtype;
    model_config.attn_config.layer_info.cos_sin_cache_ptr = cos_sin.GetPtr<void>();
    model_config.layernorm_config.layernorm_eps = config->layernorm_eps;
    Tensor captured(LOCATION_DEVICE, TYPE_BF16, {kMaxRows, 2 * width});
    void* capture_ptr = captured.GetPtr<void>();
    TensorBuffer scratch("dspark_scratch", Tensor(LOCATION_DEVICE, TYPE_BF16, {kMaxRows, width}));
    ForwardingBuffers buffers;
    buffers.hidden_buffer_0 = &scratch;
    ForwardingContext forwarding;
    forwarding.buffers_ = &buffers;
    forwarding.SetCurrentRank(0);
    forwarding.SetContext(context);
    forwarding.GetModelInput() = std::make_shared<ModelInput>(runtime, 0, context, layout);
    auto shared = std::make_unique<DeepSeekV41SharedAttentionMeta>();
#  ifdef ENABLE_KUNLUN
    std::vector<Dsv41MqaLayerMeta> layer_metas(5);
    shared->mqa_v41.layers = &layer_metas;
    shared->mqa_v41.positions_tensor = Tensor(LOCATION_DEVICE, TYPE_INT64, {kMaxRows});
#  else
    shared->mqa_v41.layer_swa_kv_cache_ptr_tensor = Tensor(LOCATION_HOST, TYPE_INT64, {7});
    std::fill_n(shared->mqa_v41.layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>(), 7, int64_t{0});
    shared->rotary_embedding_pos = Tensor(LOCATION_DEVICE, TYPE_INT64, {kMaxRows});
#  endif
    shared->mqa_v41.raw_out_loc_tensor = Tensor(LOCATION_DEVICE, TYPE_INT32, {kMaxRows});
    auto* meta = shared.get();
    forwarding.GetModelInput()->shared_attention_meta = std::move(shared);
    std::vector<std::unique_ptr<DeepSeekV41DSparkLayer>> stages;
    for (int stage = 0; stage < 3; ++stage) {
      stages.emplace_back(std::make_unique<DeepSeekV41DSparkLayer>(stage + 4, creation, model_config, nullptr,
                                                                   stage == 0, stage == 2, &captured));
    }
#  ifdef ENABLE_KUNLUN
    // This Linear only exposes the shared workspace through the public API; it never runs.
    Linear quant_observer("model.layers.4.self_attn.wkv.weight", creation, DEFAULT_LINEAR_BACKEND, true);
#  endif
    LayerCreationContext reference_creation = creation;
    reference_creation.workspace_mgr = std::make_shared<LayerWorkspaceManager>(0);
    Linear main_proj("model.layers.4.main_proj.weight", reference_creation, DEFAULT_LINEAR_BACKEND);
#  ifdef ENABLE_CUDA
    Layernorm main_norm("model.layers.4.main_norm.weight", config->layernorm_eps, reference_creation);
#  endif
    std::vector<std::unique_ptr<Linear>> reference_wkv;
    for (int stage = 0; stage < 3; ++stage) {
      reference_wkv.emplace_back(
          std::make_unique<Linear>(fmt::format("model.layers.{}.self_attn.wkv.weight", stage + 4), reference_creation,
                                   DEFAULT_LINEAR_BACKEND, true));
    }
    DSparkLayer reference_inject;
    ASSERT_TRUE(reference_inject.Init({}, runtime, context, 0).OK());
    auto& stream = context->device->GetPrimaryComputeStream();
#  ifdef ENABLE_KUNLUN
    auto* ctx = static_cast<xdnn::Context*>(context->device->ext->GetXdnnContext(stream.Get()));
    const Tensor& positions_tensor = meta->mqa_v41.positions_tensor;
    const size_t token_bytes = kHeadDim * sizeof(uint16_t);
#  else
    const Tensor& positions_tensor = meta->rotary_embedding_pos;
    const size_t token_bytes = cache_dtype == TYPE_FP8_DS_MLA ? 576 : kHeadDim;
#  endif
    const size_t scale_bytes = cache_dtype == TYPE_FP8_DS_MLA ? 8 : 0;
    Tensor norm_weight = weights->GetModelWeights("model.layers.4.main_norm.weight");
    std::vector<c10::BFloat16> host_weight(width);
    Memcpy(host_weight.data(), norm_weight.GetPtr<void>(), norm_weight.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    const size_t block_tokens = runtime.attn_backend_config.block_token_num;
    const size_t blocks = kCacheSlots / block_tokens;
    const size_t page_bytes = block_tokens * (token_bytes + scale_bytes) + 128;
    // Reuse the same stages across decode/prefill transitions. CUDA's BF16 GEMM and
    // RMSNorm require nonempty batches; both backends exercise zero local DP tokens.
    std::vector<size_t> row_counts{1, kMaxRows, 7};
#  ifdef ENABLE_KUNLUN
    row_counts.push_back(0);
#  endif
    row_counts.push_back(5);
    for (size_t rows : row_counts) {
      SCOPED_TRACE(testing::Message() << "rows=" << rows);
      captured.shape = {rows, 2 * width};
      std::vector<c10::BFloat16> host(kMaxRows * 2 * width, c10::BFloat16(-7.f));
      for (size_t j = 0; j < rows * 2 * width; ++j) {
        host[j] = c10::BFloat16(std::sin((j + rows * 71) * 0.017f) * (0.1f + (j % 19) / 8.f));
      }
      Memcpy(captured.GetPtr<void>(), host.data(), host.size() * sizeof(host[0]), MEMCPY_HOST_TO_DEVICE);
      auto& input = *forwarding.GetModelInput();
      const size_t offset = dp_slice && rows > 1 ? 3 : 0;
      const size_t local_rows = dp_slice && rows == 5 ? 0 : rows - offset;
      input.attn_dp_group_id_ = dp_slice ? 1 : 0;
      input.attn_dp_group_offsets_ = dp_slice ? std::vector<int>{0, static_cast<int>(offset)} : std::vector<int>{0};
      input.dp_context_tokens = rows > 1 ? local_rows : 0;
      input.dp_decode_tokens = rows == 1 ? local_rows : 0;
      std::vector<int64_t> positions(local_rows);
      std::vector<int32_t> locations(local_rows);
      std::vector<bool> written(blocks * page_bytes, false);
      for (size_t j = 0; j < local_rows; ++j) {
        positions[j] = j + 11;
        locations[j] = (j * 17 + 3) % kCacheSlots;
        const size_t page_start = (locations[j] / block_tokens) * page_bytes;
        const size_t slot = locations[j] % block_tokens;
        std::fill_n(written.begin() + page_start + slot * token_bytes, token_bytes, true);
        if (scale_bytes) {
          std::fill_n(written.begin() + page_start + block_tokens * token_bytes + slot * scale_bytes, scale_bytes,
                      true);
        }
      }
      if (local_rows) {
        Memcpy(positions_tensor.GetPtr<void>(), positions.data(), local_rows * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE);
        Memcpy(meta->mqa_v41.raw_out_loc_tensor.GetPtr<void>(), locations.data(), local_rows * sizeof(int32_t),
               MEMCPY_HOST_TO_DEVICE);
      }
      Tensor projected(LOCATION_DEVICE, TYPE_BF16, {rows, width});
#  ifdef ENABLE_KUNLUN
      Tensor normalized(LOCATION_DEVICE, TYPE_FP32, {rows, width});
      Tensor reference_quant, reference_scales;
      ASSERT_TRUE(reference_wkv.front()->GetQuantizedInput(rows, reference_quant, reference_scales).OK());
#  else
      Tensor normalized(LOCATION_DEVICE, TYPE_BF16, {rows, width});
#  endif
      std::vector<float> fp32_norm(rows * width);
      if (rows) {
        ASSERT_TRUE(main_proj.Forward(captured, projected).OK());
        StreamSynchronize(stream);
        std::vector<c10::BFloat16> projected_host(rows * width);
        Memcpy(projected_host.data(), projected.GetPtr<void>(), projected.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
        // Independent RMSNorm math: Kunlun retains FP32 until quantization, while CUDA
        // writes BF16 normalized hidden states back to the capture buffer.
        for (size_t r = 0; r < rows; ++r) {
          double squares = 0.;
          for (size_t j = 0; j < width; ++j) {
            const double x = static_cast<float>(projected_host[r * width + j]);
            squares += x * x;
          }
          const double inv = 1. / std::sqrt(squares / width + config->layernorm_eps);
          for (size_t j = 0; j < width; ++j) {
            fp32_norm[r * width + j] = static_cast<float>(static_cast<float>(projected_host[r * width + j]) * inv *
                                                          static_cast<float>(host_weight[j]));
          }
        }
#  ifdef ENABLE_KUNLUN
        Memcpy(normalized.GetPtr<void>(), fp32_norm.data(), normalized.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
        ASSERT_EQ(XpuPerTokenQuantInt8<float>(ctx, normalized.GetPtr<float>(), reference_quant.GetPtr<int8_t>(),
                                              reference_scales.GetPtr<float>(), rows, width),
                  0);
#  else
        ASSERT_TRUE(main_norm.Forward(projected, normalized).OK());
#  endif
      }
#  ifdef ENABLE_KUNLUN
      std::vector<int8_t> saved_quant;
      std::vector<float> saved_scales;
#  else
      StreamSynchronize(stream);
      std::vector<c10::BFloat16> expected_capture = host;
      Memcpy(expected_capture.data(), normalized.GetPtr<void>(), normalized.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
#  endif
      for (int stage = 0; stage < 3; ++stage) {
        SCOPED_TRACE(testing::Message() << "stage=" << stage);
        Tensor cache(LOCATION_DEVICE, TYPE_INT8, {blocks * page_bytes});
        Tensor expected_cache(LOCATION_DEVICE, TYPE_INT8, {blocks * page_bytes});
        MemsetAsync(cache.GetPtr<void>(), 0x55, cache.GetTotalBytes(), stream);
        MemsetAsync(expected_cache.GetPtr<void>(), 0x55, expected_cache.GetTotalBytes(), stream);
#  ifdef ENABLE_KUNLUN
        auto& layer_meta = layer_metas.at(stage + 2);
        layer_meta.swa_cache = cache.GetPtr<void>();
        layer_meta.swa_block_bytes = page_bytes;
        layer_meta.swa_blocks = blocks;
#  else
        auto* cache_table = meta->mqa_v41.layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>();
        cache_table[0] = static_cast<int64_t>(blocks);
        cache_table[1] = static_cast<int64_t>(page_bytes);
        meta->mqa_v41.layer_swa_kv_cache_ptr_tensor.GetPtr<void*>()[stage + 4] = cache.GetPtr<void>();
#  endif
        ASSERT_TRUE(stages[stage]->InjectKVForward(forwarding).OK());
        Tensor expected_kv(LOCATION_DEVICE, TYPE_BF16, {rows, kHeadDim});
        if (local_rows) {
#  ifdef ENABLE_KUNLUN
          ASSERT_TRUE(reference_wkv[stage]->Forward(reference_quant, expected_kv).OK());
#  else
          ASSERT_TRUE(reference_wkv[stage]->Forward(normalized, expected_kv).OK());
#  endif
          Tensor local_kv = expected_kv.GetView({local_rows, kHeadDim}, offset * kHeadDim);
          Tensor kv_norm = weights->GetModelWeights(fmt::format("model.layers.{}.self_attn.kv_norm.weight", stage + 4));
          ASSERT_TRUE(reference_inject
                          .ForwardInjectKV(local_kv.GetPtr<void>(), kv_norm.GetPtr<void>(),
                                           expected_cache.GetPtr<void>(), positions_tensor.GetPtr<int64_t>(),
                                           cos_sin.GetPtr<void>(), meta->mqa_v41.raw_out_loc_tensor.GetPtr<int32_t>(),
                                           config->layernorm_eps, local_rows, page_bytes, page_bits, cache_dtype,
                                           blocks)
                          .OK());
        }
        StreamSynchronize(stream);
#  ifdef ENABLE_KUNLUN
        Tensor quant, scales;
        ASSERT_TRUE(quant_observer.GetQuantizedInput(rows, quant, scales).OK());
        std::vector<int8_t> actual_quant(rows * width);
        std::vector<float> actual_scales(rows);
        if (rows) {
          Memcpy(actual_quant.data(), quant.GetPtr<void>(), actual_quant.size(), MEMCPY_DEVICE_TO_HOST);
          Memcpy(actual_scales.data(), scales.GetPtr<void>(), scales.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
        }
        if (stage == 0) {
          saved_quant = actual_quant;
          saved_scales = actual_scales;
          if (rows) {
            std::vector<int8_t> expected_quant(rows * width);
            std::vector<float> expected_scales(rows);
            Memcpy(expected_quant.data(), reference_quant.GetPtr<void>(), expected_quant.size(), MEMCPY_DEVICE_TO_HOST);
            Memcpy(expected_scales.data(), reference_scales.GetPtr<void>(), reference_scales.GetTotalBytes(),
                   MEMCPY_DEVICE_TO_HOST);
            for (size_t j = 0; j < expected_quant.size(); ++j) {
              ASSERT_LE(std::abs(static_cast<int>(actual_quant[j]) - static_cast<int>(expected_quant[j])), 1)
                  << "quant element " << j;
            }
            for (size_t r = 0; r < rows; ++r) {
              ASSERT_TRUE(std::isfinite(actual_scales[r]) && expected_scales[r] > 0.f);
              ASSERT_NEAR(actual_scales[r], expected_scales[r], expected_scales[r] * 2e-5f) << "scale row " << r;
            }
          }
        } else {
          EXPECT_EQ(actual_quant, saved_quant);
          EXPECT_EQ(actual_scales, saved_scales);
        }
        EXPECT_EQ(captured.shape, (std::vector<size_t>{rows, 2 * width}));
#  else
        EXPECT_EQ(captured.shape, (std::vector<size_t>{rows, width}));
#  endif
        EXPECT_EQ(captured.dtype, TYPE_BF16);
        EXPECT_EQ(captured.GetPtr<void>(), capture_ptr);
        std::vector<c10::BFloat16> capture_after(host.size());
        Memcpy(capture_after.data(), capture_ptr, host.size() * sizeof(host[0]), MEMCPY_DEVICE_TO_HOST);
#  ifdef ENABLE_KUNLUN
        EXPECT_EQ(capture_after, host);
        std::vector<uint16_t> actual(written.size() / sizeof(uint16_t)), expected(actual.size());
#  else
        EXPECT_EQ(capture_after, expected_capture);
        for (size_t j = 0; j < fp32_norm.size(); ++j) {
          ASSERT_NEAR(static_cast<float>(capture_after[j]), fp32_norm[j],
                      std::max(std::fabs(fp32_norm[j]), 1e-4f) * 0.008f)
              << "normalized hidden element " << j;
        }
        std::vector<uint8_t> actual(written.size()), expected(written.size());
#  endif
        Memcpy(actual.data(), cache.GetPtr<void>(), cache.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
        Memcpy(expected.data(), expected_cache.GetPtr<void>(), expected_cache.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
#  ifdef ENABLE_KUNLUN
        // Kunlun stores xbf16 KV in FP16 layout. Compare the full paged cache, including padding
        // and untouched slots; only main_norm/quant differ between the two execution paths.
        double error2 = 0., reference2 = 0.;
        size_t changed = 0;
        for (size_t j = 0; j < actual.size(); ++j) {
          if (!written[j * sizeof(uint16_t)]) {
            ASSERT_EQ(actual[j], 0x5555) << "untouched cache element " << j;
          } else {
            changed += actual[j] != 0x5555;
            const float av = kunlun_host::HalfToFp32<float16>(actual[j]);
            const float bv = kunlun_host::HalfToFp32<float16>(expected[j]);
            ASSERT_TRUE(std::isfinite(av) && std::isfinite(bv));
            ASSERT_LE(std::fabs(av - bv), 0.035f) << "cache element " << j;
            error2 += static_cast<double>(av - bv) * (av - bv);
            reference2 += static_cast<double>(bv) * bv;
          }
        }
        EXPECT_LE(std::sqrt(error2 / std::max(reference2, 1e-20)), 0.006);
#  else
        // The CUDA reference uses separate Linear/RMSNorm modules and injects the explicitly
        // sliced rows. Compare both FP8 data and the UE8M0 scale plane, plus all guard bytes.
        size_t changed = 0;
        for (size_t j = 0; j < actual.size(); ++j) {
          if (!written[j]) {
            ASSERT_EQ(actual[j], 0x55) << "untouched cache byte " << j;
          } else {
            changed += actual[j] != 0x55;
            ASSERT_EQ(actual[j], expected[j]) << "cache byte " << j;
          }
        }
#  endif
        if (local_rows) {
          EXPECT_GT(changed, 0u);
        }
      }
    }
  }

  std::shared_ptr<Environment> env_;
  std::shared_ptr<BaseModelConfig> previous_config_;
  RuntimeConfig previous_runtime_;
  PipelineConfig previous_pipeline_;
  BlockManagerConfig previous_block_manager_;
};

#  ifdef ENABLE_KUNLUN
TEST_F(DeepSeekV41DSparkTest, InjectKVForwardReusesQuantizedInputAcrossThreeStages) { Run(5120, false); }
#  else
TEST_F(DeepSeekV41DSparkTest, InjectKVForwardRunsThreeStages) { Run(5120, false); }

TEST_F(DeepSeekV41DSparkTest, InjectKVForwardSupportsDenseFp8Cache) { Run(512, false, 6, TYPE_FP8_E4M3); }
#  endif

TEST_F(DeepSeekV41DSparkTest, InjectKVForwardSlicesAttentionDpRows) {
  for (int page_bits : {1, 6, 8}) {
    Run(512, true, page_bits);
    if (HasFatalFailure()) return;
  }
}

}  // namespace
}  // namespace ksana_llm
#endif  // ENABLE_KUNLUN || ENABLE_CUDA
