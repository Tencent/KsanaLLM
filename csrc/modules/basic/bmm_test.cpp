/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "modules/basic/bmm.h"

#include <torch/torch.h>

#include <algorithm>
#include <cstdlib>
#include <tuple>

#include "configure/context.h"
#include "configure/environment.h"
#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/bmm_fp8_prequant/bmm_fp8_prequant_kernels.h"
#  include "kernels/nvidia/kernel_wrapper.h"
#endif
#include "models/base/base_weight.h"
#include "models/base/fake_weight_for_test.h"
#include "tests/test.h"
#include "utils/memory_allocator.h"
#include "utils/tensor.h"

using namespace ksana_llm;

template <typename T>
DataType GetKsanaDataType();
#define GET_KSANA_DATA_TYPE(T, KSANA_TYPE) \
  template <>                              \
  DataType GetKsanaDataType<T>() {         \
    return KSANA_TYPE;                     \
  }
GET_KSANA_DATA_TYPE(int32_t, TYPE_INT32);
GET_KSANA_DATA_TYPE(float, TYPE_FP32);
GET_KSANA_DATA_TYPE(half, TYPE_FP16);
GET_KSANA_DATA_TYPE(__nv_bfloat16, TYPE_BF16);
#undef GET_KSANA_DATA_TYPE

void AssignFromVector(Tensor& tensor, const std::vector<float>& f_vector) {
  int device_rank;
  GetDevice(&device_rank);

  if (f_vector.size() != tensor.GetElementNumber()) {
    KLLM_THROW("Vector size does not match tensor element count");
  }

  torch::Tensor cpu_tensor =
      torch::from_blob(const_cast<float*>(f_vector.data()), {static_cast<int64_t>(f_vector.size())}, torch::kFloat32);

  DataType dtype_impl = tensor.dtype;
  auto options = torch::TensorOptions().device(torch::kCUDA, device_rank).dtype(GetTorchTypeFromDataType(dtype_impl));

  void* tensor_data_ptr = tensor.GetPtr<void>();
  torch::Tensor gpu_tensor =
      torch::from_blob(tensor_data_ptr, {static_cast<int64_t>(tensor.GetElementNumber())}, options);
  gpu_tensor.copy_(cpu_tensor.to(options.device()));

  DeviceSynchronize();
}

void RandomizeInputData(std::vector<float>& input_data1, size_t tokens, size_t heads, size_t qk_nope_dim) {
  size_t total_elements = tokens * heads * qk_nope_dim;
  CustomRandomGenerator generator;
  generator.FillNormal(input_data1, total_elements, 1.0, 0.5);
}

// Batched matrix multiplication: output = input_data * weight
template <typename T>
void BatchedMatmul(const std::vector<T>& input_data, const std::vector<T>& weight, std::vector<T>& output,
                   size_t tokens, size_t heads, size_t qk_nope_dim, size_t kv_lora_rank) {
  assert(output.size() == heads * tokens * kv_lora_rank);

  for (size_t h = 0; h < heads; ++h) {             // heads
    for (size_t t = 0; t < tokens; ++t) {          // tokens
      for (size_t n = 0; n < kv_lora_rank; ++n) {  // kv_lora_rank
        T sum = 0;
        for (size_t k = 0; k < qk_nope_dim; ++k) {  // qk_nope_dim
          // input_data[tokens, heads, qk_nope_dim] 乘 weight[heads, qk_nope_dim, kv_lora_rank]
          sum += input_data[t * heads * qk_nope_dim + h * qk_nope_dim + k] *
                 weight[h * qk_nope_dim * kv_lora_rank + k * kv_lora_rank + n];
        }
        // output[tokens, heads, kv_lora_rank]
        output[t * heads * kv_lora_rank + h * kv_lora_rank + n] = sum;
      }
    }
  }
}

float GetAllowedDiff(const std::string& test_type) {
  if (test_type == "find_algo") {
    return 5e-07;
  } else if (test_type == "half_type") {
    return 0.0007;
  } else if (test_type == "float_type") {
    return 2e-07;
  } else if (test_type == "head_e1") {
    return 0.0006;
  } else if (test_type == "tokens_e1") {
    return 0.0005;
  } else if (test_type == "heads_e_tokens") {
    return 2e-07;
  }
  return 0.01f;
}

float CalcDiff(float gpu_val, float cpu_val) {
  if (cpu_val == 0.0f) {
    return std::fabs(gpu_val);
  }
  return std::fabs((gpu_val - cpu_val) / cpu_val);
}

template <typename T>
class BmmTestWeight : public BaseWeight {
 public:
  using BaseWeight::weights_map_;
  BmmTestWeight(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context)
      : BaseWeight(runtime_config, rank, context) {}
  Tensor GetModelWeights(const std::string& weight_name) override {
    if (weights_map_.count(weight_name)) return weights_map_[weight_name];
    return Tensor();
  }
};

template <typename T>
void TestBmmWithType(size_t heads, size_t qk_nope_dim, size_t kv_lora_rank, size_t tokens, std::string test_type) {
  // Initialize the relevant
  auto model_config = std::make_shared<BaseModelConfig>();
  model_config->weight_data_type = GetKsanaDataType<T>();

  RuntimeConfig runtime_config;
  runtime_config.inter_data_type = GetKsanaDataType<T>();
  auto env = Singleton<Environment>::GetInstance();
  env->SetBaseModelConfig(model_config);
  env->schedule_config_parser_.runtime_config_ = runtime_config;

  int rank = 0;
  auto ctx = std::make_shared<Context>();
  ctx->global.reset(new GlobalContext(1, 1, 1, env));
  ctx->global->InitDistributedConfig();

  ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
  ctx->device = std::make_shared<DeviceContext>(1);
  ctx->device->ext->InitNcclParam(nccl_uid);

  // weight
  size_t elem_count1 = heads * qk_nope_dim * kv_lora_rank;
  size_t byte_size1 = elem_count1 * sizeof(T);
  GTEST_LOG_(INFO) << "typesize: " << sizeof(T);

  // input
  size_t elem_count2 = heads * qk_nope_dim * tokens;
  size_t byte_size2 = elem_count2 * sizeof(T);

  // output
  size_t elem_count3 = kv_lora_rank * tokens * heads;
  size_t byte_size3 = elem_count3 * sizeof(T);

  // Create bmm_weight and Tensor
  auto bmm_weight = std::make_shared<BmmTestWeight<T>>(runtime_config, rank, ctx);

  void* new_buf = nullptr;
  cudaError_t e = cudaMalloc(&new_buf, byte_size1);
  ASSERT_EQ(e, cudaSuccess) << "CUDA memory allocation failed for gpu_buf: " << cudaGetErrorString(e);

  Tensor new_tensor(MemoryLocation::LOCATION_DEVICE, GetKsanaDataType<T>(), {heads, qk_nope_dim, kv_lora_rank},
                    new_buf);

  std::vector<float> input_data(new_tensor.GetElementNumber());
  RandomizeInputData(input_data, heads, qk_nope_dim, kv_lora_rank);
  AssignFromVector(new_tensor, input_data);

  // Initialize the layer weights
  bmm_weight->weights_map_[""] = new_tensor;

  auto matmul_factory = std::make_shared<MatMulLayerFactory>(runtime_config, rank, ctx);
  auto pipeline_config = std::make_shared<PipelineConfig>();
  BufferManager buffer_mgr;
  buffer_mgr.SetRank(rank);

  LinearComputeBackend backend = DEFAULT_LINEAR_BACKEND;
  LayerCreationContext creation_ctx;
  creation_ctx.Init(bmm_weight, ctx, rank, *pipeline_config, runtime_config, &buffer_mgr);

  Bmm my_bmm("", creation_ctx, backend);

  // Allocate space for the input and assign real values
  void* gpu_buf = nullptr;
  cudaError_t err = cudaMalloc(&gpu_buf, byte_size2);
  ASSERT_EQ(err, cudaSuccess) << "CUDA memory allocation failed for gpu_buf: " << cudaGetErrorString(err);
  Tensor gpu_tensor(MemoryLocation::LOCATION_DEVICE, GetKsanaDataType<T>(), {tokens, heads, qk_nope_dim}, gpu_buf);
  std::vector<float> input_data1(tokens * heads * qk_nope_dim);
  RandomizeInputData(input_data1, heads, tokens, qk_nope_dim);
  AssignFromVector(gpu_tensor, input_data1);

  // The space used for calculating the output
  void* gpu_buf2 = nullptr;
  cudaError_t err2 = cudaMalloc(&gpu_buf2, byte_size3);
  ASSERT_EQ(err2, cudaSuccess) << "CUDA memory allocation failed for gpu_buf1: " << cudaGetErrorString(err2);
  Tensor gpu_tensor2(MemoryLocation::LOCATION_DEVICE, GetKsanaDataType<T>(), {tokens, heads * kv_lora_rank}, gpu_buf2);
  gpu_tensor2.outer_stride = heads * kv_lora_rank + 17;

  ASSERT_TRUE(my_bmm.Forward(gpu_tensor, gpu_tensor2).OK());
  ASSERT_EQ(gpu_tensor2.shape, (std::vector<size_t>{tokens, heads, kv_lora_rank}));
  ASSERT_EQ(gpu_tensor2.outer_stride, 0);
  ASSERT_EQ(gpu_tensor2.dtype, GetKsanaDataType<T>());
  ASSERT_EQ(gpu_tensor2.GetPtr<void>(), gpu_buf2);

  gpu_tensor2.outer_stride = heads * kv_lora_rank + 17;
  ASSERT_TRUE(my_bmm.ForwardForLinear(gpu_tensor, gpu_tensor2).OK());
  ASSERT_EQ(gpu_tensor2.shape, (std::vector<size_t>{tokens, heads * kv_lora_rank}));
  ASSERT_EQ(gpu_tensor2.outer_stride, 0);
  ASSERT_EQ(gpu_tensor2.dtype, GetKsanaDataType<T>());
  ASSERT_EQ(gpu_tensor2.GetPtr<void>(), gpu_buf2);

  std::vector<T> res(gpu_tensor2.GetElementNumber());

  Memcpy(res.data(), gpu_tensor2.template GetPtr<void>(), sizeof(T) * gpu_tensor2.GetElementNumber(),
         MEMCPY_DEVICE_TO_HOST);

  std::vector<float> output(gpu_tensor2.GetElementNumber());
  BatchedMatmul<float>(input_data1, input_data, output, tokens, heads, qk_nope_dim, kv_lora_rank);

  float diff = 0;
  float max_diff = 0;
  float thresh = GetAllowedDiff(test_type);
  for (size_t i = 0; i < output.size(); i++) {
    diff = CalcDiff(static_cast<float>(res[i]), output[i]);
    EXPECT_TRUE(diff < thresh);
    max_diff = (diff > max_diff ? diff : max_diff);
  }
  std::cerr << max_diff << std::endl;
}

// half test
TEST(BmmInitTest, half_type) {
  std::string test_type = "half_type";
  size_t heads = 4, qk_nope_dim = 4, kv_lora_rank = 2, tokens = 8;
  TestBmmWithType<half>(heads, qk_nope_dim, kv_lora_rank, tokens, test_type);
}

// float test
TEST(BmmInitTest, float_type) {
  std::string test_type = "float_type";
  size_t heads = 4, qk_nope_dim = 4, kv_lora_rank = 2, tokens = 8;
  TestBmmWithType<float>(heads, qk_nope_dim, kv_lora_rank, tokens, test_type);
}

// head=1 test
TEST(BmmInitTest, head_e1) {
  std::string test_type = "head_e1";
  size_t heads = 1, qk_nope_dim = 4, kv_lora_rank = 2, tokens = 8;
  TestBmmWithType<half>(heads, qk_nope_dim, kv_lora_rank, tokens, test_type);
}

// tokens=1 test
TEST(BmmInitTest, tokens_e1) {
  std::string test_type = "tokens_e1";
  size_t heads = 8, qk_nope_dim = 12, kv_lora_rank = 20, tokens = 1;
  TestBmmWithType<half>(heads, qk_nope_dim, kv_lora_rank, tokens, test_type);
}

// find algo
TEST(BmmInitTest, find_algo) {
  std::string test_type = "find_algo";
  size_t heads = 8, qk_nope_dim = 32, kv_lora_rank = 128, tokens = 6000;
  TestBmmWithType<float>(heads, qk_nope_dim, kv_lora_rank, tokens, test_type);
}

#ifdef ENABLE_CUDA

namespace {

// Runs the grouped blockwise-FP8 BMM for one group count and compares every group
// against a dequantized FP32 reference.
void CheckGroupedFp8Bmm(const std::shared_ptr<Context>& ctx, size_t groups, size_t n, size_t k, size_t block,
                        size_t max_m, const std::vector<size_t>& rows_per_case, const char* tag,
                        bool expect_masked_grouped = false, bool group_major_output = false) {
  const size_t scale_rows = n / block;
  const size_t scale_cols = k / block;
  auto dev = torch::Device(torch::kCUDA, 0);
  auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
  auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);

  auto w = torch::randn({static_cast<int64_t>(groups), static_cast<int64_t>(n), static_cast<int64_t>(k)}, f32) * 0.05f;
  auto w_fp8 = w.to(torch::kFloat8_e4m3fn);
  auto w_scales =
      torch::rand({static_cast<int64_t>(groups), static_cast<int64_t>(scale_rows), static_cast<int64_t>(scale_cols)},
                  f32) *
      0.02f;

  Tensor weight(MemoryLocation::LOCATION_DEVICE, TYPE_FP8_E4M3, {groups, n, k});
  Tensor weight_scales(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {groups, scale_rows, scale_cols});
  MemcpyAsync(weight.GetPtr<void>(), w_fp8.data_ptr(), weight.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
              ctx->device->GetMemoryManageStream());
  MemcpyAsync(weight_scales.GetPtr<void>(), w_scales.data_ptr(), weight_scales.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
              ctx->device->GetMemoryManageStream());
  StreamSynchronize(ctx->device->GetMemoryManageStream());
  weight.name = fmt::format("{}_wo_a.weight", tag);
  weight.weight_scales = &weight_scales;

  RuntimeConfig runtime_config;
  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.max_step_token_num = max_m;
  auto bmm_weight = std::make_shared<BmmTestWeight<__nv_bfloat16>>(runtime_config, 0, ctx);
  bmm_weight->weights_map_[weight.name] = weight;

  auto pipeline_config = std::make_shared<PipelineConfig>();
  BufferManager buffer_mgr;
  buffer_mgr.SetRank(0);
  LayerCreationContext creation_ctx;
  creation_ctx.Init(bmm_weight, ctx, 0, *pipeline_config, runtime_config, &buffer_mgr);
  Bmm bmm(weight.name, creation_ctx, DEFAULT_LINEAR_BACKEND, group_major_output);
  // The eager gather + quant + scatter instance, built from the same weight/context, is the
  // bit-exact oracle for the fused path: the fusion only removes D2D copies.
  setenv("KSANA_DISABLE_BMM_FP8_FUSION", "1", 1);
  Bmm bmm_eager(weight.name, creation_ctx, DEFAULT_LINEAR_BACKEND);
  unsetenv("KSANA_DISABLE_BMM_FP8_FUSION");

  // Dequantized weight, shared by every case below.
  auto w_deq = w_fp8.to(torch::kFloat32) * w_scales.repeat_interleave(block, 1).repeat_interleave(block, 2);

  // Empty batches also replace stale metadata without borrowing the workspace.
  Tensor empty_input(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {0, groups, k});
  Tensor empty_output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1});
  void* empty_output_ptr = empty_output.GetPtr<void>();
  empty_output.outer_stride = 17;
  ASSERT_TRUE(bmm.Forward(empty_input, empty_output).OK());
  ASSERT_EQ(empty_output.shape, (std::vector<size_t>{0, groups, n}));
  ASSERT_EQ(empty_output.outer_stride, 0);
  ASSERT_EQ(empty_output.dtype, TYPE_BF16);
  ASSERT_EQ(empty_output.GetPtr<void>(false), empty_output_ptr);
  empty_output.outer_stride = 17;
  ASSERT_TRUE(bmm.ForwardForLinear(empty_input, empty_output).OK());
  ASSERT_EQ(empty_output.shape, (std::vector<size_t>{0, groups * n}));
  ASSERT_EQ(empty_output.outer_stride, 0);
  ASSERT_EQ(empty_output.dtype, TYPE_BF16);
  ASSERT_EQ(empty_output.GetPtr<void>(false), empty_output_ptr);

  for (size_t m : rows_per_case) {
    auto act = torch::randn({static_cast<int64_t>(m), static_cast<int64_t>(groups), static_cast<int64_t>(k)}, bf16);
    Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, groups, k});
    MemcpyAsync(input.GetPtr<void>(), act.data_ptr(), input.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                ctx->device->GetMemoryManageStream());
    StreamSynchronize(ctx->device->GetMemoryManageStream());

    // The fused path writes each group straight into the caller's [T, G, N] buffer, so guard
    // both ends of that buffer: a store of a padded row would land in a canary.
    constexpr size_t kCanaryBytes = 128;
    const size_t out_bytes = m * groups * n * sizeof(__nv_bfloat16);
    auto out_storage = torch::full({static_cast<int64_t>(out_bytes + 2 * kCanaryBytes)}, 0xAB,
                                   torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    auto* out_base = out_storage.data_ptr<uint8_t>();
    Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, groups * n}, out_base + kCanaryBytes);
    Tensor eager_output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, groups, n});
    output.outer_stride = groups * n + 17;
    ASSERT_TRUE(bmm.Forward(input, output).OK());
    ASSERT_EQ(output.shape, (std::vector<size_t>{m, groups, n}));
    ASSERT_EQ(output.outer_stride, 0);
    ASSERT_EQ(output.dtype, TYPE_BF16);
    ASSERT_EQ(output.GetPtr<void>(), out_base + kCanaryBytes);

    output.outer_stride = groups * n + 17;
    ASSERT_TRUE(bmm.ForwardForLinear(input, output).OK());
    ASSERT_EQ(output.dtype, TYPE_BF16);
    if (group_major_output) {
      StreamSynchronize(ctx->device->GetPrimaryComputeStream());
      ASSERT_EQ(output.shape, (std::vector<size_t>{groups, m, n}));
      ASSERT_GE(output.outer_stride, m * n);
      ASSERT_NE(output.GetPtr<void>(), out_base + kCanaryBytes);
      const std::vector<int64_t> shape{static_cast<int64_t>(groups), static_cast<int64_t>(m), static_cast<int64_t>(n)};
      auto grouped = torch::from_blob(output.GetPtr<void>(), shape,
                                      {static_cast<int64_t>(output.outer_stride), static_cast<int64_t>(n), 1}, bf16);
      auto contiguous =
          torch::from_blob(out_base + kCanaryBytes,
                           {static_cast<int64_t>(m), static_cast<int64_t>(groups), static_cast<int64_t>(n)}, bf16);
      contiguous.copy_(grouped.permute({1, 0, 2}));
      output = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, groups, n}, out_base + kCanaryBytes);
    } else {
      ASSERT_EQ(output.shape, (std::vector<size_t>{m, groups * n}));
      ASSERT_EQ(output.outer_stride, 0);
      ASSERT_EQ(output.GetPtr<void>(), out_base + kCanaryBytes);
      output.shape = {m, groups, n};
    }
    eager_output.outer_stride = groups * n + 17;
    ASSERT_TRUE(bmm_eager.Forward(input, eager_output).OK());
    ASSERT_EQ(eager_output.outer_stride, 0);
    StreamSynchronize(ctx->device->GetPrimaryComputeStream());
    ASSERT_EQ(output.shape, (std::vector<size_t>{m, groups, n}));
    ASSERT_EQ(output.dtype, TYPE_BF16);
    EXPECT_TRUE((out_storage.narrow(0, 0, static_cast<int64_t>(kCanaryBytes)) == 0xAB).all().item<bool>())
        << tag << " m=" << m << ": the store ran before the [T, G, N] buffer";
    EXPECT_TRUE((out_storage.narrow(0, static_cast<int64_t>(kCanaryBytes + out_bytes),
                                    static_cast<int64_t>(kCanaryBytes)) == 0xAB)
                    .all()
                    .item<bool>())
        << tag << " m=" << m << ": the store ran past the [T, G, N] buffer";
    {
      const std::vector<int64_t> shaped{static_cast<int64_t>(m), static_cast<int64_t>(groups), static_cast<int64_t>(n)};
      auto fused_t = torch::from_blob(output.GetPtr<void>(), shaped, bf16);
      auto eager_t = torch::from_blob(eager_output.GetPtr<void>(), shaped, bf16);
      if (!torch::equal(fused_t, eager_t)) {
        const auto fused_f = fused_t.to(torch::kFloat32);
        const auto eager_f = eager_t.to(torch::kFloat32);
        const auto diff = (fused_f - eager_f).abs();
        const double ref_norm = eager_f.norm().item<double>();
        const double rel = ref_norm > 0.0 ? diff.norm().item<double>() / ref_norm : diff.max().item<double>();
        GTEST_LOG_(INFO) << fmt::format("fused vs eager ({}): T={} max_abs_diff={:.3e} rel={:.3e}", tag, m,
                                        diff.max().item<double>(), rel);
        if (expect_masked_grouped) {
          // The masked grouped path accumulates each 32-element K slice through a different
          // block32 promotion (its tile config is chosen per shape), so it rounds partial sums in
          // a different order than the dense GEMMs it replaces. Every group is still compared
          // against the dequantized FP32 reference below, which is the accuracy gate.
          EXPECT_LT(rel, 2e-3) << tag << " m=" << m << ": the masked grouped Bmm drifted from the per-group path";
        } else {
          ADD_FAILURE() << tag << " m=" << m << ": the fused grouped Bmm differs from the eager path";
        }
      }
    }

    // Reference: emulate the layer's per-token-group FP8 activation quant, then run a
    // dequantized block matmul in fp32.
    auto act_f = act.to(torch::kFloat32);
    auto act_blk = act_f.view({static_cast<int64_t>(m), static_cast<int64_t>(groups), static_cast<int64_t>(k / block),
                               static_cast<int64_t>(block)});
    auto absmax = std::get<0>(act_blk.abs().max(/*dim=*/-1));
    auto a_scale = absmax.clamp_min(1e-10f) / torch::full_like(absmax, 448.0f);
    auto a_q = ((act_blk / a_scale.unsqueeze(-1)).clamp(-448.0f, 448.0f)).to(torch::kFloat8_e4m3fn).to(torch::kFloat32);
    auto a_deq = (a_q * a_scale.unsqueeze(-1))
                     .view({static_cast<int64_t>(m), static_cast<int64_t>(groups), static_cast<int64_t>(k)});

    auto out = torch::from_blob(output.GetPtr<void>(),
                                {static_cast<int64_t>(m), static_cast<int64_t>(groups), static_cast<int64_t>(n)}, bf16)
                   .to(torch::kFloat32);

    double worst_abs = 0.0;
    double worst_rel = 0.0;
    double worst_cos = 1.0;
    for (size_t g = 0; g < groups; ++g) {
      auto a_g = a_deq.select(1, static_cast<int64_t>(g));
      auto w_g = w_deq.select(0, static_cast<int64_t>(g));
      auto ref_g = torch::zeros({static_cast<int64_t>(m), static_cast<int64_t>(n)}, f32);
      for (size_t b = 0; b < k / block; ++b) {
        ref_g +=
            a_g.narrow(1, static_cast<int64_t>(b * block), static_cast<int64_t>(block))
                .matmul(w_g.narrow(1, static_cast<int64_t>(b * block), static_cast<int64_t>(block)).transpose(0, 1));
      }
      auto out_g = out.select(1, static_cast<int64_t>(g));
      const float ref_max = ref_g.abs().max().item<float>();
      auto within_tol = (out_g - ref_g).abs() <= (0.02f * ref_g.abs() + 0.01f * ref_max);
      EXPECT_TRUE(within_tol.all().item<bool>()) << tag << " m=" << m << " group=" << g;
      const double abs_diff = (out_g - ref_g).abs().max().item<double>();
      worst_abs = std::max(worst_abs, abs_diff);
      if (ref_max > 0.0f) {
        worst_rel = std::max(worst_rel, abs_diff / static_cast<double>(ref_max));
      }
      const double cos =
          (out_g * ref_g).sum().item<double>() / (out_g.norm().item<double>() * ref_g.norm().item<double>() + 1e-30);
      worst_cos = std::min(worst_cos, cos);
      // The FP8 block-32 quantization itself is what limits this cosine (relative error ~7e-3
      // against the dequantized fp32 reference); the hard no-loss gate is the bit-exact
      // fused-vs-eager comparison above, which the fused path has to reproduce byte for byte.
      EXPECT_GE(cos, 0.99999) << tag << " m=" << m << " group=" << g;
    }
    GTEST_LOG_(INFO) << fmt::format("grouped wo_a fp8 bmm ({}): T={:5d} max_abs_diff={:.3e} rel={:.3e} min_cos={:.6f}",
                                    tag, m, worst_abs, worst_rel, worst_cos);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Grouped blockwise-FP8 BMM: the V4.1 loader keeps attn.wo_a quantized as
// [G, N, K] with [G, N/block, K/block] scales, so the BMM has to run G
// blockwise FP8 GEMMs out of the shared layer workspace and scatter the group
// results back into [T, G, N]. G=8 is PCP4 (attn_tp=1), G=2 is TP4 base
// (attn_tp=4); both must stay numerically equivalent to the dequantized path.
// ---------------------------------------------------------------------------
TEST(BmmFp8GroupedTest, MatchesDequantizedReference) {
  constexpr size_t kN = 1024;
  constexpr size_t kK = 4096;
  constexpr size_t kBlock = 32;
  constexpr size_t kMaxM = 2176;  // PCP4 per-rank prefill rows

  const auto& env = Singleton<Environment>::GetInstance();
  auto saved_model_config = env->GetBaseModelConfig();
  const RuntimeConfig saved_runtime_config = env->schedule_config_parser_.runtime_config_;

  QuantConfig quant_config;
  quant_config.method = QUANT_BLOCK_FP8_E4M3;
  quant_config.is_fp8_blockwise = true;
  quant_config.weight_block_size = {kBlock, kBlock};

  auto model_config = std::make_shared<BaseModelConfig>();
  model_config->weight_data_type = TYPE_BF16;
  model_config->quant = &quant_config;

  RuntimeConfig runtime_config;
  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.max_step_token_num = kMaxM;

  env->SetBaseModelConfig(model_config);
  env->schedule_config_parser_.runtime_config_ = runtime_config;

  int rank = 0;
  auto ctx = std::make_shared<Context>();
  ctx->global.reset(new GlobalContext(1, 1, 1, env));
  ctx->global->InitDistributedConfig();
  ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
  ctx->device = std::make_shared<DeviceContext>(1);
  ctx->device->ext->InitNcclParam(nccl_uid);

  const int compute_capacity = ctx->device->ext->GetComputeCapacity();
  if (compute_capacity != 90 && compute_capacity != 120) {
    env->SetBaseModelConfig(saved_model_config);
    env->schedule_config_parser_.runtime_config_ = saved_runtime_config;
    GTEST_SKIP() << "Block-32 grouped BMM requires the SM90 or SM120 DeepSeek bridge";
  }

  torch::manual_seed(0);
  // Tails 1..7 exercise the padded-row tail of the fused pre-quant; 2176 is the PCP4
  // per-rank prefill row count.
  const std::vector<size_t> rows{1, 3, 5, 7, 17, 33, 129, 513, 2176};
  CheckGroupedFp8Bmm(ctx, /*groups=*/8, kN, kK, kBlock, kMaxM, rows, "pcp4_g8");
  // G=2 is the decode-TP wo_a, which runs as one masked M-grouped DeepGEMM launch.
  CheckGroupedFp8Bmm(ctx, /*groups=*/2, kN, kK, kBlock, kMaxM, rows, "tp4_g2", /*expect_masked_grouped=*/true);
  if (compute_capacity == 90) {
    for (size_t groups : {2, 8}) {
      torch::manual_seed(0);
      CheckGroupedFp8Bmm(ctx, groups, kN, kK, kBlock, kMaxM, rows, "group_major",
                         /*expect_masked_grouped=*/true, /*group_major_output=*/true);
    }
  }

  env->SetBaseModelConfig(saved_model_config);
  env->schedule_config_parser_.runtime_config_ = saved_runtime_config;
}

// ---------------------------------------------------------------------------
// Timing probe for the grouped wo_a path (KSAN-1351): the fused pre-op + in-place
// output against the eager gather / quant / scatter path, on the real PCP4 shapes.
// Only runs with BMM_FP8_BENCH_ITERS set so the unit suite stays fast; intended for
// `nsys profile` (CUDA API / kernel counts per layer) as well as wall time.
// ---------------------------------------------------------------------------
TEST(BmmFp8GroupedTest, FusedPrequantTimingProbe) {
  const char* iters_env = std::getenv("BMM_FP8_BENCH_ITERS");
  if (iters_env == nullptr) {
    GTEST_SKIP() << "set BMM_FP8_BENCH_ITERS to run the grouped wo_a timing probe";
  }
  const int iters = std::max(1, atoi(iters_env));
  constexpr size_t kGroups = 8;  // PCP4 prefill: attn_tp = 1, 8 head groups
  constexpr size_t kN = 1024;
  constexpr size_t kK = 4096;
  constexpr size_t kBlock = 32;

  const auto& env = Singleton<Environment>::GetInstance();
  auto saved_model_config = env->GetBaseModelConfig();
  const RuntimeConfig saved_runtime_config = env->schedule_config_parser_.runtime_config_;

  QuantConfig quant_config;
  quant_config.method = QUANT_BLOCK_FP8_E4M3;
  quant_config.is_fp8_blockwise = true;
  quant_config.weight_block_size = {kBlock, kBlock};
  auto model_config = std::make_shared<BaseModelConfig>();
  model_config->weight_data_type = TYPE_BF16;
  model_config->quant = &quant_config;
  RuntimeConfig runtime_config;
  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.max_step_token_num = 8704;  // the serving max_step_tokens
  env->SetBaseModelConfig(model_config);
  env->schedule_config_parser_.runtime_config_ = runtime_config;

  auto ctx = std::make_shared<Context>();
  ctx->global.reset(new GlobalContext(1, 1, 1, env));
  ctx->global->InitDistributedConfig();
  ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
  ctx->device = std::make_shared<DeviceContext>(1);
  ctx->device->ext->InitNcclParam(nccl_uid);
  const int compute_capacity = ctx->device->ext->GetComputeCapacity();
  if (compute_capacity != 90 && compute_capacity != 120) {
    env->SetBaseModelConfig(saved_model_config);
    env->schedule_config_parser_.runtime_config_ = saved_runtime_config;
    GTEST_SKIP() << "Block-32 grouped BMM requires the SM90 or SM120 DeepSeek bridge";
  }

  auto dev = torch::Device(torch::kCUDA, 0);
  auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
  auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
  auto w =
      torch::randn({static_cast<int64_t>(kGroups), static_cast<int64_t>(kN), static_cast<int64_t>(kK)}, f32) * 0.05f;
  auto w_fp8 = w.to(torch::kFloat8_e4m3fn);
  auto w_scales =
      torch::rand({static_cast<int64_t>(kGroups), static_cast<int64_t>(kN / kBlock), static_cast<int64_t>(kK / kBlock)},
                  f32) *
      0.02f;
  Tensor weight(MemoryLocation::LOCATION_DEVICE, TYPE_FP8_E4M3, {kGroups, kN, kK});
  Tensor weight_scales(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kGroups, kN / kBlock, kK / kBlock});
  MemcpyAsync(weight.GetPtr<void>(), w_fp8.data_ptr(), weight.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
              ctx->device->GetMemoryManageStream());
  MemcpyAsync(weight_scales.GetPtr<void>(), w_scales.data_ptr(), weight_scales.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
              ctx->device->GetMemoryManageStream());
  StreamSynchronize(ctx->device->GetMemoryManageStream());
  weight.name = "wo_a.weight";
  weight.weight_scales = &weight_scales;

  auto bmm_weight = std::make_shared<BmmTestWeight<__nv_bfloat16>>(runtime_config, 0, ctx);
  bmm_weight->weights_map_[weight.name] = weight;
  auto pipeline_config = std::make_shared<PipelineConfig>();
  BufferManager buffer_mgr;
  buffer_mgr.SetRank(0);
  LayerCreationContext creation_ctx;
  creation_ctx.Init(bmm_weight, ctx, 0, *pipeline_config, runtime_config, &buffer_mgr);
  Bmm bmm(weight.name, creation_ctx, DEFAULT_LINEAR_BACKEND);
  setenv("KSANA_DISABLE_BMM_FP8_FUSION", "1", 1);
  Bmm bmm_eager(weight.name, creation_ctx, DEFAULT_LINEAR_BACKEND);
  unsetenv("KSANA_DISABLE_BMM_FP8_FUSION");

  // BMM_FP8_BENCH_ROWS / BMM_FP8_BENCH_ARMS narrow a probe run to one shape and one arm so an
  // `nsys profile` trace contains only that arm's launches.
  std::vector<size_t> rows{512, 2048, 8704};
  if (const char* rows_env = std::getenv("BMM_FP8_BENCH_ROWS"); rows_env != nullptr) {
    rows = {static_cast<size_t>(atoi(rows_env))};
  }
  const std::string arms = std::getenv("BMM_FP8_BENCH_ARMS") ? std::getenv("BMM_FP8_BENCH_ARMS") : "fused,eager";
  const bool run_fused = arms.find("fused") != std::string::npos;
  const bool run_eager = arms.find("eager") != std::string::npos;
  KLLM_LOG_INFO << fmt::format("grouped wo_a probe: iters={}, arms={}, rows={}", iters, arms, Vector2Str(rows));

  const auto time_arm = [&](Bmm& arm, const Tensor& input, Tensor& output) {
    auto* stream = ctx->device->GetPrimaryComputeStream().Get();
    cudaEvent_t start = nullptr, stop = nullptr;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, stream);
    for (int i = 0; i < iters; ++i) {
      EXPECT_TRUE(arm.Forward(input, output).OK());
    }
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return static_cast<double>(elapsed_ms) / iters;
  };

  for (size_t m : rows) {
    auto act = torch::randn({static_cast<int64_t>(m), static_cast<int64_t>(kGroups), static_cast<int64_t>(kK)}, bf16);
    Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, kGroups, kK});
    Tensor output_fused(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, kGroups, kN});
    Tensor output_eager(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, kGroups, kN});
    MemcpyAsync(input.GetPtr<void>(), act.data_ptr(), input.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                ctx->device->GetMemoryManageStream());
    StreamSynchronize(ctx->device->GetMemoryManageStream());
    // Warm up both arms (JIT + cache) before measuring.
    if (run_fused) {
      ASSERT_TRUE(bmm.Forward(input, output_fused).OK());
    }
    if (run_eager) {
      ASSERT_TRUE(bmm_eager.Forward(input, output_eager).OK());
    }
    StreamSynchronize(ctx->device->GetPrimaryComputeStream());
    const double fused_ms = run_fused ? time_arm(bmm, input, output_fused) : 0.0;
    const double eager_ms = run_eager ? time_arm(bmm_eager, input, output_eager) : 0.0;
    GTEST_LOG_(INFO) << fmt::format(
        "grouped wo_a timing (G=8, N=1024, K=4096): T={:5d} iters={} fused={:.3f} ms eager={:.3f} ms delta={:+.3f} "
        "ms ({:+.1f}%)",
        m, iters, fused_ms, eager_ms, fused_ms - eager_ms,
        eager_ms > 0.0 ? 100.0 * (fused_ms - eager_ms) / eager_ms : 0.0);
  }

  env->SetBaseModelConfig(saved_model_config);
  env->schedule_config_parser_.runtime_config_ = saved_runtime_config;
}

// ---------------------------------------------------------------------------
// Timing probe for the decode-TP wo_a (G=2): the single masked M-grouped launch against the two
// per-group (pre-quant + blockwise GEMM) pairs it replaces, measured with CUDA events on the
// model compute stream. Only runs with BMM_FP8_BENCH_ITERS set so the unit suite stays fast.
// ---------------------------------------------------------------------------
TEST(BmmFp8GroupedTest, MaskedGroupedTimingProbe) {
  const char* iters_env = std::getenv("BMM_FP8_BENCH_ITERS");
  if (iters_env == nullptr) {
    GTEST_SKIP() << "set BMM_FP8_BENCH_ITERS to run the decode-TP wo_a timing probe";
  }
  const int iters = std::max(1, atoi(iters_env));
  constexpr size_t kGroups = 2;  // PCP4 decode-TP wo_a: attn_tp = 1 / cp = 4 per-rank group count
  constexpr size_t kN = 1024;
  constexpr size_t kK = 4096;
  constexpr size_t kBlock = 32;

  const auto& env = Singleton<Environment>::GetInstance();
  auto saved_model_config = env->GetBaseModelConfig();
  const RuntimeConfig saved_runtime_config = env->schedule_config_parser_.runtime_config_;

  QuantConfig quant_config;
  quant_config.method = QUANT_BLOCK_FP8_E4M3;
  quant_config.is_fp8_blockwise = true;
  quant_config.weight_block_size = {kBlock, kBlock};
  auto model_config = std::make_shared<BaseModelConfig>();
  model_config->weight_data_type = TYPE_BF16;
  model_config->quant = &quant_config;
  RuntimeConfig runtime_config;
  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.max_step_token_num = 8704;  // the serving max_step_tokens
  env->SetBaseModelConfig(model_config);
  env->schedule_config_parser_.runtime_config_ = runtime_config;

  auto ctx = std::make_shared<Context>();
  ctx->global.reset(new GlobalContext(1, 1, 1, env));
  ctx->global->InitDistributedConfig();
  ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
  ctx->device = std::make_shared<DeviceContext>(1);
  ctx->device->ext->InitNcclParam(nccl_uid);
  const int compute_capacity = ctx->device->ext->GetComputeCapacity();
  if (compute_capacity != 90 && compute_capacity != 120) {
    env->SetBaseModelConfig(saved_model_config);
    env->schedule_config_parser_.runtime_config_ = saved_runtime_config;
    GTEST_SKIP() << "Block-32 grouped BMM requires the SM90 or SM120 DeepSeek bridge";
  }

  auto dev = torch::Device(torch::kCUDA, 0);
  auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
  auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
  auto w =
      torch::randn({static_cast<int64_t>(kGroups), static_cast<int64_t>(kN), static_cast<int64_t>(kK)}, f32) * 0.05f;
  auto w_fp8 = w.to(torch::kFloat8_e4m3fn);
  auto w_scales =
      torch::rand({static_cast<int64_t>(kGroups), static_cast<int64_t>(kN / kBlock), static_cast<int64_t>(kK / kBlock)},
                  f32) *
      0.02f;
  Tensor weight(MemoryLocation::LOCATION_DEVICE, TYPE_FP8_E4M3, {kGroups, kN, kK});
  Tensor weight_scales(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kGroups, kN / kBlock, kK / kBlock});
  MemcpyAsync(weight.GetPtr<void>(), w_fp8.data_ptr(), weight.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
              ctx->device->GetMemoryManageStream());
  MemcpyAsync(weight_scales.GetPtr<void>(), w_scales.data_ptr(), weight_scales.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
              ctx->device->GetMemoryManageStream());
  StreamSynchronize(ctx->device->GetMemoryManageStream());
  weight.name = "wo_a.decode_tp.weight";
  weight.weight_scales = &weight_scales;

  auto bmm_weight = std::make_shared<BmmTestWeight<__nv_bfloat16>>(runtime_config, 0, ctx);
  bmm_weight->weights_map_[weight.name] = weight;
  auto pipeline_config = std::make_shared<PipelineConfig>();
  BufferManager buffer_mgr;
  buffer_mgr.SetRank(0);
  LayerCreationContext creation_ctx;
  creation_ctx.Init(bmm_weight, ctx, 0, *pipeline_config, runtime_config, &buffer_mgr);

  setenv("KSANA_DISABLE_BMM_MASKED_GROUPED", "1", 1);
  Bmm bmm_per_group(weight.name, creation_ctx, DEFAULT_LINEAR_BACKEND);
  unsetenv("KSANA_DISABLE_BMM_MASKED_GROUPED");
  Bmm bmm_masked(weight.name, creation_ctx, DEFAULT_LINEAR_BACKEND);

  std::vector<size_t> rows{8, 32, 64, 128, 192, 512};
  if (const char* rows_env = std::getenv("BMM_FP8_BENCH_ROWS"); rows_env != nullptr) {
    rows = {static_cast<size_t>(atoi(rows_env))};
  }
  const std::string arms = std::getenv("BMM_FP8_BENCH_ARMS") ? std::getenv("BMM_FP8_BENCH_ARMS") : "masked,pergroup";
  const bool run_masked = arms.find("masked") != std::string::npos;
  const bool run_per_group = arms.find("pergroup") != std::string::npos;
  KLLM_LOG_INFO << fmt::format("decode-TP wo_a probe: iters={}, arms={}, rows={}", iters, arms, Vector2Str(rows));

  const auto time_arm = [&](Bmm& arm, const Tensor& input, Tensor& output) {
    auto* stream = ctx->device->GetPrimaryComputeStream().Get();
    cudaEvent_t start = nullptr, stop = nullptr;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, stream);
    for (int i = 0; i < iters; ++i) {
      EXPECT_TRUE(arm.Forward(input, output).OK());
    }
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return static_cast<double>(elapsed_ms) / iters;
  };

  for (size_t m : rows) {
    auto act = torch::randn({static_cast<int64_t>(m), static_cast<int64_t>(kGroups), static_cast<int64_t>(kK)}, bf16);
    Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, kGroups, kK});
    Tensor output_masked(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, kGroups, kN});
    Tensor output_per_group(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, kGroups, kN});
    MemcpyAsync(input.GetPtr<void>(), act.data_ptr(), input.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                ctx->device->GetMemoryManageStream());
    StreamSynchronize(ctx->device->GetMemoryManageStream());
    // Warm up both arms (JIT + cache) before measuring.
    if (run_masked) {
      ASSERT_TRUE(bmm_masked.Forward(input, output_masked).OK());
    }
    if (run_per_group) {
      ASSERT_TRUE(bmm_per_group.Forward(input, output_per_group).OK());
    }
    StreamSynchronize(ctx->device->GetPrimaryComputeStream());
    const double masked_ms = run_masked ? time_arm(bmm_masked, input, output_masked) : 0.0;
    const double per_group_ms = run_per_group ? time_arm(bmm_per_group, input, output_per_group) : 0.0;
    GTEST_LOG_(INFO) << fmt::format(
        "decode-TP wo_a timing (G=2, N=1024, K=4096): T={:5d} iters={} masked={:.4f} ms per_group={:.4f} ms "
        "delta={:+.4f} ms ({:+.1f}%)",
        m, iters, masked_ms, per_group_ms, masked_ms - per_group_ms,
        per_group_ms > 0.0 ? 100.0 * (masked_ms - per_group_ms) / per_group_ms : 0.0);
  }

  env->SetBaseModelConfig(saved_model_config);
  env->schedule_config_parser_.runtime_config_ = saved_runtime_config;
}

TEST(BmmFp8GroupedTest, GroupMajorQuantMatchesUnpackThenQuant) {
  constexpr int kWidth = 1024;
  constexpr int kCanaryBytes = 128;
  const auto bf16 = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kBFloat16);
  const auto bytes = bf16.dtype(torch::kUInt8);
  const auto floats = bf16.dtype(torch::kFloat32);
  for (const int kGroups : {2, 8}) {
    const int kK = kGroups * kWidth;
    for (int m : {1, 3, 5, 7, 129, 513, 2048, 4095, 8703}) {
      const int rows = RoundUp(m, 4);
      const int grouped_rows = RoundUp(m, 128);
      auto grouped = torch::randn({kGroups, grouped_rows, kWidth}, bf16);
      auto contiguous = torch::zeros({rows, kGroups, kWidth}, bf16);
      contiguous.narrow(0, 0, m).copy_(grouped.narrow(1, 0, m).permute({1, 0, 2}));
      auto q_storage = torch::full({rows * kK + 2 * kCanaryBytes}, 0xAB, bytes);
      auto s_storage = torch::full({rows * (kK / 32) + 64}, -123.0f, floats);
      auto* q = q_storage.data_ptr<uint8_t>() + kCanaryBytes;
      auto* s = s_storage.data_ptr<float>() + 32;
      auto ref_q = torch::empty({rows, kK}, bf16.dtype(torch::kFloat8_e4m3fn));
      auto ref_s = torch::empty({kK / 32, rows}, floats);
      llm_kernels::nvidia::InvokeBmmGroupedOutputQuantFp8E4m3(grouped.data_ptr(), q, s, m, rows, kGroups, kWidth,
                                                              grouped_rows, nullptr);
      InvokePerTokenGroupQuantFp8E4m3<__nv_bfloat16>(contiguous.data_ptr(), ref_q.data_ptr(), ref_s.data_ptr(), rows,
                                                     kK, true, nullptr, 32);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_TRUE(
          torch::equal(torch::from_blob(q, {rows, kK}, bytes), torch::from_blob(ref_q.data_ptr(), {rows, kK}, bytes)))
          << "T=" << m;
      EXPECT_TRUE(torch::equal(torch::from_blob(s, {kK / 32, rows}, floats).narrow(1, 0, m), ref_s.narrow(1, 0, m)))
          << "T=" << m;
      EXPECT_TRUE((q_storage.narrow(0, 0, kCanaryBytes) == 0xAB).all().item<bool>());
      EXPECT_TRUE((q_storage.narrow(0, kCanaryBytes + rows * kK, kCanaryBytes) == 0xAB).all().item<bool>());
      EXPECT_TRUE((s_storage.narrow(0, 0, 32) == -123.0f).all().item<bool>());
      EXPECT_TRUE((s_storage.narrow(0, 32 + rows * (kK / 32), 32) == -123.0f).all().item<bool>());
    }
  }
}

TEST(BmmFp8GroupedTest, EmptyInputShortCircuits) {
  const auto& env = Singleton<Environment>::GetInstance();
  auto saved_model_config = env->GetBaseModelConfig();
  const RuntimeConfig saved_runtime_config = env->schedule_config_parser_.runtime_config_;

  QuantConfig quant_config;
  quant_config.method = QUANT_BLOCK_FP8_E4M3;
  quant_config.is_fp8_blockwise = true;
  quant_config.weight_block_size = {32, 32};
  auto model_config = std::make_shared<BaseModelConfig>();
  model_config->weight_data_type = TYPE_BF16;
  model_config->quant = &quant_config;

  RuntimeConfig runtime_config;
  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.max_step_token_num = 64;
  env->SetBaseModelConfig(model_config);
  env->schedule_config_parser_.runtime_config_ = runtime_config;

  int rank = 0;
  auto ctx = std::make_shared<Context>();
  ctx->global.reset(new GlobalContext(1, 1, 1, env));
  ctx->global->InitDistributedConfig();
  ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
  ctx->device = std::make_shared<DeviceContext>(1);
  ctx->device->ext->InitNcclParam(nccl_uid);

  // Block-32 FP8 weights are forced onto the patched DeepGEMM bridge, which BlockwiseMatMulLayer::Init
  // requires SM90/SM120 for, so A10 (SM86) cannot even construct the layer. The empty-input short
  // circuit itself is backend-agnostic, so skip the unsupported SM (same guard as the grouped-BMM
  // probe above) instead of failing the suite.
  const int compute_capacity = ctx->device->ext->GetComputeCapacity();
  if (compute_capacity != 90 && compute_capacity != 120) {
    env->SetBaseModelConfig(saved_model_config);
    env->schedule_config_parser_.runtime_config_ = saved_runtime_config;
    GTEST_SKIP() << "Block-32 BMM requires the SM90 or SM120 DeepSeek bridge; current device is SM" << compute_capacity;
  }

  constexpr size_t kGroups = 2;
  constexpr size_t kN = 32;
  constexpr size_t kK = 64;
  Tensor weight(MemoryLocation::LOCATION_DEVICE, TYPE_FP8_E4M3, {kGroups, kN, kK});
  Tensor weight_scales(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kGroups, kN / 32, kK / 32});
  weight.weight_scales = &weight_scales;
  auto bmm_weight = std::make_shared<BmmTestWeight<__nv_bfloat16>>(runtime_config, rank, ctx);
  bmm_weight->weights_map_["wo_a.weight"] = weight;

  auto pipeline_config = std::make_shared<PipelineConfig>();
  BufferManager buffer_mgr;
  buffer_mgr.SetRank(rank);
  LayerCreationContext creation_ctx;
  creation_ctx.Init(bmm_weight, ctx, rank, *pipeline_config, runtime_config, &buffer_mgr);
  Bmm bmm("wo_a.weight", creation_ctx, DEFAULT_LINEAR_BACKEND);

  Tensor empty_input(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {0, kGroups, kK});
  Tensor empty_output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {0, kGroups, kN});
  ASSERT_TRUE(bmm.Forward(empty_input, empty_output).OK());
  EXPECT_EQ(empty_output.shape, (std::vector<size_t>{0, kGroups, kN}));
  EXPECT_EQ(empty_output.dtype, TYPE_BF16);

  env->SetBaseModelConfig(saved_model_config);
  env->schedule_config_parser_.runtime_config_ = saved_runtime_config;
}
#endif  // ENABLE_CUDA
