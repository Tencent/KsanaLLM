/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#include <gtest/gtest.h>

#include "csrc/utils/nvidia/cuda_utils.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

#include "csrc/kernels/nvidia/layernorm/layernorm.h"

namespace llm_kernels {
namespace nvidia {
namespace test {

class LlamaNvidiaLayernormTestSuit : public NvidiaTestSuitBase {
 public:
  void SetUp() override { NvidiaTestSuitBase::SetUp(); }

  void TearDown() override { NvidiaTestSuitBase::TearDown(); }

 protected:
  using NvidiaTestSuitBase::stream;
  const std::vector<std::pair<int, int>> m_n_pairs = {{1, 2048}, {2, 4096}, {64000, 8}};

  // Host fp32 reference for LayerNorm (mean-subtracting, with bias) and RMSNorm, replacing the torch
  // references. Both mirror the torch expressions they replace: statistics in float32 with a single
  // rounding to T for LayerNorm, and for RMSNorm an extra rounding of the normalized value back to T
  // before applying gamma, as `weight * hidden_states.to(input_dtype)` does.
  template <typename T>
  void FillLayerNormRefs(BufferMeta& input_meta, BufferMeta& weight_meta, BufferMeta& bias_meta,
                         BufferMeta& layernorm_ref_meta, BufferMeta& rmsnorm_ref_meta, const size_t m, const size_t n,
                         const float layernorm_eps) {
    BufferMeta input_host = CopyToHost<T>(input_meta);
    BufferMeta weight_host = CopyToHost<T>(weight_meta);
    BufferMeta bias_host = CopyToHost<T>(bias_meta);
    const T* h_input = reinterpret_cast<const T*>(input_host.data_ptr);
    const T* h_weight = reinterpret_cast<const T*>(weight_host.data_ptr);
    const T* h_bias = reinterpret_cast<const T*>(bias_host.data_ptr);
    T* h_layernorm_ref = reinterpret_cast<T*>(layernorm_ref_meta.data_ptr);
    T* h_rmsnorm_ref = reinterpret_cast<T*>(rmsnorm_ref_meta.data_ptr);

    std::vector<float> row(n);
    for (size_t r = 0; r < m; ++r) {
      const T* h_row = h_input + r * n;
      float sum = 0.0f;
      float sum_sq = 0.0f;
      for (size_t c = 0; c < n; ++c) {
        row[c] = static_cast<float>(h_row[c]);
        sum += row[c];
        sum_sq += row[c] * row[c];
      }
      const float mean = sum / static_cast<float>(n);
      float var = 0.0f;
      for (size_t c = 0; c < n; ++c) {
        const float diff = row[c] - mean;
        var += diff * diff;
      }
      const float rstd = rsqrtf(var / static_cast<float>(n) + layernorm_eps);
      const float rms_rstd = rsqrtf(sum_sq / static_cast<float>(n) + layernorm_eps);
      for (size_t c = 0; c < n; ++c) {
        h_layernorm_ref[r * n + c] =
            static_cast<T>((row[c] - mean) * rstd * static_cast<float>(h_weight[c]) + static_cast<float>(h_bias[c]));
        const T normed = static_cast<T>(row[c] * rms_rstd);
        h_rmsnorm_ref[r * n + c] = static_cast<T>(static_cast<float>(h_weight[c]) * static_cast<float>(normed));
      }
    }
    DeleteBuffer(bias_host);
    DeleteBuffer(weight_host);
    DeleteBuffer(input_host);
  }

  // Host reference for the 3D / fused-QKV RMSNorm kernels: rows whose mask entry is 0 (and every row
  // outside the normalized window) keep the in-place input, the rest are normalized with gamma.
  template <typename T>
  void FillRmsNormRowsRef(BufferMeta& input_meta, BufferMeta& weight_meta, BufferMeta& ref_meta, const size_t tokens,
                          const size_t rows, const size_t n, const size_t normalized_rows,
                          const std::vector<int64_t>& h_mask, const float layernorm_eps) {
    BufferMeta input_host = CopyToHost<T>(input_meta);
    BufferMeta weight_host = CopyToHost<T>(weight_meta);
    const T* h_input = reinterpret_cast<const T*>(input_host.data_ptr);
    const T* h_weight = reinterpret_cast<const T*>(weight_host.data_ptr);
    T* h_ref = reinterpret_cast<T*>(ref_meta.data_ptr);
    for (size_t t = 0; t < tokens; ++t) {
      const bool masked = h_mask[t] == 0;
      for (size_t r = 0; r < rows; ++r) {
        const T* h_row = h_input + (t * rows + r) * n;
        T* h_out_row = h_ref + (t * rows + r) * n;
        if (masked || r >= normalized_rows) {
          for (size_t c = 0; c < n; ++c) {
            h_out_row[c] = h_row[c];
          }
          continue;
        }
        float sum_sq = 0.0f;
        for (size_t c = 0; c < n; ++c) {
          const float val = static_cast<float>(h_row[c]);
          sum_sq += val * val;
        }
        const float rstd = rsqrtf(sum_sq / static_cast<float>(n) + layernorm_eps);
        for (size_t c = 0; c < n; ++c) {
          // `weight * hidden_states.to(input_dtype)`: the normalized value is rounded to T first.
          const T normed = static_cast<T>(static_cast<float>(h_row[c]) * rstd);
          h_out_row[c] = static_cast<T>(static_cast<float>(h_weight[c]) * static_cast<float>(normed));
        }
      }
    }
    DeleteBuffer(weight_host);
    DeleteBuffer(input_host);
  }

  template <typename T>
  void TestLayerNorm(const size_t m, const size_t n) {
    std::string type_str = "float";
    if (std::is_same<T, half>::value) {
      type_str = "half";
    } else if (std::is_same<T, __nv_bfloat16>::value) {
      type_str = "bfloat16";
    }

    BufferMeta input_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, {m, n},
                                            /*is_random_init*/ true);
    BufferMeta weight_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, {n},
                                             /*is_random_init*/ true);
    BufferMeta bias_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, {n},
                                           /*is_random_init*/ true);
    BufferMeta layernorm_output_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, {m, n},
                                                       /*is_random_init*/ false);
    BufferMeta rmsnorm_output_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, {m, n},
                                                     /*is_random_init*/ false);
    BufferMeta layernorm_output_ref_meta = CreateBuffer<T>(MemoryType::MEMORY_CPU, {m, n},
                                                           /*is_random_init*/ false);
    BufferMeta rmsnorm_output_ref_meta = CreateBuffer<T>(MemoryType::MEMORY_CPU, {m, n},
                                                         /*is_random_init*/ false);
    float layernorm_eps = 1e-6;

    FillLayerNormRefs<T>(input_meta, weight_meta, bias_meta, layernorm_output_ref_meta, rmsnorm_output_ref_meta, m, n,
                         layernorm_eps);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaDeviceSynchronize());

    InvokeLayerNorm<T>(reinterpret_cast<T*>(layernorm_output_meta.data_ptr),
                       reinterpret_cast<const T*>(input_meta.data_ptr),
                       reinterpret_cast<const T*>(weight_meta.data_ptr), reinterpret_cast<const T*>(bias_meta.data_ptr),
                       layernorm_eps, m, n, stream);
    // compute rmsnorm if bias is none
    InvokeRMSNorm<T>(reinterpret_cast<T*>(rmsnorm_output_meta.data_ptr), reinterpret_cast<T*>(input_meta.data_ptr),
                     reinterpret_cast<T*>(weight_meta.data_ptr), layernorm_eps, m, n, stream);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaDeviceSynchronize());
    float tolerance = 1e-5f;
    if (std::is_same<T, half>::value) {
      tolerance = 1e-3f;
    }
    EXPECT_TRUE(CheckResult<T>("layernorm_" + type_str + "_m_" + std::to_string(m) + "_n_" + std::to_string(n),
                               layernorm_output_ref_meta, layernorm_output_meta, tolerance, tolerance));
    EXPECT_TRUE(CheckResult<T>("rmsnorm_" + type_str + "_m_" + std::to_string(m) + "_n_" + std::to_string(n),
                               rmsnorm_output_ref_meta, rmsnorm_output_meta, tolerance, tolerance));

    auto cuda_run = [&]() {
      InvokeLayerNorm<T>(reinterpret_cast<T*>(layernorm_output_meta.data_ptr),
                         reinterpret_cast<const T*>(input_meta.data_ptr),
                         reinterpret_cast<const T*>(weight_meta.data_ptr),
                         reinterpret_cast<const T*>(bias_meta.data_ptr), layernorm_eps, m, n, stream);
    };
    float milliseconds = MeasureCudaExecutionTime(cuda_run, stream, 10, 100);
    auto cuda_run_rmsnorm = [&]() {
      InvokeRMSNorm<T>(reinterpret_cast<T*>(rmsnorm_output_meta.data_ptr), reinterpret_cast<T*>(input_meta.data_ptr),
                       reinterpret_cast<T*>(weight_meta.data_ptr), layernorm_eps, m, n, stream);
    };
    float milliseconds_rmsnorm = MeasureCudaExecutionTime(cuda_run_rmsnorm, stream, 10, 100);
    std::cout << std::left << type_str << " m=" << std::setw(6) << m << " n=" << std::setw(6) << n
              << " execution 1 times : "
              << "layernorm " << std::setw(10) << milliseconds << " ms "
              << "| rmsnorm " << milliseconds_rmsnorm << " ms" << std::endl;
    DeleteBuffer(rmsnorm_output_ref_meta);
    DeleteBuffer(layernorm_output_ref_meta);
    DeleteBuffer(rmsnorm_output_meta);
    DeleteBuffer(layernorm_output_meta);
    DeleteBuffer(bias_meta);
    DeleteBuffer(weight_meta);
    DeleteBuffer(input_meta);
  }

  template <typename T>
  void TestLayerNorm3D(const size_t l, const size_t m, const size_t n) {
    std::string type_str = "float";
    if (std::is_same<T, half>::value) {
      type_str = "half";
    } else if (std::is_same<T, __nv_bfloat16>::value) {
      type_str = "bfloat16";
    }

    BufferMeta input_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, {l, m, n},
                                            /*is_random_init*/ true);
    BufferMeta weight_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, {n},
                                             /*is_random_init*/ true);
    BufferMeta rmsnorm_3d_output_ref_meta = CreateBuffer<T>(MemoryType::MEMORY_CPU, {l, m, n},
                                                            /*is_random_init*/ false);
    BufferMeta d_mask = CreateBuffer<int64_t>(MemoryType::MEMORY_GPU, {l}, /*is_random_init*/ false);
    std::vector<int64_t> h_mask(l, 1);
    std::fill(h_mask.begin(), h_mask.begin() + 2, 0);
    cudaMemcpy(d_mask.data_ptr, h_mask.data(), l * sizeof(int64_t), cudaMemcpyHostToDevice);

    float layernorm_eps = 1e-6;

    FillRmsNormRowsRef<T>(input_meta, weight_meta, rmsnorm_3d_output_ref_meta, l, m, n, /*normalized_rows=*/2, h_mask,
                          layernorm_eps);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaDeviceSynchronize());

    // compute 3d rmsnorm
    InvokeRmsNorm3D<T>(reinterpret_cast<T*>(input_meta.data_ptr), reinterpret_cast<const T*>(input_meta.data_ptr),
                       reinterpret_cast<const T*>(weight_meta.data_ptr), layernorm_eps, l, m, n, 0, 2,
                       reinterpret_cast<int64_t*>(d_mask.data_ptr), stream);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaDeviceSynchronize());

    EXPECT_TRUE(CheckResult<T>(
        "rmsnorm_3d_" + type_str + "_l_" + std::to_string(l) + "_m_" + std::to_string(m) + "_n_" + std::to_string(n),
        rmsnorm_3d_output_ref_meta, input_meta, 1e-3f, 1e-3f));

    auto cuda_run_3d = [&]() {
      InvokeRmsNorm3D<T>(reinterpret_cast<T*>(input_meta.data_ptr), reinterpret_cast<const T*>(input_meta.data_ptr),
                         reinterpret_cast<const T*>(weight_meta.data_ptr), layernorm_eps, l, m, n, 0, 2,
                         reinterpret_cast<int64_t*>(d_mask.data_ptr), stream);
    };
    float milliseconds = MeasureCudaExecutionTime(cuda_run_3d, stream, 10, 100);
    std::cout << std::left << type_str << " l=" << std::setw(6) << l << " m=" << std::setw(6) << m
              << " n=" << std::setw(6) << n << " execution 1 times : "
              << "rmsnorm_3d " << std::setw(10) << milliseconds << " ms" << std::endl;
    DeleteBuffer(rmsnorm_3d_output_ref_meta);
    DeleteBuffer(d_mask);
    DeleteBuffer(weight_meta);
    DeleteBuffer(input_meta);
  }

  template <typename T>
  void TestLayerNormFusedQKV(const size_t l, const size_t num_heads, const size_t num_kv_heads, const size_t n) {
    std::string type_str = "float";
    if (std::is_same<T, half>::value) {
      type_str = "half";
    } else if (std::is_same<T, __nv_bfloat16>::value) {
      type_str = "bfloat16";
    }

    BufferMeta input_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, {l, num_heads + 2 * num_kv_heads, n},
                                            /*is_random_init*/ true);
    BufferMeta weight_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, {n},
                                             /*is_random_init*/ true);
    BufferMeta rmsnorm_fused_qkv_output_ref_meta =
        CreateBuffer<T>(MemoryType::MEMORY_CPU, {l, num_heads + 2 * num_kv_heads, n},
                        /*is_random_init*/ false);
    BufferMeta d_mask = CreateBuffer<int64_t>(MemoryType::MEMORY_GPU, {l}, /*is_random_init*/ false);
    std::vector<int64_t> h_mask(l, 1);
    std::fill(h_mask.begin(), h_mask.begin() + 2, 0);
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(d_mask.data_ptr, h_mask.data(), l * sizeof(int64_t), cudaMemcpyHostToDevice));

    float layernorm_eps = 1e-6;

    // The launch covers num_heads + num_kv_heads columns, all of them using the same weight here.
    FillRmsNormRowsRef<T>(input_meta, weight_meta, rmsnorm_fused_qkv_output_ref_meta, l, num_heads + 2 * num_kv_heads,
                          n, num_heads + num_kv_heads, h_mask, layernorm_eps);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaDeviceSynchronize());

    // compute rmsnorm fused qkv
    InvokeFusedQKVRmsNorm<T>(reinterpret_cast<T*>(input_meta.data_ptr), reinterpret_cast<const T*>(input_meta.data_ptr),
                             reinterpret_cast<const T*>(weight_meta.data_ptr),
                             reinterpret_cast<const T*>(weight_meta.data_ptr), layernorm_eps, l, num_heads,
                             num_kv_heads, n, reinterpret_cast<int64_t*>(d_mask.data_ptr), stream);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaDeviceSynchronize());

    std::string check_msg_str = "rmsnorm_3d_" + type_str + "_l_" + std::to_string(l) + "_m_" +
                                std::to_string(num_heads + 2 * num_kv_heads) + "_n_" + std::to_string(n);
    EXPECT_TRUE(CheckResult<T>(check_msg_str, rmsnorm_fused_qkv_output_ref_meta, input_meta, 1e-3f, 1e-3f));

    auto cuda_run = [&]() {
      InvokeFusedQKVRmsNorm<T>(
          reinterpret_cast<T*>(input_meta.data_ptr), reinterpret_cast<const T*>(input_meta.data_ptr),
          reinterpret_cast<const T*>(weight_meta.data_ptr), reinterpret_cast<const T*>(weight_meta.data_ptr),
          layernorm_eps, l, num_heads, num_kv_heads, n, reinterpret_cast<int64_t*>(d_mask.data_ptr), stream);
    };
    float milliseconds = MeasureCudaExecutionTime(cuda_run, stream, 10, 100);
    std::cout << std::left << type_str << " l=" << std::setw(6) << l << " m=" << std::setw(6)
              << num_heads + 2 * num_kv_heads << " n=" << std::setw(6) << n << " execution 1 times : "
              << "rmsnorm_fused_qkv " << std::setw(10) << milliseconds << " ms" << std::endl;
    DeleteBuffer(rmsnorm_fused_qkv_output_ref_meta);
    DeleteBuffer(d_mask);
    DeleteBuffer(weight_meta);
    DeleteBuffer(input_meta);
  }

  // Fused add + layernorm (mean-subtracting), in-place:
  //   residual[i] += input[i]; input[i] = layernorm(input + residual) * gamma[i]
  // Verified against a host fp32 reference (no python dependency), covering both
  // the normed output and the in-place residual update.
  template <typename T>
  void TestFusedAddLayerNorm(const size_t m, const size_t n) {
    std::string type_str = "half";
    if (std::is_same<T, __nv_bfloat16>::value) {
      type_str = "bfloat16";
    }
    const float norm_eps = 1e-6f;

    BufferMeta input_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, {m, n},
                                            /*is_random_init*/ true);
    BufferMeta residual_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, {m, n},
                                               /*is_random_init*/ true);
    BufferMeta weight_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, {n},
                                             /*is_random_init*/ true);
    BufferMeta normed_ref_meta = CreateBuffer<T>(MemoryType::MEMORY_CPU, {m, n},
                                                  /*is_random_init*/ false);
    BufferMeta residual_ref_meta = CreateBuffer<T>(MemoryType::MEMORY_CPU, {m, n},
                                                   /*is_random_init*/ false);

    BufferMeta input_host = CopyToHost<T>(input_meta);
    BufferMeta residual_host = CopyToHost<T>(residual_meta);
    BufferMeta weight_host = CopyToHost<T>(weight_meta);
    const T* h_input = reinterpret_cast<const T*>(input_host.data_ptr);
    const T* h_residual = reinterpret_cast<const T*>(residual_host.data_ptr);
    const T* h_weight = reinterpret_cast<const T*>(weight_host.data_ptr);
    T* h_normed_ref = reinterpret_cast<T*>(normed_ref_meta.data_ptr);
    T* h_residual_ref = reinterpret_cast<T*>(residual_ref_meta.data_ptr);

    for (size_t r = 0; r < m; ++r) {
      float mean = 0.0f;
      for (size_t c = 0; c < n; ++c) {
        const float sum = static_cast<float>(h_input[r * n + c]) + static_cast<float>(h_residual[r * n + c]);
        h_residual_ref[r * n + c] = static_cast<T>(sum);
        mean += sum;
      }
      mean /= static_cast<float>(n);
      float var = 0.0f;
      for (size_t c = 0; c < n; ++c) {
        const float sum = static_cast<float>(h_residual_ref[r * n + c]);
        var += (sum - mean) * (sum - mean);
      }
      var /= static_cast<float>(n);
      const float rstd = rsqrtf(var + norm_eps);
      for (size_t c = 0; c < n; ++c) {
        const float sum = static_cast<float>(h_residual_ref[r * n + c]);
        h_normed_ref[r * n + c] = static_cast<T>((sum - mean) * rstd * static_cast<float>(h_weight[c]));
      }
    }

    InvokeFusedAddLayerNorm<T>(input_meta.data_ptr, residual_meta.data_ptr, weight_meta.data_ptr, norm_eps,
                               static_cast<int32_t>(m), static_cast<int32_t>(n), stream);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaDeviceSynchronize());

    const std::string shape_str = "_m_" + std::to_string(m) + "_n_" + std::to_string(n);
    EXPECT_TRUE(CheckResult<T>("fused_add_layernorm_normed_" + type_str + shape_str, input_meta, normed_ref_meta, 1e-3f,
                               1e-3f));
    EXPECT_TRUE(CheckResult<T>("fused_add_layernorm_residual_" + type_str + shape_str, residual_meta,
                               residual_ref_meta, 1e-3f, 1e-3f));

    auto cuda_run = [&]() {
      InvokeFusedAddLayerNorm<T>(input_meta.data_ptr, residual_meta.data_ptr, weight_meta.data_ptr, norm_eps,
                                 static_cast<int32_t>(m), static_cast<int32_t>(n), stream);
    };
    float milliseconds = MeasureCudaExecutionTime(cuda_run, stream, 10, 100);
    std::cout << std::left << "Fused Add LayerNorm " << type_str << " m=" << std::setw(6) << m << " n=" << std::setw(6)
              << n << " execution 1 times " << std::setw(10) << milliseconds << " ms" << std::endl;

    DeleteBuffer(normed_ref_meta);
    DeleteBuffer(residual_ref_meta);
    DeleteBuffer(weight_host);
    DeleteBuffer(residual_host);
    DeleteBuffer(input_host);
    DeleteBuffer(weight_meta);
    DeleteBuffer(residual_meta);
    DeleteBuffer(input_meta);
  }
};

TEST_F(LlamaNvidiaLayernormTestSuit, DISABLED_InvokeFusedQKVRmsNormFloatPerfTest) {
  using T = float;
  auto s = this->stream;
  const float layernorm_eps = 1e-6f;
  const std::vector<std::tuple<int, int, int, int>> shapes = {
      {32, 5, 10, 32}, {64, 5, 10, 64}, {128, 8, 8, 128}, {256, 8, 8, 128}};

  for (const auto& shp : shapes) {
    const int l = std::get<0>(shp);
    const int num_heads = std::get<1>(shp);
    const int num_kv_heads = std::get<2>(shp);
    const int head_size = std::get<3>(shp);
    std::vector<size_t> input_shape_float = {static_cast<size_t>(l), static_cast<size_t>(num_heads + 2 * num_kv_heads),
                                             static_cast<size_t>(head_size)};
    BufferMeta input_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, input_shape_float, true);
    std::vector<size_t> weight_shape_float = {static_cast<size_t>(head_size)};
    BufferMeta weight_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, weight_shape_float, true);
    std::vector<size_t> mask_shape_float = {static_cast<size_t>(l)};
    BufferMeta mask_meta = CreateBuffer<int64_t>(MemoryType::MEMORY_GPU, mask_shape_float, false);
    std::vector<int64_t> h_mask(l, 1);
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(mask_meta.data_ptr, h_mask.data(), l * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(s));

    auto run = [&]() {
      InvokeFusedQKVRmsNorm<T>(
          reinterpret_cast<T*>(input_meta.data_ptr), reinterpret_cast<const T*>(input_meta.data_ptr),
          reinterpret_cast<const T*>(weight_meta.data_ptr), reinterpret_cast<const T*>(weight_meta.data_ptr),
          layernorm_eps, l, num_heads, num_kv_heads, head_size, reinterpret_cast<int64_t*>(mask_meta.data_ptr), s);
    };
    float ms = MeasureCudaExecutionTime(run, s, 10, 200);
    std::cout << "[InvokeFusedQKVRmsNorm][float] l=" << l << " heads=" << num_heads << "+2*" << num_kv_heads
              << " n=" << head_size << " time=" << ms << " ms" << std::endl;

    DeleteBuffer(mask_meta);
    DeleteBuffer(weight_meta);
    DeleteBuffer(input_meta);
  }
}

TEST_F(LlamaNvidiaLayernormTestSuit, DISABLED_InvokeFusedQKVRmsNormHalfPerfTest) {
  using T = half;
  auto s = this->stream;
  const float layernorm_eps = 1e-6f;
  const std::vector<std::tuple<int, int, int, int>> shapes = {
      {32, 5, 10, 32}, {64, 5, 10, 64}, {128, 8, 8, 128}, {256, 8, 8, 128}};

  for (const auto& shp : shapes) {
    const int l = std::get<0>(shp);
    const int num_heads = std::get<1>(shp);
    const int num_kv_heads = std::get<2>(shp);
    const int head_size = std::get<3>(shp);
    std::vector<size_t> input_shape_half = {static_cast<size_t>(l), static_cast<size_t>(num_heads + 2 * num_kv_heads),
                                            static_cast<size_t>(head_size)};
    BufferMeta input_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, input_shape_half, true);
    std::vector<size_t> weight_shape_half = {static_cast<size_t>(head_size)};
    BufferMeta weight_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, weight_shape_half, true);
    std::vector<size_t> mask_shape_half = {static_cast<size_t>(l)};
    BufferMeta mask_meta = CreateBuffer<int64_t>(MemoryType::MEMORY_GPU, mask_shape_half, false);
    std::vector<int64_t> h_mask(l, 1);
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(mask_meta.data_ptr, h_mask.data(), l * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(s));

    auto run = [&]() {
      InvokeFusedQKVRmsNorm<T>(
          reinterpret_cast<T*>(input_meta.data_ptr), reinterpret_cast<const T*>(input_meta.data_ptr),
          reinterpret_cast<const T*>(weight_meta.data_ptr), reinterpret_cast<const T*>(weight_meta.data_ptr),
          layernorm_eps, l, num_heads, num_kv_heads, head_size, reinterpret_cast<int64_t*>(mask_meta.data_ptr), s);
    };
    float ms = MeasureCudaExecutionTime(run, s, 10, 200);
    std::cout << "[InvokeFusedQKVRmsNorm][half] l=" << l << " heads=" << num_heads << "+2*" << num_kv_heads
              << " n=" << head_size << " time=" << ms << " ms" << std::endl;

    DeleteBuffer(mask_meta);
    DeleteBuffer(weight_meta);
    DeleteBuffer(input_meta);
  }
}

TEST_F(LlamaNvidiaLayernormTestSuit, DISABLED_InvokeFusedQKVRmsNormBf16PerfTest) {
  using T = __nv_bfloat16;
  auto s = this->stream;
  const float layernorm_eps = 1e-6f;
  const std::vector<std::tuple<int, int, int, int>> shapes = {
      {32, 5, 10, 32}, {64, 5, 10, 64}, {128, 8, 8, 128}, {256, 8, 8, 128}};

  for (const auto& shp : shapes) {
    const int l = std::get<0>(shp);
    const int num_heads = std::get<1>(shp);
    const int num_kv_heads = std::get<2>(shp);
    const int head_size = std::get<3>(shp);
    std::vector<size_t> input_shape_bf16 = {static_cast<size_t>(l), static_cast<size_t>(num_heads + 2 * num_kv_heads),
                                            static_cast<size_t>(head_size)};
    BufferMeta input_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, input_shape_bf16, true);
    std::vector<size_t> weight_shape_bf16 = {static_cast<size_t>(head_size)};
    BufferMeta weight_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, weight_shape_bf16, true);
    std::vector<size_t> mask_shape_bf16 = {static_cast<size_t>(l)};
    BufferMeta mask_meta = CreateBuffer<int64_t>(MemoryType::MEMORY_GPU, mask_shape_bf16, false);
    std::vector<int64_t> h_mask(l, 1);
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(mask_meta.data_ptr, h_mask.data(), l * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(s));

    auto run = [&]() {
      InvokeFusedQKVRmsNorm<T>(
          reinterpret_cast<T*>(input_meta.data_ptr), reinterpret_cast<const T*>(input_meta.data_ptr),
          reinterpret_cast<const T*>(weight_meta.data_ptr), reinterpret_cast<const T*>(weight_meta.data_ptr),
          layernorm_eps, l, num_heads, num_kv_heads, head_size, reinterpret_cast<int64_t*>(mask_meta.data_ptr), s);
    };
    float ms = MeasureCudaExecutionTime(run, s, 10, 200);
    std::cout << "[InvokeFusedQKVRmsNorm][bf16] l=" << l << " heads=" << num_heads << "+2*" << num_kv_heads
              << " n=" << head_size << " time=" << ms << " ms" << std::endl;

    DeleteBuffer(mask_meta);
    DeleteBuffer(weight_meta);
    DeleteBuffer(input_meta);
  }
}

TEST_F(LlamaNvidiaLayernormTestSuit, HalfLayernormCommonTest) {
  for (const auto& m_n_pair : m_n_pairs) {
    TestLayerNorm<half>(static_cast<size_t>(m_n_pair.first), static_cast<size_t>(m_n_pair.second));
  }
}

TEST_F(LlamaNvidiaLayernormTestSuit, FloatLayernormCommonTest) {
  for (const auto& m_n_pair : m_n_pairs) {
    TestLayerNorm<float>(static_cast<size_t>(m_n_pair.first), static_cast<size_t>(m_n_pair.second));
  }
}

TEST_F(LlamaNvidiaLayernormTestSuit, Bf16LayernormCommonTest) {
  for (const auto& m_n_pair : m_n_pairs) {
    TestLayerNorm<__nv_bfloat16>(static_cast<size_t>(m_n_pair.first), static_cast<size_t>(m_n_pair.second));
  }
}

TEST_F(LlamaNvidiaLayernormTestSuit, HalfLayernorm3DTest) { TestLayerNorm3D<half>(5, 5, 6); }

TEST_F(LlamaNvidiaLayernormTestSuit, FloatLayernorm3DTest) { TestLayerNorm3D<float>(5, 5, 6); }

TEST_F(LlamaNvidiaLayernormTestSuit, Bf16Layernorm3DTest) { TestLayerNorm3D<__nv_bfloat16>(5, 5, 6); }

TEST_F(LlamaNvidiaLayernormTestSuit, HalfLayernormFusedQKVTest) {
  TestLayerNormFusedQKV<half>(5, 2, 2, 6);
  TestLayerNormFusedQKV<half>(10, 2, 2, 6);
}

TEST_F(LlamaNvidiaLayernormTestSuit, FloatLayernormFusedQKVTest) {
  TestLayerNormFusedQKV<float>(5, 2, 2, 6);
  TestLayerNormFusedQKV<float>(10, 2, 2, 6);
}

TEST_F(LlamaNvidiaLayernormTestSuit, Bf16LayernormFusedQKVTest) {
  TestLayerNormFusedQKV<__nv_bfloat16>(5, 2, 2, 6);
  TestLayerNormFusedQKV<__nv_bfloat16>(10, 2, 2, 6);
}

// Correctness of the fused add-layernorm kernel: FP16 only, host fp32 reference.
TEST_F(LlamaNvidiaLayernormTestSuit, HalfFusedAddLayerNormCommonTest) {
  for (const auto& m_n_pair : m_n_pairs) {
    TestFusedAddLayerNorm<half>(static_cast<size_t>(m_n_pair.first), static_cast<size_t>(m_n_pair.second));
  }
}

// Unsupported configs (fp32 / odd hidden size) must fail fast instead of
// silently falling into the per-channel-beta kernel.
TEST_F(LlamaNvidiaLayernormTestSuit, FusedAddLayerNormUnsupportedConfigTest) {
  BufferMeta input_meta = CreateBuffer<float>(MemoryType::MEMORY_GPU, {2, 8},
                                              /*is_random_init*/ true);
  BufferMeta residual_meta = CreateBuffer<float>(MemoryType::MEMORY_GPU, {2, 8},
                                                 /*is_random_init*/ true);
  BufferMeta weight_meta = CreateBuffer<float>(MemoryType::MEMORY_GPU, {8},
                                               /*is_random_init*/ true);
  // fp32 is not supported by the fused kernel.
  EXPECT_ANY_THROW(InvokeFusedAddLayerNorm<float>(input_meta.data_ptr, residual_meta.data_ptr, weight_meta.data_ptr,
                                                  1e-6f, 2, 8, stream));

  BufferMeta half_input_meta = CreateBuffer<half>(MemoryType::MEMORY_GPU, {2, 7},
                                                  /*is_random_init*/ true);
  BufferMeta half_residual_meta = CreateBuffer<half>(MemoryType::MEMORY_GPU, {2, 7},
                                                     /*is_random_init*/ true);
  BufferMeta half_weight_meta = CreateBuffer<half>(MemoryType::MEMORY_GPU, {7},
                                                   /*is_random_init*/ true);
  // Odd hidden size is not supported by the fused kernel.
  EXPECT_ANY_THROW(InvokeFusedAddLayerNorm<half>(half_input_meta.data_ptr, half_residual_meta.data_ptr,
                                                 half_weight_meta.data_ptr, 1e-6f, 2, 7, stream));

  DeleteBuffer(half_weight_meta);
  DeleteBuffer(half_residual_meta);
  DeleteBuffer(half_input_meta);
  DeleteBuffer(weight_meta);
  DeleteBuffer(residual_meta);
  DeleteBuffer(input_meta);
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
