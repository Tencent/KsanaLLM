/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "torch_op/vision_op.h"

#ifdef ENABLE_CUDA
#  include <ATen/ATen.h>
#  include <ATen/cuda/CUDAContext.h>
#  include <c10/cuda/CUDAGuard.h>
#  include <torch/csrc/utils/pybind.h>

#  include <limits>

#  include "kernels/nvidia/vision_kernel_wrapper.h"
#  include "pybind11/pybind11.h"

// DeepSeek V4.1 视觉算子的 Python/Torch 入口。
// 本层负责 at::Tensor 的设备、dtype、连续性、形状和索引范围校验，并处理设备 guard、
// 输出分配、当前 stream/cublas handle 与 pinned descriptor 上传；底层 InvokeVision*
// 只做最小安全校验。当前仅支持 V4.1 视觉布局（dim=1024、P14 patch、每头 64 维 RoPE），
// 其它模型需要新增 kernel 或参数化后再扩展。
namespace ksana_llm {
namespace {

void CheckTensor(const at::Tensor& value, at::ScalarType dtype, const char* name) {
  TORCH_CHECK(value.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(value.scalar_type() == dtype, name, " has an invalid dtype");
  TORCH_CHECK(value.is_contiguous(), name, " must be contiguous");
}

void CheckMatrix(const at::Tensor& input) {
  CheckTensor(input, at::kBFloat16, "input");
  TORCH_CHECK(input.dim() == 2, "input must be a matrix");
  TORCH_CHECK(input.size(0) <= std::numeric_limits<int>::max() && input.size(1) <= std::numeric_limits<int>::max() &&
                  input.numel() <= std::numeric_limits<int>::max(),
              "input exceeds kernel indexing limits");
}

at::Tensor RmsNorm(const at::Tensor& input, const at::Tensor& weight) {
  CheckMatrix(input);
  CheckTensor(weight, at::kFloat, "weight");
  TORCH_CHECK(input.size(1) == 1024 && weight.dim() == 1 && weight.size(0) == 1024,
              "RMSNorm requires input [rows, 1024] and weight [1024]");
  TORCH_CHECK(weight.device() == input.device(), "weight and input must use the same device");
  const c10::cuda::CUDAGuard guard(input.device());
  auto output = at::empty_like(input);
  InvokeVisionRmsNormBF16FP32Weight(input.data_ptr(), weight.data_ptr<float>(), output.data_ptr(), input.size(0),
                                    input.size(1), at::cuda::getCurrentCUDAStream());
  return output;
}

at::Tensor SwiGLU(const at::Tensor& input) {
  CheckMatrix(input);
  TORCH_CHECK(input.size(1) > 0 && input.size(1) % 16 == 0, "SwiGLU requires width divisible by 16");
  const c10::cuda::CUDAGuard guard(input.device());
  auto output = at::empty({input.size(0), input.size(1) / 2}, input.options());
  InvokeVisionSwiGLU(input.data_ptr(), output.data_ptr(), input.size(0), input.size(1) / 2,
                     at::cuda::getCurrentCUDAStream());
  return output;
}

pybind11::tuple QkvRope(const at::Tensor& input, const at::Tensor& cos, const at::Tensor& sin, int heads) {
  CheckMatrix(input);
  CheckTensor(cos, at::kFloat, "cos");
  CheckTensor(sin, at::kFloat, "sin");
  TORCH_CHECK(heads > 0 && heads <= std::numeric_limits<int>::max() / 192 && input.size(1) == heads * 192,
              "QKV requires input [rows, 3 * heads * 64]");
  TORCH_CHECK(cos.dim() == 2 && cos.size(0) == input.size(0) && cos.size(1) == 32 && sin.sizes() == cos.sizes(),
              "cos and sin must have shape [rows, 32]");
  TORCH_CHECK(cos.device() == input.device() && sin.device() == input.device(),
              "RoPE tensors must use the same device");
  const c10::cuda::CUDAGuard guard(input.device());
  auto output = at::empty({3, input.size(0), heads, 64}, input.options());
  if (heads == 16) {
    InvokeVisionQkvRope(input.data_ptr(), cos.data_ptr<float>(), sin.data_ptr<float>(), output.data_ptr(),
                        input.size(0), at::cuda::getCurrentCUDAStream());
  } else {
    InvokeVisionQkvRopeHeads(input.data_ptr(), cos.data_ptr<float>(), sin.data_ptr<float>(), output.data_ptr(),
                             input.size(0), heads, at::cuda::getCurrentCUDAStream());
  }
  return pybind11::make_tuple(output.select(0, 0), output.select(0, 1), output.select(0, 2));
}

at::Tensor LinearFP32(const at::Tensor& input, const at::Tensor& weight) {
  CheckMatrix(input);
  CheckMatrix(weight);
  TORCH_CHECK(weight.device() == input.device(), "weight and input must use the same device");
  TORCH_CHECK(weight.size(0) > 0 && input.size(1) > 0 && weight.size(1) == input.size(1),
              "linear requires input [rows, input_dim] and weight [output_dim, input_dim]");
  const c10::cuda::CUDAGuard guard(input.device());
  auto output = at::empty({input.size(0), weight.size(0)}, input.options().dtype(at::kFloat));
  InvokeVisionRowLinearBF16FP32(input.data_ptr(), weight.data_ptr(), output.data_ptr(), input.size(0), input.size(1),
                                weight.size(0), at::cuda::getCurrentCUDABlasHandle());
  return output;
}

void Pixels(const at::Tensor& input, const at::Tensor& descriptors, const at::Tensor& output, int64_t max_elements) {
  CheckTensor(input, at::kByte, "input");
  TORCH_CHECK(descriptors.device().is_cpu() && descriptors.scalar_type() == at::kLong && descriptors.is_contiguous(),
              "descriptors must be a contiguous CPU int64 tensor");
  CheckTensor(output, at::kBFloat16, "output");
  TORCH_CHECK(output.device() == input.device(), "pixel tensors must use the same device");
  TORCH_CHECK(input.dim() == 1 && descriptors.dim() == 2 && descriptors.size(1) == 4,
              "pixels require flat RGB input and descriptors [batch, 4]");
  TORCH_CHECK(output.dim() == 4 && output.size(1) == 3 && output.size(2) == 14 && output.size(3) == 14 &&
                  output.numel() == input.numel(),
              "output must have shape [patches, 3, 14, 14]");
  const int64_t batch = descriptors.size(0);
  TORCH_CHECK(batch <= 65535, "pixels batch exceeds CUDA grid limits");
  if (batch == 0) {
    TORCH_CHECK(input.numel() == 0, "empty descriptors require empty pixel buffers");
    return;
  }
  TORCH_CHECK(max_elements > 0 && max_elements <= std::numeric_limits<int32_t>::max(),
              "pixels max_elements exceeds kernel indexing limits");
  const auto* data = descriptors.data_ptr<int64_t>();
  int64_t expected_offset = 0;
  for (int64_t image = 0; image < batch; ++image) {
    const auto* d = data + image * 4;
    TORCH_CHECK(d[2] >= 14 && d[3] >= 14 && d[2] % 14 == 0 && d[3] % 14 == 0, "pixels image ", image,
                " requires positive height/width divisible by 14");
    TORCH_CHECK(d[2] <= max_elements / 3 / d[3], "pixels image ", image, " exceeds max_elements");
    const int64_t elements = d[2] * d[3] * 3;
    // 按图序紧凑打包，禁止空洞、重叠和越界，保证每个输出元素都会写入。
    TORCH_CHECK(d[0] == expected_offset && d[1] == expected_offset && elements <= input.numel() - expected_offset,
                "pixels image ", image, " has invalid offsets or buffer coverage");
    expected_offset += elements;
  }
  TORCH_CHECK(expected_offset == input.numel(), "pixels descriptors must cover the complete buffers");
  const c10::cuda::CUDAGuard guard(input.device());
  // 先在 CPU 校验已有 descriptor，再异步上传；不回读 GPU，也不强制同步 stream。
  const auto pinned = descriptors.is_pinned() ? descriptors : descriptors.pin_memory();
  const auto device_descriptors = pinned.to(input.device(), true);
  InvokeVisionPixels(input.data_ptr<uint8_t>(), device_descriptors.data_ptr<int64_t>(), batch, max_elements,
                     input.numel(), output.data_ptr(), output.numel(), at::cuda::getCurrentCUDAStream());
}

}  // namespace

void BindVisionKernels(pybind11::module_& module) {
  // 导出视觉算子到 Python；Tensor 保持设备存储，计算异步提交到 PyTorch 当前 stream。
  auto kernels = module.def_submodule("vision_kernels");
  kernels.def("rms", &RmsNorm, pybind11::arg("input"), pybind11::arg("weight"));
  kernels.def("swiglu", &SwiGLU, pybind11::arg("input"));
  kernels.def("rope", &QkvRope, pybind11::arg("input"), pybind11::arg("cos"), pybind11::arg("sin"),
              pybind11::arg("heads") = 16);
  kernels.def("linear_fp32", &LinearFP32, pybind11::arg("input"), pybind11::arg("weight"));
  kernels.def("pixels", &Pixels, pybind11::arg("input"), pybind11::arg("descriptors"), pybind11::arg("output"),
              pybind11::arg("max_elements"));
}

}  // namespace ksana_llm
#endif
