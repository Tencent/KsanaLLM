/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace ksana_llm {

// V4.1 视觉算子异步提交到调用方的 stream；调用方保持设备缓冲区有效直到计算完成。
// RMSNorm、SwiGLU 和 RoPE 的输入输出为 BF16，权重与 RoPE 表为 FP32。
// rows 须非负，为零时不启动计算；尺寸校验失败时抛出异常。
// 本层是 torch-free 的 C++ 调用边界，只做最小参数安全校验和零行短路；完整的
// Tensor 设备/dtype/形状校验由 torch_op 入口（vision_op.cpp）负责。
// 当前仅支持 DeepSeek V4.1 视觉布局：RMSNorm dim=1024、P14 patch、每头 64 维 RoPE。

// RMSNorm 的 dim 必须为 1024，epsilon 固定为 1e-6；rows * 1024 须在 int32 索引范围内。
void InvokeVisionRmsNormBF16FP32Weight(const void* input, const float* weight, void* output, int32_t rows, int32_t dim,
                                       cudaStream_t stream);

// input 每行按 [gate, up] 排列，两部分宽度均为 hidden；hidden 必须为 8 的正整数倍。
// 输入输出首地址须按 16 字节对齐，rows * hidden * 2 须在 int32 索引范围内。
void InvokeVisionSwiGLU(const void* input, void* output, int32_t rows, int32_t hidden, cudaStream_t stream);

// 将 [rows, 3, heads, 64] 的 QKV 输入旋转并排成 [3, rows, heads, 64]；默认 heads 为 16。
// cos 和 sin 均为 [rows, 32]，每张图片的位置由调用方生成。
// rows * heads * 192 须在 int32 索引范围内，输入输出不得重叠。
void InvokeVisionQkvRope(const void* input, const float* cos, const float* sin, void* output, int32_t rows,
                         cudaStream_t stream);
void InvokeVisionQkvRopeHeads(const void* input, const float* cos, const float* sin, void* output, int32_t rows,
                              int32_t heads, cudaStream_t stream);

// 连续行主序 BF16 input @ weight.T 写入 FP32 output；input_dim 和 output_dim 须为正数。
// 借用的 handle 须设置当前设备、stream 和 host pointer mode；本函数不修改这些设置。
void InvokeVisionRowLinearBF16FP32(const void* input, const void* weight, void* output, int32_t rows, int32_t input_dim,
                                   int32_t output_dim, cublasHandle_t handle);

// 将设备上的 uint8 RGB 归一化并排成 BF16 P14 patches；batch 为零时不启动计算。
// descriptors 每张图片包含输入偏移、输出偏移、高、宽，高宽须为 14 的倍数。
// max_elements 至少覆盖单张图片的元素数；input_elements/output_elements 为缓冲区元素数。
// 调用方在上传 descriptor 前校验正尺寸、14 的倍数、非负偏移及完整缓冲区覆盖。
// 本函数不重复校验 descriptor 内容，仅信任调用方的前置校验。
void InvokeVisionPixels(const uint8_t* input, const int64_t* descriptors, int64_t batch, int64_t max_elements,
                        int64_t input_elements, void* output, int64_t output_elements, cudaStream_t stream);

}  // namespace ksana_llm
