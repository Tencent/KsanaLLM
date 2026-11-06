/*
 * Copyright 2026 Tencent Inc. All rights reserved.
 */

#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace llm_kernels {
namespace nvidia {

// DeepSeek V4.1 专用视觉算子。所有指针均指向当前设备上的连续缓冲区，
// 输入输出不得重叠；调用方保持缓冲区有效直到 stream 完成。
// rows 为零时不启动计算；非法主机参数抛出 std::runtime_error。

// input/output: [rows, 1024] BF16；weight: [1024] FP32；epsilon 固定为 1e-6。
// rows * 1024 不得超过 INT32_MAX，归约和乘权重保留 FP32 中间舍入。
void InvokeVisionRmsNormBF16FP32Weight(const void* input, const float* weight, void* output, int32_t rows,
                                       cudaStream_t stream);

// input: [rows, 3, heads, 64] BF16；output: [3, rows, heads, 64] BF16。
// cos/sin: [rows, 32] FP32；仅旋转 Q/K，V 保持原值；默认 heads 为 16。
// heads 须为正数，rows * 3 * heads * 64 不得超过 INT32_MAX。
void InvokeVisionQkvRope(const void* input, const float* cos, const float* sin, void* output, int32_t rows,
                         cudaStream_t stream);
void InvokeVisionQkvRopeHeads(const void* input, const float* cos, const float* sin, void* output, int32_t rows,
                              int32_t heads, cudaStream_t stream);

// input: [rows, 2 * hidden] BF16，每行先 gate 后 up；output: [rows, hidden] BF16。
// hidden 须为 8 的正整数倍，rows * 2 * hidden 不得超过 INT32_MAX。
// 输入输出首地址均须按 16 字节对齐；SiLU 与后续乘法各自舍入到 BF16。
void InvokeVisionSwiGLU(const void* input, void* output, int32_t rows, int32_t hidden, cudaStream_t stream);

// input: 平铺 uint8 RGB；output: 连续 BF16 [patches, 3, 14, 14]。
// descriptors: 设备 int64 [batch, 4]，四列为输入元素偏移、输出元素偏移、高、宽。
// 调用方在上传前校验：高宽为正且均为 14 的倍数，每图 3*h*w <= max_elements，
// 偏移非负且图片完整位于 input_elements/output_elements 指定的缓冲区内。
// 偏移以元素计；batch <= 65535，0 < max_elements <= INT32_MAX；batch=0 不启动计算。
// 设备侧跳过非法 descriptor 防止非法地址访问；调用方负责保证输出完整覆盖。
// 归一化保留原 CPU 图片预处理的最终 BF16 舍入。
void InvokeVisionPixels(const uint8_t* input, const int64_t* descriptors, int64_t batch, int64_t max_elements,
                        int64_t input_elements, void* output, int64_t output_elements, cudaStream_t stream);

}  // namespace nvidia
}  // namespace llm_kernels
