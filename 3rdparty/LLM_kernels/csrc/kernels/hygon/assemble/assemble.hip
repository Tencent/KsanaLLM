/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "assemble.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

namespace llm_kernels {
namespace hygon {

namespace {
__device__ inline float ToFloat(float x) { return x; }
__device__ inline float ToFloat(__half x) { return __half2float(x); }
__device__ inline float ToFloat(hip_bfloat16 x) { return static_cast<float>(x); }
}  // namespace

template <typename T>
__global__ void AssembleTokensHiddenKernel(T* __restrict__ output, const T* __restrict__ inputs,
                                           const size_t* __restrict__ logits_idx, uint32_t hidden_units) {
  const size_t dst = static_cast<size_t>(blockIdx.x);
  const size_t src = logits_idx[dst];
  const size_t src_off = src * hidden_units;
  const size_t dst_off = dst * hidden_units;
  for (uint32_t h = threadIdx.x; h < hidden_units; h += blockDim.x) {
    output[dst_off + h] = inputs[src_off + h];
  }
}

template <typename T>
void AssembleTokensHidden(T* output, const T* inputs, const size_t* logits_idx, int32_t accepted_tokens_size,
                          uint32_t hidden_units, hipStream_t stream) {
  if (accepted_tokens_size <= 0) return;
  const uint32_t threads = hidden_units < 256u ? hidden_units : 256u;
  const dim3 grid(static_cast<unsigned>(accepted_tokens_size));
  const dim3 block(threads > 0 ? threads : 1);
  AssembleTokensHiddenKernel<T><<<grid, block, 0, stream>>>(output, inputs, logits_idx, hidden_units);
}

#define INSTANTIATE_ASSEMBLE(T)                                                                \
  template void AssembleTokensHidden<T>(T * output, const T* inputs, const size_t* logits_idx, \
                                        int32_t accepted_tokens_size, uint32_t hidden_units, hipStream_t stream);

INSTANTIATE_ASSEMBLE(float)
INSTANTIATE_ASSEMBLE(__half)
INSTANTIATE_ASSEMBLE(hip_bfloat16)

#undef INSTANTIATE_ASSEMBLE

template <typename T>
__global__ void DataToFloatKernel(const T* __restrict__ input, int32_t vocab_size, int32_t vocab_size_pad,
                                  float* __restrict__ output) {
  const size_t row = static_cast<size_t>(blockIdx.x);
  const size_t in_off = row * vocab_size_pad;
  const size_t out_off = row * vocab_size;
  for (int32_t h = threadIdx.x; h < vocab_size; h += blockDim.x) {
    output[out_off + h] = ToFloat(input[in_off + h]);
  }
}

template <typename T>
void DataToFloat(const T* input, int32_t data_size, int32_t vocab_size, int32_t vocab_size_pad, float* output,
                 hipStream_t stream) {
  if (data_size <= 0 || vocab_size <= 0 || vocab_size_pad <= 0) return;
  const int32_t rows = data_size / vocab_size_pad;
  if (rows <= 0) return;
  const uint32_t threads = vocab_size < 256 ? static_cast<uint32_t>(vocab_size) : 256u;
  const dim3 grid(static_cast<unsigned>(rows));
  const dim3 block(threads > 0 ? threads : 1);
  DataToFloatKernel<T><<<grid, block, 0, stream>>>(input, vocab_size, vocab_size_pad, output);
}

#define INSTANTIATE_DATA_TO_FLOAT(T)                                                                          \
  template void DataToFloat<T>(const T* input, int32_t data_size, int32_t vocab_size, int32_t vocab_size_pad, \
                               float* output, hipStream_t stream);

INSTANTIATE_DATA_TO_FLOAT(float)
INSTANTIATE_DATA_TO_FLOAT(__half)
INSTANTIATE_DATA_TO_FLOAT(hip_bfloat16)

#undef INSTANTIATE_DATA_TO_FLOAT

}  // namespace hygon
}  // namespace llm_kernels
