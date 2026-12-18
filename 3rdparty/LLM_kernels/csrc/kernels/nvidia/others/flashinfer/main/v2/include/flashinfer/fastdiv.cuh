/*
 * Copyright (c) 2024 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef FLASHINFER_FASTDIV_CUH_
#define FLASHINFER_FASTDIV_CUH_
#include <cstdint>

// KsanaLLM note (CUDA 12.8): upstream's uint_fastdiv wraps
// cuda::fast_mod_div, which only exists in CUDA >= 12.9's libcu++. This
// backport implements the same API (operator/ % divmod, host+device)
// with plain uint32 arithmetic; the kernels call it on pbs values (64/256)
// which are powers of two, and nvcc strength-reduces the division anyway.
namespace flashinfer {

struct uint_fastdiv {
  uint32_t d_ = 0;

  __host__ __device__ uint_fastdiv() : d_(0) {}
  __host__ __device__ uint_fastdiv(uint32_t d) : d_(d ? d : 1) {}
  __host__ __device__ operator unsigned int() const { return d_; }

  __host__ __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    q = d_ ? n / d_ : 0;
    r = d_ ? n - q * d_ : 0;
  }
};

__host__ __device__ __forceinline__ uint32_t operator/(const uint32_t n,
                                                       const uint_fastdiv& divisor) {
  uint32_t q, r;
  divisor.divmod(n, q, r);
  return q;
}

__host__ __device__ __forceinline__ uint32_t operator%(const uint32_t n,
                                                       const uint_fastdiv& divisor) {
  uint32_t q, r;
  divisor.divmod(n, q, r);
  return r;
}

}  // namespace flashinfer

#endif  // FLASHINFER_FASTDIV_CUH_
