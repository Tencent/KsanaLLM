/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/cast_layer.h"

#include <cstdint>
#include <limits>

#include "kernels/hygon/kernel_wrapper.h"

namespace ksana_llm {

template <typename SRC_DTYPE>
Status CastLayer::ForwardT(const Tensor* input, size_t byte_offset, size_t vocab_size, size_t vocab_size_pad,
                           Tensor* output) {
  const size_t elements = input->GetElementNumber();
  const DataType source_dtype = input->dtype;
  if (input->shape.empty() || input->dtype != inter_data_type_ || vocab_size == 0 || vocab_size_pad == 0 ||
      vocab_size > vocab_size_pad || elements % vocab_size_pad != 0 || byte_offset % alignof(float) != 0 ||
      byte_offset > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()) ||
      elements > std::numeric_limits<int32_t>::max() || vocab_size_pad > std::numeric_limits<int32_t>::max()) {
    return Status(RET_INVALID_ARGUMENT, "DCU Cast expects complete padded rows, valid widths and aligned FP32 offset.");
  }
  const auto result_shape =
      vocab_size == vocab_size_pad ? input->shape : std::vector<size_t>{elements / vocab_size_pad, vocab_size};
  if (elements == 0) {
    output->shape = result_shape;
    output->dtype = TYPE_FP32;
    return Status();
  }
  const uintptr_t input_begin = reinterpret_cast<uintptr_t>(input->GetPtr<void>());
  const uintptr_t output_base = reinterpret_cast<uintptr_t>(output->GetPtr<void>());
  const size_t input_bytes = elements * sizeof(SRC_DTYPE);
  const size_t output_bytes = (elements / vocab_size_pad) * vocab_size * sizeof(float);
  const uintptr_t max_address = std::numeric_limits<uintptr_t>::max();
  if (byte_offset > max_address - output_base || input_bytes > max_address - input_begin ||
      output_bytes > max_address - (output_base + byte_offset)) {
    return Status(RET_INVALID_ARGUMENT, "DCU Cast buffer range overflows the address space.");
  }
  const uintptr_t output_begin = output_base + byte_offset;
  if (input_begin < output_begin + output_bytes && output_begin < input_begin + input_bytes) {
    if (output_begin == input_begin && source_dtype == TYPE_FP32 && vocab_size == vocab_size_pad) {
      output->shape = result_shape;
      output->dtype = TYPE_FP32;
      return Status();
    }
    return Status(RET_INVALID_ARGUMENT, "DCU Cast does not support overlapping input/output conversion.");
  }
  void* output_ptr = reinterpret_cast<void*>(output_begin);
  DataToFloat<SRC_DTYPE>(reinterpret_cast<const void*>(input->GetPtr<void>()), elements, vocab_size, vocab_size_pad,
                         output_ptr, context_->device->GetPrimaryComputeStream().Get());
  output->dtype = DataType::TYPE_FP32;
  output->shape = result_shape;
  return Status();
}

Status CastLayer::Forward(const Tensor* input, size_t byte_offset, size_t vocab_size, size_t vocab_size_pad,
                          Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, input, byte_offset, vocab_size, vocab_size_pad, output);
}

}  // namespace ksana_llm
