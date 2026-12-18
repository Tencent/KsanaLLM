/* Copyright 2026 Tencent Inc. All rights reserved. */
#pragma once
#include <functional>
#include <utility>
#include "device/hygon/graph/graph_executor.h"
#include "utils/tensor.h"

namespace ksana_llm {
// DCU piecewise attention owns stable tensor views; backend operations remain at the caller.
class DcuAttentionGraphEagerRunner final : public GraphEagerRunner {
 public:
  using AttentionOp = std::function<Status(Tensor&, Tensor&)>;
  using ClearTailOp = std::function<Status(void*, size_t, const GraphRuntimeContext&)>;
  DcuAttentionGraphEagerRunner(const Tensor& input, const Tensor& output, size_t output_row_bytes,
                               AttentionOp attention, ClearTailOp clear_tail)
      : input_(input),
        output_(output),
        capacity_tokens_(input.shape.empty() ? 0 : input.shape[0]),
        output_row_bytes_(output_row_bytes),
        attention_(std::move(attention)),
        clear_tail_(std::move(clear_tail)) {}

  Status Run(const GraphRuntimeContext& context) override {
    if (context.actual_tokens == 0 || context.actual_tokens > context.bucket_tokens ||
        context.bucket_tokens > capacity_tokens_ || output_row_bytes_ == 0) {
      return Status(RET_INVALID_ARGUMENT, "Piecewise attention runner received an invalid token shape.");
    }
    input_.shape[0] = context.actual_tokens;
    STATUS_CHECK_RETURN(attention_(input_, output_));
    if (context.bucket_tokens > context.actual_tokens) {
      STATUS_CHECK_RETURN(
          clear_tail_(static_cast<uint8_t*>(output_.GetPtr<void>()) + context.actual_tokens * output_row_bytes_,
                      (context.bucket_tokens - context.actual_tokens) * output_row_bytes_, context));
    }
    return Status();
  }

 private:
  Tensor input_;
  Tensor output_;
  size_t capacity_tokens_;
  size_t output_row_bytes_;
  AttentionOp attention_;
  ClearTailOp clear_tail_;
};
}  // namespace ksana_llm
