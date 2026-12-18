/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#pragma once

#ifdef ENABLE_KUNLUN
#  include <memory>
#  include <vector>

#  include "configure/context.h"
#  include "configure/model_structures.h"
#  include "layers/copy_layer.h"
#  include "utils/tensor.h"

namespace ksana_llm {

// Contiguous token shards and collectives over the TP group. Local I/O and
// collective scratch are reserved once and reused across decoder layers.
class SpCommunicator {
 public:
  class StepScope {
   public:
    explicit StepScope(SpCommunicator* communicator) : communicator_(communicator) {}

    ~StepScope() {
      if (communicator_) communicator_->End();
    }

    StepScope(const StepScope&) = delete;
    StepScope& operator=(const StepScope&) = delete;

   private:
    SpCommunicator* communicator_;
  };

  SpCommunicator(const RuntimeConfig& runtime_config, const MhcConfig& mhc_config, std::shared_ptr<Context> context,
                 size_t min_tokens, bool require_shift_mhc = true);

  // Explicit opt-in for models that bridge contiguous SP shards to PCP's
  // zigzag attention rows. Other models retain the CP/SP exclusion.
  SpCommunicator(const RuntimeConfig& runtime_config, const MhcConfig& mhc_config, std::shared_ptr<Context> context,
                 size_t min_tokens, bool require_shift_mhc, bool allow_pcp);

  ~SpCommunicator();

  // max_tokens must be divisible by TP. Widths bound local residual/hidden storage
  // and packed projection rows (in inter-dtype elements).
  Status Reserve(size_t max_tokens, size_t max_residual_width, size_t max_hidden_width);

  // Activates a new shard layout if this forward is eligible; returns false
  // during graph capture, for an ineligible layout or if shards already exist.
  bool Active(size_t rows, bool graph_capturing = false);
  void End() {
    active_ = false;
    rows_ = shard_rows_ = valid_rows_ = 0;
  }
  bool IsActive() const { return active_; }

  size_t Rows() const { return rows_; }
  size_t ShardRows() const { return shard_rows_; }
  size_t ValidRows() const { return valid_rows_; }
  size_t RowOffset() const { return rank_ * shard_rows_; }

  // Padded local storage. Compute callers take valid-row views; collectives
  // use all ShardRows() rows, including ranks with no valid tokens.
  // Omitting width uses the reserved row width.
  Tensor InputBuffer() const { return InputBuffer(input_buffer_.shape[1]); }
  Tensor InputBuffer(size_t width) const;

  // Shares communication scratch. Consume hidden before GatherInputs or an overlapping AllGather.
  Tensor OutputBuffer() const { return OutputBuffer(output_buffer_.shape[1]); }
  Tensor OutputBuffer(size_t width) const;

  // These operations require an active layout and matching full/local dtypes and widths.
  // Local buffers contain exactly ShardRows() padded rows.
  // Full buffers must have capacity for RoundUp(Rows(), TP) rows, even when their
  // logical shape contains only Rows() valid tokens. Padding values are ignored.
  Status ScatterToLocal(const Tensor& full, Tensor& local);
  Status AllGather(const Tensor& local, Tensor& full);
  Status ReduceScatter(const Tensor& full, Tensor& local);

  // Exchange [Rows(), width/TP] column shards into this rank's padded
  // [ShardRows(), width] token shard. columns must have capacity for RoundUp(Rows(), TP)
  // rows despite its logical shape. All buffers must be disjoint; workspace and local
  // must be equally sized. Padding is transported but never consumed by compute.
  Status AllToAllColumns(const Tensor& columns, Tensor& local, Tensor& workspace);

  // Requires an active layout. Gathers valid-row fields in place. Each caller-owned field must reserve
  // Rows() rows. Pack padded local shards, then unpack only the valid full rows.
  Status GatherInputs(const std::vector<Tensor*>& inputs);

 private:
  std::shared_ptr<Context> context_;
  std::unique_ptr<CopyLayer> copy_layer_;

  DataType dtype_;
  size_t tp_size_;
  size_t rank_;  // TP communicator rank, independent of the node-local device id.
  const size_t min_tokens_;
  bool enabled_ = false;

  size_t max_rows_ = 0;
  size_t rows_ = 0;
  size_t shard_rows_ = 0;
  size_t valid_rows_ = 0;
  bool active_ = false;

  Tensor input_buffer_;
  Tensor scratch_buffer_;  // Owns the allocation shared by communication and local hidden.
  Tensor output_buffer_;   // BF16 view into scratch_buffer_.
};

}  // namespace ksana_llm
#endif
