/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "runtime/hidden_unit_buffer.h"
#include "runtime/model_input.h"
#include "runtime/model_instance.h"
#include "runtime/model_output.h"
#include "utils/status.h"

namespace ksana_llm {

class ModelExecutor {
 public:
  // prev_ring_dev (build-ahead Phase 1 previous-step sampler ring) is threaded via
  // model_input->prev_ring_dev, read inside Forward and passed down to CommonModel::Forward for the
  // device-side placeholder backfill. nullptr on the slow path.
  Status Forward(std::shared_ptr<NewModelInput> model_input, HiddenUnitDeviceBuffer* hidden_unit,
                 std::shared_ptr<NewModelOutput> model_output);

  void SetModelInstance(std::shared_ptr<ModelInstance> model_instance);
  void SetModelWeight(std::shared_ptr<BaseWeight> model_weight);
  void SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager);

  // KUNLUN forward layout switch (setting.global.enable_kunlun_mixed_forward, default on).
  // true: one mixed forward for kMain/kNextN (CUDA-aligned); false: split kContext->kDecode
  // sub-forwards with staged draft row offsets. GLM MTP keeps stage-split execution.
  // Wired by ExecutorRuntime::Initialize.
  void SetKunlunMixedForward(bool enable) { kunlun_mixed_forward_ = enable; }

  std::shared_ptr<ModelInstance> GetModelInstance() const { return model_instance_; }
  std::shared_ptr<BaseWeight> GetModelWeight() const { return model_weight_; }

 private:
  // Split kContext -> kDecode sub-forwards (ACL layout). The draft's aux/chain storage is
  // row-0-anchored per sub-forward, so kDecode is fed the running row base of the preceding
  // stage via SetDraftRowOffset. Unused on CUDA builds.
#if !defined(ENABLE_CUDA)
  Status ForwardSplitByStage(std::shared_ptr<NewModelInput> model_input, HiddenUnitDeviceBuffer* hidden_unit,
                             size_t slot, const int64_t* prev_ring_dev, bool gpu_input_already_prepared,
                             NewModelOutput* model_output = nullptr);
#endif

  std::shared_ptr<ModelInstance> model_instance_ = nullptr;
  std::shared_ptr<BaseWeight> model_weight_ = nullptr;
  std::shared_ptr<BlockAllocatorManager> block_allocator_manager_ = nullptr;

  // KUNLUN only: whether Forward takes the single mixed-forward path. Default true.
  bool kunlun_mixed_forward_ = true;
};

}  // namespace ksana_llm
