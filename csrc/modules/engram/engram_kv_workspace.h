/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Engram's receive view is bound after every initialization-time workspace growth.
class EngramKvWorkspace {
 public:
  EngramKvWorkspace() = default;
  EngramKvWorkspace(const EngramKvWorkspace&) = delete;
  EngramKvWorkspace& operator=(const EngramKvWorkspace&) = delete;

  Status Init(size_t elements, std::shared_ptr<Tensor> owner) {
    if (owner_ != nullptr || elements == 0 || elements > std::numeric_limits<size_t>::max() / sizeof(uint16_t)) {
      return Status(RET_INVALID_ARGUMENT, "Engram workspace requires one nonempty, bounded initialization");
    }
    elements_ = elements;
    owner_ = std::move(owner);
    return CheckOwner();
  }

  Status Finalize() {
    if (bound_) return Validate();
    STATUS_CHECK_RETURN(CheckOwner());
    const auto address = reinterpret_cast<uintptr_t>(owner_->GetPtr<void>(false));
    if (address % alignof(uint16_t) != 0 || CapacityBytes() - 1 > std::numeric_limits<uintptr_t>::max() - address) {
      return Status(RET_INVALID_ARGUMENT, "Engram workspace backing is unaligned or its address range overflows");
    }
    view_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {elements_}, owner_->GetPtr<void>(false));
    bound_owner_bytes_ = owner_->shape[0];
    bound_ = true;
    return Status();
  }

  Status Validate() const {
    if (!bound_) return Status(RET_RUNTIME_FAILED, "Engram workspace has not been finalized");
    STATUS_CHECK_RETURN(CheckOwner());
    if (owner_->GetPtr<void>(false) != view_.GetPtr<void>(false) || owner_->shape[0] != bound_owner_bytes_) {
      return Status(RET_RUNTIME_FAILED, "Engram workspace backing changed after finalization");
    }
    return Status();
  }

  Status CheckDisjoint(const Tensor& tensor) const {
    STATUS_CHECK_RETURN(Validate());
    const size_t bytes = tensor.GetTotalBytes();
    if (bytes == 0) return Status();
    const auto source = reinterpret_cast<uintptr_t>(tensor.GetPtr<void>(false));
    const auto destination = reinterpret_cast<uintptr_t>(view_.GetPtr<void>(false));
    if (source == 0 || bytes - 1 > std::numeric_limits<uintptr_t>::max() - source ||
        (destination >= source ? destination - source < bytes : source - destination < CapacityBytes())) {
      return Status(RET_INVALID_ARGUMENT, "Engram workspace overlaps a live tensor or its address range is invalid");
    }
    return Status();
  }

  const Tensor& GetTensor() const {
    KLLM_CHECK_WITH_INFO(bound_, "Engram workspace view requested before finalization");
    return view_;
  }
  size_t CapacityBytes() const { return elements_ * sizeof(uint16_t); }

 private:
  Status CheckOwner() const {
    if (owner_ == nullptr || elements_ == 0 || owner_->location != MemoryLocation::LOCATION_DEVICE ||
        owner_->shape.size() != 1 || (owner_->dtype != TYPE_INT8 && owner_->dtype != TYPE_UINT8) ||
        owner_->shape[0] < CapacityBytes() || owner_->GetPtr<void>(false) == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "Engram workspace requires a sufficiently large device byte buffer");
    }
    return Status();
  }

  std::shared_ptr<Tensor> owner_;
  Tensor view_;
  size_t elements_ = 0;
  size_t bound_owner_bytes_ = 0;
  bool bound_ = false;
};

}  // namespace ksana_llm
