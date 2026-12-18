/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>
#include <filesystem>
#include <numeric>
#include <thread>
#include <vector>

#include "device/device_types.h"
#include "multimodal/embedding_store.h"
#include "tensor.h"
#include "tensor_test_helper.h"
#include "test.h"
#include "utils/singleton.h"

namespace ksana_llm {

// An absent weight is represented by a default-constructed Tensor, not by one built with an explicit
// empty shape. The latter throws, because the constructor rejects an empty shape for any real dtype
// (csrc/utils/tensor.cpp: "Tensor could not be created with empty shape"). This is the distinction the
// MhcLayer empty-fn_w path relies on: MhcLayer::FinalForwardT branches on fn_w.shape.empty(), and Mhc
// passes a default-constructed Tensor when weight_name is empty (csrc/modules/basic/mhc.cpp).
TEST(TensorConstructionTest, DefaultConstructedTensorIsEmptyWhileExplicitEmptyShapeThrows) {
  // Default construction leaves location/dtype/shape at their member defaults: dtype TYPE_INVALID
  // (tensor.h) and shape empty (tensor.h), and the explicit constructor returns early for TYPE_INVALID
  // (tensor.cpp), so nothing is allocated.
  Tensor dummy;
  EXPECT_TRUE(dummy.shape.empty());
  EXPECT_EQ(dummy.dtype, DataType::TYPE_INVALID);

  // A real dtype with an explicit empty shape is rejected at construction time.
  // Extra parentheses: EXPECT_THROW splits its arguments on top-level commas, and the Tensor call has its own.
  EXPECT_THROW((Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, std::vector<size_t>{})),
               std::runtime_error);
}

TEST(TensorConstructionTest, FromExternalMemoryRetainsOwnerAndSharedRegionAcrossViews) {
  auto backing = std::make_shared<std::vector<float>>(8);
  std::iota(backing->begin(), backing->end(), 10.0f);
  std::weak_ptr<std::vector<float>> weak_backing = backing;
  auto owner = std::shared_ptr<void>(backing, backing->data());
  auto region = std::make_shared<EmbeddingReference>(
      EmbeddingReference{"store-id", "ksana-embedding-store-id", 4096, 7, 256, 8 * sizeof(float)});

  Tensor external = Tensor::FromExternalMemory(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, {2, 4},
                                               backing->data(), owner, region);
  backing.reset();
  owner.reset();
  region.reset();

  Tensor view = external.GetView({4}, 4);
  ASSERT_NE(view.GetEmbeddingReference(), nullptr);
  EXPECT_EQ(view.GetEmbeddingReference()->offset, 256 + 4 * sizeof(float));
  EXPECT_EQ(view.GetEmbeddingReference()->bytes, 4 * sizeof(float));

  external = Tensor();
  EXPECT_FALSE(weak_backing.expired());
  EXPECT_FLOAT_EQ(view.GetPtr<float>()[2], 16.0f);

  view = Tensor();
  EXPECT_TRUE(weak_backing.expired());
}

TEST(TensorConstructionTest, GetViewRejectsOutOfBoundsSharedRegion) {
  auto backing = std::make_shared<std::vector<uint16_t>>(8, 1);
  auto owner = std::shared_ptr<void>(backing, backing->data());
  auto region = std::make_shared<EmbeddingReference>(
      EmbeddingReference{"store-id", "ksana-embedding-store-id", 4096, 1, 64, 8 * sizeof(uint16_t)});
  Tensor external = Tensor::FromExternalMemory(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {8},
                                               backing->data(), owner, region);
  EXPECT_THROW((external.GetView({5}, 4)), std::runtime_error);
  EXPECT_THROW((external.GetView({1}, 9)), std::runtime_error);
}

}  // namespace ksana_llm
