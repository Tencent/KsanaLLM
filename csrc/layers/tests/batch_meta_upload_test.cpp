/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "layers/batch_meta_upload.h"

#include <cstdint>
#include <vector>

#include "device/device_context.h"
#include "tests/batch_meta_test_helper.h"

using namespace ksana_llm;

class BatchMetaUploadTest : public ::testing::Test {
 protected:
  void SetUp() override { device_ = std::make_shared<DeviceContext>(1); }

  template <typename T>
  std::vector<T> Download(const Tensor& tensor) {
    return testing_utils::Download<T>(tensor, device_->GetH2DStream());
  }

  std::shared_ptr<DeviceContext> device_;
};

TEST_F(BatchMetaUploadTest, MixedTypesUseAlignedDisjointSlicesAtFullCapacity) {
  constexpr size_t kBuckets = 5;
  BatchMetaUpload upload;
  Tensor positions, indices;
  upload.Init({{&positions, TYPE_INT64, kBuckets}, {&indices, TYPE_INT32, kBuckets + 1}}, sizeof(int32_t) * kBuckets);
  Tensor empty_host, lod_host;
  Tensor empty = upload.GetView(positions, {0}, empty_host);
  Tensor lod = upload.GetView(indices, {1}, lod_host);
  lod_host.GetPtr<int32_t>()[0] = -1;
  upload.Upload({{empty, empty_host}, {lod, lod_host}}, device_->GetH2DStream());
  std::vector<Tensor> device_positions, device_indices, host_positions, host_indices;
  for (size_t i = 0; i < kBuckets; ++i) {
    Tensor hp, hi;
    device_positions.push_back(upload.GetView(positions, {1}, hp));
    device_indices.push_back(upload.GetView(indices, {1}, hi));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(device_positions.back().GetPtr<void>()) % alignof(int64_t), 0u);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(hp.GetPtr<void>()) % alignof(int64_t), 0u);
    hp.GetPtr<int64_t>()[0] = 100 + i;
    hi.GetPtr<int32_t>()[0] = 200 + i;
    host_positions.push_back(hp);
    host_indices.push_back(hi);
  }
  // Reservation and preparation order may differ; every async source remains live.
  for (size_t i = kBuckets; i-- > 0;) {
    upload.Upload({{device_positions[i], host_positions[i]}, {device_indices[i], host_indices[i]}},
                  device_->GetH2DStream());
  }
  EXPECT_EQ(Download<int32_t>(lod), (std::vector<int32_t>{-1}));
  for (size_t i = 0; i < kBuckets; ++i) {
    EXPECT_EQ(Download<int64_t>(device_positions[i]), (std::vector<int64_t>{100 + static_cast<int64_t>(i)}));
    EXPECT_EQ(Download<int32_t>(device_indices[i]), (std::vector<int32_t>{200 + static_cast<int32_t>(i)}));
  }
  Tensor overflow_host;
  EXPECT_THROW(upload.GetView(indices, {1}, overflow_host), std::runtime_error);
  const void* base = lod.GetPtr<void>();
  upload.Reset();
  Tensor next = upload.GetView(indices, {1}, lod_host);
  EXPECT_EQ(next.GetPtr<void>(), base);
  lod_host.GetPtr<int32_t>()[0] = 700;
  upload.Upload({{next, lod_host}}, device_->GetH2DStream());
  EXPECT_EQ(Download<int32_t>(next), (std::vector<int32_t>{700}));
}

TEST_F(BatchMetaUploadTest, RejectsHostPayloadOutsideTheReservedSlice) {
  BatchMetaUpload upload;
  Tensor values, host;
  upload.Init({{&values, TYPE_INT32, 2}});
  Tensor view = upload.GetView(values, {2}, host);
  Tensor other_host(LOCATION_HOST, TYPE_INT32, {2});
  EXPECT_THROW(upload.Upload({{view, other_host}}, device_->GetH2DStream()), std::runtime_error);
  Tensor oversized = host;
  oversized.shape = {3};
  EXPECT_THROW(upload.Upload({{view, oversized}}, device_->GetH2DStream()), std::runtime_error);
}

#ifdef ENABLE_CUDA
TEST_F(BatchMetaUploadTest, OneCopyForMixedFieldsAndNoCopyForEmptyFields) {
  BatchMetaUpload upload;
  Tensor a, b, ha, hb, he;
  upload.Init({{&a, TYPE_INT32, 3}, {&b, TYPE_INT64, 1}}, sizeof(int32_t));
  Tensor va = upload.GetView(a, {3}, ha);
  Tensor vb = upload.GetView(b, {1}, hb);
  Tensor empty = upload.GetView(a, {0}, he);
  ha.GetPtr<int32_t>()[0] = 1;
  ha.GetPtr<int32_t>()[1] = 2;
  ha.GetPtr<int32_t>()[2] = 3;
  hb.GetPtr<int64_t>()[0] = 4;
  auto& stream = device_->GetH2DStream();
  testing_utils::ExpectOneH2DCopy(stream, [&] {
    upload.Upload({{va, ha}, {vb, hb}}, stream);
    upload.Upload({{empty, he}}, stream);
  });
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(Download<int32_t>(va), (std::vector<int32_t>{1, 2, 3}));
  EXPECT_EQ(Download<int64_t>(vb), (std::vector<int64_t>{4}));
}
#endif
