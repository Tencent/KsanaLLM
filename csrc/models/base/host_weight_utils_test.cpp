/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/host_weight_utils.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "tests/test.h"

namespace ksana_llm {
namespace {

Tensor MakeHostWeight(const std::vector<size_t>& shape, const std::vector<int32_t>& values) {
  auto owner = std::make_shared<std::vector<int32_t>>(values);
  return Tensor::FromExternalMemory(MemoryLocation::LOCATION_HOST, TYPE_INT32, shape, owner->data(), owner);
}

void ExpectHostWeight(const Tensor& weight, const std::vector<size_t>& shape, const std::vector<int32_t>& values) {
  ASSERT_EQ(weight.location, MemoryLocation::LOCATION_HOST);
  ASSERT_EQ(weight.dtype, TYPE_INT32);
  ASSERT_EQ(weight.shape, shape);
  ASSERT_EQ(weight.GetElementNumber(), values.size());
  EXPECT_EQ(std::vector<int32_t>(weight.GetPtr<int32_t>(), weight.GetPtr<int32_t>() + values.size()), values);
}

}  // namespace

TEST(HostWeightUtilsTest, StagingLocationMatchesBackend) {
#ifdef ENABLE_KUNLUN
  EXPECT_EQ(GetWeightStagingLocation(), MemoryLocation::LOCATION_HOST);
#else
  EXPECT_EQ(GetWeightStagingLocation(), MemoryLocation::LOCATION_DEVICE);
#endif
}

TEST(HostWeightUtilsTest, ByteViewSharesStorageAndRetainsOwner) {
  auto owner = std::make_shared<std::vector<int32_t>>(std::initializer_list<int32_t>{0x12345678, -1});
  std::weak_ptr<std::vector<int32_t>> weak_owner = owner;
  auto input = Tensor::FromExternalMemory(MemoryLocation::LOCATION_HOST, TYPE_INT32, {1, 2}, owner->data(), owner);
  auto bytes = HostWeightBytes(input);
  EXPECT_EQ(bytes.scalar_type(), torch::kUInt8);
  EXPECT_EQ(bytes.sizes().vec(), (std::vector<int64_t>{1, 2, sizeof(int32_t)}));
  EXPECT_EQ(bytes.data_ptr(), input.GetPtr<void>());
  EXPECT_EQ(std::memcmp(bytes.data_ptr(), owner->data(), input.GetTotalBytes()), 0);

  input = Tensor();
  owner.reset();
  EXPECT_FALSE(weak_owner.expired());
  bytes = torch::Tensor();
  EXPECT_TRUE(weak_owner.expired());
}

TEST(HostWeightUtilsTest, OwnHostWeightMakesNoncontiguousDataContiguousAndKeepsItAlive) {
  Tensor weight;
  {
    auto data = torch::tensor({{1, 2, 3}, {4, 5, 6}}, torch::kInt32).transpose(0, 1);
    ASSERT_FALSE(data.is_contiguous());
    weight = OwnHostWeight(data, TYPE_INT32, {3, 2});
  }
  ExpectHostWeight(weight, {3, 2}, {1, 4, 2, 5, 3, 6});
}

TEST(HostWeightUtilsTest, PermutationPreservesMultibyteElements) {
  auto input = MakeHostWeight({2, 2, 3}, {1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012});
  ExpectHostWeight(PermuteHostWeight(input, {2, 0, 1}), {3, 2, 2},
                   {1001, 1004, 1007, 1010, 1002, 1005, 1008, 1011, 1003, 1006, 1009, 1012});
  ExpectHostWeight(PermuteHostWeight(input, {0, 1, 2}), input.shape,
                   {1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012});
}

TEST(HostWeightUtilsTest, SliceRowsEvenly) {
  auto input = MakeHostWeight({4, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
  ExpectHostWeight(SliceHostWeight2D(input, 0, 2, 0), {2, 2}, {1, 2, 3, 4});
  ExpectHostWeight(SliceHostWeight2D(input, 1, 2, 0), {2, 2}, {5, 6, 7, 8});
}

TEST(HostWeightUtilsTest, SliceColumnsPadsTailTransposesAndWrapsRank) {
  auto input = MakeHostWeight({2, 5}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  ExpectHostWeight(SliceHostWeight2D(input, 0, 2, 1), {2, 3}, {1, 2, 3, 6, 7, 8});
  ExpectHostWeight(SliceHostWeight2D(input, 1, 2, 1), {2, 3}, {4, 5, 0, 9, 10, 0});
  ExpectHostWeight(SliceHostWeight2D(input, 3, 2, 1, true), {3, 2}, {4, 9, 5, 10, 0, 0});
}

TEST(HostWeightUtilsTest, SliceBeyondInputIsAllZero) {
  auto input = MakeHostWeight({2, 3}, {1, 2, 3, 4, 5, 6});
  ExpectHostWeight(SliceHostWeight2D(input, 3, 4, 0), {1, 3}, {0, 0, 0});
  ExpectHostWeight(SliceHostWeight2D(input, 3, 4, 1), {2, 1}, {0, 0});
}

TEST(HostWeightUtilsTest, SameDtypeCastSharesStorage) {
  auto input = MakeHostWeight({2}, {123, -456});
  auto output = CastHostWeight(input, TYPE_INT32);
  EXPECT_EQ(output.GetPtr<void>(), input.GetPtr<void>());
  input = Tensor();
  ExpectHostWeight(output, {2}, {123, -456});
}

TEST(HostWeightUtilsTest, CastToHalfAndBackPreservesValues) {
  auto input = OwnHostWeight(torch::tensor({-2.5f, 0.0f, 1.25f, 65504.0f}), TYPE_FP32, {2, 2});
  auto half = CastHostWeight(input, TYPE_FP16);
  EXPECT_EQ(half.location, MemoryLocation::LOCATION_HOST);
  EXPECT_EQ(half.dtype, TYPE_FP16);
  EXPECT_EQ(half.shape, input.shape);
  auto output = CastHostWeight(half, TYPE_FP32);
  ASSERT_EQ(output.dtype, TYPE_FP32);
  ASSERT_EQ(output.shape, input.shape);
  for (size_t i = 0; i < input.GetElementNumber(); ++i) {
    EXPECT_FLOAT_EQ(output.GetPtr<float>()[i], input.GetPtr<float>()[i]);
  }
}

TEST(HostWeightUtilsTest, RejectsInvalidHostOperations) {
  auto input = MakeHostWeight({2, 2}, {1, 2, 3, 4});
  EXPECT_THROW(PermuteHostWeight(input, {0}), std::runtime_error);
  EXPECT_THROW(PermuteHostWeight(input, {0, 2}), std::out_of_range);
  EXPECT_THROW(PermuteHostWeight(input, {0, 0}), c10::Error);
  EXPECT_THROW(SliceHostWeight2D(input, -1, 2, 0), std::runtime_error);
  EXPECT_THROW(SliceHostWeight2D(input, 0, 0, 0), std::runtime_error);
  EXPECT_THROW(SliceHostWeight2D(input, 0, 2, 2), std::runtime_error);
  EXPECT_THROW(SliceHostWeight2D(MakeHostWeight({4}, {1, 2, 3, 4}), 0, 2, 0), std::runtime_error);

  input.location = MemoryLocation::LOCATION_DEVICE;
  EXPECT_THROW(HostWeightBytes(input), std::runtime_error);
  EXPECT_THROW(CastHostWeight(input, TYPE_FP32), std::runtime_error);
}

class HostWeightDeviceTest : public testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    GetDeviceCount(&count);
    if (count == 0) {
      GTEST_SKIP() << "No device available";
    }
    SetDevice(0);
    stream_ = std::make_unique<Stream>();
  }

  void TearDown() override {
    if (stream_) {
      stream_->Destroy();
    }
  }

  std::unique_ptr<Stream> stream_;
};

TEST_F(HostWeightDeviceTest, LoadAndPermuteViaHost) {
  Tensor device;
  ASSERT_TRUE(LoadHostWeight(MakeHostWeight({2, 3}, {1, 2, 3, 4, 5, 6}), device, *stream_).OK());
  EXPECT_EQ(device.location, MemoryLocation::LOCATION_DEVICE);
  EXPECT_EQ(device.dtype, TYPE_INT32);
  EXPECT_EQ(device.shape, (std::vector<size_t>{2, 3}));
  auto host = MakeHostWeight({2, 3}, {0, 0, 0, 0, 0, 0});
  Memcpy(host.GetPtr<void>(), device.GetPtr<void>(), device.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  ExpectHostWeight(host, {2, 3}, {1, 2, 3, 4, 5, 6});

  ASSERT_TRUE(PermuteDeviceWeightViaHost(device, device, {1, 0}, *stream_).OK());
  EXPECT_EQ(device.location, MemoryLocation::LOCATION_DEVICE);
  EXPECT_EQ(device.dtype, TYPE_INT32);
  EXPECT_EQ(device.shape, (std::vector<size_t>{3, 2}));
  host.shape = {3, 2};
  Memcpy(host.GetPtr<void>(), device.GetPtr<void>(), device.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  ExpectHostWeight(host, {3, 2}, {1, 4, 2, 5, 3, 6});
}

TEST_F(HostWeightDeviceTest, RejectsWrongInputLocation) {
  auto input = MakeHostWeight({2}, {1, 2});
  Tensor output;
  EXPECT_EQ(PermuteDeviceWeightViaHost(input, output, {0}, *stream_).GetCode(), RET_INVALID_ARGUMENT);
  input.location = MemoryLocation::LOCATION_DEVICE;
  EXPECT_EQ(LoadHostWeight(input, output, *stream_).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(output.location, MemoryLocation::LOCATION_UNKNOWN);
}

}  // namespace ksana_llm
