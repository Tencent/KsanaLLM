/* Copyright 2026 Tencent Inc. All rights reserved. */
#ifdef ENABLE_DCU
#  include "utils/attention_backend/hygon/hygon_flash_attention_backend.h"

#  include <atomic>
#  include <cstdlib>
#  include <stdexcept>
#  include <thread>
#  include <vector>
#  include "gtest/gtest.h"

namespace ksana_llm {

// Exercise the production initialization state machine without Python, a shared library or a device.
class HygonFlashAttentionBackendTest : public testing::Test {
 protected:
  void SetUp() override {
    const char* old = std::getenv("KSANA_DCU_ATTN_BACKEND");
    had_mode_ = old != nullptr;
    if (old) old_mode_ = old;
  }
  void TearDown() override {
    if (had_mode_)
      setenv("KSANA_DCU_ATTN_BACKEND", old_mode_.c_str(), 1);
    else
      unsetenv("KSANA_DCU_ATTN_BACKEND");
  }
  static std::unique_ptr<HygonFlashAttentionBackend> Make(const char* mode) {
    setenv("KSANA_DCU_ATTN_BACKEND", mode, 1);
    return std::unique_ptr<HygonFlashAttentionBackend>(new HygonFlashAttentionBackend());
  }
  static bool Init(HygonFlashAttentionBackend& backend, const std::function<bool()>& loader) {
    return backend.InitializeWithLoader(loader);
  }
  static void DenseOnly(HygonFlashAttentionBackend& backend) {
    backend.mha_varlen_fwd_ = reinterpret_cast<void*>(&Stub);
  }
  static void Complete(HygonFlashAttentionBackend& backend) {
    DenseOnly(backend);
    backend.hg_prefix_decode_varlen_fwd_ = reinterpret_cast<void*>(&Stub);
  }

 private:
  static void Stub() {}
  bool had_mode_ = false;
  std::string old_mode_;
};

TEST_F(HygonFlashAttentionBackendTest, AutoFailureRemainsReadyOnRepeatedCalls) {
  auto backend = Make("auto");
  int loads = 0;
  auto loader = [&]() {
    ++loads;
    return false;
  };
  EXPECT_TRUE(Init(*backend, loader));
  EXPECT_TRUE(Init(*backend, loader));
  EXPECT_TRUE(backend->Ready());
  EXPECT_FALSE(backend->UseDas());
  EXPECT_EQ(loads, 1);
}

TEST_F(HygonFlashAttentionBackendTest, PartialAutoRetainsIndependentDenseCapability) {
  auto backend = Make("auto");
  auto loader = [&]() {
    DenseOnly(*backend);
    return false;
  };
  EXPECT_TRUE(Init(*backend, loader));
  EXPECT_TRUE(backend->UseDas());
  EXPECT_NE(backend->mha_varlen_fwd(), nullptr);
  EXPECT_EQ(backend->hg_prefix_prefill_varlen_fwd(), nullptr);
  EXPECT_EQ(backend->hg_prefix_decode_varlen_fwd(), nullptr);
}

TEST_F(HygonFlashAttentionBackendTest, StrictFailureRemainsUnusable) {
  auto backend = Make("das");
  int loads = 0;
  auto loader = [&]() {
    ++loads;
    DenseOnly(*backend);
    return false;
  };
  EXPECT_FALSE(Init(*backend, loader));
  EXPECT_FALSE(Init(*backend, loader));
  EXPECT_FALSE(backend->Ready());
  EXPECT_FALSE(backend->UseDas());
  EXPECT_EQ(loads, 1);
}

TEST_F(HygonFlashAttentionBackendTest, NaiveSkipsLoadingAndCachesMode) {
  auto backend = Make("naive");
  int loads = 0;
  EXPECT_TRUE(Init(*backend, [&]() {
    ++loads;
    return false;
  }));
  setenv("KSANA_DCU_ATTN_BACKEND", "das", 1);
  EXPECT_TRUE(Init(*backend, [&]() {
    ++loads;
    return false;
  }));
  EXPECT_FALSE(backend->UseDas());
  EXPECT_EQ(loads, 0);
}

TEST_F(HygonFlashAttentionBackendTest, LoaderExceptionClearsPartialCapabilities) {
  auto backend = Make("auto");
  EXPECT_TRUE(Init(*backend, [&]() -> bool {
    DenseOnly(*backend);
    throw std::runtime_error("load failure");
  }));
  EXPECT_TRUE(backend->Ready());
  EXPECT_FALSE(backend->UseDas());
  EXPECT_EQ(backend->mha_varlen_fwd(), nullptr);
}

TEST_F(HygonFlashAttentionBackendTest, ConcurrentInitializationPublishesOnce) {
  auto backend = Make("das");
  std::atomic<int> loads{0}, ready{0};
  std::vector<std::thread> callers;
  for (int i = 0; i < 8; ++i)
    callers.emplace_back([&]() {
      if (Init(*backend, [&]() {
            ++loads;
            Complete(*backend);
            return true;
          }))
        ++ready;
    });
  for (auto& caller : callers) caller.join();
  EXPECT_EQ(loads, 1);
  EXPECT_EQ(ready, 8);
  EXPECT_TRUE(backend->Ready());
  EXPECT_TRUE(backend->UseDas());
}

}  // namespace ksana_llm
#endif
