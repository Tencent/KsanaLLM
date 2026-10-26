/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "kernels/nvidia/triton_wrapper.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace ksana_llm {

namespace {

namespace fs = std::filesystem;

void WriteEmptyFile(const fs::path& path) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path);
  out << "{}";
}

// RAII helper: snapshot an env var on construction and restore it on
// destruction, so mutating it inside a test never leaks into other tests.
class ScopedEnv {
 public:
  explicit ScopedEnv(const char* name) : name_(name) {
    const char* value = std::getenv(name);
    if (value != nullptr) {
      had_value_ = true;
      old_value_ = value;
    }
  }

  ~ScopedEnv() {
    if (had_value_) {
      setenv(name_.c_str(), old_value_.c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
  }

  void Set(const std::string& value) { setenv(name_.c_str(), value.c_str(), /*overwrite=*/1); }
  void Unset() { unsetenv(name_.c_str()); }

 private:
  std::string name_;
  bool had_value_ = false;
  std::string old_value_;
};

class ScopedCwd {
 public:
  explicit ScopedCwd(const fs::path& path) : old_(fs::current_path()) { fs::current_path(path); }
  ~ScopedCwd() { fs::current_path(old_); }

 private:
  fs::path old_;
};

}  // namespace

// Covers TritonWrapper::InitKernelsDir()'s single-directory selection by
// priority: KSANA_TRITON_KERNEL_PATH > cmake-baked absolute TRITON_KERNEL_PATH.
class TritonWrapperInitKernelsDirTest : public testing::Test {
 protected:
  ScopedEnv triton_path_env_{"KSANA_TRITON_KERNEL_PATH"};

  fs::path MakeIsolatedCwd() {
    fs::path dir = fs::path(testing::TempDir()) / "ksana_triton_cwd" /
                   ::testing::UnitTest::GetInstance()->current_test_info()->name() / "cwd";
    fs::remove_all(dir.parent_path());
    fs::create_directories(dir);
    return dir;
  }
};

TEST_F(TritonWrapperInitKernelsDirTest, PrefersExplicitEnvOverride) {
  const fs::path cwd = MakeIsolatedCwd();
  fs::create_directories(cwd.parent_path() / "triton_kernel_files");
  ScopedCwd in_cwd(cwd);
  triton_path_env_.Set("/opt/custom/ksana");

  TritonWrapper wrapper;
  EXPECT_EQ(wrapper.GetKernelsDir(), "/opt/custom/ksana/triton_kernel_files");
}

TEST_F(TritonWrapperInitKernelsDirTest, FallsBackToCompiledDefaultWhenEnvUnset) {
  ScopedCwd in_cwd(MakeIsolatedCwd());
  triton_path_env_.Unset();

  TritonWrapper wrapper;
  EXPECT_EQ(wrapper.GetKernelsDir(), TRITON_KERNEL_PATH);
}

TEST_F(TritonWrapperInitKernelsDirTest, EmptyEnvFallsBackToCompiledDefault) {
  ScopedCwd in_cwd(MakeIsolatedCwd());
  triton_path_env_.Set("");

  TritonWrapper wrapper;
  EXPECT_EQ(wrapper.GetKernelsDir(), TRITON_KERNEL_PATH);
}

TEST_F(TritonWrapperInitKernelsDirTest, CompiledDefaultIsIndependentOfCwd) {
  ScopedCwd in_cwd(MakeIsolatedCwd());
  triton_path_env_.Unset();

  TritonWrapper wrapper;
  EXPECT_EQ(wrapper.GetKernelsDir(), TRITON_KERNEL_PATH);
  EXPECT_NE(wrapper.GetKernelsDir(), "../triton_kernel_files");
}

TEST_F(TritonWrapperInitKernelsDirTest, ReResolvesOnSubsequentCall) {
  ScopedCwd in_cwd(MakeIsolatedCwd());
  triton_path_env_.Unset();

  TritonWrapper wrapper;
  EXPECT_EQ(wrapper.GetKernelsDir(), TRITON_KERNEL_PATH);

  triton_path_env_.Set("/opt/custom/ksana");
  wrapper.InitKernelsDir();
  EXPECT_EQ(wrapper.GetKernelsDir(), "/opt/custom/ksana/triton_kernel_files");
}

TEST_F(TritonWrapperInitKernelsDirTest, SetKernelsDirOverrides) {
  ScopedCwd in_cwd(MakeIsolatedCwd());
  triton_path_env_.Unset();

  TritonWrapper wrapper;
  wrapper.SetKernelsDir("/explicit/dir");
  EXPECT_EQ(wrapper.GetKernelsDir(), "/explicit/dir");
}

class TritonWrapperResolveArtifactTest : public TritonWrapperInitKernelsDirTest {
 protected:
  fs::path MakeRoot() {
    fs::path root = fs::path(testing::TempDir()) / "ksana_triton_resolve" /
                    ::testing::UnitTest::GetInstance()->current_test_info()->name();
    fs::remove_all(root);
    fs::create_directories(root);
    return root;
  }
};

TEST_F(TritonWrapperResolveArtifactTest, HitsJobSubdirectory) {
  triton_path_env_.Unset();
  TritonWrapper wrapper;
  const fs::path root = MakeRoot();
  const fs::path expected = root / "kda" / "stem.json";
  WriteEmptyFile(expected);
  wrapper.SetKernelsDir(root.string());
  EXPECT_EQ(wrapper.ResolveKernelArtifact("stem", ".json"), expected.string());
}

TEST_F(TritonWrapperResolveArtifactTest, IgnoresFlatRootFile) {
  triton_path_env_.Unset();
  TritonWrapper wrapper;
  const fs::path root = MakeRoot();
  WriteEmptyFile(root / "stem.json");
  wrapper.SetKernelsDir(root.string());
  EXPECT_THROW(wrapper.ResolveKernelArtifact("stem", ".json"), std::runtime_error);
}

TEST_F(TritonWrapperResolveArtifactTest, PrefersSubdirWhenFlatAlsoPresent) {
  triton_path_env_.Unset();
  TritonWrapper wrapper;
  const fs::path root = MakeRoot();
  WriteEmptyFile(root / "stem.json");
  const fs::path expected = root / "kda" / "stem.json";
  WriteEmptyFile(expected);
  wrapper.SetKernelsDir(root.string());
  EXPECT_EQ(wrapper.ResolveKernelArtifact("stem", ".json"), expected.string());
}

TEST_F(TritonWrapperResolveArtifactTest, ThrowsWhenTwoJobSubdirsMatch) {
  triton_path_env_.Unset();
  TritonWrapper wrapper;
  const fs::path root = MakeRoot();
  WriteEmptyFile(root / "fused_moe" / "stem.json");
  WriteEmptyFile(root / "kda" / "stem.json");
  wrapper.SetKernelsDir(root.string());
  EXPECT_THROW(wrapper.ResolveKernelArtifact("stem", ".json"), std::runtime_error);
}

TEST_F(TritonWrapperResolveArtifactTest, SkipsMd5SumDirectory) {
  triton_path_env_.Unset();
  TritonWrapper wrapper;
  const fs::path root = MakeRoot();
  WriteEmptyFile(root / "md5_sum" / "stem.json");
  wrapper.SetKernelsDir(root.string());
  EXPECT_THROW(wrapper.ResolveKernelArtifact("stem", ".json"), std::runtime_error);
}

TEST_F(TritonWrapperResolveArtifactTest, SkipsMd5SumInsideJobSubdir) {
  triton_path_env_.Unset();
  TritonWrapper wrapper;
  const fs::path root = MakeRoot();
  WriteEmptyFile(root / "kda" / "md5_sum" / "stem.json");
  wrapper.SetKernelsDir(root.string());
  EXPECT_THROW(wrapper.ResolveKernelArtifact("stem", ".json"), std::runtime_error);
}

// FindTritonKernel: 非抛错的 Init 期探测。判据与 ResolveKernelArtifact 一致，
// 但要求 cubin 与 json 成对、且绝不抛异常（返回 nullopt）。
class TritonWrapperFindKernelTest : public testing::Test {
 protected:
  fs::path MakeRoot() {
    fs::path root = fs::path(testing::TempDir()) / "ksana_triton_find" /
                    ::testing::UnitTest::GetInstance()->current_test_info()->name();
    fs::remove_all(root);
    fs::create_directories(root);
    return root;
  }

  // "_quant_tensor_kernel" 在 kernel_key_map_ 注册的键序为 {"N"}，
  // 拼出的完整名 = _quant_tensor_kernel_N_<N>。
  const std::unordered_map<std::string, std::string> n128_map_ = {{"N", "128"}};
};

TEST_F(TritonWrapperFindKernelTest, FoundWhenCubinAndJsonPaired) {
  TritonWrapper wrapper;
  const fs::path root = MakeRoot();
  WriteEmptyFile(root / "kda" / "_quant_tensor_kernel_N_128.cubin");
  WriteEmptyFile(root / "kda" / "_quant_tensor_kernel_N_128.json");
  wrapper.SetKernelsDir(root.string());
  const auto found = wrapper.FindTritonKernel("_quant_tensor_kernel", n128_map_);
  ASSERT_TRUE(found.has_value());
  EXPECT_EQ(*found, "_quant_tensor_kernel_N_128");
}

TEST_F(TritonWrapperFindKernelTest, FailsWhenJsonMissing) {
  TritonWrapper wrapper;
  const fs::path root = MakeRoot();
  WriteEmptyFile(root / "kda" / "_quant_tensor_kernel_N_128.cubin");
  wrapper.SetKernelsDir(root.string());
  EXPECT_FALSE(wrapper.FindTritonKernel("_quant_tensor_kernel", n128_map_).has_value());
}

TEST_F(TritonWrapperFindKernelTest, FailsWhenArtifactAbsent) {
  TritonWrapper wrapper;
  wrapper.SetKernelsDir(MakeRoot().string());
  EXPECT_FALSE(wrapper.FindTritonKernel("_quant_tensor_kernel", n128_map_).has_value());
}

TEST_F(TritonWrapperFindKernelTest, FailsWhenAmbiguousAcrossJobDirs) {
  TritonWrapper wrapper;
  const fs::path root = MakeRoot();
  WriteEmptyFile(root / "fused_moe" / "_quant_tensor_kernel_N_128.cubin");
  WriteEmptyFile(root / "fused_moe" / "_quant_tensor_kernel_N_128.json");
  WriteEmptyFile(root / "kda" / "_quant_tensor_kernel_N_128.cubin");
  WriteEmptyFile(root / "kda" / "_quant_tensor_kernel_N_128.json");
  wrapper.SetKernelsDir(root.string());
  EXPECT_FALSE(wrapper.FindTritonKernel("_quant_tensor_kernel", n128_map_).has_value());
}

TEST_F(TritonWrapperFindKernelTest, FailsForUnregisteredBaseName) {
  TritonWrapper wrapper;
  const fs::path root = MakeRoot();
  WriteEmptyFile(root / "kda" / "no_such_kernel.cubin");
  WriteEmptyFile(root / "kda" / "no_such_kernel.json");
  wrapper.SetKernelsDir(root.string());
  EXPECT_FALSE(wrapper.FindTritonKernel("no_such_kernel", {}).has_value());
}

TEST_F(TritonWrapperFindKernelTest, FailsWhenKeyMissing) {
  TritonWrapper wrapper;
  const fs::path root = MakeRoot();
  WriteEmptyFile(root / "kda" / "_quant_tensor_kernel_N_128.cubin");
  WriteEmptyFile(root / "kda" / "_quant_tensor_kernel_N_128.json");
  wrapper.SetKernelsDir(root.string());
  // 键序要求 N，但 map 未提供 → 拼不出文件名。
  EXPECT_FALSE(wrapper.FindTritonKernel("_quant_tensor_kernel", {}).has_value());
}

}  // namespace ksana_llm
