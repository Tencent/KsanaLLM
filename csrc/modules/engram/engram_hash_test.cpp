/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_hash.h"

#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "modules/engram/engram_meta.h"
#include "nlohmann/json.hpp"
#include "tests/test.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {

constexpr char kDefaultModelDir[] = "/home/yancyliu/models/DeepSeek-V4.1-Flash";

std::string GetSourceModelDir() {
  const char* env = std::getenv("KSANA_ENGRAM_TEST_MODEL_DIR");
  return (env != nullptr && *env != '\0') ? std::string(env) : std::string(kDefaultModelDir);
}

EngramMetaSpec LoadSpec(const std::string& model_dir) {
  std::ifstream input(model_dir + "/config.json");
  nlohmann::json config;
  input >> config;

  EngramMetaSpec spec;
  spec.model_dir = model_dir;
  EXPECT_TRUE(ParseEngramMetaSpec(config, spec).OK());
  return spec;
}

std::string FindReferenceScript() {
  const std::string relative = "csrc/modules/engram/engram_hash_reference.py";
  for (const std::string prefix : {"", "../", "../../", "../../../"}) {
    const std::string candidate = prefix + relative;
    if (access(candidate.c_str(), F_OK) == 0) {
      return candidate;
    }
  }
  return "";
}

// Requests plus expected hash ids emitted by engram_hash_reference.py.
struct ReferenceCase {
  std::vector<std::vector<int32_t>> histories;
  std::vector<std::vector<int32_t>> tokens;
  std::vector<int64_t> expected;
};

bool ReadReferenceCase(const std::string& path, ReferenceCase& out) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return false;
  }
  std::string blob((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  size_t cursor = 0;
  auto read = [&](void* dst, size_t bytes) {
    if (cursor + bytes > blob.size()) {
      return false;
    }
    std::memcpy(dst, blob.data() + cursor, bytes);
    cursor += bytes;
    return true;
  };
  auto read_vector = [&](std::vector<int32_t>& dst, size_t count) {
    dst.resize(count);
    return read(dst.data(), count * sizeof(int32_t));
  };

  char magic[9] = {0};
  uint32_t request_num = 0;
  if (!read(magic, 9) || std::memcmp(magic, "ENGRAMREF", 9) != 0) return false;
  if (!read(&request_num, sizeof(request_num))) return false;

  out.histories.resize(request_num);
  out.tokens.resize(request_num);
  for (uint32_t i = 0; i < request_num; ++i) {
    uint32_t history_size = 0, token_num = 0;
    if (!read(&history_size, sizeof(history_size))) return false;
    if (!read(&token_num, sizeof(token_num))) return false;
    if (!read_vector(out.histories[i], history_size)) return false;
    if (!read_vector(out.tokens[i], token_num)) return false;
  }

  uint64_t expected_num = 0;
  if (!read(&expected_num, sizeof(expected_num))) return false;
  out.expected.resize(expected_num);
  return read(out.expected.data(), expected_num * sizeof(int64_t));
}

class EngramHashMapTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const std::string source = GetSourceModelDir();
    if (!std::filesystem::exists(source + "/tokenizer.json") ||
        !std::filesystem::exists(source + "/config.json")) {
      GTEST_SKIP() << "no model checkout at " << source << "; set KSANA_ENGRAM_TEST_MODEL_DIR";
    }
    root_ = std::filesystem::temp_directory_path() / ("engram_hash_test_" + std::to_string(::getpid()));
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_ / "model");
    std::filesystem::copy(source + "/config.json", root_ / "model" / "config.json");
    std::filesystem::copy(source + "/tokenizer.json", root_ / "model" / "tokenizer.json");
    model_dir_ = (root_ / "model").string();

    const char* home = std::getenv("HOME");
    had_home_ = home != nullptr;
    old_home_ = had_home_ ? home : "";
    const std::string new_home = root_.string();
    ::setenv("HOME", new_home.c_str(), 1);

    ASSERT_TRUE(EngramMetaLoader::LoadOrGenerate(LoadSpec(model_dir_), meta_).OK());
  }

  void TearDown() override {
    if (had_home_) {
      ::setenv("HOME", old_home_.c_str(), 1);
    } else {
      ::unsetenv("HOME");
    }
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
  }

  std::string BlobPath() const { return model_dir_ + "/engram_meta.bin"; }

  std::filesystem::path root_;
  std::string model_dir_;
  std::string old_home_;
  bool had_home_ = false;
  EngramMeta meta_;
};

TEST_F(EngramHashMapTest, MatchesReferenceImplementation) {
  const std::string script = FindReferenceScript();
  ASSERT_FALSE(script.empty()) << "engram_hash_reference.py not found";
  const std::string reference = (root_ / "hash_ref.bin").string();
  const std::string command = "python3 '" + script + "' --meta '" + BlobPath() + "' --out '" + reference + "'";
  ASSERT_EQ(std::system(command.c_str()), 0) << "reference generator failed: " << command;

  ReferenceCase expected;
  ASSERT_TRUE(ReadReferenceCase(reference, expected)) << "cannot parse " << reference;

  std::vector<EngramHashRequest> requests;
  requests.reserve(expected.tokens.size());
  size_t total_tokens = 0;
  for (size_t i = 0; i < expected.tokens.size(); ++i) {
    EngramHashRequest request;
    request.history = expected.histories[i].empty() ? nullptr : expected.histories[i].data();
    request.history_size = expected.histories[i].size();
    request.tokens = expected.tokens[i].empty() ? nullptr : expected.tokens[i].data();
    request.token_num = expected.tokens[i].size();
    total_tokens += request.token_num;
    requests.push_back(request);
  }
  ASSERT_GT(total_tokens, 0u);

  const EngramHashMap hash_map(meta_);
  std::vector<int64_t> actual;
  ASSERT_TRUE(hash_map.ComputeHashIds(requests, actual).OK());
  ASSERT_EQ(actual.size(), expected.expected.size());

  size_t mismatches = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    if (actual[i] != expected.expected[i]) {
      if (mismatches < 5) {
        const size_t n_hash_cols = static_cast<size_t>(meta_.n_hash_cols());
        const size_t token = i / (static_cast<size_t>(meta_.n_layers) * n_hash_cols);
        const size_t col = i % n_hash_cols;
        ADD_FAILURE() << "hash mismatch at token " << token << " layer " << (i / n_hash_cols) % meta_.n_layers
                      << " col " << col << ": got " << actual[i] << ", want " << expected.expected[i];
      }
      ++mismatches;
    }
  }
  EXPECT_EQ(mismatches, 0u) << mismatches << " of " << actual.size() << " hash ids differ from the reference";
}

TEST_F(EngramHashMapTest, HashIdsStayInsideTheirBucketRanges) {
  // Every hash id must land in the disjoint prime-sized range owned by its (n-gram, head),
  // otherwise lookups would read another bucket's rows.
  const std::vector<int32_t> tokens = {5, 17, 300, 90000, 1, 42};
  const EngramHashRequest request{nullptr, 0, tokens.data(), tokens.size()};

  const EngramHashMap hash_map(meta_);
  std::vector<int64_t> hash_ids;
  ASSERT_TRUE(hash_map.ComputeHashIds({request}, hash_ids).OK());

  const size_t n_hash_cols = static_cast<size_t>(meta_.n_hash_cols());
  for (size_t token = 0; token < tokens.size(); ++token) {
    for (int layer = 0; layer < meta_.n_layers; ++layer) {
      for (size_t col = 0; col < n_hash_cols; ++col) {
        const size_t index = (token * static_cast<size_t>(meta_.n_layers) + layer) * n_hash_cols + col;
        const int64_t offset = meta_.offsets[static_cast<size_t>(layer) * n_hash_cols + col];
        const int64_t prime = meta_.primes[static_cast<size_t>(layer) * n_hash_cols + col];
        EXPECT_GE(hash_ids[index], offset);
        EXPECT_LT(hash_ids[index], offset + prime);
      }
    }
  }
}

TEST_F(EngramHashMapTest, SequenceStartIsFullyPadded) {
  // At position 0 every look-back is out of range, so all n-grams collapse onto the pad token.
  const EngramHashMap hash_map(meta_);
  const int32_t token = 1234;
  const int32_t compressed = hash_map.Compress(token);
  const int32_t pad = hash_map.compressed_pad_id();

  std::vector<int64_t> at_start;
  ASSERT_TRUE(hash_map.ComputeHashIds({{nullptr, 0, &compressed, 1}}, at_start).OK());

  // Feed the same token preceded by enough pad tokens: identical hashes prove the padding rule.
  std::vector<int32_t> padded(meta_.max_ngram_size - 1, pad);
  std::vector<int32_t> seq = padded;
  seq.push_back(compressed);
  std::vector<int64_t> with_pads;
  const EngramHashRequest request{seq.data(), seq.size() - 1, seq.data() + seq.size() - 1, 1};
  ASSERT_TRUE(hash_map.ComputeHashIds({request}, with_pads).OK());
  EXPECT_EQ(at_start, with_pads);
}

TEST_F(EngramHashMapTest, DeadTokenBlocksLongerNgrams) {
  const EngramHashMap hash_map(meta_);
  const int32_t pad = hash_map.compressed_pad_id();
  const std::vector<int32_t> history = {7, EngramHashMap::kDeadToken, 9};
  const std::vector<int32_t> tokens = {11};

  std::vector<int64_t> with_dead;
  ASSERT_TRUE(hash_map.ComputeHashIds({{history.data(), history.size(), tokens.data(), 1}}, with_dead).OK());

  // Once look-back hits DEAD the slot and every longer one is padded. History is ordered
  // oldest-first, so the blocked slots are history[1] and history[0]; history[2] is still read.
  std::vector<int32_t> replaced = {pad, pad, 9};
  std::vector<int64_t> with_pad;
  ASSERT_TRUE(hash_map.ComputeHashIds({{replaced.data(), replaced.size(), tokens.data(), 1}}, with_pad).OK());
  EXPECT_EQ(with_dead, with_pad);
}

TEST_F(EngramHashMapTest, EmptyRequestsProduceNoOutput) {
  const EngramHashMap hash_map(meta_);
  std::vector<int64_t> hash_ids;
  ASSERT_TRUE(hash_map.ComputeHashIds({}, hash_ids).OK());
  EXPECT_TRUE(hash_ids.empty());
}

}  // namespace
}  // namespace ksana_llm
