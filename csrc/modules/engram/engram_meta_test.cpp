/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_meta.h"

#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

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

// Build the spec the way the model config parser will, straight from config.json.
EngramMetaSpec LoadSpec(const std::string& model_dir) {
  std::ifstream input(model_dir + "/config.json");
  nlohmann::json config;
  input >> config;

  EngramMetaSpec spec;
  spec.model_dir = model_dir;
  EXPECT_TRUE(ParseEngramMetaSpec(config, spec).OK());
  return spec;
}

void ExpectMatchesSpec(const EngramMeta& meta, const EngramMetaSpec& spec) {
  EXPECT_EQ(meta.n_vocab, spec.vocab_size);
  EXPECT_EQ(meta.compressed_vocab_size, spec.compressed_vocab_size);
  ASSERT_EQ(static_cast<size_t>(meta.n_layers), spec.layer_ids.size());
  EXPECT_EQ(meta.max_ngram_size, spec.max_ngram_size);
  EXPECT_EQ(meta.n_heads, spec.n_heads);
  EXPECT_EQ(meta.head_dim, spec.head_dim);

  // The compression map must cover the whole vocab and use exactly the compressed range,
  // otherwise every n-gram would hash into the wrong bucket.
  ASSERT_EQ(meta.token_map.size(), static_cast<size_t>(spec.vocab_size));
  const int32_t max_compressed = *std::max_element(meta.token_map.begin(), meta.token_map.end());
  EXPECT_EQ(max_compressed + 1, spec.compressed_vocab_size);

  const size_t n_hash_cols = static_cast<size_t>(meta.n_hash_cols());
  ASSERT_EQ(meta.primes.size(), static_cast<size_t>(meta.n_layers) * n_hash_cols);
  ASSERT_EQ(meta.offsets.size(), static_cast<size_t>(meta.n_layers) * n_hash_cols);
  ASSERT_EQ(meta.multipliers.size(), static_cast<size_t>(meta.n_layers) * spec.max_ngram_size);
  for (int layer = 0; layer < meta.n_layers; ++layer) {
    int64_t rows = 0;
    for (size_t col = 0; col < n_hash_cols; ++col) {
      rows += meta.primes[static_cast<size_t>(layer) * n_hash_cols + col];
    }
    EXPECT_EQ(rows, spec.num_embeddings[static_cast<size_t>(layer)])
        << "sum(primes) must equal engram_num_embeddings for layer " << layer;
  }

  // Offsets carve each layer's table into disjoint per-(n-gram, head) bucket ranges.
  for (int layer = 0; layer < meta.n_layers; ++layer) {
    int64_t running = 0;
    for (size_t col = 0; col < n_hash_cols; ++col) {
      EXPECT_EQ(meta.offsets[static_cast<size_t>(layer) * n_hash_cols + col], running);
      running += meta.primes[static_cast<size_t>(layer) * n_hash_cols + col];
    }
  }
}

class EngramMetaLoaderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const std::string source = GetSourceModelDir();
    if (!std::filesystem::exists(source + "/tokenizer.json") ||
        !std::filesystem::exists(source + "/config.json")) {
      GTEST_SKIP() << "no model checkout at " << source
                   << "; set KSANA_ENGRAM_TEST_MODEL_DIR to a DeepSeek-V4.1-Flash directory";
    }
    // Work on a copy so the generated blob lands in tmp instead of the model directory,
    // which also lets the corruption test safely rewrite it.
    root_ = std::filesystem::temp_directory_path() / ("engram_meta_test_" + std::to_string(::getpid()));
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_ / "model");
    std::filesystem::copy(source + "/config.json", root_ / "model" / "config.json");
    std::filesystem::copy(source + "/tokenizer.json", root_ / "model" / "tokenizer.json");
    model_dir_ = (root_ / "model").string();

    // Point HOME at the temp root so the fallback cache dir and its lock file are isolated too.
    const char* home = std::getenv("HOME");
    had_home_ = home != nullptr;
    old_home_ = had_home_ ? home : "";
    const std::string new_home = root_.string();
    ::setenv("HOME", new_home.c_str(), 1);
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
};

TEST_F(EngramMetaLoaderTest, InvalidSpecIsRejected) {
  EngramMeta meta;
  EXPECT_FALSE(EngramMetaLoader::LoadOrGenerate(EngramMetaSpec{}, meta).OK());
}

TEST_F(EngramMetaLoaderTest, ParsesSpecFromNestedTextConfig) {
  std::ifstream input(model_dir_ + "/config.json");
  nlohmann::json config;
  input >> config;

  EngramMetaSpec spec;
  spec.model_dir = "/caller/owned/path";
  ASSERT_TRUE(ParseEngramMetaSpec(config, spec).OK());
  EXPECT_EQ(spec.model_dir, "/caller/owned/path")
      << "the parser must not clear model_dir, or the loader loses the model directory";
  EXPECT_GT(spec.vocab_size, 0);
  EXPECT_FALSE(spec.layer_ids.empty());
  EXPECT_EQ(spec.layer_ids.size(), spec.num_embeddings.size());
  EXPECT_GE(spec.max_ngram_size, 2);
  EXPECT_GT(spec.n_heads, 0);
  EXPECT_GT(spec.head_dim, 0);
  EXPECT_GT(spec.compressed_vocab_size, 0);
}

TEST_F(EngramMetaLoaderTest, RejectsConfigsThatCannotDescribeEngram) {
  EngramMetaSpec spec;

  nlohmann::json empty = nlohmann::json::object();
  EXPECT_FALSE(ParseEngramMetaSpec(empty, spec).OK()) << "no engram_layer_ids at all";

  nlohmann::json mismatched = {{"engram_layer_ids", {1, 14}},
                               {"engram_num_embeddings", {384006168}},
                               {"vocab_size", 129280},
                               {"engram_max_ngram_size", 4},
                               {"engram_vocab_size", 16000000},
                               {"engram_n_heads", 8},
                               {"engram_head_dim", 256},
                               {"engram_compressed_vocab_size", 99092}};
  EXPECT_FALSE(ParseEngramMetaSpec(mismatched, spec).OK()) << "layer count and table count must agree";
}

TEST_F(EngramMetaLoaderTest, RejectsCountsWrittenAsFloats) {
  nlohmann::json config = {{"engram_layer_ids", {1}},
                           {"engram_num_embeddings", {384006168}},
                           {"vocab_size", 129280},
                           {"engram_max_ngram_size", 4.0},
                           {"engram_vocab_size", 16000000},
                           {"engram_n_heads", 8},
                           {"engram_head_dim", 256},
                           {"engram_compressed_vocab_size", 99092}};
  EngramMetaSpec spec;
  EXPECT_FALSE(ParseEngramMetaSpec(config, spec).OK())
      << "a count written as 4.0 is a typo; truncating it would silently change every hash";
}

TEST_F(EngramMetaLoaderTest, GeneratesAndValidates) {
  const EngramMetaSpec spec = LoadSpec(model_dir_);
  EngramMeta meta;
  ASSERT_TRUE(EngramMetaLoader::LoadOrGenerate(spec, meta).OK());
  ASSERT_TRUE(std::filesystem::exists(BlobPath()));
  ExpectMatchesSpec(meta, spec);
}

TEST_F(EngramMetaLoaderTest, SecondLoadReusesExistingBlob) {
  const EngramMetaSpec spec = LoadSpec(model_dir_);
  EngramMeta first;
  ASSERT_TRUE(EngramMetaLoader::LoadOrGenerate(spec, first).OK());
  ASSERT_TRUE(std::filesystem::exists(BlobPath()));

  std::filesystem::file_time_type written = std::filesystem::last_write_time(BlobPath());
  EngramMeta second;
  ASSERT_TRUE(EngramMetaLoader::LoadOrGenerate(spec, second).OK());
  // A regeneration would rewrite the file and bump its mtime.
  EXPECT_EQ(std::filesystem::last_write_time(BlobPath()), written);
  EXPECT_EQ(first.token_map, second.token_map);
  EXPECT_EQ(first.primes, second.primes);
}

TEST_F(EngramMetaLoaderTest, CorruptedBlobIsDetectedAndRegenerated) {
  const EngramMetaSpec spec = LoadSpec(model_dir_);
  EngramMeta meta;
  ASSERT_TRUE(EngramMetaLoader::LoadOrGenerate(spec, meta).OK());

  // Truncate the payload. The header (and therefore the fingerprint) stays intact, so only
  // the length check can catch this.
  std::filesystem::resize_file(BlobPath(), std::filesystem::file_size(BlobPath()) - 16);

  EngramMeta healed;
  ASSERT_TRUE(EngramMetaLoader::LoadOrGenerate(spec, healed).OK());
  ExpectMatchesSpec(healed, spec);
}

}  // namespace
}  // namespace ksana_llm
