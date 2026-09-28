/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_meta.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "utils/logger.h"

namespace ksana_llm {
namespace {

constexpr char kMagic[] = "KSENGRAM";
constexpr uint32_t kFormatVersion = 1;

constexpr uint64_t kFnvOffset = 0xCBF29CE484222325ull;
constexpr uint64_t kFnvPrime = 0x100000001B3ull;

// Locks are an optimization, not a correctness requirement: see LoadOrGenerate.
constexpr char kLockName[] = "engram_meta.lock";

std::string JoinInts(const std::vector<int64_t>& values) {
  std::string out;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) out += ",";
    out += std::to_string(values[i]);
  }
  return out;
}

std::string JoinInts(const std::vector<int>& values) {
  std::string out;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) out += ",";
    out += std::to_string(values[i]);
  }
  return out;
}

uint64_t Fnv1a64(const std::string& text) {
  uint64_t digest = kFnvOffset;
  for (unsigned char byte : text) {
    digest ^= byte;
    digest *= kFnvPrime;
  }
  return digest;
}

std::string ShellQuote(const std::string& value) {
  std::string out = "'";
  for (char c : value) {
    if (c == '\'') {
      out += "'\\''";
    } else {
      out += c;
    }
  }
  out += "'";
  return out;
}

bool IsWritableDirectory(const std::string& dir) {
  const std::string probe = dir + "/.engram_write_probe." + std::to_string(::getpid());
  {
    std::ofstream file(probe);
    if (!file) {
      return false;
    }
  }
  std::error_code ec;
  std::filesystem::remove(probe, ec);
  return true;
}

// Read `count` little-endian values of type T. Returns false when the buffer is short.
template <typename T>
bool ReadVector(const char*& cursor, const char* end, size_t count, std::vector<T>& out) {
  const size_t bytes = count * sizeof(T);
  if (bytes > static_cast<size_t>(end - cursor)) {
    return false;
  }
  out.resize(count);
  if (bytes > 0) {
    std::memcpy(out.data(), cursor, bytes);
    cursor += bytes;
  }
  return true;
}

template <typename T>
bool ReadScalar(const char*& cursor, const char* end, T& out) {
  if (sizeof(T) > static_cast<size_t>(end - cursor)) {
    return false;
  }
  std::memcpy(&out, cursor, sizeof(T));
  cursor += sizeof(T);
  return true;
}

}  // namespace

namespace {

// Read `key` as T, failing when the field is missing or not a number.
template <typename T>
Status ReadIntField(const nlohmann::json& config, const std::string& key, T& out) {
  auto it = config.find(key);
  // Every field read here is a count, so a float is a typo in the config rather than a value to
  // truncate: 4.0 for a layer count would silently change every hash if it were accepted.
  if (it == config.end() || !it->is_number_integer()) {
    return Status(RetCode::RET_INVALID_ARGUMENT, fmt::format("engram config is missing integer field '{}'", key));
  }
  out = it->get<T>();
  return Status();
}

template <typename T>
Status ReadIntArrayField(const nlohmann::json& config, const std::string& key, std::vector<T>& out) {
  auto it = config.find(key);
  if (it == config.end() || !it->is_array()) {
    return Status(RetCode::RET_INVALID_ARGUMENT, fmt::format("engram config is missing array field '{}'", key));
  }
  out.clear();
  for (const auto& value : *it) {
    if (!value.is_number_integer()) {
      return Status(RetCode::RET_INVALID_ARGUMENT,
                    fmt::format("engram config field '{}' has a non-integer entry", key));
    }
    out.push_back(value.get<T>());
  }
  return Status();
}

}  // namespace

Status ParseEngramMetaSpec(const nlohmann::json& config_json, EngramMetaSpec& spec) {
  const nlohmann::json* config = &config_json;
  if (config_json.contains("text_config") && config_json["text_config"].is_object() &&
      config_json["text_config"].contains("engram_layer_ids")) {
    config = &config_json["text_config"];
  }

  if (!config->contains("engram_layer_ids")) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "config has no engram_layer_ids; engram is not enabled here");
  }

  EngramMetaSpec parsed;
  // Carry over what the config cannot supply. Any field added to EngramMetaSpec that does not
  // come from config.json must be copied here, or it gets silently dropped -- model_dir was
  // lost this way once, which broke every load that happened to reuse a spec.
  parsed.model_dir = spec.model_dir;
  STATUS_CHECK_RETURN(ReadIntField(*config, "vocab_size", parsed.vocab_size));
  STATUS_CHECK_RETURN(ReadIntField(*config, "engram_max_ngram_size", parsed.max_ngram_size));
  STATUS_CHECK_RETURN(ReadIntField(*config, "engram_vocab_size", parsed.engram_vocab_size));
  STATUS_CHECK_RETURN(ReadIntField(*config, "engram_n_heads", parsed.n_heads));
  STATUS_CHECK_RETURN(ReadIntField(*config, "engram_head_dim", parsed.head_dim));
  STATUS_CHECK_RETURN(ReadIntField(*config, "engram_compressed_vocab_size", parsed.compressed_vocab_size));
  STATUS_CHECK_RETURN(ReadIntArrayField(*config, "engram_layer_ids", parsed.layer_ids));
  STATUS_CHECK_RETURN(ReadIntArrayField(*config, "engram_num_embeddings", parsed.num_embeddings));

  // pad_token_id has a model-independent default, so it is tolerated when absent.
  if (config->contains("engram_pad_token_id") && (*config)["engram_pad_token_id"].is_number()) {
    parsed.pad_token_id = (*config)["engram_pad_token_id"].get<int>();
  }

  if (parsed.layer_ids.empty()) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram_layer_ids is empty");
  }
  if (parsed.layer_ids.size() != parsed.num_embeddings.size()) {
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  fmt::format("engram_layer_ids has {} entries but engram_num_embeddings has {}",
                              parsed.layer_ids.size(), parsed.num_embeddings.size()));
  }
  if (parsed.max_ngram_size < 2 || parsed.n_heads <= 0 || parsed.head_dim <= 0 || parsed.compressed_vocab_size <= 0) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram config has a non-positive dimension");
  }

  spec = std::move(parsed);
  return Status();
}

uint64_t EngramMetaLoader::ComputeFingerprint(const EngramMetaSpec& spec) {
  const std::string tokenizer_path = spec.model_dir + "/tokenizer.json";
  struct stat tokenizer_stat;
  uint64_t size = 0;
  int64_t mtime_ns = 0;
  // POSIX stat matches python's os.stat(), so both sides see the same epoch-based values.
  if (::stat(tokenizer_path.c_str(), &tokenizer_stat) == 0) {
    size = static_cast<uint64_t>(tokenizer_stat.st_size);
    mtime_ns = static_cast<int64_t>(tokenizer_stat.st_mtim.tv_sec) * 1000000000LL + tokenizer_stat.st_mtim.tv_nsec;
  }

  // Keep in lockstep with compute_fingerprint() in tools/gen_engram_meta.py.
  std::vector<std::string> fields = {
      "v1",
      "layer_ids=" + JoinInts(spec.layer_ids),
      "max_ngram_size=" + std::to_string(spec.max_ngram_size),
      "n_heads=" + std::to_string(spec.n_heads),
      "head_dim=" + std::to_string(spec.head_dim),
      "engram_vocab_size=" + std::to_string(spec.engram_vocab_size),
      "pad_token_id=" + std::to_string(spec.pad_token_id),
      "compressed_vocab_size=" + std::to_string(spec.compressed_vocab_size),
      "num_embeddings=" + JoinInts(spec.num_embeddings),
      "tokenizer=" + std::to_string(size) + ":" + std::to_string(mtime_ns),
  };

  std::string joined;
  for (const auto& field : fields) {
    if (!joined.empty()) joined += "|";
    joined += field;
  }
  return Fnv1a64(joined);
}

bool EngramMetaLoader::TryLoad(const std::string& path, const EngramMetaSpec& spec, EngramMeta& meta) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return false;
  }
  std::string blob((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (blob.size() < std::strlen(kMagic) + 12) {
    return false;
  }

  const char* cursor = blob.data();
  const char* end = blob.data() + blob.size();

  char magic[8] = {0};
  uint32_t version = 0;
  uint64_t fingerprint = 0;
  int32_t n_vocab = 0, compressed_vocab_size = 0, n_layers = 0, max_ngram_size = 0, n_heads = 0, head_dim = 0;
  int32_t pad_id = 0;

  if (sizeof(magic) > static_cast<size_t>(end - cursor)) return false;
  std::memcpy(magic, cursor, sizeof(magic));
  cursor += sizeof(magic);
  if (std::memcmp(magic, kMagic, sizeof(magic)) != 0) return false;

  if (!ReadScalar(cursor, end, version) || version != kFormatVersion) return false;
  if (!ReadScalar(cursor, end, fingerprint) || fingerprint != ComputeFingerprint(spec)) return false;
  if (!ReadScalar(cursor, end, n_vocab)) return false;
  if (!ReadScalar(cursor, end, compressed_vocab_size)) return false;
  if (!ReadScalar(cursor, end, n_layers)) return false;
  if (!ReadScalar(cursor, end, max_ngram_size)) return false;
  if (!ReadScalar(cursor, end, n_heads)) return false;
  if (!ReadScalar(cursor, end, head_dim)) return false;
  if (!ReadScalar(cursor, end, pad_id)) return false;

  if (compressed_vocab_size != spec.compressed_vocab_size) return false;
  if (n_layers != static_cast<int>(spec.layer_ids.size())) return false;
  if (max_ngram_size != spec.max_ngram_size || n_heads != spec.n_heads || head_dim != spec.head_dim) return false;
  if (spec.vocab_size > 0 && n_vocab != spec.vocab_size) return false;

  const size_t n_hash_cols = static_cast<size_t>((max_ngram_size - 1) * n_heads);
  EngramMeta loaded;
  loaded.n_vocab = n_vocab;
  loaded.compressed_vocab_size = compressed_vocab_size;
  loaded.n_layers = n_layers;
  loaded.max_ngram_size = max_ngram_size;
  loaded.n_heads = n_heads;
  loaded.head_dim = head_dim;
  loaded.pad_id = pad_id;

  if (!ReadVector(cursor, end, n_layers, loaded.num_embeddings)) return false;
  if (!ReadVector(cursor, end, n_vocab, loaded.token_map)) return false;
  if (!ReadVector(cursor, end, static_cast<size_t>(n_layers) * max_ngram_size, loaded.multipliers)) return false;
  if (!ReadVector(cursor, end, static_cast<size_t>(n_layers) * n_hash_cols, loaded.primes)) return false;
  if (!ReadVector(cursor, end, static_cast<size_t>(n_layers) * n_hash_cols, loaded.offsets)) return false;
  if (cursor != end) return false;

  // A wrong compression map would silently hash every n-gram into the wrong bucket, so
  // verify the two invariants that pin down the whole layout before trusting the blob.
  if (loaded.token_map.empty() || loaded.primes.size() != static_cast<size_t>(n_layers) * n_hash_cols) return false;
  int32_t max_compressed = 0;
  for (int32_t value : loaded.token_map) {
    max_compressed = std::max(max_compressed, value);
  }
  if (max_compressed + 1 != compressed_vocab_size) return false;
  for (int layer = 0; layer < n_layers; ++layer) {
    int64_t rows = 0;
    for (size_t col = 0; col < n_hash_cols; ++col) {
      rows += loaded.primes[static_cast<size_t>(layer) * n_hash_cols + col];
    }
    if (rows != loaded.num_embeddings[layer]) return false;
  }

  meta = std::move(loaded);
  return true;
}

std::string EngramMetaLoader::GetCacheDir() {
  const char* home = std::getenv("HOME");
  const std::string base = (home != nullptr && *home != '\0') ? std::string(home) : "/tmp";
  const std::string dir = base + "/.cache/KsanaLLM/engram";
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  return dir;
}

std::string EngramMetaLoader::FindGeneratorScript() {
  if (const char* env = std::getenv("KSANA_ENGRAM_META_GENERATOR")) {
    if (*env != '\0' && access(env, F_OK) == 0) {
      return env;
    }
  }
  // The server runs with build/ as its working directory, the unit tests deeper still.
  const std::string relative = "tools/gen_engram_meta.py";
  for (const std::string prefix : {"", "../", "../../", "../../../"}) {
    const std::string candidate = prefix + relative;
    if (access(candidate.c_str(), F_OK) == 0) {
      return candidate;
    }
  }
  return "";
}

Status EngramMetaLoader::LoadOrGenerate(const EngramMetaSpec& spec, EngramMeta& meta) {
  if (spec.model_dir.empty() || spec.layer_ids.empty() || spec.max_ngram_size < 2 || spec.n_heads <= 0 ||
      spec.compressed_vocab_size <= 0 || spec.num_embeddings.size() != spec.layer_ids.size()) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "engram meta spec is incomplete");
  }
  const uint64_t fingerprint = ComputeFingerprint(spec);
  const std::string cache_dir = GetCacheDir();
  const std::string model_blob = spec.model_dir + "/engram_meta.bin";
  const std::string cache_blob = cache_dir + "/engram_meta." + fmt::format("{:016x}", fingerprint) + ".bin";

  for (const auto& candidate : {model_blob, cache_blob}) {
    if (TryLoad(candidate, spec, meta)) {
      KLLM_LOG_INFO << fmt::format("Loaded engram meta from {}", candidate);
      return Status();
    }
  }

  // Slow path. The lock only saves redundant work when several executor processes start
  // together; correctness comes from the pid-suffixed temp file plus the atomic rename.
  const std::string lock_path = cache_dir + "/" + kLockName;
  int lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0666);
  if (lock_fd >= 0) {
    ::flock(lock_fd, LOCK_EX);
  }
  struct LockGuard {
    int fd;
    ~LockGuard() {
      if (fd >= 0) {
        ::flock(fd, LOCK_UN);
        ::close(fd);
      }
    }
  } lock_guard{lock_fd};

  for (const auto& candidate : {model_blob, cache_blob}) {
    if (TryLoad(candidate, spec, meta)) {
      KLLM_LOG_INFO << fmt::format("Loaded engram meta from {} after waiting for the generator", candidate);
      return Status();
    }
  }

  const std::string script = FindGeneratorScript();
  if (script.empty()) {
    return Status(RetCode::RET_MODEL_INVALID,
                  "engram meta generator not found; set KSANA_ENGRAM_META_GENERATOR to tools/gen_engram_meta.py");
  }

  // rename() cannot cross filesystems, so the temp file has to sit next to its destination.
  // Prefer the model dir so the blob travels with the model, and fall back to the cache dir
  // when the checkpoint is read-only.
  const std::string dst_dir = IsWritableDirectory(spec.model_dir) ? spec.model_dir : cache_dir;
  const std::string dst_blob = (dst_dir == spec.model_dir) ? model_blob : cache_blob;
  const std::string tmp_path = dst_blob + ".tmp." + std::to_string(::getpid());

  const std::string command =
      "python3 " + ShellQuote(script) + " --model_dir " + ShellQuote(spec.model_dir) + " --out " + ShellQuote(tmp_path);
  KLLM_LOG_INFO << fmt::format("Generating engram meta (first run): {}", command);
  const int rc = std::system(command.c_str());
  if (rc != 0 || !TryLoad(tmp_path, spec, meta)) {
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    return Status(RetCode::RET_MODEL_INVALID,
                  fmt::format("failed to generate engram meta (rc={}); install the python deps with "
                              "'pip install tokenizers numpy', or run '{}' manually",
                              rc, command));
  }

  std::error_code ec;
  std::filesystem::rename(tmp_path, dst_blob, ec);
  if (ec) {
    std::filesystem::remove(tmp_path, ec);
    return Status(RetCode::RET_MODEL_INVALID,
                  fmt::format("failed to publish engram meta to {}: {}", dst_blob, ec.message()));
  }
  KLLM_LOG_INFO << fmt::format("Generated engram meta at {}", dst_blob);
  return Status();
}

}  // namespace ksana_llm
