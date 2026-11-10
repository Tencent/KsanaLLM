/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/

#include "kernels/hygon/aiter_moe_tuned_config.h"
#include "aiter_moe_tuned_config_data.h"

#include <algorithm>
#include <charconv>
#include <functional>
#include <iterator>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "fmt/format.h"
#include "utils/logger.h"

#ifndef KSANA_AITER_GPU_ARCH
#  error "KSANA_AITER_GPU_ARCH must be provided by the DCU build"
#endif

namespace ksana_llm {
namespace {

constexpr AiterAsmMoeTuningConfig kDefaultAiterMoeConfig{/*token_num=*/0,
                                                         /*stage1_solution=*/11000,
                                                         /*stage2_solution=*/21001,
                                                         /*block_size=*/32};

struct AiterMoeShape {
  size_t inter_size;
  size_t hidden_size;
  size_t expert_num;
  size_t topk;

  bool operator==(const AiterMoeShape& other) const {
    return inter_size == other.inter_size && hidden_size == other.hidden_size && expert_num == other.expert_num &&
           topk == other.topk;
  }
};

struct AiterMoeShapeHash {
  size_t operator()(const AiterMoeShape& shape) const {
    size_t seed = 0;
    const auto combine = [&seed](size_t value) {
      seed ^= std::hash<size_t>{}(value) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    };
    combine(shape.inter_size);
    combine(shape.hidden_size);
    combine(shape.expert_num);
    combine(shape.topk);
    return seed;
  }
};

using TuningTable = std::unordered_map<AiterMoeShape, std::vector<AiterAsmMoeTuningConfig>, AiterMoeShapeHash>;

struct TunedConfigState {
  bool loaded = false;
  size_t row_count = 0;
  std::string config_path;
  std::string error;
  TuningTable table;
};

std::vector<std::string> SplitCsvRow(const std::string& row) {
  std::vector<std::string> fields;
  std::stringstream stream(row);
  std::string field;
  while (std::getline(stream, field, ',')) fields.emplace_back(std::move(field));
  if (!row.empty() && row.back() == ',') fields.emplace_back();
  return fields;
}

int64_t GetAiterAsmBlockSize(int stage1_solution) {
  if (stage1_solution >= 10000 && stage1_solution < 11000) return 16;
  if (stage1_solution >= 11000 && stage1_solution < 12000) return 32;
  if (stage1_solution >= 12000 && stage1_solution < 13000) return 64;
  if (stage1_solution >= 13000 && stage1_solution < 14000) return 128;
  if (stage1_solution >= 14000 && stage1_solution < 15000) return 256;
  return 0;
}

template <typename T>
T ParseUnsignedDecimal(const std::string& value) {
  if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
    throw std::invalid_argument("expected an unsigned decimal integer");
  }
  T parsed{};
  const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
  if (result.ec != std::errc() || result.ptr != value.data() + value.size()) {
    throw std::out_of_range("tuning value is outside its integer range");
  }
  return parsed;
}

TunedConfigState ParseTunedConfig(std::istream& input, const std::string& source) {
  TunedConfigState state;
  state.config_path = source;

  std::string row;
  std::getline(input, row);
  if (!row.empty() && row.back() == '\r') row.pop_back();
  if (row != "token,inter_dim,model_dim,expert,topk,stage1_solution,stage2_solution") {
    state.error = fmt::format("{}:1 has an invalid tuning header", source);
    return state;
  }
  size_t line_number = 1;
  while (std::getline(input, row)) {
    ++line_number;
    if (!row.empty() && row.back() == '\r') row.pop_back();
    if (row.empty() || row.front() == '#') continue;

    const std::vector<std::string> fields = SplitCsvRow(row);
    if (fields.size() != 7) {
      state.error = fmt::format("{}:{} has {} columns; expected 7", state.config_path, line_number, fields.size());
      state.table.clear();
      return state;
    }
    try {
      const size_t token_num = ParseUnsignedDecimal<size_t>(fields[0]);
      const AiterMoeShape shape{/*inter_size=*/ParseUnsignedDecimal<size_t>(fields[1]),
                                /*hidden_size=*/ParseUnsignedDecimal<size_t>(fields[2]),
                                /*expert_num=*/ParseUnsignedDecimal<size_t>(fields[3]),
                                /*topk=*/ParseUnsignedDecimal<size_t>(fields[4])};
      const int stage1_solution = ParseUnsignedDecimal<int>(fields[5]);
      const int stage2_solution = ParseUnsignedDecimal<int>(fields[6]);
      const int64_t block_size = GetAiterAsmBlockSize(stage1_solution);
      if (token_num == 0 || shape.inter_size == 0 || shape.hidden_size == 0 || shape.expert_num == 0 ||
          shape.topk == 0 || shape.topk > shape.expert_num || stage2_solution <= 0 || block_size == 0) {
        state.error = fmt::format("{}:{} contains an invalid tuning entry", state.config_path, line_number);
        state.table.clear();
        return state;
      }
      state.table[shape].push_back(AiterAsmMoeTuningConfig{token_num, stage1_solution, stage2_solution, block_size});
      ++state.row_count;
    } catch (const std::exception& exception) {
      state.error = fmt::format("{}:{} could not be parsed: {}", state.config_path, line_number, exception.what());
      state.table.clear();
      return state;
    }
  }

  if (state.table.empty()) {
    state.error =
        fmt::format("{} contains no FP16 shuffle tuning entries for arch {}", state.config_path, KSANA_AITER_GPU_ARCH);
    return state;
  }
  for (auto& shape_and_configs : state.table) {
    auto& configs = shape_and_configs.second;
    std::sort(configs.begin(), configs.end(),
              [](const auto& lhs, const auto& rhs) { return lhs.token_num < rhs.token_num; });
    const auto duplicate = std::adjacent_find(configs.begin(), configs.end(), [](const auto& lhs, const auto& rhs) {
      return lhs.token_num == rhs.token_num;
    });
    if (duplicate != configs.end()) {
      state.error = fmt::format("{} contains a duplicate token bucket {}", state.config_path, duplicate->token_num);
      state.table.clear();
      return state;
    }
  }
  state.loaded = true;
  return state;
}

const TunedConfigState& GetTunedConfigState() {
  static const TunedConfigState state = []() {
    std::istringstream input(kEmbeddedAiterMoeTunedConfig);
    return ParseTunedConfig(input, fmt::format("<embedded:{}>", KSANA_AITER_GPU_ARCH));
  }();
  return state;
}

const std::vector<AiterAsmMoeTuningConfig>* FindTunedConfigs(const TunedConfigState& state, size_t hidden_size,
                                                             size_t inter_size, size_t expert_num, size_t topk) {
  const AiterMoeShape shape{inter_size, hidden_size, expert_num, topk};
  const auto group_it = state.table.find(shape);
  return group_it == state.table.end() ? nullptr : &group_it->second;
}

bool SelectTunedEntry(const std::vector<AiterAsmMoeTuningConfig>* configs, size_t token_num,
                      AiterAsmMoeTuningConfig& config) {
  if (token_num == 0 || configs == nullptr || configs->empty()) return false;
  const auto right =
      std::lower_bound(configs->begin(), configs->end(), token_num,
                       [](const AiterAsmMoeTuningConfig& entry, size_t target) { return entry.token_num < target; });
  if (right == configs->begin()) {
    config = *right;
  } else if (right == configs->end()) {
    config = configs->back();
  } else if (token_num - std::prev(right)->token_num <= right->token_num - token_num) {
    config = *std::prev(right);
  } else {
    config = *right;
  }
  return true;
}

void WarnMissingShapeOnce(size_t hidden_size, size_t inter_size, size_t expert_num, size_t topk) {
  static std::mutex warning_mutex;
  static std::unordered_set<AiterMoeShape, AiterMoeShapeHash> warned_shapes;
  const AiterMoeShape shape{inter_size, hidden_size, expert_num, topk};
  std::lock_guard<std::mutex> lock(warning_mutex);
  if (warned_shapes.insert(shape).second) {
    KLLM_LOG_WARNING << fmt::format(
        "No FP16 AITER ASM MoE shuffle tuning entry for arch={}, hidden={}, inter={}, experts={}, topk={}; "
        "using shuffle fallback solution 11000+21001 with block=32.",
        KSANA_AITER_GPU_ARCH, hidden_size, inter_size, expert_num, topk);
  }
}

}  // namespace

namespace aiter_moe_detail {
bool ValidateTuningTable(const std::string& csv, std::string* error) {
  std::istringstream input(csv);
  const auto state = ParseTunedConfig(input, "<validation>");
  if (error) *error = state.error;
  return state.loaded;
}
bool SelectTuningTable(const std::string& csv, size_t token_num, size_t hidden_size, size_t inter_size,
                       size_t expert_num, size_t topk, AiterAsmMoeTuningConfig& config) {
  std::istringstream input(csv);
  const auto state = ParseTunedConfig(input, "<validation>");
  if (!state.loaded) return false;
  return SelectTunedEntry(FindTunedConfigs(state, hidden_size, inter_size, expert_num, topk), token_num, config);
}
}  // namespace aiter_moe_detail

bool LoadTunedConfig(std::string* detail) {
  const TunedConfigState& state = GetTunedConfigState();
  if (detail != nullptr) *detail = state.loaded ? state.config_path : state.error;
  if (!state.loaded) {
    static std::once_flag warning_once;
    std::call_once(warning_once, [&state]() {
      KLLM_LOG_WARNING << fmt::format(
          "Failed to load DCU AITER MoE tuned config: {}; using shuffle fallback "
          "solution 11000+21001 with block=32.",
          state.error);
    });
  }
  return state.loaded;
}

bool GetTunedAiterMoeConfig(size_t token_num, size_t hidden_size, size_t inter_size, size_t expert_num, size_t topk,
                            AiterAsmMoeTuningConfig& config) {
  if (token_num == 0 || !LoadTunedConfig()) return false;

  const auto* configs = FindTunedConfigs(GetTunedConfigState(), hidden_size, inter_size, expert_num, topk);
  if (configs == nullptr || configs->empty()) return false;

  return SelectTunedEntry(configs, token_num, config);
}

AiterAsmMoeTuningConfig GetAiterMoeConfig(size_t token_num, size_t hidden_size, size_t inter_size, size_t expert_num,
                                          size_t topk) {
  AiterAsmMoeTuningConfig config = kDefaultAiterMoeConfig;
  if (!GetTunedAiterMoeConfig(token_num, hidden_size, inter_size, expert_num, topk, config) &&
      GetTunedConfigState().loaded) {
    WarnMissingShapeOnce(hidden_size, inter_size, expert_num, topk);
  }
  return config;
}

void LogTunedAiterMoeTokenBucketsOnce(size_t hidden_size, size_t inter_size, size_t expert_num, size_t topk, int rank) {
  if (!LoadTunedConfig()) return;
  const auto* configs = FindTunedConfigs(GetTunedConfigState(), hidden_size, inter_size, expert_num, topk);
  if (configs == nullptr || configs->empty()) {
    WarnMissingShapeOnce(hidden_size, inter_size, expert_num, topk);
    return;
  }

  static std::mutex log_mutex;
  static std::unordered_set<std::string> logged_shapes;
  const std::string log_key = fmt::format("{}:{}:{}:{}:{}", rank, hidden_size, inter_size, expert_num, topk);
  {
    std::lock_guard<std::mutex> lock(log_mutex);
    if (!logged_shapes.insert(log_key).second) return;
  }

  std::ostringstream buckets;
  for (size_t index = 0; index < configs->size(); ++index) {
    if (index != 0) buckets << ',';
    buckets << configs->at(index).token_num;
  }
  KLLM_LOG_INFO << fmt::format(
      "Rank[{}] loaded FP16 AITER ASM MoE shuffle tuning: arch={}, hidden={}, inter={}, experts={}, topk={}, "
      "token_buckets=[{}], config={}",
      rank, KSANA_AITER_GPU_ARCH, hidden_size, inter_size, expert_num, topk, buckets.str(),
      GetTunedConfigState().config_path);
}

}  // namespace ksana_llm
