/* Copyright 2026 Tencent Inc. All rights reserved. */
#include "layers/low_precision_all_reduce_sum_layer.h"

#include <dlfcn.h>
#include <algorithm>
#include <cstdlib>
#include <string>

#include "configure/environment.h"
#include "device/nvidia/nccl_utils.h"

namespace ksana_llm {
size_t LparMinElements(LparMode mode, int world) {
  if (mode == LparMode::kFp8 && world == 4) return 432ul * 4096;
  if (mode == LparMode::kFp8 && world == 8) return 704ul * 5120;
  return 0;
}

uint64_t LparThresholdBytes(const LparThreshold& threshold, int world) {
  if (threshold.kind == LparThresholdKind::kBytes) return threshold.bytes;
  const size_t minimum = LparMinElements(LparMode::kFp8, world);
  // The first calibrated byte count is inclusive; a strict > threshold is
  // one byte below that count. Explicit numeric values always retain strict >.
  if (threshold.kind == LparThresholdKind::kAuto && minimum) return minimum * 2 - 1;
  return UINT64_MAX;
}

bool LparThresholdMatches(const LparThreshold& threshold, uint64_t original_bytes, int world) {
  return threshold.Enabled() && original_bytes > LparThresholdBytes(threshold, world);
}

LparMatch LparHardwareMatch(int sm, bool full_nvlink) {
  LparMatch match;
  match.Require(sm == 120, "requires SM120; actual SM=" + std::to_string(sm));
  match.Require(!full_nvlink, "requires no full NVLink");
  return match;
}

LparMatch LparConfigMatch(bool supported_model, int world, int tp, int adp, bool graph, bool full_shared, bool bf16) {
  LparMatch match;
  match.Require(supported_model, "requires DSv4 hidden4096/layers43 or DSv4.1 hidden5120/layers40");
  match.Require(world == 4 || world == 8, "requires TP4/TP8 communicator; actual size=" + std::to_string(world));
  match.Require(tp == world, "TP size differs from communicator size");
  match.Require(adp == 1, "requires ADP1");
  match.Require(!graph, "CUDA Graph is unsupported");
  match.Require(!full_shared, "full shared expert is unsupported");
  match.Require(bf16, "requires BF16 activations");
  return match;
}

LparMatch LparSoftwareMatch(bool supported_build, const Status& nccl_support, const char* p2p) {
  LparMatch match;
  match.Require(supported_build, "LPAR AOT build support is disabled");
  match.Require(nccl_support.OK(), nccl_support.GetMessage());
  match.Require(p2p != nullptr && std::string(p2p) == "PHB", "NCCL_P2P_LEVEL must be set exactly to PHB");
  return match;
}

Status DecideLparStartup(const LparThreshold& threshold, int tp_size, const LparMatches& matches, bool* fp8_required) {
  *fp8_required = false;
  if (threshold.kind == LparThresholdKind::kInvalid) {
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  "KSANA_LPAR_THRESHOLD must be auto, inf, or unsigned BF16 bytes; do not also set KSANA_LPAR_MODE");
  }
  if (!threshold.Enabled() || tp_size == 1) return Status();
  if (!matches.hardware.matched) {
    if (threshold.kind == LparThresholdKind::kAuto) return Status();
    return Status(RetCode::RET_INVALID_ARGUMENT, "LPAR hardware_match failed: " + matches.hardware.reason);
  }
  std::string failures;
  if (!matches.config.matched) failures = "config_match: " + matches.config.reason;
  if (!matches.software.matched) {
    if (!failures.empty()) failures += "; ";
    failures += "software_match: " + matches.software.reason;
  }
  if (!failures.empty()) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "LPAR requires FP8 on SM120 without NVLink; " + failures);
  }
  *fp8_required = true;
  return Status();
}

namespace {
uint64_t Hash(uint64_t seed, const std::string& text) {
  for (unsigned char c : text) {
    seed = (seed ^ c) * UINT64_C(1099511628211);
  }
  return seed;
}
}  // namespace

Status LowPrecisionAllReduceSumLayer::Prepare(size_t capacity, const RuntimeConfig& config,
                                              const std::shared_ptr<Context>& context, int rank, LparStartup* startup) {
  *startup = {};
#if !defined(HAS_SM120) && !defined(HAS_SM120A)
  return Status();
#else
  if (context->device->ext->GetComputeCapacity() != 120) return Status();
  const int tp_size_ = context->global->GetTensorParallelSize();
  if (tp_size_ == 1) return Status();
  size_t capacity_ = capacity, hidden_units_ = 0;
  int layers_ = 0, world_ = 1;
  LparThreshold threshold_;
  LparMode mode_;
  LparMatches matches_;
  bool fp8_required_ = false;
  const char* threshold = std::getenv("KSANA_LPAR_THRESHOLD");
  const char* legacy_mode = std::getenv("KSANA_LPAR_MODE");
  threshold_ = ParseLparThreshold(threshold);
  if (legacy_mode) {
    const auto legacy = ParseLparMode(legacy_mode);
    if (threshold || legacy == LparMode::kInvalid) {
      threshold_ = {LparThresholdKind::kInvalid, 0};
    } else {
      threshold_ = ParseLparThreshold(legacy == LparMode::kFp8 ? "auto" : "inf");
      KLLM_LOG_WARNING << "KSANA_LPAR_MODE is deprecated; use KSANA_LPAR_THRESHOLD=" << LparThresholdName(threshold_);
    }
  }
  mode_ = threshold_.Enabled() ? LparMode::kFp8 : LparMode::kBf16;
  const auto& base = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  layers_ = static_cast<int>(base->num_layer + base->num_nextn_predict_layers);
  hidden_units_ = base->hidden_units;
  int device = 0, version = 0, world = 1;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp properties{};
  CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  const auto nccl_support = GetLparNcclSupport(properties.major * 10 + properties.minor, &version);
  const auto comm = context->device->ext->GetNCCLParam().nccl_comm;
  // TP1 keeps the existing copy path and has no NCCL communicator.
  if (tp_size_ > 1) NCCL_CHECK(ncclCommCount(comm, &world));
  world_ = world;
  const char* p2p = std::getenv("NCCL_P2P_LEVEL");
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
  constexpr bool supported_build = true;
#  else
  constexpr bool supported_build = false;
#  endif
  const bool supported_model =
      (base->model_arch == ModelArchitecture::ARCH_DEEPSEEK_V41 && hidden_units_ == 5120 && base->num_layer == 40) ||
      (base->model_arch == ModelArchitecture::ARCH_DEEPSEEK_V4 && hidden_units_ == 4096 && base->num_layer == 43);
  matches_.hardware = LparHardwareMatch(properties.major * 10 + properties.minor, context->device->ext->IsFullNvLink());
  matches_.config =
      LparConfigMatch(supported_model, world, tp_size_, config.parallel_basic_config.attn_data_parallel_size,
                      config.enable_cuda_graph, config.enable_full_shared_expert, config.inter_data_type == TYPE_BF16);
  matches_.software = LparSoftwareMatch(supported_build, nccl_support, p2p);
  auto decision = DecideLparStartup(threshold_, tp_size_, matches_, &fp8_required_);
  const auto log_match = [&](const char* name, const LparMatch& match) {
    KLLM_LOG_INFO << "LPAR_MATCH rank=" << rank << " " << name << "=" << match.matched
                  << " reason=" << (match.matched ? "ok" : match.reason);
  };
  log_match("hardware_match", matches_.hardware);
  log_match("config_match", matches_.config);
  log_match("software_match", matches_.software);
  uint64_t signature = Hash(UINT64_C(14695981039346656037), kLparPolicyId);
  signature = Hash(signature, LparModeName(mode_));
  signature = Hash(signature, LparThresholdName(threshold_));
  signature = Hash(signature, std::to_string(matches_.hardware.matched) + ":" + matches_.hardware.reason);
  signature = Hash(signature, std::to_string(matches_.config.matched) + ":" + matches_.config.reason);
  signature = Hash(signature, std::to_string(matches_.software.matched) + ":" + matches_.software.reason);
  signature =
      Hash(signature,
           std::to_string(version) + ":" + std::to_string(NCCL_VERSION_CODE) + ":" +
               std::to_string(properties.major * 10 + properties.minor) + ":" + (p2p ? p2p : "unset") + ":" +
               std::to_string(tp_size_) + ":" + std::to_string(config.parallel_basic_config.attn_data_parallel_size) +
               ":" + std::to_string(config.enable_cuda_graph) + ":" + std::to_string(config.enable_full_shared_expert) +
               ":" + std::to_string(config.inter_data_type) + ":" + std::to_string(static_cast<int>(base->model_arch)) +
               ":" + std::to_string(fp8_required_) + ":" + std::to_string(capacity_) + ":" + std::to_string(layers_) +
               ":" + std::to_string(hidden_units_) + ":" + std::to_string(LparMinElements(mode_, world_)) + ":" +
               std::to_string(kLparMaxElements));
  if (tp_size_ > 1) {
    STATUS_CHECK_RETURN(AgreeLparConfiguration(comm, signature, context->device->GetPrimaryComputeStream().Get()));
  }
  STATUS_CHECK_RETURN(decision);
  *startup = {capacity_, hidden_units_, layers_, world_, mode_, threshold_, matches_, fp8_required_};
  return Status();
#endif
}

Status LowPrecisionAllReduceSumLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& config,
                                           std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(BaseLayer::Init(parameters, config, context, rank));
  LparStartup startup;
  if (parameters.size() > 1) {
    startup = std::any_cast<LparStartup>(parameters.at(1));
  } else {
    STATUS_CHECK_RETURN(Prepare(std::any_cast<size_t>(parameters.at(0)), config, context, rank, &startup));
  }
  if (!startup.Needed()) return Status(RetCode::RET_INVALID_ARGUMENT, "LPAR layer is not needed");
  capacity_ = startup.capacity;
  hidden_units_ = startup.hidden_units;
  layers_ = startup.layers;
  world_ = startup.world;
  mode_ = startup.mode;
  threshold_ = startup.threshold;
  matches_ = startup.matches;
  fp8_required_ = startup.fp8_required;
  const auto comm = context_->device->ext->GetNCCLParam().nccl_comm;

  if (fp8_required_) {
    Status allocation;
    try {
      collective_ = std::make_unique<LowPrecisionAllReduce>();
    } catch (const std::exception& error) {
      allocation =
          Status(RetCode::RET_INFER_FAILED, "LPAR workspace owner allocation failed: " + std::string(error.what()));
    }
    STATUS_CHECK_RETURN(AgreeLparInitialization(comm, allocation, context_->device->GetPrimaryComputeStream().Get()));
  }

  return Status();
}

size_t LowPrecisionAllReduceSumLayer::GetWorkspaceSize() {
  return fp8_required_ ? LowPrecisionAllReduce::GetWorkspaceSize(capacity_) : 0;
}

Status LowPrecisionAllReduceSumLayer::SetWorkspaceBuffer(const std::shared_ptr<Tensor>& workspace_buffer) {
  STATUS_CHECK_RETURN(BaseLayer::SetWorkspaceBuffer(workspace_buffer));
  if (collective_ && (!workspace_buffer_ || workspace_buffer_->GetTotalBytes() < GetWorkspaceSize())) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "LPAR requires the shared layer workspace");
  }
  const auto stream = context_->global->IsRunContextDecodeAndDecodeSerially()
                          ? context_->device->GetPrimaryComputeStream().Get()
                          : context_->device->GetCommStream().Get();
  if (collective_) {
    STATUS_CHECK_RETURN(collective_->Init(context_->device->ext->GetNCCLParam().nccl_comm, capacity_, mode_, stream,
                                          workspace_buffer_->GetPtr<void>(), workspace_buffer_->GetTotalBytes()));
  }
  int version = 0;
  NCCL_CHECK(ncclGetVersion(&version));
  Dl_info library{};
  dladdr(reinterpret_cast<void*>(ncclAllReduce), &library);
  KLLM_LOG_INFO << "LPAR_INIT mode=" << LparModeName(mode_) << " rank=" << rank_
                << " threshold=" << LparThresholdName(threshold_) << " fp8_required=" << fp8_required_
                << " threshold_bytes=" << LparThresholdBytes(threshold_, world_)
                << " strict_greater_than=1 hidden_units=" << hidden_units_ << " layers=" << layers_
                << " hardware_match=" << matches_.hardware.matched << " config_match=" << matches_.config.matched
                << " software_match=" << matches_.software.matched << " capacity=" << capacity_
                << " eligible_configuration=1 policy=" << kLparPolicyId << " nccl=" << version
                << " nccl_headers=" << NCCL_VERSION_CODE
                << " nccl_all_reduce_library=" << (library.dli_fname ? library.dli_fname : "unknown")
                << " native_e4m3_sum_verified=" << (collective_ != nullptr)
                << " workspace_bytes=" << (collective_ ? collective_->WorkspaceBytes() : 0) << " workspace_shared=1";
  return Status();
}

Status LowPrecisionAllReduceSumLayer::Select(const Tensor& input, bool* low_precision) const {
  *low_precision = false;
  if (!fp8_required_ || tp_size_ == 1 || !LparThresholdMatches(threshold_, input.GetTotalBytes(), world_))
    return Status();
  const bool supported =
      collective_ && input.dtype == TYPE_BF16 && input.GetElementNumber() > 0 &&
      input.GetElementNumber() <= capacity_ &&
      (input.location == MemoryLocation::LOCATION_DEVICE || input.location == MemoryLocation::LOCATION_DEVICE_IPC) &&
      input.GetPtr<void>(false) != nullptr;
  if (!supported) {
    return Status(RetCode::RET_INVALID_ARGUMENT,
                  "Requested FP8 SUM has unsupported dtype/device/capacity; BF16 fallback is forbidden");
  }
  *low_precision = supported;
  return Status();
}

Status LowPrecisionAllReduceSumLayer::Forward(const Tensor* input, Tensor* output) {
  if (!collective_ || !workspace_buffer_) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "LPAR shared workspace is not initialized");
  }
  const auto stream = context_->global->IsRunContextDecodeAndDecodeSerially()
                          ? context_->device->GetPrimaryComputeStream().Get()
                          : context_->device->GetCommStream().Get();
  STATUS_CHECK_RETURN(collective_->Forward(input->GetPtr<__nv_bfloat16>(), output->GetPtr<__nv_bfloat16>(),
                                           input->GetElementNumber(), stream, {}, workspace_buffer_->GetPtr<void>(),
                                           workspace_buffer_->GetTotalBytes()));
  if (!first_use_logged_.exchange(true, std::memory_order_relaxed)) {
    KLLM_LOG_INFO << "LPAR_FIRST_USE mode=" << LparModeName(mode_) << " rank=" << rank_ << " policy=" << kLparPolicyId
                  << " elements=" << input->GetElementNumber();
  }
  output->shape = input->shape;
  output->dtype = input->dtype;
  return Status();
}

}  // namespace ksana_llm
