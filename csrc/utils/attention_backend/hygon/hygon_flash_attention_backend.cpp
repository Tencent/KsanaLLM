/* Copyright 2026 Tencent Inc.  All rights reserved.

See hygon_flash_attention_backend.h for design context.
==============================================================================*/

#include "utils/attention_backend/hygon/hygon_flash_attention_backend.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "utils/logger.h"

namespace ksana_llm {

namespace {
constexpr const char* kEnvVar = "KLLM_DCU_ATTN_BACKEND";
constexpr const char* kModuleName = "flash_attn_2_cuda";
constexpr const char* kDistName = "flash_attn";
constexpr const char* kHgPrefixDecodeMangled =
    "_Z27hg_prefix_decode_varlen_fwdRN2at6TensorERKS0_S3_RSt8optionalIS0_ES3_S6_S1_S6_S1_iiffbbiifbiS5_S5_S5_S5_b";
constexpr const char* kHgPrefixPrefillMangled =
    "_Z28hg_prefix_prefill_varlen_fwdRKN2at6TensorES2_S2_RSt8optionalIS0_ES2_S5_RS0_S5_S6_iiffbbiifbiS4_S4_S4_S4_b";

// Dummy function-pointer type used only for dlsym. Concrete invocation types
// live in csrc/kernels/hygon/flash_attn_hygon_wrapper.cpp, which reinterprets
// the void* stored on the backend into the real signature when calling.
using AnyFn = void (*)();
}  // namespace

HygonFlashAttentionBackend* HygonFlashAttentionBackend::GetInstance() {
  static HygonFlashAttentionBackend instance;
  return &instance;
}

HygonFlashAttentionBackend::Mode HygonFlashAttentionBackend::ParseMode() {
  const char* raw = std::getenv(kEnvVar);
  if (raw == nullptr || raw[0] == '\0') {
    return Mode::kDas;  // strict default
  }
  std::string v = raw;
  for (auto& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (v == "das") return Mode::kDas;
  if (v == "naive") return Mode::kNaive;
  if (v == "auto") return Mode::kAuto;
  KLLM_LOG_WARNING << kEnvVar << "='" << raw << "' is not one of {das, naive, auto}, "
                   << "falling back to 'das' (strict).";
  return Mode::kDas;
}

std::string HygonFlashAttentionBackend::RunPython(const std::string& code) const {
  std::string command = "env -u HSA_TOOLS_LIB python -c \"" + code + "\" 2>/dev/null";
  FILE* pipe = popen(command.c_str(), "r");
  if (pipe == nullptr) return "";

  char buf[512];
  std::string out;
  while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
    out.append(buf);
  }
  int rc = pclose(pipe);
  if (rc != 0) return "";
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
  return out;
}

std::string HygonFlashAttentionBackend::LookupModulePath(const std::string& module_name) const {
  // torch must be imported first; flash_attn_2_cuda.so depends on libc10 and
  // libtorch which only resolve after torch pokes its LD_LIBRARY_PATH hooks.
  const std::string code =
      "import sys\n"
      "try:\n"
      "    import torch, " +
      module_name +
      "\n"
      "    print(" +
      module_name +
      ".__file__)\n"
      "except Exception:\n"
      "    sys.exit(1)";
  return RunPython(code);
}

std::string HygonFlashAttentionBackend::LookupModuleVersion(const std::string& dist_name) const {
  const std::string code =
      "from importlib import metadata\n"
      "try:\n"
      "    print(metadata.version('" +
      dist_name +
      "'))\n"
      "except Exception:\n"
      "    import sys; sys.exit(1)";
  return RunPython(code);
}

bool HygonFlashAttentionBackend::LoadDasLibrary() {
  const std::string path = LookupModulePath(kModuleName);
  if (path.empty()) {
    KLLM_LOG_WARNING << "Python module '" << kModuleName << "' not found; cannot use DAS FlashAttention.";
    return false;
  }

  library_path_ = path;
  library_version_ = LookupModuleVersion(kDistName);  // informational only

  dll_ = std::make_shared<RuntimeDllManager>();
  if (!dll_->Load(library_path_)) {
    KLLM_LOG_ERROR << "dlopen failed for DAS FlashAttention at '" << library_path_ << "'.";
    return false;
  }

  // DAS exports these symbols with C linkage (verified via `nm -D`). We just
  // need the *address* — the typed call lives in the wrapper .cpp. We use an
  // AnyFn pointer type purely so RuntimeDllManager::GetRawFunctionPointer can
  // go through its non-void* branch; we never actually invoke through AnyFn.
  auto resolve = [&](const char* name) -> void* {
    AnyFn fn = dll_->GetRawFunctionPointer<AnyFn>(name);
    return reinterpret_cast<void*>(fn);
  };

  mha_varlen_fwd_ = resolve("mha_varlen_fwd");

  // Prefix prefill/decode use HG entry points provided by
  // the extension's DT_NEEDED libflash_attention.so. Resolve them through the
  // already-loaded flash_attn_2_cuda extension handle: dlsym searches that
  // object's dependency scope, preserving the extension/library pairing and
  // avoiding a second hard-coded dlopen of an internal package path.
  AnyFn hg_prefix_prefill = dll_->GetRawFunctionPointer<AnyFn>(kHgPrefixPrefillMangled);
  hg_prefix_prefill_varlen_fwd_ = reinterpret_cast<void*>(hg_prefix_prefill);
  AnyFn hg_prefix_decode = dll_->GetRawFunctionPointer<AnyFn>(kHgPrefixDecodeMangled);
  hg_prefix_decode_varlen_fwd_ = reinterpret_cast<void*>(hg_prefix_decode);

  if (mha_varlen_fwd_ == nullptr || hg_prefix_decode_varlen_fwd_ == nullptr) {
    KLLM_LOG_ERROR << "DAS FlashAttention .so loaded but missing required symbols "
                   << "(mha_varlen_fwd=" << mha_varlen_fwd_
                   << ", hg_prefix_decode_varlen_fwd=" << hg_prefix_decode_varlen_fwd_ << ").";
    return false;
  }

  if (hg_prefix_prefill_varlen_fwd_ == nullptr) {
    KLLM_LOG_WARNING << "DAS library does not export hg_prefix_prefill_varlen_fwd; prefix_varlen prefill "
                        "will use legacy mha_varlen_fwd.";
  }

  return true;
}

bool HygonFlashAttentionBackend::Initialize() {
  return InitializeWithLoader([this]() { return LoadDasLibrary(); });
}

bool HygonFlashAttentionBackend::InitializeWithLoader(const std::function<bool()>& load_das) {
  std::call_once(initialize_once_, [this, &load_das]() { ready_ = InitializeOnce(load_das); });
  return ready_;
}

bool HygonFlashAttentionBackend::InitializeOnce(const std::function<bool()>& load_das) {
  mode_ = ParseMode();

  if (mode_ == Mode::kNaive) {
    use_das_ = false;
    KLLM_LOG_INFO << "DCU attention backend: naive " << "(explicitly requested via " << kEnvVar << "=naive).";
    return true;
  }

  bool loaded = false;
  try {
    loaded = load_das();
  } catch (const std::exception& error) {
    KLLM_LOG_ERROR << "DAS initialization threw: " << error.what();
    mha_varlen_fwd_ = nullptr;
    hg_prefix_prefill_varlen_fwd_ = hg_prefix_decode_varlen_fwd_ = nullptr;
    dll_.reset();
  }
  use_das_ =
      mha_varlen_fwd_ != nullptr || hg_prefix_prefill_varlen_fwd_ != nullptr || hg_prefix_decode_varlen_fwd_ != nullptr;
  if (loaded) {
    use_das_ = true;
    KLLM_LOG_INFO << "DCU attention backend: DAS FlashAttention loaded "
                  << "(version=" << (library_version_.empty() ? "unknown" : library_version_) << ", prefill_api="
                  << (hg_prefix_prefill_varlen_fwd_ != nullptr ? "hg_prefix_prefill_varlen_fwd"
                                                               : "mha_varlen_fwd(fallback)")
                  << ", decode_api=hg_prefix_decode_varlen_fwd" << ", dense_prefill_api=mha_varlen_fwd"
                  << ", dense_prefill_qkv=packed_strided_thd" << ", path=" << library_path_ << ").";
    return true;
  }

  // load failed
  if (mode_ == Mode::kAuto) {
    KLLM_LOG_WARNING << "DCU attention backend: " << (use_das_ ? "partial DAS" : "naive")
                     << " (DAS initialization incomplete, auto mode; per-entry capabilities: dense="
                     << (mha_varlen_fwd_ != nullptr)
                     << ", prefix_prefill=" << (hg_prefix_prefill_varlen_fwd_ != nullptr)
                     << ", prefix_decode=" << (hg_prefix_decode_varlen_fwd_ != nullptr) << ").";
    return true;
  }

  // mode_ == kDas and load failed → fatal
  use_das_ = false;
  KLLM_LOG_ERROR << "DCU attention backend: DAS FlashAttention required but not loadable. "
                 << "Install the DAS-optimized flash_attn (e.g. " << "'flash_attn 2.8.3+das.opt1.dtk2604.torch290.*'), "
                 << "or set " << kEnvVar << "=naive to force the slower naive kernels, " << "or " << kEnvVar
                 << "=auto to allow silent fallback.";
  return false;
}

}  // namespace ksana_llm
