/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU-only FlashAttention backend. Loads the DAS-optimized
flash_attn_2_cuda.cpython-*.so (ships inside the `flash_attn` Python package,
versioned like "2.8.3+das.opt1.dtk2604.torch290.*") via boost::dll and exposes
dense prefill and HG prefix-prefill/decode function pointers for DCU attention.

Parallel to csrc/utils/attention_backend/flash_attention_backend.{h,cpp} (which
is CUDA-only) — kept separate on purpose so no Nvidia code has to change.

The Python extension exports the legacy entry points with **C linkage**. Its
DT_NEEDED dependency exports the graph-safe prefix-prefill/decode functions
with C++-mangled names. Resolve both through the extension handle so the
dynamic loader selects the exact libflash_attention.so paired with that
extension. Concrete signatures live in
csrc/kernels/hygon/flash_attn_hygon_wrapper.cpp.

Runtime selection is controlled by env var KSANA_DCU_ATTN_BACKEND:
  - "das"   (default) : require DAS, abort if unavailable.
  - "naive"           : do not load DAS; keep using the naive HIP kernels.
  - "auto"            : try DAS, fall back to naive with a WARN.

==============================================================================*/
#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <string>

#include "utils/runtime_dll_manager/runtime_dll_manager.h"

namespace ksana_llm {

class HygonFlashAttentionBackend {
 public:
  enum class Mode {
    kDas,    // strict — DAS required, startup aborts if not loadable
    kNaive,  // explicit — do not touch DAS at all
    kAuto,   // permissive — try DAS, fall back with WARN
  };

  static HygonFlashAttentionBackend* GetInstance();

  // Idempotent. Parses KSANA_DCU_ATTN_BACKEND, attempts to load the DAS .so
  // when appropriate, and prints exactly one INFO/WARN line naming the
  // effective path. Returns true when the backend is ready (naive OR DAS).
  // Returns false only when mode==kDas AND loading failed — in that case the
  // function has already logged the error and the caller should treat it as
  // fatal.
  bool Initialize();

  // A ready backend may expose only some DAS entries in auto mode. Callers must check
  // the entry they need; UseDas reports whether any DAS entry is available.
  bool Ready() const { return ready_; }
  bool UseDas() const { return ready_ && use_das_; }

  // Raw function pointers into the DAS .so. Exposed as void* so consumers
  // that can't pull torch headers (e.g. .hip files compiled by hipcc) can
  // still pass the handle to the wrapper. Actual typed call lives in
  // csrc/kernels/hygon/flash_attn_hygon_wrapper.cpp.
  void* mha_varlen_fwd() const { return mha_varlen_fwd_; }
  void* hg_prefix_prefill_varlen_fwd() const { return hg_prefix_prefill_varlen_fwd_; }
  void* hg_prefix_decode_varlen_fwd() const { return hg_prefix_decode_varlen_fwd_; }
  void* pagedkv_to_contiguouskv() const { return pagedkv_to_contiguouskv_; }
  void* paged_attention() const { return paged_attention_; }

  // Diagnostics.
  const std::string& library_path() const { return library_path_; }
  const std::string& library_version() const { return library_version_; }

 private:
  friend class HygonFlashAttentionBackendTest;
  HygonFlashAttentionBackend() = default;
  bool InitializeWithLoader(const std::function<bool()>& load_das);
  bool InitializeOnce(const std::function<bool()>& load_das);
  HygonFlashAttentionBackend(const HygonFlashAttentionBackend&) = delete;
  HygonFlashAttentionBackend& operator=(const HygonFlashAttentionBackend&) = delete;

  Mode ParseMode();

  bool LoadDasLibrary();

  // Tiny helpers to avoid pulling the Nvidia FlashAttentionBackend private
  // Python helpers out — this path is DCU-only and has a stable module name
  // (`flash_attn_2_cuda`) on DAS builds, so a plain popen is enough.
  std::string RunPython(const std::string& code) const;
  std::string LookupModulePath(const std::string& module_name) const;
  std::string LookupModuleVersion(const std::string& dist_name) const;

  std::once_flag initialize_once_;
  bool ready_ = false;
  bool use_das_ = false;
  Mode mode_ = Mode::kDas;

  std::shared_ptr<RuntimeDllManager> dll_;
  std::string library_path_;
  std::string library_version_;

  void* mha_varlen_fwd_ = nullptr;
  void* hg_prefix_prefill_varlen_fwd_ = nullptr;
  void* hg_prefix_decode_varlen_fwd_ = nullptr;
  void* pagedkv_to_contiguouskv_ = nullptr;
  void* paged_attention_ = nullptr;
};

}  // namespace ksana_llm
