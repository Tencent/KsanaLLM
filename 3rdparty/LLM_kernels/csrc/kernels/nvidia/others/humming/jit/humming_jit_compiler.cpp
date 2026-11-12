/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * HummingJitCompiler implementation.
 *
 * Three-step decoupled JIT: Generate (Python/Jinja2) -> Cache (nvcc -> cubin) -> Use.
 * Reads kernel metadata from cubin ELF sections.
 * Multi-process safe with flock. Supports HUMMING_REGENERATE env var.
 */

#include "csrc/kernels/nvidia/others/humming/jit/humming_jit_compiler.h"
#include "csrc/kernels/nvidia/others/humming/jit/process_utils.h"
#include "csrc/utils/nvidia/jit_cache_dir.h"

#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "csrc/utils/nvidia/assert.h"

#include <nlohmann/json.hpp>

namespace llm_kernels {
namespace nvidia {
namespace humming {

// ── Static dir-mutex map for intra-process mutual exclusion ─────────────────
// flock() is process-level and does NOT block sibling threads within the same
// process.  These per-directory mutexes provide thread-level exclusion so that
// only one thread at a time enters the generate→compile→rename critical
// section for a given cache directory.

std::mutex HummingJitCompiler::dir_mutexes_mutex_;
std::unordered_map<std::string, std::unique_ptr<std::mutex>> HummingJitCompiler::dir_mutexes_;

std::mutex* HummingJitCompiler::GetDirMutex(const std::string& dir) {
  std::lock_guard<std::mutex> lg(dir_mutexes_mutex_);
  auto& ptr = dir_mutexes_[dir];
  if (!ptr) ptr = std::make_unique<std::mutex>();
  return ptr.get();
}

// ════════════════════════════════════════════════════════════════════════════════
// ELF64 structures for cubin reading (self-contained, no external elf.h dependency)
// ════════════════════════════════════════════════════════════════════════════════

namespace {

constexpr uint32_t kShtSymtab = 2;  // SHT_SYMTAB
constexpr uint32_t kShtNobits = 8;  // SHT_NOBITS
constexpr uint8_t kSttFunc = 2;     // STT_FUNC

#pragma pack(push, 1)
struct Elf64Ehdr {
  unsigned char e_ident[16];
  uint16_t e_type;
  uint16_t e_machine;
  uint32_t e_version;
  uint64_t e_entry;
  uint64_t e_phoff;
  uint64_t e_shoff;
  uint32_t e_flags;
  uint16_t e_ehsize;
  uint16_t e_phentsize;
  uint16_t e_phnum;
  uint16_t e_shentsize;
  uint16_t e_shnum;
  uint16_t e_shstrndx;
};

struct Elf64Shdr {
  uint32_t sh_name;
  uint32_t sh_type;
  uint64_t sh_flags;
  uint64_t sh_addr;
  uint64_t sh_offset;
  uint64_t sh_size;
  uint32_t sh_link;
  uint32_t sh_info;
  uint64_t sh_addralign;
  uint64_t sh_entsize;
};

struct Elf64Sym {
  uint32_t st_name;
  uint8_t st_info;
  uint8_t st_other;
  uint16_t st_shndx;
  uint64_t st_value;
  uint64_t st_size;
};
#pragma pack(pop)

/// Lightweight ELF reader for cubin files. Reads symbol table to find:
/// 1. __constant__ uint32_t metadata values (by name -> file offset -> read value)
/// 2. Kernel function symbols (STT_FUNC type matching a name pattern)
class CubinElfReader {
 public:
  struct SymbolInfo {
    std::string name;
    uint64_t file_offset;  // 0 for SHT_NOBITS sections
    uint8_t st_info;
    uint16_t st_shndx;
  };

  explicit CubinElfReader(const std::string& path) : path_(path) {
    std::ifstream fs(path, std::ios::binary);
    KLLM_KERNEL_CHECK_WITH_INFO(fs.good(), "Failed to open cubin file: %s", path.c_str());

    // Read ELF header
    Elf64Ehdr ehdr;
    fs.read(reinterpret_cast<char*>(&ehdr), sizeof(ehdr));
    KLLM_KERNEL_CHECK_WITH_INFO(fs.good(), "Failed to read ELF header from: %s", path.c_str());

    // Validate ELF magic
    KLLM_KERNEL_CHECK_WITH_INFO(
        ehdr.e_ident[0] == 0x7f && ehdr.e_ident[1] == 'E' && ehdr.e_ident[2] == 'L' && ehdr.e_ident[3] == 'F',
        "Not a valid ELF file: %s", path.c_str());

    // Read section headers
    std::vector<Elf64Shdr> shdrs(ehdr.e_shnum);
    fs.seekg(static_cast<std::streamoff>(ehdr.e_shoff));
    fs.read(reinterpret_cast<char*>(shdrs.data()), static_cast<std::streamsize>(sizeof(Elf64Shdr) * ehdr.e_shnum));
    KLLM_KERNEL_CHECK_WITH_INFO(fs.good(), "Failed to read section headers from: %s", path.c_str());

    // Find and read all symbol tables
    for (uint16_t i = 0; i < ehdr.e_shnum; ++i) {
      if (shdrs[i].sh_type == kShtSymtab) {
        ReadSymbolTable(fs, shdrs, i);
      }
    }
  }

  /// Read a uint32_t value from a named symbol.
  uint32_t GetUint32(const std::string& name) const {
    auto it = symbol_offsets_.find(name);
    KLLM_KERNEL_CHECK_WITH_INFO(it != symbol_offsets_.end(), "Symbol '%s' not found in cubin: %s", name.c_str(),
                                path_.c_str());

    // SHT_NOBITS section: value is 0
    if (it->second == 0ULL) return 0;

    std::ifstream fs(path_, std::ios::binary);
    KLLM_KERNEL_CHECK_WITH_INFO(fs.good(), "Failed to reopen cubin: %s", path_.c_str());

    uint32_t val = 0;
    fs.seekg(static_cast<std::streamoff>(it->second));
    fs.read(reinterpret_cast<char*>(&val), sizeof(uint32_t));
    return val;
  }

  /// Read a boolean from a named symbol (uint32 > 0 → true).
  bool GetBool(const std::string& name) const { return GetUint32(name) > 0; }

  /// Find the first function symbol (STT_FUNC) whose name contains base_name.
  std::string FindFuncSymbol(const std::string& base_name) const {
    for (const auto& sym : symbols_) {
      // Check if it's a function symbol (lower 4 bits of st_info == STT_FUNC)
      uint8_t sym_type = sym.st_info & 0x0f;
      if (sym_type != kSttFunc) continue;

      // Check if the name contains the base name
      if (sym.name.find(base_name) != std::string::npos) {
        return sym.name;
      }
    }
    return "";
  }

 private:
  void ReadSymbolTable(std::ifstream& fs, const std::vector<Elf64Shdr>& shdrs, uint16_t sym_idx) {
    const Elf64Shdr& symtab = shdrs[sym_idx];
    const Elf64Shdr& strtab = shdrs[symtab.sh_link];

    // Read string table
    std::vector<char> names(strtab.sh_size);
    fs.seekg(static_cast<std::streamoff>(strtab.sh_offset));
    fs.read(names.data(), static_cast<std::streamsize>(strtab.sh_size));

    // Read symbol entries
    size_t count = symtab.sh_size / symtab.sh_entsize;
    std::vector<Elf64Sym> syms(count);
    fs.seekg(static_cast<std::streamoff>(symtab.sh_offset));
    fs.read(reinterpret_cast<char*>(syms.data()), static_cast<std::streamsize>(symtab.sh_size));

    for (const auto& sym : syms) {
      if (sym.st_name == 0 || sym.st_name >= names.size()) continue;
      if (sym.st_shndx >= shdrs.size()) continue;

      std::string sym_name = &names[sym.st_name];
      const auto& shdr = shdrs[sym.st_shndx];

      uint64_t abs_offset = 0;
      if (shdr.sh_type == kShtNobits) {
        abs_offset = 0;
      } else {
        abs_offset = shdr.sh_offset + sym.st_value;
      }

      symbol_offsets_[sym_name] = abs_offset;
      symbols_.push_back({sym_name, abs_offset, sym.st_info, sym.st_shndx});
    }
  }

  std::string path_;
  std::map<std::string, uint64_t> symbol_offsets_;
  std::vector<SymbolInfo> symbols_;
};

/// Join an argv vector into a single space-separated string (for error messages).
std::string JoinArgv(const std::vector<std::string>& argv) {
  std::string s;
  for (const auto& a : argv) {
    if (!s.empty()) s += " ";
    s += a;
  }
  return s;
}

/// Check if a file exists.
bool FileExists(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

/// Find nvcc in PATH or CUDA_HOME.
std::string FindNvcc() {
  // Try CUDA_HOME first
  const char* cuda_home = std::getenv("CUDA_HOME");
  if (cuda_home) {
    std::string nvcc_path = std::string(cuda_home) + "/bin/nvcc";
    if (FileExists(nvcc_path)) return nvcc_path;
  }

  // Try /usr/local/cuda
  if (FileExists("/usr/local/cuda/bin/nvcc")) {
    return "/usr/local/cuda/bin/nvcc";
  }

  // Fallback: hope it's in PATH
  return "nvcc";
#if (defined(HAS_SM120) || defined(HAS_SM120A))
}

/// Target SM for JIT-generated kernels. WGMMA is sm90a-only; SM120 (no wgmma)
/// uses the mma.sync path. Query the current device; never substitute SM90.
static int JitTargetSmVersion() {
  int device = 0, major = 0, minor = 0;
  KLLM_KERNEL_CHECK(cudaGetDevice(&device) == cudaSuccess);
  KLLM_KERNEL_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess);
  KLLM_KERNEL_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess);
  return major * 10 + minor;
}

/// nvcc -gencode arch string for the JIT target ("90a" / "120a").
static std::string JitTargetArchSuffix() {
  return std::to_string(JitTargetSmVersion()) + "a";
}

/// Max dynamic shared memory per block (opt-in) of the JIT target device.
/// sm120 caps at 101376 B (99 KB) vs sm90's 227 KB.
static int DeviceMaxDynamicSmem() {
  int device = 0, smem = 0;
  KLLM_KERNEL_CHECK(cudaGetDevice(&device) == cudaSuccess);
  KLLM_KERNEL_CHECK(cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess);
  return smem;
}

// Use exactly the Python generator's identity for fallback and normal keys.
static std::string HummingCacheIdentity(const std::string& tool_path) {
  const auto result =
      ExecuteCommand({"python3", "-c",
                      "import runpy,sys; print(runpy.run_path(sys.argv[1])['_sm120_cache_identity']())", tool_path},
                     30);
  KLLM_KERNEL_CHECK_WITH_INFO(result.Ok(), "Cannot determine Humming source identity: %s", result.stderr_data.c_str());
  std::string identity = result.stdout_data;
  const size_t end = identity.find_last_not_of("\r\n");
  KLLM_KERNEL_CHECK_WITH_INFO(end != std::string::npos && identity.rfind("hv", 0) == 0 &&
                                  identity.find("_src") != std::string::npos &&
                                  identity.find("unknown") == std::string::npos,
                              "Invalid Humming source identity");
  identity.resize(end + 1);
  return identity;
#endif
}

/// Derive default humming_tool.py path from compile-time source file location.
/// __FILE__ -> .../humming/jit/humming_jit_compiler.cpp -> .../humming/jit/humming_tool.py
std::string GetDefaultHummingToolPath() {
  std::string file_path(__FILE__);
  size_t pos = file_path.rfind("/jit/");
  if (pos != std::string::npos) {
    return file_path.substr(0, pos) + "/jit/humming_tool.py";
  }
  return "";
}

/// Derive the humming operator base directory from compile-time source file location.
/// __FILE__ -> .../humming/jit/humming_jit_compiler.cpp -> .../humming
/// This is the parent of the local include/ directory containing the .cuh headers.
std::string GetDefaultBaseDir() {
  std::string file_path(__FILE__);
  size_t pos = file_path.rfind("/jit/");
  if (pos != std::string::npos) {
    return file_path.substr(0, pos);
  }
  return "";
}

/// Resolve the local humming include directory.
/// 1. $HUMMING_INCLUDE_DIR env var (explicit override)
/// 2. base_dir + "/include" where base_dir is derived from __FILE__
/// 3. Falls back to empty string (caller should handle)
///
/// Note: $KSANA_HUMMING_BASE_DIR is intentionally NOT used here. In the
/// constructor it has different semantics (points at the jit/ subdirectory
/// for humming_tool.py), so reusing it for include resolution would yield
/// a wrong path. Use $HUMMING_INCLUDE_DIR to override the include dir directly.
std::string ResolveLocalIncludeDir() {
  const char* env = std::getenv("HUMMING_INCLUDE_DIR");
  if (env && env[0] != '\0') return env;

  std::string base_dir = GetDefaultBaseDir();
  if (base_dir.empty()) return "";
  return base_dir + "/include";
}

}  // anonymous namespace

// ════════════════════════════════════════════════════════════════════════════════
// Shared cache-root resolution
// ════════════════════════════════════════════════════════════════════════════════

std::string GetKernelCacheRootDir() {
  // Engine-specific full-path override first, then the shared JIT base dir.
  const char* cache_env = std::getenv("KSANA_HUMMING_KERNEL_PATH");
  if (cache_env && cache_env[0] != '\0') {
    return std::string(cache_env);
  }
  return llm_kernels::nvidia::GetJitKernelCacheBaseDir() + "/humming_kernel_files";
}

// ════════════════════════════════════════════════════════════════════════════════
// Constructor / Destructor
// ════════════════════════════════════════════════════════════════════════════════

HummingJitCompiler::HummingJitCompiler() : nvcc_path_(FindNvcc()), force_regenerate_(false) {
  // ── 1. Resolve humming_tool.py path: KSANA_HUMMING_BASE_DIR env, or derive from __FILE__ ──
  const char* base_env = std::getenv("KSANA_HUMMING_BASE_DIR");
  if (base_env && base_env[0] != '\0') {
    humming_tool_path_ = std::string(base_env) + "/humming_tool.py";
  } else {
    humming_tool_path_ = GetDefaultHummingToolPath();
    KLLM_KERNEL_CHECK_WITH_INFO(!humming_tool_path_.empty(),
                                "Cannot resolve humming_tool.py path from __FILE__ (%s). "
                                "Set $KSANA_HUMMING_BASE_DIR environment variable.",
                                __FILE__);
  }

  // ── 2. Resolve include dir: local copy of humming headers ──
  include_dir_ = ResolveLocalIncludeDir();
  KLLM_KERNEL_CHECK_WITH_INFO(!include_dir_.empty(),
                              "Cannot resolve local humming include directory. "
                              "Set $HUMMING_INCLUDE_DIR environment variable. "
                              "Expected .cuh headers under <base_dir>/include/humming/.");
  // Sentinel check: verify the local headers are actually present.
  KLLM_KERNEL_CHECK_WITH_INFO(FileExists(include_dir_ + "/humming/kernel/humming.cuh"),
                              "Local humming include directory '%s' does not contain "
                              "humming/kernel/humming.cuh. Expected the vendored humming %s .cuh "
                              "headers under <base_dir>/include/humming/. Set $HUMMING_INCLUDE_DIR "
                              "to override.",
                              include_dir_.c_str(), kHummingTargetVersion);
#if defined(HAS_SM120) || defined(HAS_SM120A)
  source_cache_identity_ = HummingCacheIdentity(humming_tool_path_);
#endif

  // ── 3. Cache dir: shared resolver (KSANA_HUMMING_KERNEL_PATH env, or default) ──
  cache_dir_ = GetKernelCacheRootDir();

  // ── 4. Check HUMMING_REGENERATE ──
  const char* regen_env = std::getenv("HUMMING_REGENERATE");
  if (regen_env && std::string(regen_env) == "1") {
    force_regenerate_ = true;
  }

  // ── 5. Check HUMMING_JIT_LOG ──
  const char* log_env = std::getenv("HUMMING_JIT_LOG");
  if (log_env && std::string(log_env) == "1") {
    verbose_ = true;
  }

  // Ensure cache directory exists
  MkdirP(cache_dir_);
}

HummingJitCompiler::~HummingJitCompiler() {
  // Unload all CUDA modules
  for (auto& mod : modules_) {
    if (mod) {
      cuModuleUnload(mod);
    }
  }
  modules_.clear();
  kernel_table_.clear();
}

// ════════════════════════════════════════════════════════════════════════════════
// Public API
// ════════════════════════════════════════════════════════════════════════════════

void HummingJitCompiler::CompileKernels(const std::vector<KernelConfig>& configs, bool compile_extend_configs) {
  // When compile_extend_configs is false, skip extend/variant configs to save
  // compilation time.  Only heuristic configs (is_heuristic == true) are compiled.
  // The caller (MoE layer) decides this based on whether profiling is enabled
  // (QUANT_PROFILE != 0), keeping environment-variable reading out of the JIT
  // compiler for clean separation of concerns.
  std::vector<const KernelConfig*> filtered_configs;
  for (const auto& config : configs) {
    if (!compile_extend_configs && !config.is_heuristic) continue;
    filtered_configs.push_back(&config);
  }

  if (filtered_configs.empty()) return;

  if (verbose_) {
    std::lock_guard<std::mutex> _ll(log_mutex_);
    std::cout << "[HUMMING JIT] CompileKernels: " << filtered_configs.size() << " config(s)"
              << (force_regenerate_ ? " (force regenerate)" : "") << std::endl;
  }

  // Phase 1: Separate cached vs. uncached configs
  std::vector<const KernelConfig*> cached, uncached;
  for (const auto* config : filtered_configs) {
    if (!force_regenerate_ && CacheExists(*config)) {
      cached.push_back(config);
    } else {
      uncached.push_back(config);
    }
  }

  if (verbose_ && !cached.empty()) {
    std::cout << "[HUMMING JIT]   " << cached.size() << " cached, " << uncached.size() << " to build" << std::endl;
  }

  // Phase 2: Fast path — load already-cached cubins in main thread
  for (const auto* config : cached) {
    std::string key = config->cache_key;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (loaded_keys_.count(key)) continue;  // already loaded from a prior CompileKernels call
    }
    if (verbose_) {
      std::lock_guard<std::mutex> _ll(log_mutex_);
      std::cout << "[HUMMING JIT]   [cache hit] " << key << std::endl;
    }
    std::string cubin_path = GetCacheDir(*config) + "/kernel.cubin";
    LoadAndRegister(*config, cubin_path);
    std::lock_guard<std::mutex> lock(mutex_);
    loaded_keys_.insert(key);
  }

  if (uncached.empty()) return;

  // Phase 3a: Render ALL uncached .cu sources in a single python process.
  // Import of torch dominates per-process cost (~10 s, ~600 MB); rendering is
  // <1 ms per config after template warm-up.  Re-check the cache first — a
  // sibling process may have finished some configs since the Phase-1 scan.
  {
    std::vector<const KernelConfig*> to_generate;
    for (const auto* config : uncached) {
      if (!force_regenerate_ && CacheExists(*config)) continue;
      to_generate.push_back(config);
    }
    GenerateSources(to_generate);
  }

  // Phase 3b: compile in parallel across threads.
  // Each config gets its own cache dir and flock — no cross-config contention.
  // Threads do NOT call LoadAndRegister: CUDA driver API is per-thread and
  // spawned threads do not inherit the main thread's CUDA context.  Loading
  // is deferred to Phase 4 in the main thread.
  std::vector<std::thread> threads;
  std::atomic<bool> has_error{false};
  std::string error_msg;
  std::mutex error_mutex;  // protects error_msg
  std::atomic<int> active_count{static_cast<int>(uncached.size())};

  for (const auto* config : uncached) {
    threads.emplace_back([this, config, &has_error, &error_msg, &error_mutex, &active_count]() {
      try {
        std::string dir = GetCacheDir(*config);

        if (verbose_) {
          std::lock_guard<std::mutex> _ll(log_mutex_);
          std::cout << "[HUMMING JIT]   [build] " << config->cache_key << std::endl;
        }

        // Intra-process lock: flock() does NOT block sibling threads in the
        // same process, so we serialize per-cache-dir access with a mutex.
        std::mutex* dir_mutex = GetDirMutex(dir);
        std::lock_guard<std::mutex> intra_lock(*dir_mutex);

        MkdirP(dir);
        int lock_fd = AcquireLock(dir);

        // Double-check after acquiring lock (another process/thread may have compiled it)
        if (!force_regenerate_ && CacheExists(*config)) {
          if (verbose_) {
            std::lock_guard<std::mutex> _ll(log_mutex_);
            std::cout << "[HUMMING JIT]     (already built by sibling process)" << std::endl;
          }
          ReleaseLock(lock_fd);
          // Defer loading to Phase 4 (main thread has CUDA context)
          --active_count;
          return;
        }

        // Generate + Compile (the heavy work — benefits from parallelism)
        std::string source_path = dir + "/kernel.cu";
        std::string cubin_path = dir + "/kernel.cubin";
        try {
          // .cu was rendered by Phase 3a batch; a missing .cu means rendering
          // failed for this config (same skip semantics as the old per-config
          // generate failure).
          if (!FileExists(source_path)) {
            if (verbose_) {
              std::lock_guard<std::mutex> _ll(log_mutex_);
              std::cerr << "[HUMMING JIT] WARNING: no rendered source for " << config->cache_key << ", skipping nvcc"
                        << std::endl;
            }
            ReleaseLock(lock_fd);
            --active_count;
            return;
          }
          CompileCubin(source_path, cubin_path, include_dir_);
        } catch (const std::exception& e) {
          ReleaseLock(lock_fd);
          // Compilation failure (e.g., insufficient registers, smem limit) —
          // log warning and skip this config. Not fatal: the profiler will
          // just have fewer candidates to choose from.
          if (verbose_) {
            std::lock_guard<std::mutex> _ll(log_mutex_);
            std::cerr << "[HUMMING JIT] WARNING: Compilation failed for " << config->cache_key
                      << ", skipping. Error: " << e.what() << std::endl;
          }
          --active_count;
          return;
        }
        ReleaseLock(lock_fd);
        // Defer loading to Phase 4 (main thread has CUDA context)

        --active_count;
        if (verbose_) {
          std::lock_guard<std::mutex> _ll(log_mutex_);
          std::cout << "[HUMMING JIT]     compiled (" << active_count.load() << " remaining)" << std::endl;
        }
      } catch (const std::exception& e) {
        if (!has_error.exchange(true)) {
          std::lock_guard<std::mutex> lg(error_mutex);
          error_msg = std::string(e.what()) + " (config: " + config->cache_key + ")";
        }
      } catch (...) {
        if (!has_error.exchange(true)) {
          std::lock_guard<std::mutex> lg(error_mutex);
          error_msg = "Unknown exception (config: " + config->cache_key + ")";
        }
      }
    });
  }

  for (auto& t : threads) {
    t.join();
  }

  KLLM_KERNEL_CHECK_WITH_INFO(!has_error.load(), "Parallel compilation failed: %s", error_msg.c_str());

  // Phase 4: Load all cubins in the main thread.
  // cuModuleLoad requires a CUDA context current on the calling thread.
  // Spawned threads (Phase 3) do not inherit the main thread's CUDA context,
  // so we load here where the context is guaranteed to be active.
  for (const auto* config : uncached) {
    std::string key = config->cache_key;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (loaded_keys_.count(key)) continue;  // already loaded from a prior CompileKernels call
    }
    std::string cubin_path = GetCacheDir(*config) + "/kernel.cubin";
    if (!FileExists(cubin_path)) continue;  // skip configs that failed to compile in Phase 3
    LoadAndRegister(*config, cubin_path);
    std::lock_guard<std::mutex> lock(mutex_);
    loaded_keys_.insert(key);
  }
}

void HummingJitCompiler::CompileKernels(int64_t size_n, int64_t size_k, int64_t num_experts, ComputeDtype compute_dtype,
                                        GemmType gemm_type, bool compile_extend_configs) {
  // Fast path: skip if this shape has already been compiled
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto key =
        std::make_tuple(size_n, size_k, num_experts, static_cast<int>(compute_dtype), static_cast<int>(gemm_type));
    if (compiled_shapes_.count(key)) return;
  }

  if (verbose_) {
    std::lock_guard<std::mutex> _ll(log_mutex_);
    std::cout << "[HUMMING JIT] CompileKernels(shape): N=" << size_n << " K=" << size_k << " E=" << num_experts
              << " dt=" << static_cast<int>(compute_dtype) << std::endl;
  }

  // Query humming heuristic
  auto configs = QueryKernelConfigs(size_n, size_k, num_experts, compute_dtype, gemm_type);

  // Compile all configs (vector overload — handles cache/load dedup internally)
  CompileKernels(configs, compile_extend_configs);

  // Mark shape as compiled
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto key =
        std::make_tuple(size_n, size_k, num_experts, static_cast<int>(compute_dtype), static_cast<int>(gemm_type));
    compiled_shapes_.insert(key);
  }
}

const KernelMeta* HummingJitCompiler::SelectKernel(int64_t size_m, int64_t size_n, int64_t size_k, GemmType gemm_type,
                                                   ComputeDtype compute_dtype, int64_t num_experts) const {
  std::lock_guard<std::mutex> lock(mutex_);

  const KernelMeta* best = nullptr;
  int64_t best_waste = INT64_MAX;

  for (const auto& meta : kernel_table_) {
    // Must match problem dimensions (N, K), gemm type, and compute dtype
    if (meta.size_n != size_n || meta.size_k != size_k) continue;
    if (num_experts > 0 && meta.num_experts != num_experts) continue;
    if (meta.gemm_type != gemm_type) continue;
    if (meta.compute_dtype != compute_dtype) continue;

    // If this kernel has a shape_m range from heuristic, prefer range-based selection
    if (meta.min_shape_m > 1 || meta.max_shape_m < INT64_MAX) {
      // Range-based: check if size_m falls within this kernel's optimal range
      if (size_m >= meta.min_shape_m && size_m <= meta.max_shape_m) {
        // Exact range match — this is the best kernel (heuristic-determined)
        return &meta;
      }
      continue;
    }

    // Fallback to tile-waste heuristic for kernels without range metadata
    int64_t block_m = meta.block_m;
    int64_t num_tiles = (size_m + block_m - 1) / block_m;
    int64_t waste = num_tiles * block_m - size_m;

    if (waste < best_waste) {
      best_waste = waste;
      best = &meta;
    }
  }

  return best;
}

// ════════════════════════════════════════════════════════════════════════════════
// Private: Generate / Compile / Load
// ════════════════════════════════════════════════════════════════════════════════

void HummingJitCompiler::GenerateSources(const std::vector<const KernelConfig*>& configs) {
  if (configs.empty()) return;

  static std::atomic<uint64_t> manifest_counter{0};
  const std::string manifest_path = cache_dir_ + "/.batch_manifest_" + std::to_string(getpid()) + "_" +
                                    std::to_string(manifest_counter.fetch_add(1)) + ".json";

  nlohmann::json kernels = nlohmann::json::array();
  for (const auto* config : configs) {
    // Create the config's cache dir up front: the batch renderer writes
    // dir/kernel.cu before Phase 3b threads re-create it (MkdirP is
    // idempotent and EEXIST-tolerant, so this is safe without any lock).
    const std::string dir = GetCacheDir(*config);
    MkdirP(dir);
    nlohmann::json entry;
    entry["size_n"] = config->size_n;
    entry["size_k"] = config->size_k;
    entry["num_experts"] = config->num_experts;
    entry["compute_dtype"] = static_cast<int>(config->compute_dtype);
    entry["gemm_type"] = static_cast<int>(config->gemm_type);
    entry["block_shape"] = {config->block_m, config->block_n, config->block_k};
    entry["warp_shape"] = {config->warp_shape[0], config->warp_shape[1], config->warp_shape[2]};
    entry["use_stream_k"] = config->use_stream_k;
    entry["num_stages"] = config->num_stages;
    entry["num_ctas_per_sm"] = config->num_ctas_per_sm;
    entry["use_tma_a"] = config->use_tma_a;
    entry["use_tma_b"] = config->use_tma_b;
    entry["use_tma_c"] = config->use_tma_c;
    entry["use_tma_bs"] = config->use_tma_bs;
    entry["use_mbarrier"] = config->use_mbarrier;
    entry["use_warp_spec"] = config->use_warp_spec;
    entry["use_f16_accum"] = config->use_f16_accum;
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    entry["reduce_overlap_last_stage_only"] = config->reduce_overlap_last_stage_only;
    entry["sm_version"] = JitTargetSmVersion();
#endif
    entry["output"] = dir + "/kernel.cu";
    kernels.push_back(entry);
  }

  {
    std::ofstream ofs(manifest_path);
    ofs << nlohmann::json({{"kernels", kernels}}).dump();
    if (!ofs.good()) {
      KLLM_KERNEL_CHECK_WITH_INFO(false, "Failed to write batch manifest: %s", manifest_path.c_str());
    }
  }

  if (verbose_) {
    std::lock_guard<std::mutex> _ll(log_mutex_);
    std::cout << "[HUMMING JIT]   batch generate: " << configs.size() << " config(s) in ONE python process"
              << std::endl;
  }

  // NOTE: no flock here.  Concurrent .cu writes by sibling ranks are made
  // safe by tmp-file + atomic rename on the python side; a reader (nvcc)
  // holding the old inode is unaffected by a rename.
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  const CommandResult result =
      ExecuteCommand({"python3", humming_tool_path_, "generate-batch", "--manifest", manifest_path,
                      "--sm_version", std::to_string(JitTargetSmVersion())},
                     1800);
#else
  const CommandResult result =
      ExecuteCommand({"python3", humming_tool_path_, "generate-batch", "--manifest", manifest_path}, 1800);
#endif
  unlink(manifest_path.c_str());

  size_t generated = 0, failed = 0;
  if (result.Ok() && !result.stdout_data.empty()) {
    try {
      const auto summary = nlohmann::json::parse(result.stdout_data);
      if (summary.contains("generated")) generated = summary["generated"].size();
      if (summary.contains("failed")) {
        for (const auto& f : summary["failed"]) {
          ++failed;
          if (verbose_) {
            std::lock_guard<std::mutex> _ll(log_mutex_);
            std::cerr << "[HUMMING JIT] WARNING: batch generate failed for " << f.value("output", std::string("?"))
                      << ": " << f.value("error", std::string("?")) << std::endl;
          }
        }
      }
    } catch (const nlohmann::json::exception& e) {
      // Unconditional: parse failure silently skips ALL configs; must be visible without HUMMING_JIT_LOG=1.
      std::lock_guard<std::mutex> _ll(log_mutex_);
      std::cerr << "[HUMMING JIT] WARNING: generate-batch summary parse error: " << e.what() << std::endl;
    }
  } else {
    // Unconditional: process-level failure (spawn fail / timeout / non-zero exit /
    // empty stdout) silently skips ALL configs; must be visible without HUMMING_JIT_LOG=1.
    std::lock_guard<std::mutex> _ll(log_mutex_);
    std::cerr << "[HUMMING JIT] WARNING: generate-batch failed (spawn=" << result.spawned
              << " timed_out=" << result.timed_out << " exit=" << result.exit_code << ")\n"
              << result.stderr_data << std::endl;
  }
  if (verbose_) {
    std::lock_guard<std::mutex> _ll(log_mutex_);
    std::cout << "[HUMMING JIT]   batch generate done: " << generated << " generated, " << failed << " failed"
              << std::endl;
  }
}

void HummingJitCompiler::CompileCubin(const std::string& source_path, const std::string& cubin_path,
                                      const std::string& include_dir) {
  if (verbose_) {
    std::lock_guard<std::mutex> lg(log_mutex_);
    std::cout << "[HUMMING JIT]     nvcc: " << source_path << " -> " << cubin_path << std::endl;
  }

  // Write to temp file first, then atomically rename.  This prevents sibling
  // threads in the same process (which share the same flock) from seeing a
  // partially-written cubin when double-checking the cache.
  std::string tmp_path = cubin_path + ".tmp";

  // nvcc flags from humming 0.1.13 NVCCCompiler.get_flags():
  // -cubin -std=c++17 -O3 --use_fast_math
  // --ptxas-options=--register-usage-level=10
  // --expt-relaxed-constexpr --expt-extended-lambda
  // -gencode=arch=compute_90a,code=sm_90a
  // --compiler-options=-fPIC,-O3,-Wno-deprecated-declarations,-Wno-abi
  // --diag-suppress=39,161,174,177,940,1444  (1444 added in 0.1.13)
  std::vector<std::string> cmd = {nvcc_path_,
                                  source_path,
                                  "-o",
                                  tmp_path,
                                  "-cubin",
                                  "-std=c++17",
#if defined(HAS_SM120A)
                                  "-DHAS_SM120A=1",
#elif defined(HAS_SM120)
                                  "-DHAS_SM120=1",
#endif
                                  "-O3",
                                  "--use_fast_math",
                                  "--ptxas-options=--register-usage-level=10",
                                  "--expt-relaxed-constexpr",
                                  "--expt-extended-lambda",
#if (defined(HAS_SM120) || defined(HAS_SM120A))
                                  "-gencode=arch=compute_" + JitTargetArchSuffix() + ",code=sm_" + JitTargetArchSuffix(),
#else
                                  "-gencode=arch=compute_90a,code=sm_90a",
#endif
                                  "--compiler-options=-fPIC,-O3,-Wno-deprecated-declarations,-Wno-abi",
                                  "--diag-suppress=39,161,174,177,940,1444",
                                  "-I" + include_dir};

  CommandResult result = ExecuteCommand(cmd, 1800);
  KLLM_KERNEL_CHECK_WITH_INFO(result.Ok(),
                              "nvcc compilation failed (spawn=%d timed_out=%d exit=%d) for %s.\nCommand: %s\n"
                              "stdout: %s\nstderr: %s",
                              static_cast<int>(result.spawned), static_cast<int>(result.timed_out), result.exit_code,
                              source_path.c_str(), JoinArgv(cmd).c_str(), result.stdout_data.c_str(),
                              result.stderr_data.c_str());
  KLLM_KERNEL_CHECK_WITH_INFO(FileExists(tmp_path), "nvcc did not produce cubin file: %s", tmp_path.c_str());

  // Atomically rename temp → final.  Only after this point can other threads
  // or processes see the cubin via CacheExists().
  if (rename(tmp_path.c_str(), cubin_path.c_str()) != 0) {
    KLLM_KERNEL_CHECK_WITH_INFO(false, "Failed to rename %s -> %s (errno=%d)", tmp_path.c_str(), cubin_path.c_str(),
                                errno);
  }
}

void HummingJitCompiler::LoadAndRegister(const KernelConfig& config, const std::string& cubin_path) {
  std::lock_guard<std::mutex> lock(mutex_);

  // Step 1: Load the cubin as a CUDA module
  CUmodule module = nullptr;
  CUresult cu_ret = cuModuleLoad(&module, cubin_path.c_str());

  if (verbose_) {
    std::lock_guard<std::mutex> _ll(log_mutex_);
    std::cout << "[HUMMING JIT]     cuModuleLoad: " << cubin_path << std::endl;
  }

  // CUDA_ERROR_INVALID_IMAGE (201) usually means the cubin was corrupted by a
  // prior buggy parallel compilation.  Delete it so the next run regenerates.
  if (cu_ret == 201) {
    if (verbose_) {
      std::lock_guard<std::mutex> _ll(log_mutex_);
      std::cerr << "[HUMMING JIT] WARNING: Corrupted cubin detected (CUresult=201), "
                << "deleting: " << cubin_path << std::endl;
      std::cerr << "[HUMMING JIT] This was likely caused by a prior race condition. "
                << "Please re-run to regenerate." << std::endl;
    }
    // Delete the cached files for this config so next run regenerates them.
    // NOTE: Uses shell "rm -rf" instead of std::filesystem::remove_all because
    // libtorch.so exports a buggy std::filesystem::remove_all symbol that
    // overrides the standard library version via symbol interposition, causing
    // SIGSEGV (null function pointer dereference).  See DeepGEMM's
    // removeDirectoryRecursive in compiler.cuh for the same issue.  Once the
    // symbol conflict is resolved, switch to std::filesystem::remove_all.
    std::string dir = cubin_path.substr(0, cubin_path.rfind('/'));
    ExecuteCommand({"rm", "-rf", dir}, 60);  // best-effort cleanup; result ignored (same as before)
  }

  KLLM_KERNEL_CHECK_WITH_INFO(cu_ret == CUDA_SUCCESS, "cuModuleLoad failed (CUresult=%d) for: %s",
                              static_cast<int>(cu_ret), cubin_path.c_str());
  modules_.push_back(module);

  // Step 2: Find the kernel function symbol from ELF
  std::string kernel_symbol = FindKernelSymbol(cubin_path, "humming");
  KLLM_KERNEL_CHECK_WITH_INFO(!kernel_symbol.empty(), "No kernel function symbol containing 'humming' found in: %s",
                              cubin_path.c_str());

  // Step 3: Get the kernel function handle
  CUfunction func = nullptr;
  cu_ret = cuModuleGetFunction(&func, module, kernel_symbol.c_str());
  KLLM_KERNEL_CHECK_WITH_INFO(cu_ret == CUDA_SUCCESS, "cuModuleGetFunction failed (CUresult=%d) for symbol '%s' in: %s",
                              static_cast<int>(cu_ret), kernel_symbol.c_str(), cubin_path.c_str());

  // Step 4: Read all metadata from the cubin ELF __constant__ symbols
  KernelMeta meta;
  meta.func = func;
  meta.kernel_name = kernel_symbol;
  meta.source_cache_key = config.cache_key;
  meta.smem_size = static_cast<int>(ReadCubinUint32(cubin_path, "SMEM_SIZE"));
  meta.num_threads = static_cast<int>(ReadCubinUint32(cubin_path, "NUM_THREADS"));
  meta.size_n = static_cast<int64_t>(ReadCubinUint32(cubin_path, "PROBLEM_SHAPE_N"));
  meta.size_k = static_cast<int64_t>(ReadCubinUint32(cubin_path, "PROBLEM_SHAPE_K"));
  meta.num_experts = config.num_experts;
  meta.block_m = static_cast<int>(ReadCubinUint32(cubin_path, "BLOCK_SHAPE_M"));
  meta.block_n = static_cast<int>(ReadCubinUint32(cubin_path, "BLOCK_SHAPE_N"));
  meta.block_k = static_cast<int>(ReadCubinUint32(cubin_path, "BLOCK_SHAPE_K"));
  meta.num_stages = static_cast<int>(ReadCubinUint32(cubin_path, "NUM_STAGES"));
  meta.num_ctas_per_sm = static_cast<int>(ReadCubinUint32(cubin_path, "NUM_CTAS_PER_SM"));
  meta.use_tma_a = ReadCubinBool(cubin_path, "USE_TMA_A");
  meta.use_tma_b = ReadCubinBool(cubin_path, "USE_TMA_B");
  meta.use_tma_c = ReadCubinBool(cubin_path, "USE_TMA_C");
  meta.use_tma_bs = ReadCubinBool(cubin_path, "USE_TMA_BS");
  meta.use_stream_k = ReadCubinBool(cubin_path, "USE_STREAM_K");
  meta.use_warp_spec = ReadCubinBool(cubin_path, "USE_WARP_SPEC");
  meta.use_fused_e8m0_scale = ReadCubinBool(cubin_path, "USE_FUSED_E8M0_SCALE");

  uint32_t gemm_type_id = ReadCubinUint32(cubin_path, "GEMM_TYPE_ID");
  meta.gemm_type = static_cast<GemmType>(gemm_type_id);
  meta.compute_dtype = config.compute_dtype;

#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // Step 4.5: Drop configs whose dynamic smem exceeds the device opt-in limit.
  // The variant generator deliberately probes large tiles (e.g. 16x256x256 on
  // sm120 → 118784 B > 101376 B cap) expecting "over-budget combos are
  // dropped" (humming_tool.py); nvcc accepts them (dynamic smem is data, not
  // code), so the drop must happen here — skip without registering, same
  // semantics as the per-config compile-failure skip in Phase 3b.
  if (meta.smem_size > DeviceMaxDynamicSmem()) {
    {
      std::lock_guard<std::mutex> _ll(log_mutex_);
      std::cerr << "[HUMMING JIT] WARNING: skip config smem=" << meta.smem_size
                << " > device opt-in limit " << DeviceMaxDynamicSmem() << ": " << cubin_path << std::endl;
    }
    cuModuleUnload(module);
    modules_.erase(std::find(modules_.begin(), modules_.end(), module));
    return;
  }

#endif
  // Step 5: Set shared memory attribute
  cu_ret = cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, meta.smem_size);
  KLLM_KERNEL_CHECK_WITH_INFO(cu_ret == CUDA_SUCCESS, "cuFuncSetAttribute (smem=%d) failed (CUresult=%d) for: %s",
                              meta.smem_size, static_cast<int>(cu_ret), cubin_path.c_str());

  // Store the shape_m range from the config (heuristic range metadata)
  meta.min_shape_m = config.min_shape_m;
  meta.max_shape_m = config.max_shape_m;

  kernel_table_.push_back(meta);

  if (verbose_) {
    std::lock_guard<std::mutex> _ll(log_mutex_);
    std::cout << "[HUMMING JIT]     loaded: " << kernel_symbol << " smem=" << meta.smem_size
              << " threads=" << meta.num_threads << " N=" << meta.size_n << " K=" << meta.size_k << " block=("
              << meta.block_m << "," << meta.block_n << "," << meta.block_k << ")"
              << " ctas=" << meta.num_ctas_per_sm << " sk=" << meta.use_stream_k << " ws=" << meta.use_warp_spec
              << " tma=(" << meta.use_tma_a << meta.use_tma_b << meta.use_tma_c << meta.use_tma_bs << ")" << std::endl;
  }
}

// ════════════════════════════════════════════════════════════════════════════════
// Public: QueryKernelConfigs
// ════════════════════════════════════════════════════════════════════════════════

std::vector<HummingJitCompiler::KernelConfig> HummingJitCompiler::BuildFallbackConfigs(
    int64_t size_n, int64_t size_k, int64_t num_experts, ComputeDtype compute_dtype, GemmType gemm_type) {
  // Valid humming 0.1.13 INDEXED config: no TMA (indexed GEMM asserts tma_a/c/as
  // off), warp_n=32 (block_n/warp_n=4 four-warp WGMMA group), S3 (WGMMA
  // asserts num_stages >= 3).  Cache key embeds the target humming version
  // (mirrors the Python-side hv<version> tag) so stale cubins from another
  // humming version are never reused.  Key is generated from cfg fields, not
  // a hardcoded literal, so it can never drift from the field values.
  std::vector<KernelConfig> configs;
  for (int bm : {64, 128}) {
    KernelConfig cfg;
    cfg.size_n = size_n;
    cfg.size_k = size_k;
    cfg.num_experts = num_experts;
    cfg.gemm_type = gemm_type;
    cfg.compute_dtype = compute_dtype;
    cfg.block_m = bm;
    cfg.min_shape_m = (bm == 64) ? 1 : 65;
    cfg.max_shape_m = (bm == 64) ? 64 : INT64_MAX;
    cfg.block_n = 128;
    cfg.block_k = 64;
    cfg.warp_shape = {16, 32, 64};
    cfg.use_stream_k = true;
    cfg.num_stages = 3;
    cfg.num_ctas_per_sm = 1;
    cfg.use_tma_a = false;
    cfg.use_tma_b = false;
    cfg.use_tma_c = false;
    cfg.use_tma_bs = false;
    cfg.use_mbarrier = false;
    cfg.use_warp_spec = false;
    cfg.use_f16_accum = false;
    cfg.is_heuristic = true;
    std::ostringstream oss;
    oss << "hv" << kHummingTargetVersion << "_n" << cfg.size_n << "_k" << cfg.size_k << "_e" << cfg.num_experts
        << "_dt" << static_cast<int>(cfg.compute_dtype) << "_gt" << static_cast<int>(cfg.gemm_type) << "_bm"
        << cfg.block_m << "_bn" << cfg.block_n << "_bk" << cfg.block_k << "_wp" << cfg.warp_shape[0] << "x"
        << cfg.warp_shape[1] << "x" << cfg.warp_shape[2] << "_sk" << (cfg.use_stream_k ? 1 : 0) << "_stages"
        << cfg.num_stages << "_ctas" << cfg.num_ctas_per_sm << "_tma" << cfg.use_tma_a << cfg.use_tma_b
        << cfg.use_tma_c << cfg.use_tma_bs << "_mbar" << cfg.use_mbarrier << "_wspec" << cfg.use_warp_spec
        << "_f16acc" << cfg.use_f16_accum;
    cfg.cache_key = oss.str();
    configs.push_back(cfg);
  }
  return configs;
}

std::vector<HummingJitCompiler::KernelConfig> HummingJitCompiler::QueryKernelConfigs(int64_t size_n, int64_t size_k,
                                                                                     int64_t num_experts,
                                                                                     ComputeDtype compute_dtype,
                                                                                     GemmType gemm_type) {
  // Call Python script to query humming heuristic + generate variants
  std::vector<std::string> cmd = {
      "python3",
      humming_tool_path_,
      "query-configs",
      "--size_n",
      std::to_string(size_n),
      "--size_k",
      std::to_string(size_k),
      "--num_experts",
      std::to_string(num_experts),
      "--compute_dtype",
#if (defined(HAS_SM120) || defined(HAS_SM120A))
      std::to_string(static_cast<int>(compute_dtype)),
      "--sm_version",
      std::to_string(JitTargetSmVersion())};
#else
      std::to_string(static_cast<int>(compute_dtype))};
#endif

#if (defined(HAS_SM120) || defined(HAS_SM120A))
  cmd.push_back("--gemm_type");
  cmd.push_back(std::to_string(static_cast<int>(gemm_type)));
#endif

  if (verbose_) {
    std::lock_guard<std::mutex> _ll(log_mutex_);
    std::cout << "[HUMMING JIT] QueryKernelConfigs: N=" << size_n << " K=" << size_k << " E=" << num_experts
              << " dt=" << static_cast<int>(compute_dtype) << std::endl;
  }

  CommandResult result = ExecuteCommand(cmd, 300);
  // JSON comes from stdout ONLY — stderr (warnings from torch/humming) must
  // never corrupt the parse.  The old popen("... 2>&1") merged the streams,
  // so any stderr output silently degraded us to the 2-config fallback.
  std::string output = result.stdout_data;
  int ret = result.Ok() ? 0 : 1;
  if (ret != 0 && verbose_) {
    std::lock_guard<std::mutex> _ll(log_mutex_);
    std::cerr << "[HUMMING JIT]   query-configs failed (spawn=" << result.spawned << " timed_out=" << result.timed_out
              << " exit=" << result.exit_code << ")\nstderr: " << result.stderr_data << std::endl;
  }

  // Helper lambda to parse a single config from JSON
  auto parse_config = [&](const nlohmann::json& item) {
    KernelConfig cfg;
    cfg.size_n = size_n;
    cfg.size_k = size_k;
    cfg.num_experts = num_experts;
    cfg.gemm_type = gemm_type;
    cfg.compute_dtype = compute_dtype;
    cfg.min_shape_m = item.at("min_shape_m").get<int64_t>();
    cfg.max_shape_m = item.at("max_shape_m").get<int64_t>();
    cfg.block_m = item.at("block_m").get<int>();
    cfg.block_n = item.at("block_n").get<int>();
    cfg.block_k = item.at("block_k").get<int>();
    const auto& ws = item.at("warp_shape");
    cfg.warp_shape = {ws[0].get<int>(), ws[1].get<int>(), ws[2].get<int>()};
    cfg.use_stream_k = item.at("use_stream_k").get<bool>();
    cfg.num_stages = item.at("num_stages").get<int>();
    cfg.num_ctas_per_sm = item.at("num_ctas_per_sm").get<int>();
    cfg.use_tma_a = item.at("use_tma_a").get<bool>();
    cfg.use_tma_b = item.at("use_tma_b").get<bool>();
    cfg.use_tma_c = item.at("use_tma_c").get<bool>();
    cfg.use_tma_bs = item.at("use_tma_bs").get<bool>();
    cfg.use_mbarrier = item.at("use_mbarrier").get<bool>();
    cfg.use_warp_spec = item.at("use_warp_spec").get<bool>();
    cfg.use_f16_accum = item.at("use_f16_accum").get<bool>();
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    cfg.reduce_overlap_last_stage_only = item.value("reduce_overlap_last_stage_only", false);
#endif
    cfg.cache_key = item.at("cache_key").get<std::string>();
    cfg.is_heuristic = item.at("is_heuristic").get<bool>();
    return cfg;
  };

  std::vector<KernelConfig> configs;

#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // Fallback configs for when the python heuristic query fails.  FP4 (MXMMA)
  // needs its own shape: 4-bit activations require warp_shape[2] >= 128
  // (HummingKernel.check_shape) and block_k*4 bits >= 512 (loader_a.cuh:28),
  // and the launcher does not build FP4 TMA descriptors yet — so block_k=128,
  // warp {bm,32,128}, all TMA off, 2 stages (no WGMMA >= 3-stage constraint).
  // BF16/FP8 (dt=0/1) must mirror humming_tool.py's fallback: 0.1.13 forbids
  // warp_shape[1] > 64 and (INDEXED) TMA A/C, and sm90 WGMMA needs
  // block_n/warp_n % 4 == 0 — block 128x128x64, warp {16,32,64}, TMA B/BS on
  // (INDEXED-correct descriptors; implies mbarrier), 3 stages (WGMMA >= 3).
  auto make_fallback_configs = [&]() {
    const bool is_fp4 = compute_dtype == ComputeDtype::FP4;
    for (int bm : {64, 128}) {
      KernelConfig cfg;
      cfg.size_n = size_n;
      cfg.size_k = size_k;
      cfg.num_experts = num_experts;
      cfg.gemm_type = gemm_type;
      cfg.compute_dtype = compute_dtype;
      cfg.block_m = bm;
      cfg.min_shape_m = (bm == 64) ? 1 : 65;
      cfg.max_shape_m = (bm == 64) ? 64 : INT64_MAX;
      cfg.block_n = 128;
      cfg.block_k = is_fp4 ? 128 : 64;
      cfg.warp_shape = is_fp4 ? std::array<int, 3>{bm, 32, 128} : std::array<int, 3>{16, 32, 64};
      cfg.use_stream_k = true;
      cfg.num_stages = is_fp4 ? 2 : 3;
      cfg.num_ctas_per_sm = 1;
      cfg.use_tma_a = false;
      cfg.use_tma_b = !is_fp4;
      cfg.use_tma_c = false;
      cfg.use_tma_bs = !is_fp4;
      cfg.use_mbarrier = !is_fp4;
      cfg.use_warp_spec = false;
      cfg.use_f16_accum = false;
      cfg.is_heuristic = true;
      std::ostringstream oss;
      // Match the generator's version/content identity and final config fields.
      oss << "sm" << JitTargetSmVersion() << "_" << source_cache_identity_ << "_n" << size_n << "_k" << size_k << "_e"
          << num_experts << "_dt" << static_cast<int>(compute_dtype) << "_gt" << static_cast<int>(gemm_type) << "_bm"
          << bm;
      if (is_fp4) {
        oss << "_bn128_bk128_wp" << bm << "x32x128_sk1_stages2_ctas1_tma0000_mbar0_wspec0_f16acc0_ro0";
      } else {
        oss << "_bn128_bk64_wp16x32x64_sk1_stages3_ctas1_tma0101_mbar1_wspec0_f16acc0_ro0";
      }
      cfg.cache_key = oss.str();
      configs.push_back(cfg);
    }
  };

#endif
  if (ret != 0 || output.empty()) {
#if !defined(HAS_SM120) && !defined(HAS_SM120A)
    // Fallback: use default block_m={64, 128}
    // Valid humming 0.1.13 INDEXED config: no TMA (indexed asserts tma_a/c/as
    // off), warp_n=32 (block_n/warp_n=4 four-warp WGMMA group), S3 (WGMMA
    // asserts num_stages >= 3).  Cache key embeds the target humming version
    // (mirrors the Python-side hv<version> tag) so stale cubins from another
    // humming version are never reused.
#endif
    if (verbose_) {
      std::lock_guard<std::mutex> _ll(log_mutex_);
      std::cout << "[HUMMING JIT]   query-configs failed (exit=" << ret << "), using fallback" << std::endl;
    }
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    make_fallback_configs();
#else
    configs = BuildFallbackConfigs(size_n, size_k, num_experts, compute_dtype, gemm_type);
#endif
    return configs;
  }

  try {
    auto parsed = nlohmann::json::parse(output);
    const auto& heuristic = parsed["heuristic_configs"];
    const auto& extend = parsed["extend_configs"];

    for (const auto& item : heuristic) {
      configs.push_back(parse_config(item));
    }
    for (const auto& item : extend) {
      configs.push_back(parse_config(item));
    }

    if (verbose_) {
      std::lock_guard<std::mutex> _ll(log_mutex_);
      std::cout << "[HUMMING JIT]   heuristic: " << heuristic.size() << ", extend: " << extend.size() << " config(s)"
                << std::endl;
    }
  } catch (const nlohmann::json::exception& e) {
    // JSON parse error — fallback (same valid 0.1.13 INDEXED config as above)
    if (verbose_) {
      std::lock_guard<std::mutex> _ll(log_mutex_);
      std::cout << "[HUMMING JIT]   JSON parse error: " << e.what() << ", using fallback" << std::endl;
      std::cerr << "[HUMMING JIT]   query-configs stderr: " << result.stderr_data << std::endl;
    }
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    make_fallback_configs();
#else
    configs = BuildFallbackConfigs(size_n, size_k, num_experts, compute_dtype, gemm_type);
#endif
  }

  return configs;
}

// ════════════════════════════════════════════════════════════════════════════════
// Private: Cache management
// ════════════════════════════════════════════════════════════════════════════════

bool HummingJitCompiler::CacheExists(const KernelConfig& config) const {
  std::string cubin_path = GetCacheDir(config) + "/kernel.cubin";
  return FileExists(cubin_path);
}

std::string HummingJitCompiler::GetCacheDir(const KernelConfig& config) const {
  return cache_dir_ + "/" + config.cache_key;
}

// ════════════════════════════════════════════════════════════════════════════════
// Private: Multi-process locking
// ════════════════════════════════════════════════════════════════════════════════

int HummingJitCompiler::AcquireLock(const std::string& dir_path) {
  std::string lock_path = dir_path + "/.lock";
  int fd = open(lock_path.c_str(), O_CREAT | O_RDWR, 0666);
  KLLM_KERNEL_CHECK_WITH_INFO(fd >= 0, "Failed to open lock file: %s", lock_path.c_str());

  int ret = flock(fd, LOCK_EX);
  KLLM_KERNEL_CHECK_WITH_INFO(ret == 0, "flock(LOCK_EX) failed for: %s", lock_path.c_str());

  return fd;
}

void HummingJitCompiler::ReleaseLock(int fd) {
  if (fd >= 0) {
    flock(fd, LOCK_UN);
    close(fd);
  }
}

// ════════════════════════════════════════════════════════════════════════════════
// Static: ELF/Cubin reader utilities
// ════════════════════════════════════════════════════════════════════════════════

uint32_t HummingJitCompiler::ReadCubinUint32(const std::string& cubin_path, const std::string& symbol_name) {
  CubinElfReader reader(cubin_path);
  return reader.GetUint32(symbol_name);
}

bool HummingJitCompiler::ReadCubinBool(const std::string& cubin_path, const std::string& symbol_name) {
  CubinElfReader reader(cubin_path);
  return reader.GetBool(symbol_name);
}

std::string HummingJitCompiler::FindKernelSymbol(const std::string& cubin_path, const std::string& base_name) {
  CubinElfReader reader(cubin_path);
  return reader.FindFuncSymbol(base_name);
}

}  // namespace humming
}  // namespace nvidia
}  // namespace llm_kernels
