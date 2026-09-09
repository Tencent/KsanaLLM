### A. 问题分析与方案总述

**问题分析（代码层面）**：

1. `kimi.sh` 中的 11 个环境变量当前只能通过 shell 脚本手动 `export`，无代码管理入口。KUNLUN 底层算子库（XMLIR/XPUAPI/BKCL/xflash-attention/XInfer）在 XPU runtime 初始化时读取这些变量，错失注入时机会导致默认行为不符预期。

2. `schedule_config_parser.cpp:194-197` 已在 `enable_cuda_graph` 条件下内联 `setenv` 了 4 个变量（`XMLIR_FORCE_USE_XPU_GRAPH`、`XMLIR_DIST_SINGLETON_STREAM`、`DIST_MULTI_STREAM`、`XPU_USE_DEFAULT_CTX`），但这些逻辑嵌入在 `ParseRuntimeConfig` 中，缺乏平台分离和统一管理。

3. 当前 `csrc/configure/` 是扁平结构，所有 `.cpp` 在同一层。`configure/CMakeLists.txt:6` 用 `GLOB_RECURSE` 无差别收集所有 cpp，没有平台目录分离。对比 `csrc/device/CMakeLists.txt:7-53` 已有的成熟模式（先排除所有平台子目录，再按 `WITH_CUDA`/`WITH_KUNLUN`/`WITH_ACL` 分别 glob），configure 层需要复制同等模式。

4. Python 侧 `python/utilize/utils.py:55` 已有 `sync_visible_devices()` 处理 `XPU_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` 双向同步，`serving_server.py:12` 在 `import torch`（`serving_server.py:17`）前调用。环境变量注入需在此窗口完成。

5. 按模型类型控制环境变量时，`model_config.model_arch`（`ModelArchitecture` 枚举，定义于 `csrc/models/base/model_arch.h`）是 `ModelWeightLoaderFactory::CreateModelWeightLoader` dispatch 的唯一真源。`kimi_k2`/`kimi_k25` 映射到 `ARCH_DEEPSEEK`，`kimi_k3` 映射到 `ARCH_KIMI_K3`，`kimi_linear` 映射到 `ARCH_KIMI_LINEAR`。

**方案总体思路**：

按平台目录拆分实现（不用 `#ifdef` 宏门控），Python 侧 + C++ 侧两层注入：
- **Python 侧**：新建 `python/utilize/env_setup/` 子包，按平台分文件（`nvidia.py`、`kunlun.py`、`ascend.py`），由 `__init__.py` 的 `setup_platform_env()` 按运行时检测分发。在 `serving_server.py` 的 `sync_visible_devices()` 之后、`import torch` 之前调用。
- **C++ 侧**：新建 `csrc/configure/env_setup.h` 平台无关头文件 + `csrc/configure/{nvidia,kunlun,ascend}/env_setup.cpp` 平台实现。`ScheduleConfigParser::ParseScheduleConfig` 结尾调用 `SetupPlatformRuntimeEnv(runtime_config_, model_config)`。现有 cuda_graph 分支的 4 个 `setenv` 迁移到 `kunlun/env_setup.cpp`。
- **CMake**：`configure/CMakeLists.txt` 改为平台目录分离编译，参照 `csrc/device/CMakeLists.txt` 模式。
- **文档**：`docs/kunlun/` 新建目录说明所有 Kunlun 环境变量。

方案选型取舍：用户明确要求不用 `#ifdef` 宏、按平台目录拆分（与 `csrc/device/` 和 `csrc/models/` 结构一致）。平台目录分离的代价是 CMake 需修改 glob 模式，但收益是编译隔离（非 Kunlun 平台不链接 Kunlun 代码）和代码可维护性。

### B. 代码定位

#### Phase A：C++ 侧平台 env_setup 模块

**A1. 新建 `csrc/configure/env_setup.h`**
```cpp
#pragma once
#include "configure/schedule_config_parser.h"
#include "models/base/base_model_config.h"
namespace ksana_llm {
// Platform-agnostic interface. Each platform's env_setup.cpp implements this.
// Called at the end of ScheduleConfigParser::ParseScheduleConfig.
void SetupRuntimeEnv(const RuntimeConfig &runtime_config,
                     const ModelConfig &model_config);
}
```

**A2. 新建 `csrc/configure/kunlun/env_setup.cpp`**
- 实现 `SetupPlatformRuntimeEnv`：
  - 无条件注入的 Kunlun 通用变量（`overwrite=0`）：
    - `XMLIR_ENABLE_FAST_FC=true`
    - `XPUAPI_SDNN_BF16_ROUND_MODE=3`
    - `BKCL_TREE_THRESHOLD=1048576`
    - `XINFER_QUANT_SDNN=1`（当前方案 A：无害即设，不按模型区分）
    - `XINFER_SIGMOID_GROUP_TOPK_UNSTABLE=1`（同上）
    - `XPU_FLASH_ATTENTION_DECODER_USE_BALANCE=1`
    - `XPU_FLASH_ATTENTION_DECODER_DYNAMIC_PARTITION=1`
  - 条件注入（`enable_cuda_graph == true`，迁移自 `schedule_config_parser.cpp:194-197`）：
    - `XMLIR_FORCE_USE_XPU_GRAPH=1`
    - `XMLIR_DIST_SINGLETON_STREAM=true`
    - `DIST_MULTI_STREAM=true`
    - `XPU_USE_DEFAULT_CTX=1`
  - 保留现有 warning 日志逻辑（`schedule_config_parser.cpp:198-205`）
  - 保留 `model_arch` 参数供未来按模型扩展（当前不使用但传入）

**A3. 新建 `csrc/configure/nvidia/env_setup.cpp`**
- 实现 `SetupPlatformRuntimeEnv`：空实现或仅 log（NVIDIA 侧环境变量主要在 Python 侧处理，C++ 侧暂无需要注入的变量）

**A4. 新建 `csrc/configure/ascend/env_setup.cpp`**
- 同 A3，Ascend 侧暂为空实现

**A5. 修改 `csrc/configure/CMakeLists.txt`**
- 当前（`:6-8`）：
  ```cmake
  file(GLOB_RECURSE configure_SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/*.cpp)
  list(FILTER configure_SRCS EXCLUDE REGEX ".*test.cpp")
  ```
- 改为参照 `csrc/device/CMakeLists.txt:7-53` 模式：
  ```cmake
  # 顶层 cpp（排除平台子目录和 test）
  file(GLOB_RECURSE configure_SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/*.cpp)
  list(FILTER configure_SRCS EXCLUDE REGEX ".*test.cpp")
  list(FILTER configure_SRCS EXCLUDE REGEX ".*/nvidia/.*")
  list(FILTER configure_SRCS EXCLUDE REGEX ".*/ascend/.*")
  list(FILTER configure_SRCS EXCLUDE REGEX ".*/kunlun/.*")

  set(configure_nvidia_SRCS "")
  if(WITH_CUDA)
    file(GLOB configure_nvidia_SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/nvidia/*.cpp)
  endif()

  set(configure_ascend_SRCS "")
  if(WITH_ACL)
    file(GLOB configure_ascend_SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/ascend/*.cpp)
  endif()

  set(configure_kunlun_SRCS "")
  if(WITH_KUNLUN)
    file(GLOB configure_kunlun_SRCS ${PROJECT_SOURCE_DIR}/csrc/configure/kunlun/*.cpp)
  endif()

  add_library(configure STATIC
    ${configure_SRCS} ${configure_nvidia_SRCS} ${configure_ascend_SRCS} ${configure_kunlun_SRCS})
  ```
  注意：需确认顶层 CMakeLists.txt 是否定义了 `WITH_KUNLUN` 变量（当前 `kunlun.cmake:139` 只 `add_definitions(-DENABLE_KUNLUN)`，需检查 `WITH_KUNLUN` 是否也已 set）。

**A6. 修改 `csrc/configure/schedule_config_parser.h`**
- 在 `ScheduleConfigParser` 类的 private 区域新增成员函数声明（约 `:706` 附近）：
  ```cpp
  // Runtime environment setup (env vars injection).
  // Implemented per-platform in configure/<platform>/env_setup.cpp.
  void SetupRuntimeEnv();
  ```
  或直接在 `ParseScheduleConfig` 中调用自由函数 `SetupPlatformRuntimeEnv(runtime_config_, model_config_)`，避免新增类成员。

**A7. 修改 `csrc/configure/schedule_config_parser.cpp`**
- `ParseScheduleConfig`（`:509`）结尾，在 `return Status();`（`:806`）之前、`AlignLongTaskAndFetchThreadNum()`（`:802`）之后，插入：
  ```cpp
  // Inject platform-specific runtime environment variables (e.g., Kunlun XMLIR/XPUAPI).
  // Each platform's env_setup.cpp provides the implementation; CMake selects
  // which one to link based on WITH_CUDA/WITH_KUNLUN/WITH_ACL.
  SetupRuntimeEnv(runtime_config_, model_config_);
  ```
- 删除 `ParseRuntimeConfig` 中 `:180-206` 的 cuda_graph `setenv` 块（迁移到 `kunlun/env_setup.cpp`）。保留 `enable_cuda_graph` 的 yaml 读取和 `cuda_graph_bs` 解析逻辑（`:172-179`）。
- 在 `ParseRuntimeConfig` 的 cuda_graph 分支处保留 `enable_cuda_graph` 的 yaml 读取，但删除 `setenv` 四行和 warning 日志块。

#### Phase B：Python 侧平台 env_setup 模块

**B1. 新建 `python/utilize/env_setup/__init__.py`**
```python
"""Platform-specific environment variable setup.

Called from serving_server.py after sync_visible_devices() and before
import torch. Detects platform (Kunlun/NVIDIA) and dispatches to the
corresponding module.
"""
import os
import sys

def setup_platform_env():
    """Inject platform-specific default env vars (user-set values take priority)."""
    # Kunlun detection: XPU_VISIBLE_DEVICES set, or torch_xmlir importable
    is_kunlun = _detect_kunlun()
    if is_kunlun:
        from utilize.env_setup.kunlun import setup_kunlun_env
        setup_kunlun_env()
    else:
        from utilize.env_setup.nvidia import setup_nvidia_env
        setup_nvidia_env()

def _detect_kunlun() -> bool:
    if os.environ.get("XPU_VISIBLE_DEVICES") is not None:
        return True
    # Fallback: check if torch_xmlir is importable (find_spec doesn't trigger import hook)
    try:
        import importlib.util
        return importlib.util.find_spec("torch_xmlir") is not None
    except Exception:
        return False
```

**B2. 新建 `python/utilize/env_setup/kunlun.py`**
```python
"""Kunlun XPU platform environment variables.

These are read by XPU runtime / XMLIR / XPUAPI / BKCL / xflash-attention
at initialization time. All use os.environ.setdefault() so user-set values
take priority.
"""
import os

def setup_kunlun_env():
    # PyTorch-level (must be before import torch)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "OAM_ID")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # NOTE: The C++ side (configure/kunlun/env_setup.cpp) handles XMLIR/XPUAPI/
    # BKCL/XINFER variables that are read at XPU runtime init, not by PyTorch.
```

**B3. 新建 `python/utilize/env_setup/nvidia.py`**
```python
"""NVIDIA CUDA platform environment variables."""
import os

def setup_nvidia_env():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync")
```

**B4. 新建 `python/utilize/env_setup/ascend.py`**
```python
"""Ascend NPU platform environment variables."""
def setup_ascend_env():
    pass  # Placeholder, no env vars to inject currently
```

**B5. 修改 `python/serving_server.py`**
- 删除 `:12`（`sync_visible_devices()` 调用）和 `:11`（`from utilize.utils import sync_visible_devices`）
- 在 `import torch` 之前插入：
  ```python
  from utilize.env_setup import setup_platform_env
  # Detect platform, sync XPU_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES (Kunlun),
  # and inject platform-specific default env vars — all before `import torch`.
  setup_platform_env()
  ```
- `sync_visible_devices` 函数已从 `python/utilize/utils.py` 迁移到 `python/utilize/env_setup/kunlun.py`，由 `setup_kunlun_env()` 在注入默认环境变量之前调用。`serving_server.py` 不再单独调用 `sync_visible_devices`，统一由 `setup_platform_env()` 内部分发。

#### Phase C：文档

**C1. 新建 `docs/kunlun/` 目录及环境变量文档**
- `docs/kunlun/env_vars.md`：列出所有 Kunlun 平台环境变量及其默认值、读取方、注入时机、用户覆盖方式
- `docs/ksana_env_guide.md`：追加引用链接指向 `docs/kunlun/env_vars.md`

### C. 调用链影响

- `SetupPlatformRuntimeEnv(runtime_config, model_config)` — 调用方：`ScheduleConfigParser::ParseScheduleConfig`（`schedule_config_parser.cpp:509`）结尾
  - 该函数是 `Environment::ParseModelAndScheduleConfig`（`environment.cpp:226`）调用的最后一步，时序上在所有 yaml 解析完成后、`UpdateModelConfig` 之后
  - 注入时机安全：`ParseScheduleConfig` 在引擎 `Initialize` 之前，`Initialize` 的第一步才是 `InitDeviceCommunication`，所以 `setenv` 在任何 XPU/CUDA runtime 调用之前完成

- `setup_platform_env()` — 调用方：`serving_server.py:12` 之后
  - 在 `import torch`（`serving_server.py:17`）之前完成，满足 PyTorch 环境变量的时序要求
  - 在 `pre_configure_cuda()`（`serving_server.py:15`）之前，两者无冲突（`pre_configure_cuda` 只处理 `CUDA_VISIBLE_DEVICES`，不涉及 `PYTORCH_CUDA_ALLOC_CONF` 等）

- `configure/CMakeLists.txt` 修改 — 影响所有使用 configure 库的 target（`environment.cpp`、`schedule_config_parser.cpp` 等）
  - `configure` 是 STATIC 库，被 `models`、`runtime`、`executor` 等 target 依赖
  - GLOB 模式变更后需验证现有顶层 cpp 仍被正确编译

### E. 测试要点

| ID | 测试点 | 映射来源 | 验证方式 |
|----|--------|----------|----------|
| T01 | Kunlun 平台 Python 侧注入：不设任何 KUNLUN 变量启动 `serving_server.py`，检查进程内 `CUDA_DEVICE_ORDER=OAM_ID`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | §G T01 / INV-5 | manual |
| T02 | 用户优先：启动前 `export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`，检查进程内值仍为用户值 | §G T02 / INV-1 | manual |
| T03 | NVIDIA 平台默认：非 Kunlun 启动后检查 `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` | §G T03 / FB-2 | manual |
| T04 | C++ cuda_graph 触发：`enable_cuda_graph=true` 时 `XMLIR_FORCE_USE_XPU_GRAPH=1`；false 时不注入 | §G T04 / INV-3 | manual |
| T05 | 非 Kunlun 编译：NVIDIA 编译产物中不含 `configure/kunlun/env_setup.cpp` 符号 | §G T05 / INV-4 | manual（`nm` 检查） |
| T06 | CMake 平台分离：`WITH_KUNLUN=ON` 只编译 kunlun/，`WITH_CUDA=ON` 只编译 nvidia/ | §G T06 / FB-5 | manual |
| T07 | **新增**：Python `setup_platform_env()` 单测——mock 环境变量，验证 `setdefault` 逻辑 | 本阶段补充 | unit（可单测） |
| T08 | **新增**：C++ 编译验证——`configure` 库在各平台 `WITH_*` 开关下编译成功 | 本阶段补充 / FB-5 | unit（编译级） |

### G. 风险待办

- RISK-1：~~`WITH_KUNLUN` 变量需确认在顶层 CMakeLists.txt 中已 `set`~~。**已确认**：顶层 `CMakeLists.txt:43` 定义 `option(WITH_KUNLUN "Enable Kunlun XPU" OFF)`，`csrc/device/CMakeLists.txt:49` 已使用 `if(WITH_KUNLUN)` 模式。`configure/CMakeLists.txt` 可直接复用此模式，无需额外设置。

- RISK-2：`XMLIR_ENABLE_FAST_FC` 等变量的读取时机（GAP-1/GAP-2 from context-snapshot）。C++ 侧在 `ParseScheduleConfig` 结尾注入，时序上在 `Environment::ParseModelAndScheduleConfig`（`environment.cpp:226`）中、`Initialize` 之前。若 XMLIR/XPUAPI 在首次 `#include <xpu/runtime.h>` 时就读取环境变量（编译期），则 `setenv` 太晚。但根据现有 `schedule_config_parser.cpp:194` 的 `setenv` 已验证可用，说明这些变量在 runtime 初始化时（非编译期）读取。**影响**：低，但需在首次 XPU 调用前完成注入。

- RISK-3：Python 侧平台检测 `_detect_kunlun()` 在 `import torch` 之前执行，无法用 `torch.cuda.is_available()` 等。当前用 `XPU_VISIBLE_DEVICES` 存在性 + `torch_xmlir` find_spec 检测。若用户在纯 NVIDIA 环境误设 `XPU_VISIBLE_DEVICES`，会被误判为 Kunlun。**缓解**：`sync_visible_devices` 已保证两者同步，且 Kunlun 环境变量在 NVIDIA 上无害。

### Env 执行环境提示

- **能否在编码环境内自检**：部分能。Python 侧 `setup_platform_env()` 可写单测（mock `os.environ` 验证 `setdefault` 逻辑）；C++ 侧 `env_setup.h` 和平台 cpp 可做编译级验证（需 CMake 配置 `WITH_KUNLUN`/`WITH_CUDA`）。
- **是否需容器验证**：是。环境变量注入效果需在真实 Kunlun XPU / NVIDIA GPU 环境验证（检查进程内环境变量值、算子库行为）。
- **增量单测目标**：
  - `python/utilize/env_setup/test_env_setup.py`（T07：mock 环境变量验证 `setdefault` 逻辑）
  - C++ 编译验证（T08：各平台 `WITH_*` 开关下 `configure` 库编译成功）
- **是否预判需要集成测试**：是。需在真实 Kunlun 硬件上验证环境变量注入后 XPU runtime 行为正确（T01/T04）。自动化程度：需人工触发 + 人工判定结果（环境变量检查需 `cat /proc/self/environ` 或 log 输出确认）。
