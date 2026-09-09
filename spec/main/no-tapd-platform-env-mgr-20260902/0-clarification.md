---
spec_version: "1"
spec_type: change
id: "no-tapd-platform-env-mgr-20260902"
status: draft
subdomain: main
cross_subdomains: [scheduler]
complexity: L
work_type: feature
---

### A. 工作类型（work_type）

`feature` — 功能实现（新增能力/配置/对外行为）

次要动机：架构重构（将散落的环境变量统一管理），但主类型为 feature，因为外部调用算子库的行为发生了变化——新增了对底层算子库环境变量的程序化注入能力，取代了原来由 shell 脚本手动 `export` 的方式。

### B. 目标（goal）

**问题 1：环境变量散落且无法程序化管理**

KUNLUN 底层算子库（XMLIR、XPUAPI、BKCL、xflash-attention、XInfer）会直接读取进程环境变量来决定运行时行为。当前这些环境变量只能通过 `kimi.sh` 等 shell 脚本在启动 Ksana 前手动 `export`，无法通过代码统一管理、按平台区分、按配置条件触发。

**问题 2：`enable_cuda_graph` 分支已有部分环境变量注入但未统一**

`schedule_config_parser.cpp:194-197` 已在 `enable_cuda_graph` 条件下用 `setenv` 注入了 4 个 XMLIR/DIST 环境变量（`XMLIR_FORCE_USE_XPU_GRAPH`、`XMLIR_DIST_SINGLETON_STREAM`、`DIST_MULTI_STREAM`、`XPU_USE_DEFAULT_CTX`），但这些逻辑内嵌在 `ParseRuntimeConfig` 中，缺乏统一管理和平台分离。

**问题 3：非 Kunlun 平台缺乏等价管理机制**

NVIDIA/Ascend 平台同样有需要程序化注入的环境变量（如 NVIDIA 侧的 `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` 默认值），但当前完全没有统一管理入口。

**目标**：按平台目录拆分（Python 侧 + C++ 侧），将历史散落在 shell 脚本和代码内联中的所有环境变量统一到平台目录管理，代码提供默认值，用户手动设置优先。**新增对底层算子库环境变量的程序化注入能力，按平台目录分离实现，取代 shell 脚本手动 export 方式。**

### C. 非目标（non_goals）

- 不为每个环境变量新增 YAML 配置字段（本次纯代码注入默认值 + `setenv(..., overwrite=0)` 语义）
- 不做环境变量冲突检测/告警以外的校验逻辑
- 不改变现有 `ksana_env_guide.md` 的结构，仅在 `docs/kunlun/` 新增平台专属文档
- 不涉及构建期环境变量（`CMAKE_ARGS`、`BUILD_JOBS` 等），仅管运行时环境变量

### D. 影响面（impact_surface）

**Python 侧**：
- `python/utilize/utils.py`（现有 `sync_visible_devices` 所在文件）
- `python/utilize/env_setup/`（新建子包：`__init__.py`、`nvidia.py`、`kunlun.py`、`ascend.py`）
- `python/serving_server.py`（调用入口，`import torch` 前）

**C++ 侧**：
- `csrc/configure/env_setup.h`（新建平台无关接口头文件）
- `csrc/configure/nvidia/env_setup.cpp`（新建）
- `csrc/configure/kunlun/env_setup.cpp`（新建）
- `csrc/configure/ascend/env_setup.cpp`（新建）
- `csrc/configure/CMakeLists.txt`（修改 GLOB 模式为平台目录分离编译，参考 `csrc/device/CMakeLists.txt`）
- `csrc/configure/schedule_config_parser.cpp`（调用入口，`ParseScheduleConfig` 结尾调用 `SetupPlatformRuntimeEnv`，迁移现有 cuda_graph 分支的 4 个 `setenv`）
- `csrc/configure/schedule_config_parser.h`（新增成员函数声明）

**文档侧**：
- `docs/kunlun/`（新建目录及环境变量说明文档）
- `docs/ksana_env_guide.md`（追加引用链接）

### E. 行为不变量（invariants）

- INV-1：用户在 shell 中手动 `export` 的环境变量值不会被代码覆盖（`setenv(..., overwrite=0)` / `os.environ.setdefault()` 语义）
- INV-2：不引入 `#ifdef ENABLE_KUNLUN` / `#ifdef ENABLE_CUDA` 宏条件编译来选择环境变量注入逻辑——平台选择由 CMake 目录分离实现，非宏门控
- INV-3：现有 `XMLIR_FORCE_USE_XPU_GRAPH` 等 4 个 cuda_graph 相关环境变量的触发条件不变——仍需 `runtime_config_.enable_cuda_graph == true` 才注入
- INV-4：非 Kunlun 平台（NVIDIA/Ascend）编译时不会链接 Kunlun 平台的 env_setup.cpp，反之亦然
- INV-5：Python 侧环境变量注入在 `import torch` 之前完成；C++ 侧在 `ParseScheduleConfig` 结尾、首次 XPU/CUDA runtime 调用之前完成
- INV-6：`sync_visible_devices()` 现有行为不变（XPU_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES 双向同步）
- INV-7：C++ 侧按模型类型控制环境变量时，判断依据必须与 `ModelWeightLoaderFactory::CreateModelWeightLoader` 的 dispatch 逻辑对齐——即使用 `model_config.model_arch`（`ModelArchitecture` 枚举），而非自由匹配 `model_config.type` 字符串。`model_arch` 由 `GetModelArchitectureFromString(model_type)` 在 config 解析阶段确定，是 weight loader dispatch 的唯一真源。参见 `csrc/models/base/model_arch.cpp` 和 `csrc/model_loader/weight_loader/model_weight_loader_factory.cpp`

### F. 功能分支（functional_branches）

- FB-1：Python 侧 Kunlun 平台检测——如何判断当前是 Kunlun 平台？通过检测 `XPU_VISIBLE_DEVICES` 环境变量是否存在，或检测 `torch_xmlir` 是否可 import（与 `sync_visible_devices` 的时机一致，在 `import torch` 之前只能用环境变量检测）
- FB-2：Python 侧 NVIDIA 平台检测——默认 fallback（非 Kunlun 即按 NVIDIA 处理），或检测 `CUDA_VISIBLE_DEVICES` 存在
- FB-3：C++ 侧 `ParseScheduleConfig` 结尾调用 `SetupPlatformRuntimeEnv(runtime_config_, model_config)`——需传入 `runtime_config_`（获取 `enable_cuda_graph` 等条件）和 `model_config`（获取 `model_arch` 用于按模型类型控制环境变量，与 `ModelWeightLoaderFactory` dispatch 对齐）
- FB-4：现有 cuda_graph 分支的 4 个 `setenv` 迁移到 `configure/kunlun/env_setup.cpp` 中，保留 `enable_cuda_graph` 条件判断
- FB-5：`configure/CMakeLists.txt` 修改——参考 `csrc/device/CMakeLists.txt` 模式：先 glob 所有 configure 顶层 cpp，再按 `WITH_CUDA`/`WITH_KUNLUN`/`WITH_ACL` 分别 glob 各平台子目录
- FB-6：用户手动设置优先——所有 `setenv` 使用 `overwrite=0`，Python 侧使用 `os.environ.setdefault()`
- FB-7：模型类型控制环境变量时，必须通过 `model_config.model_arch`（`ModelArchitecture` 枚举）判断，与 `ModelWeightLoaderFactory::CreateModelWeightLoader` 的 `switch (model_arch)` dispatch 对齐。例如 `ARCH_KIMI_LINEAR` / `ARCH_KIMI_K3` / `ARCH_DEEPSEEK` 等对应 Kimi 系列模型。不使用字符串匹配 `model_config.type`，避免 dispatch 不一致

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: Kunlun 平台 Python 侧环境变量注入——启动 serving_server.py 前不设任何 KUNLUN 环境变量，启动后检查进程内 `XMLIR_ENABLE_FAST_FC` 等变量已设为默认值
  expect: `os.environ["XMLIR_ENABLE_FAST_FC"] == "true"` 等 7 个 Kunlun 变量全部注入
  covers: FB-1, INV-5
  check_type: manual
  check_id: ""

- id: T02
  scenario: 用户手动设置优先——启动前 `export XMLIR_ENABLE_FAST_FC=false`，启动后检查进程内值仍为 `false`
  expect: 代码不覆盖用户设置的值
  covers: INV-1, FB-6
  check_type: manual
  check_id: ""

- id: T03
  scenario: NVIDIA 平台 Python 侧默认变量——非 Kunlun 平台启动后检查 `PYTORCH_CUDA_ALLOC_CONF` 已设为 `backend:cudaMallocAsync`
  expect: `os.environ.get("PYTORCH_CUDA_ALLOC_CONF")` 非空
  covers: FB-2
  check_type: manual
  check_id: ""

- id: T04
  scenario: C++ 侧 cuda_graph 条件触发——`enable_cuda_graph=true` 时 `XMLIR_FORCE_USE_XPU_GRAPH` 被注入；`enable_cuda_graph=false` 时不注入
  expect: cuda_graph=true 时进程环境变量含 `XMLIR_FORCE_USE_XPU_GRAPH=1`；false 时不含
  covers: FB-3, FB-4, INV-3
  check_type: manual
  check_id: ""

- id: T05
  scenario: 非 Kunlun 平台编译验证——NVIDIA 编译产物中不含 `configure/kunlun/env_setup.cpp` 的符号
  expect: `nm libtorch_serving.so | grep KunlunEnvSetup` 无输出
  covers: INV-4, INV-2
  check_type: manual
  check_id: ""

- id: T06
  scenario: CMake 平台目录分离编译——修改 configure/CMakeLists.txt 后，`WITH_KUNLUN=ON` 只编译 kunlun/env_setup.cpp，`WITH_CUDA=ON` 只编译 nvidia/env_setup.cpp
  expect: 构建成功，无链接错误
  covers: FB-5, INV-4
  check_type: manual
  check_id: ""

### H. 资源/硬件约束（resource_constraints）

- 需要 Kunlun XPU 硬件验证 Kunlun 平台环境变量注入效果
- NVIDIA GPU 验证 NVIDIA 平台环境变量注入效果
- CMake 需有 `WITH_KUNLUN` / `WITH_CUDA` / `WITH_ACL` 开关（已存在于顶层 CMakeLists.txt）

### I. 回退方案（rollback）

- Python 侧：注释掉 `serving_server.py` 中对 `setup_platform_env()` 的调用即可回退到纯 shell 脚本方式
- C++ 侧：注释掉 `ParseScheduleConfig` 中对 `SetupPlatformRuntimeEnv` 的调用即可
- 新增的平台目录和文件不影响现有代码路径

### J. 风险备注（risk_notes）

- RISK-1：Python 侧平台检测在 `import torch` 之前执行，无法用 `torch.cuda.is_available()` 等方式检测平台。当前方案依赖 `XPU_VISIBLE_DEVICES` 环境变量是否存在来判断 Kunlun 平台——如果用户未设该变量但确实是 Kunlun 环境，检测会失败。缓解：`sync_visible_devices` 已保证 CUDA_VISIBLE_DEVICES 也会同步到 XPU_VISIBLE_DEVICES，但前提是用户至少设了一个。
- RISK-2：C++ 侧 `configure/CMakeLists.txt` 修改 GLOB 模式可能影响现有编译——当前是 `GLOB_RECURSE` 收集所有 cpp，改为平台分离后需要确保不遗漏现有的顶层 cpp（如 `environment.cpp`、`schedule_config_parser.cpp` 等）。
- RISK-3：`XMLIR_ENABLE_FAST_FC` 等 Kunlun 算子库变量的默认值来自 `kimi.sh`，但 `kimi.sh` 是为 Kimi K26 模型调优的——这些默认值是否适用于所有 Kunlun 模型尚未验证。当前方案选择"无害即设"策略（变量在非触发路径不读无副作用），但 `XMLIR_ENABLE_FAST_FC=true` 是否对非 Kimi 模型有性能回退需后续验证。
- RISK-4：`XPU_FLASH_ATTENTION_DECODER_USE_BALANCE` 和 `XPU_FLASH_ATTENTION_DECODER_DYNAMIC_PARTITION` 这两个 xflash-attention 库变量是否应在 C++ 侧注入（XPU runtime 初始化时读取）还是 Python 侧注入（可能更早），时序边界不确定。

### K. 需要人确认的点（待确认清单）

- [x] [BLOCK] Q1 工作类型：`feature` — 已确认
- [x] [BLOCK] Q2 方案选型：方案 C（Python + C++ 两层） — 已确认
- [x] [BLOCK] Q3 模型约束机制：方案 A（纯 platform 维度，不分模型） — 已确认
- [x] [BLOCK] Q4 确认选 A，且不用 ENABLE 宏、按平台目录拆分 — 已确认
- [x] [BLOCK] Q5 Python/C++ 分工边界 — 已确认；NVIDIA 侧新增 `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` 默认值
- [x] [BLOCK] Q6 非目标确认 — 已确认：(a) 新建 docs/kunlun/ (b) 需要为非 Kunlun 平台添加等价管理 (c) 用户手动设置优先
- [x] [BLOCK] Q7 C++ 目录结构：`csrc/configure/{nvidia,kunlun,ascend}/` + `env_setup.h` — 已确认
- [x] [?] Q8 Python 目录结构：`python/utilize/env_setup/` — 已确认，需评价是否与 C++ 保持一致结构
- [x] [BLOCK] Q9 调用时机：Python 侧在 `sync_visible_devices` 相同时机；C++ 在 `ParseScheduleConfig` 结尾 — 已确认
- [x] [BLOCK] Q10 现有 cuda_graph 环境变量迁移到新模块统一管理 — 已确认

### L. 补充约束（用户追加）

- SUPP-1（来自用户追加消息）：C++ 侧按模型类型控制环境变量时，必须保证与 `csrc/models` 实际 dispatch 到的 `model_weight_loader` 对齐。模型 dispatch 的真源是 `ModelWeightLoaderFactory::CreateModelWeightLoader`（`csrc/model_loader/weight_loader/model_weight_loader_factory.cpp`），它通过 `switch (model_arch)` 分发到各 weight loader。`model_arch` 由 `GetModelArchitectureFromString(model_type)` 在 config 解析阶段从 `model_config.type` 字符串映射为 `ModelArchitecture` 枚举。因此环境变量按模型控制时必须使用 `model_arch` 枚举判断，不可重新做字符串匹配。`ModelArchitecture` 枚举定义于 `csrc/models/base/model_arch.h`，映射表定义于 `csrc/models/base/model_arch.cpp`。
