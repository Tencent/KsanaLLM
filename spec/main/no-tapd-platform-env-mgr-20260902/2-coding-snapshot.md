## Summary Card【必读】
- 改动范围（implementation_scope）：按平台目录拆分实现环境变量统一管理。C++ 侧新建 `configure/env_setup.h` + `{nvidia,kunlun,ascend}/env_setup.cpp`，迁移 `schedule_config_parser.cpp` 中 cuda_graph setenv 逻辑；Python 侧新建 `utilize/env_setup/` 子包；CMake 改为平台目录分离编译；新增 `docs/kunlun/env_vars.md` 文档。
- 调用链摘要（call_chain_summary）：`ScheduleConfigParser::ParseScheduleConfig` 结尾 → `SetupRuntimeEnv(runtime_config_, model_config)` → 平台实现（Kunlun: setenv 11 个变量；NVIDIA/Ascend: no-op）。Python: `serving_server.py` → `sync_visible_devices()` → `setup_platform_env()` → 平台模块（Kunlun: setdefault 2 个变量；NVIDIA: setdefault 1 个变量）。
- 兼容风险（compat_risks）：低。所有 setenv 使用 overwrite=0，用户设置优先。现有 cuda_graph 分支行为不变（迁移后触发条件相同）。CMake GLOB 模式变更需验证现有顶层 cpp 不遗漏。
- 测试前置（test_prep）：需 Kunlun XPU 硬件验证环境变量注入效果；NVIDIA GPU 验证 NVIDIA 侧。C++ 编译需 CMake 配置 WITH_KUNLUN/WITH_CUDA。
- 需回源（needs_reread）：`1-change-plan.md` §B Phase A/B/C 改动点清单；`0-clarification.md` §E invariants（INV-1~INV-7）。

## Verification Handoff【必填，本项目新增】
- 本地自检能力：**无编译条件，未验证**。本机为 macOS，无 Kunlun XPU / NVIDIA GPU 编译环境，无法验证 CMake 平台分离编译和 setenv 效果。Python 侧 `env_setup/__init__.py` 的 `setup_platform_env()` 逻辑可做语法级检查（已通过 lint，无 import 错误）。
- 增量单测范围（unit_test_targets）：
  - Python: `python/utilize/env_setup/` — 可单测 `setup_platform_env()` 的 `setdefault` 逻辑（mock `os.environ`）
  - C++: 编译验证 `configure` 库在 `WITH_KUNLUN` / `WITH_CUDA` 下成功编译
- 覆盖缺口对照：
  - T01 (Kunlun Python 注入) — 需 Kunlun 硬件，不在增量单测范围
  - T02 (用户优先) — 可单测（Python setdefault 逻辑），建议补 `test_env_setup.py`
  - T03 (NVIDIA 默认) — 需 NVIDIA 环境，不在增量单测范围
  - T04 (cuda_graph 触发) — 需 Kunlun 硬件，不在增量单测范围
  - T05 (非 Kunlun 编译) — 编译级验证，需容器
  - T06 (CMake 平台分离) — 编译级验证，需容器
  - T07 (Python 单测) — 在增量单测范围
  - T08 (C++ 编译) — 编译级验证，需容器
- 是否需要集成测试：是。需在真实 Kunlun XPU 硬件上验证环境变量注入后 XPU runtime 行为正确（T01/T04）。自动化程度：需人工触发 + 人工判定结果。
- 已知不确定项（供容器侧失败归因参考）：
  1. CMake `GLOB` 模式改为平台目录分离后，现有顶层 cpp 是否仍正确编译——可能导致编译失败（configure 库 SRCS 列表变化）
  2. `env_setup.h` include `schedule_config_parser.h` 和 `model_config_parser.h` 是否引入循环依赖——可能导致编译失败
  3. `schedule_config_parser.cpp` 删除 cuda_graph setenv 块后，`enable_cuda_graph` 的 `if` 空分支是否触发 lint 警告——可能导致编译 warning（不影响功能）
