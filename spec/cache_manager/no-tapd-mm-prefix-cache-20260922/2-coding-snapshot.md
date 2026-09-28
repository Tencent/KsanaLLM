## Summary Card【必读】
- 改动范围（implementation_scope）：`ParseScheduleConfig` 放开视觉 + prefix cache；Qwen2/3/3.5 VL 在 scatter 之后把图像占位换成 `pad_value`；`PrepareInputIds` 只夹查表 id。未改 `PrefixCacheManager`。
- 调用链摘要（call_chain_summary）：yaml `enable_auto_prefix_cache` → `EngineArgs` → `plugin_kwargs["enable_mm_prefix_cache"]` → 三个 Qwen 插件 `maybe_replace_image_prefix` → `input_tokens` → `GetPrefillingTokens` 做 prefix 匹配；`PrepareInputIds` 另写夹紧后的 `input_ids_cpu` 给 embedding。
- 兼容风险（compat_risks）：旧的 `image_token_id` 序列不会命中新的 pad 序列。split fuse / batch shared 与视觉仍降成纯文本。internvl、旧 qwen_vl、arc 未接线。
- 测试前置（test_prep）：Python 单测无 GPU。`schedule_config_parser_test` 需能完成链接；本机 `make` 会因 Mooncake CMakeCache 指向 `dpv3_mn_build` 而在配置阶段失败。
- 需回源（needs_reread）：`1-change-plan.md` §B Phase A/B、§E T01–T07、§G 未接线插件。

## Verification Handoff【必填，本项目新增】
- 本地自检能力：部分自检。`python -m unittest python.tests.test_mm_prefix_cache` 5 项通过。`schedule_config_parser.cpp`、`schedule_config_parser_test.cpp`、`model_input.cpp` 用现有 flags 单独编过目标文件，退出码 0。未链接、未跑 gtest：`make schedule_config_parser_test` 在 Mooncake 配置阶段失败（`CMakeCache.txt` 属于 `dpv3_mn_test` 路径，缓存却写着 `dpv3_mn_build`）。不得把这次当成 gtest 已通过。
- 增量单测范围（unit_test_targets）：`schedule_config_parser_test`；`python -m unittest python.tests.test_mm_prefix_cache`
- 覆盖缺口对照：
  - T01/T02：已写进 `schedule_config_parser_test`（`VisualPrefixCacheKeepsVisual`、`VisualSplitFuseStillTextOnly`、`VisualBatchSharedStillTextOnly`）。本机未跑。
  - T03/T04/T05：`test_mm_prefix_cache.py` 已跑过。T05 断言 `should_reraise_preprocess_error`；`KsanaPlugin` 三个 except 分支调用该函数后 `raise`。未加载真实插件进程。
  - 夹紧：`ClampEmbeddingTokenIdTest` 写在 `schedule_config_parser_test.cpp`，测的是 `model_input.h` 的内联函数，本机未跑。
  - T06/T07：未覆盖，需要 Qwen 服务和 GPU，人工看 prefix 命中长度。
- 是否需要集成测试：是，T06/T07。`pending_integration_decision`：需人工触发 Qwen 并对照命中 token 数，不是容器里的自动用例。
- 已知不确定项（供容器侧失败归因参考）：
  - Mooncake CMakeCache 路径不一致可能导致编译失败（环境，不是这次源码语法）。
  - `schedule_config_parser_test.cpp` 包含 `model_input.h`，若测试目标原先不链这块依赖，链接阶段可能缺符号（可能导致编译失败）。单独编译该 cpp 已通过。
  - 插件经 importlib 加载时，`mm_prefix_cache` 依赖 `sys.path` 已插入 `python/ksana_plugin`。三个插件都在 `sys.path.append(parent_dir)` 之后再 import。若加载顺序变化，会在 import 阶段失败（可能导致测试失败）。

## 修复历史（仅 --redo 重入时追加，每次完整自包含）
- 无。这是 revision 1。
