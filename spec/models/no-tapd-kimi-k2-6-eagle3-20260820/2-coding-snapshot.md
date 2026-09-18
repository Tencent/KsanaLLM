## Summary Card【必读】

- 改动范围（implementation_scope）：`1-change-plan.md §B` 的 29/29 个改动点已完成覆盖审计。Kimi-K2.6 Eagle3 主实现和验证修复由当前分支的 `6d259e63`、`476a46eb`、`9b1e56bd` 完整覆盖，包括共享 `MtpStateGuard` 对 `sampling_token_num` 的正常/异常恢复，以及 `ScheduleConfigParser::UpdateModelConfig` 对 Eagle3 与 global/remote cache connector 的启动互斥和 YAML 回归。相对 `origin/master` 的纯代码差异为 99 个文件、2894 行新增、198 行删除；`python/ksana_plugin/kimi_k25/` 无差异，多模态改动已从 Eagle3 提交历史剥离。
- 调用链摘要（call_chain_summary）：checkpoint/运行开关经 `DeepSeekV3ConfigParser -> ScheduleConfigParser -> CacheLayoutFactory` 建立 Eagle3 能力；`InferenceExecutor -> SpeculativeRegistry -> CompositeSpeculativeDecoder -> Eagle3DecoderAdapter` 注册独占 decoder；主前向抓取 aux hidden，postprocess 先验证上一轮 Draft，再由 `Eagle3Decoder -> ModelBuilder -> ModelExecutor -> DeepSeekV3Model(kNextN) -> Eagle3DraftRuntime -> ModelSampler` 生成下一轮 Draft。Target/Draft 共享逻辑 block ID、使用独立 MLA/MHA device pool，Draft attention 将逻辑层 61 映射到物理 cache 层 0。Draft 循环退出时 `MtpStateGuard` 恢复 forwarding/KV/prefix/draft-num/sampling-token-num 五项状态。启动期 `ParseScheduleConfig -> InitGlobalCacheConnectorConfig -> UpdateModelConfig` 会在 Eagle3 active 且 endpoint 非空时 fail-fast，防止 remote hit 只填 Target 页而留下陈旧 Draft 页。
- 兼容风险（compat_risks）：Eagle3 与 global/remote cache connector 现在按设计互斥，已配置 endpoint 的旧部署会在启动期明确失败；回退方式仍是设置 `eagle3_step_num=0` 后重启，Target-only 行为和客户端 API 不变。`MtpStateGuard` 被 Eagle3、MTP 和 DSpark 共用；恢复 `sampling_token_num` 的语义是回到进入 Draft forward 前的 Target 验证 token 数。既有 Eagle3 IPC 仍要求 engine/executor 同版本原子部署，Target/Draft allocator 的 block 数和 base ID 必须一致。
- 测试前置（test_prep）：本地为 Release、CUDA ON、SM90a，GCC 12.2.0、CMake 3.28.0-rc5，8 张 NVIDIA H20；build cache 启用 `WITH_STANDALONE_TEST=ON`。干净代码提交 `9b1e56bd2c599a1bf1d542221e0128293f3e64b1` 已以 `-j` 构建 9 个聚焦目标，9 组测试共 47/47 通过，`git diff --check` 通过。正式集成仍需要 Kimi-K2.6 Target/Draft checkpoint、TP8、`block_token_num=64`、部署版 FA3、GSM8K 和两组长上下文数据集。
- 需回源（needs_reread）：容器集成前必须回读 `1-change-plan.md §E-§G/§Env` 和 `0-clarification.md §D/§G/§K`，重点确认 T01-T05、Eagle3 独占、global/remote cache 新增启动互斥、`auto`/`fp8_e4m3` 两套验收、两组 32K-128K 数据集、step=0 重启回退，以及 SGLang 版本/配置/比较值由需求方在最终验收前补齐。

## Verification Handoff【必填，本项目新增】

- 本地自检能力：有编译条件，已过编译。`schedule_config_parser_test`、`draft_generator_test`、`eagle3_decoder_adapter_test`、`composite_speculative_decoder_test`、`speculative_resource_profile_test`、`cache_layout_test`、`llm_kernels_nvidia_kernel_paged_attention_test`、`ipc_test`、`attention_layers_test` 及其 `configure/models/runtime/torch_serving` 依赖均以 `-j` 构建成功。9 组聚焦测试共 47 passed / 0 failed，`git diff --check` 通过。
- 增量单测范围（unit_test_targets）：
  - `build/bin/schedule_config_parser_test --gtest_filter='ScheduleConfigParserTest.Eagle3RejectsGlobalCacheConnector'`：1/1 通过，确认 YAML 同时启用 Eagle3 和 global cache endpoint 时命中明确启动错误。
  - `build/bin/draft_generator_test --gtest_filter='DSparkDecoderTest.MtpStateGuard*'`：3/3 通过，覆盖五字段保存、正常恢复和异常栈展开恢复。
  - `build/bin/eagle3_decoder_adapter_test --gtest_filter='Eagle3DecoderAdapterTest.RunsAsTheOnlySpeculativeDecoder'`：1/1 通过。
  - `build/bin/composite_speculative_decoder_test --gtest_filter='CompositeSpeculativeDecoderTest.*'`：19/19 通过。
  - `build/bin/speculative_resource_profile_test --gtest_filter='SpeculativeRegistryTest.*'`：8/8 通过。
  - `build/bin/cache_layout_test --gtest_filter='Eagle3CacheLayoutTest.*'`：1/1 通过。
  - `build/bin/llm_kernels_nvidia_kernel_paged_attention_test --gtest_filter='ConvertToCacheTypeStrideTest.ReadsStridedRowsAndWritesCompactRows'`：1/1 通过。
  - `build/bin/ipc_test --gtest_filter='CreateBlockManager*.*'`：12/12 通过。
  - `build/bin/attention_layers_test --gtest_filter='LayerTest.AttentionLayerTest'`：1/1 通过。
- 覆盖缺口对照：
  - T01 Target-only：本地未启动真实 Kimi 服务；需要 checkpoint 缺失和 step=0 两种服务配置。
  - T02 互斥：新增 global/remote cache 启动门禁回归已覆盖；Eagle3 adapter 独占和 composite 双向兼容性已有单测。MTP/DSpark/PTP/CPU-Trie、PD/PP/flexible cache 的完整启动矩阵仍需生产等价环境补证据。
  - T03/T04/T05：均为生产等价环境的 manual integration/comparison，本阶段未执行；真实数据集和 SGLang 对比不能由单测替代。
  - 补充实现验证：状态恢复、layout、FP8 stride、独占、双向兼容、KV 资源聚合、allocator IPC、attention 参数契约和 global-cache 边界共 47/47 通过；分支隔离检查确认 Eagle3 差异不含 Kimi 多模态插件路径。
  - 补充异常边界：五个请求字段的正常/异常恢复已覆盖；fake executor/sampler 在第 1-N 步返回 Status 错误，以及 external gather builder/waiter 的端到端清理尚无自动化用例，需在容器或集成阶段补证据。
- 是否需要集成测试：是；`pending_integration_decision`。T01-T04 的启动、请求完成数和错误数可脚本化，T03-T05 的吞吐、延迟、精度、接受率及 SGLang 同口径比较由需求方人工触发和判定。
- 已知不确定项（供容器侧失败归因参考）：可能导致编译失败：本地未发现，9 个相关目标及共享依赖均已编译。可能导致测试失败：部署容器的 Kimi checkpoint/TP8/FA3 ABI、Draft unit scale、长上下文容量和线上 SGLang 配置尚未在本阶段验证；本地基础 FA3 attention 单测不等同于真实 Kimi paged FA3 全链路验收。

## 修复历史（仅 --redo 重入时追加，每次完整自包含）

- revision 2：`3-verify-report.md` revision 1 的 compile/unit 本身通过；其后的 verify-informed review 将 Eagle3 global/remote cache 双池生命周期缺口识别为 CODE_GAP。本轮按 `code_bug` 修复：新增 endpoint 启动门禁及 1 个回归用例。提交历史清理时又将 Kimi 多模态插件完整移出 Eagle3 分支，由独立 `Kimi_MultiModal` 分支承载；revision 1 已归档到 `revisions/2-coding-snapshot-r1-20260820-224939.md`。
