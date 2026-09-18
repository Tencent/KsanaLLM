## 0. Summary Card【必读】

- report revision: 2
- compile: result=pass
- unit: pass=47 / fail=0 / result=pass
- integration: not_run
- 归因（若 fail）：n/a
- 建议下一步：执行 `/ai-review --mode=verify_informed`；真实模型和数据集的端到端 Integration 仍需在参数齐备后单独执行

## A. Compile 结果【必填，前置于 Unit】

- 是否通过：是
- 执行命令：`cmake --build build -j --target schedule_config_parser_test draft_generator_test eagle3_decoder_adapter_test composite_speculative_decoder_test speculative_resource_profile_test cache_layout_test llm_kernels_nvidia_kernel_paged_attention_test ipc_test attention_layers_test`
- 结果：退出码 0，manifest 对应的 9 个测试可执行目标均构建成功
- 非阻塞告警：外部依赖配置提示缺少可选的 `libssh2`、`GnuTLS` 和 `AsciiDoc`；未影响目标构建
- 工具链/编译环境标识：Release，CMake 3.28.0-rc5，GCC 12.2.0，CUDA 12.8，`WITH_CUDA=ON`，`WITH_STANDALONE_TEST=ON`

## B. Unit 测试结果【必填；若 A 失败则本节仅写 skipped 状态】

- 前置条件：Compile=pass 后执行
- 执行口径：9 条命令按 manifest 的参数和过滤器原样、串行执行；首次测试出现一条既有 gcov checksum 告警，不影响退出码或测试结果

| manifest 目标 | 通过 | 失败 | 结果 |
|---|---:|---:|---|
| `build/bin/schedule_config_parser_test --gtest_filter='ScheduleConfigParserTest.Eagle3RejectsGlobalCacheConnector'` | 1 | 0 | pass |
| `build/bin/draft_generator_test --gtest_filter='DSparkDecoderTest.MtpStateGuard*'` | 3 | 0 | pass |
| `build/bin/eagle3_decoder_adapter_test --gtest_filter='Eagle3DecoderAdapterTest.RunsAsTheOnlySpeculativeDecoder'` | 1 | 0 | pass |
| `build/bin/composite_speculative_decoder_test --gtest_filter='CompositeSpeculativeDecoderTest.*'` | 19 | 0 | pass |
| `build/bin/speculative_resource_profile_test --gtest_filter='SpeculativeRegistryTest.*'` | 8 | 0 | pass |
| `build/bin/cache_layout_test --gtest_filter='Eagle3CacheLayoutTest.*'` | 1 | 0 | pass |
| `build/bin/llm_kernels_nvidia_kernel_paged_attention_test --gtest_filter='ConvertToCacheTypeStrideTest.ReadsStridedRowsAndWritesCompactRows'` | 1 | 0 | pass |
| `build/bin/ipc_test --gtest_filter='CreateBlockManager*.*'` | 12 | 0 | pass |
| `build/bin/attention_layers_test --gtest_filter='LayerTest.AttentionLayerTest'` | 1 | 0 | pass |

- 合计：47 passed，0 failed
- FA3 观测：`LayerTest.AttentionLayerTest` 成功加载 `flash_attn_3` 3.0.0b1；该单测不等价于真实 Kimi-K2.6 paged FA3 服务验收
- 失败详情：无

## C. Integration 测试结果【视方案而定】

- manifest 请求：`integration_test_requested=true`
- 本轮结果：not_run
- 原因：manifest 未提供 Integration 命令、模型和数据路径、服务启动参数或对照输入；`/ai-verify` 以 manifest 为唯一权威输入，不能从历史会话补造执行参数
- 影响：按 workflow 规则，Integration 未自动运行不阻塞 compile+unit 通过后推进到 `verifying`

## D. 环境信息【必填，供失败归因参考】

- 容器标识：`/.dockerenv` 存在；hostname=`TENCENT64.site`
- 系统：Tencent Linux，kernel 5.4.241-1-tlinux4-0017.7，x86_64
- GPU：8 x NVIDIA H20，单卡 97871 MiB，compute capability 9.0，driver 550.144.03
- 执行的 commit：`9b1e56bd2c599a1bf1d542221e0128293f3e64b1`
- 版本校验：manifest `produced_by_commit` 与 `git rev-parse HEAD` 一致，F5 检查通过
- 可复现性备注：验证对象是已提交的干净代码树；相对 `origin/master` 无 `python/ksana_plugin/kimi_k25/` 差异，未依赖未提交源码修改
- 历史报告：revision 1 已归档到 `revisions/3-verify-report-r1-20260820-225659.md`
- 验证时间：2026-08-21T12:40:43+08:00
