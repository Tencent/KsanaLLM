## Summary Card【必读】
- 改动范围（implementation_scope）：`ParseScheduleConfig` 对会改写的视觉模型保留 split fuse；`ClipRefitToTail` 改为按 `[win_begin, win_end)` 窗口裁；`PrepareInputRefit`、`PrepareDeepstack` 用同一窗口；`PrepareMRopePos` 首块只拷本块位置。插件、`InferRequest` 切块、`PrefixCacheManager` 未改。
- 调用链摘要（call_chain_summary）：调度把 `forwarding_tokens` 截到 `prefill_start_offset + prefill_token_num`，`kv_cached_token_num = prefill_start_offset` → `ForwardRequest::GetSkipTokenNum()` 作窗口左端、`forwarding_tokens->size()` 作右端 → refit / deepstack 丢弃不相交的段，相交段按块内下标写入；mrope 首块截到本块长度，续块沿用 `[skip, token_len)`。
- 兼容风险（compat_risks）：`split_fuse_token_num = 0` 时窗口右端等于整段长度，结果与改动前只裁左端相同。deepstack 以前不看 skip，prefix cache 命中后会整段重写；现在按窗口裁，Qwen3-VL 的 prefix cache 行为会变（本轮没有 Qwen3-VL 服务验收）。
- 测试前置（test_prep）：`dpv3_mn_test` 的 Mooncake CMakeCache 指向 `dpv3_mn_build`，`make schedule_config_parser_test` 在配置阶段失败。
- 需回源（needs_reread）：`1-change-plan.md` §B Phase A/B、§E T01–T11。

## Verification Handoff【必填，本项目新增】
- 本地自检能力：部分自检。
  - `dpv3_mn_build` 增量编译 `torch_serving mooncake_connector` 成功（`build_dpv3.sh --rebuild`，make 100s）。
  - 从 `csrc/models/base/model_input.h` 原样抽出 `RefitTailSlice` / `ClipRefitToTail` / `FirstChunkMRopeElems`，`g++ -UNDEBUG` 编译运行，T03 / T10 的断言全部通过（`inline window checks passed`）。
  - `schedule_config_parser_test` 未链接、未运行：`dpv3_mn_test` 配置阶段报 mooncake_pd_v2 source 与 cache 不一致。不得把这次当成 gtest 已通过。
- 增量单测范围（unit_test_targets）：`schedule_config_parser_test`（`RewritingVisualModelKeepsSplitFuse`、`RewritingVisualBatchSharedStillTextOnly`、`VisualSplitFuseStillTextOnly`、`ClipRefitToTailTest.*`、`FirstChunkMRopeElemsTest.*`）。
- 覆盖缺口对照：
  - T01/T02：写进 `schedule_config_parser_test`，本机未跑。
  - T03/T10：gtest 写了；等价断言已用抽出的头文件函数跑过。
  - T11：deepstack 段裁剪复用 `ClipRefitToTail`，函数层已覆盖；`PrepareDeepstack` 的行偏移和多层拷贝没有独立单测。
  - T04–T09：未覆盖，需要 Qwen2.5-VL 服务、GPU、关/开 split fuse 两组对比。
  - T12：用户确认不做 Qwen3-VL 服务验收。
- 是否需要集成测试：是，T04–T09。`pending_integration_decision`：人工启动 Qwen2.5-VL-7B-Instruct-17879，文本逐 token 对比可脚本化，logits 记最大差不设阈值。
- 已知不确定项（供容器侧失败归因参考）：
  - Mooncake CMakeCache 路径不一致会导致 gtest 目标配置失败（环境，不是本次源码）。
  - `PrepareDeepstack` 改为逐段逐层拷贝，Qwen3-VL 多段时 H2D 次数变多；只影响有 deepstack 的模型。
  - `mm_split_refit` 日志是 INFO，写在 executor 日志里（`dpv3_mn_build/log/ksana_llm_executor0.log`），不在 engine 日志。

## 修复历史（仅 --redo 重入时追加，每次完整自包含）
- 无。这是 revision 1。
