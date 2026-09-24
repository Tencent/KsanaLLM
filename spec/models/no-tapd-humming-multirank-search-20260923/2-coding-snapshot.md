# Humming W4A8 MoE 多卡搜索 — 编码快照

> 回溯交接：业务代码已在 `1164de6fd`、`6acac3f6e` 两个提交中实现；本轮 `ai-go` 只补交接文档，没有修改业务代码。交接代码版本：`6acac3f6e33e9bd0cdd1da81c47e47f3a420de9f`。

## Summary Card【必读】
- 改动范围（implementation_scope）：`1-change-plan.md §B` 的 B01–B06 均可在当前分支 5 个代码/测试文件中定位；涵盖 W4A8 `Preprocess`、bucket 分片/合并、搜索缓存文件会合和增量单测。
- 调用链摘要（call_chain_summary）：W4A8 层 `Preprocess` → 进程内调度表 → `TryLoadAnyRank` → 多 rank generation/状态/分片文件协议 → `ProfileAllBuckets` → `MergeProfiledSchedules` → `AddProfiledSchedule` / `Save`；W4A16 独立，不走此新路径。
- 兼容风险（compat_risks）：持久缓存格式未改；TP 各 rank 需共同可见本地缓存目录；`TryLoadAnyRank` 的非空判定未证明缓存全 bucket 完整，分片合并也未核对预期 bucket 数。
- 测试前置（test_prep）：`build/` 已配置；增量编译命令 `cd build && ninja -j64`，单测命令 `cd build && CUDA_VISIBLE_DEVICES=0 ./bin/humming_search_cache_test`。多 rank 服务/只读缓存/故障注入仍需另行验证。
- 需回源（needs_reread）：评审 `0-clarification.md §E/§F` 的完整性与失败回退不变量时，须回读 `1-change-plan.md §G` 和 `0-context-snapshot.md §D`；已有测试不足以证明这些路径全部满足。

## §B 施工映射

- B01：`csrc/layers/humming_fused_wfp4afp8_moe_layer.h` 中 `ProfileAllBuckets` 追加 `shard_rank`/`shard_world_size` 默认参数。
- B02：`csrc/layers/nvidia/humming_fused_wfp4afp8_moe_layer.cpp::Preprocess` 按进程内状态、peer cache、TP>1 会合与本地回退分支执行。
- B03：同一 CPP 中 `ProfileAllBuckets` 计算降序蛇形 owner，`MergeProfiledSchedules` 排序合并，缺失分片可补算。
- B04：`csrc/layers/nvidia/humming_search_cache.cpp::TryLoadAnyRank` 优先本 rank，再查 peer rank；调用方尝试复制保存。
- B05：`HummingMultirankSearchSession` 及五个会合/状态/分片接口位于 `humming_search_cache.h/.cpp`，使用 `.multirank` 目录且持久缓存仍经原 `Save`。
- B06：`csrc/layers/tests/humming_search_cache_test.cpp` 增加快速命中、开关、会合与分片往返测试。以上是实现映射，不等于澄清中全部验收条件已通过。

## Verification Handoff【必填】

- 本地自检能力：有编译条件；本轮执行 `cd build && ninja -j64`，退出码 0；执行 `cd build && CUDA_VISIBLE_DEVICES=0 ./bin/humming_search_cache_test`，18/18 通过。容器侧 `ai-verify` 仍须独立重新编译、再跑单测，不得将此记录替代其权威结论。
- 增量单测范围（unit_test_targets）：`humming_search_cache_test`。
- 覆盖缺口对照：
  - T01：文件协议 round-trip 有单测，蛇形 owner 恰好一次/全 bucket 覆盖及所有 rank 完整调度表尚无直接单测或本轮服务验证。
  - T02：peer cache 命中且不建会合目录有单测；只读缓存目录与无 profiling 的服务级路径未在本轮验证。
  - T03：缓存禁用/强制重搜的缓存行为有单测；对应服务级本地搜索路径未在本轮验证。
  - T04：同 generation、miss、分片写读有单测；完整合并后持久缓存回放需服务级补验。
  - T05：目录不可写、分片缺失、合并冲突的故障注入未覆盖。
  - T06：此前同机 TP4 对比有 126.621 秒 → 32.641 秒的实测记录，但本轮没有重新运行高耗时服务搜索，不视作本次 verify 的通过结果。
- 是否需要集成测试：是；`pending_integration_decision`。建议人工触发多 GPU 冷/热缓存服务及故障注入，并人工核对请求、日志和 bucket 覆盖。当前 `integration: not_run`。
- 已知不确定项（供容器侧失败归因参考）：
  - 可能导致测试失败：自洽但部分缺失的缓存可通过现有 `TryLoad`，`TryLoadAnyRank` 只检查非空；需测试缓存完整性要求。
  - 可能导致测试失败：分片合并未核对预期 bucket 数；异常空分片可能被当作已到达。
  - 可能导致服务启动延迟：会合超时为 10 分钟，rank 异常/目录权限问题可能先等待再本地补搜。
- 工作区交接注意：`spec/` 新文档当前未提交；独立 checkout 的容器 agent 需先取得这些文档，否则单凭代码 commit 无法读取本 manifest。
