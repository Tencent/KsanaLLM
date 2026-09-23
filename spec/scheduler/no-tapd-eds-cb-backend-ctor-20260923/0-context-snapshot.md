## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：4
- 关键结论数：3；待确认缺口数：1
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域匹配 — 结论摘要：batch_scheduler / 组 batch 归 `scheduler`。
- `ai_docs/code_wiki/4.2. 调度策略与负载均衡.md` — 相关原因：EDS 后端 — 结论摘要：`ContinuousBatchingBackend` 实现 `ScheduleBackendInterface`，扫 prefill/decode 队列；未写构造参数。
- `ai_docs/code_wiki/4. 批量调度与动态Batching.md` — 相关原因：组件表 — 结论摘要：backend 规划 `decoding_reqs`/`prefilling_reqs`；未写 `RuntimeConfig`。
- `ai_docs/code_wiki/12.1. 配置体系与部署构建.md` — 相关原因：`RuntimeConfig` — 结论摘要：`Environment::GetRuntimeConfig` 产出运行时配置；未写必须传入 EDS backend 构造。

## B. 关键结论（供 go 编码遵守）
- 只改 `event_driven_schedule_processor_test.cpp` 三处构造，传入已有 `runtime_config_`。
- 不要改 `continuous_batching_backend.h/.cpp` 的构造签名或生产 `Schedule()` 行为。
- 对齐同文件已有写法：`ContinuousBatchingBackend backend(cfg_, runtime_config_)`；`make_shared` 同样两参。不要为测试另造一份 `RuntimeConfig`。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- wiki 未写 backend 为何收 `RuntimeConfig` — 假设：本单测用默认 `RuntimeConfig runtime_config_{}` 即可通过构造，不依赖具体字段 — 影响：若构造体内对 runtime 某字段 CHECK 非默认值，仅补第二参仍可能运行失败（编译阶段不会暴露）。

## D. 供 review 核对的约束清单
- Diff 只允许 `event_driven_schedule_processor_test.cpp`。
- 三处必须两参：E3 队头续块、R5 `M>1` skip、E5 `UpdateWithGenerationResult` TTFT。
- 不得改 `ProcessPrefillingQueue` / `NotifyStep` / 构造函数本体。
