# Humming W4A8 MoE 多卡搜索 — 改动计划

> 回溯计划：对应当前分支相对 `upstream/master` 的 `1164de6fd`、`6acac3f6e`，不是授权新增其它 Humming 优化。复杂度沿用 `meta.yaml` 的 L。

### A. 问题分析与方案总述

- 问题分析：原 `HummingFusedWfp4Afp8MoeLayer::Preprocess` 在每个 rank 上分别调用 `ProfileAllBuckets` 遍历同一组 GEMM1/GEMM2 bucket。既有 `HummingMoeSearchCache::CacheFilePath` 含 rank，单个 rank 未命中时不能利用 peer 已有的完整缓存。
- 方案总体思路：先查本 rank 与 peer 的有效持久缓存；命中即返回。全部未命中且 TP>1 时，使用现有缓存目录下的独立 `.multirank` 命名空间做文件会合，rank 0 发布 generation，各 rank 按降序蛇形分担 bucket，发布并收集分片后合并成完整调度表，仍通过既有 `Save` 写持久缓存。文件会合不依赖设备 collective；写入、等待或合并失败时退回可用的本地搜索路径。这样沿用缓存校验与格式，同时把昂贵的 cold profile 工作分散到多卡。
- 范围界限：仅 W4A8 Humming MoE；W4A16、MoE 工厂、JIT 候选生成与内核计算语义不改。

### B. 代码定位

- B01 `csrc/layers/humming_fused_wfp4afp8_moe_layer.h` — 扩展 `ProfileAllBuckets(..., int shard_rank=0, int shard_world_size=1)`，保留单 rank 默认参数以兼容旧调用。
- B02 `csrc/layers/nvidia/humming_fused_wfp4afp8_moe_layer.cpp` — 在 `Preprocess` 的 `search_or_load` 中按“进程内调度表 → `TryLoadAnyRank` → 多 rank 文件会合 → 本地完整搜索回退”分流；对 GEMM1/GEMM2 都走相同逻辑，保留 `HUMMING_SEARCH_CACHE` / `HUMMING_SEARCH_REGENERATE` 语义。
- B03 同一 CPP — `ProfileAllBuckets` 用降序索引与长度 `2 * shard_world_size` 的往返蛇形 owner 计算，仅 profile 本 rank 分片；`MergeProfiledSchedules` 按 `size_m` 排序合并并拒绝相同 bucket 指向不同 kernel；`CollectMultirankShards` 超时后补算未到达 owner，合并失败则完整本地重搜。
- B04 `csrc/layers/nvidia/humming_search_cache.h/.cpp` — 增加 `TryLoadAnyRank`：本 rank 优先，之后逐 rank 查有效非空缓存；命中 peer 时由调用方尝试保存本 rank 缓存，保存失败不影响返回。
- B05 同一缓存头/实现 — 增加 `HummingMultirankSearchSession` 与 `StartOrJoinMultirankSession`、`PublishMultirankCacheStatus`、`WaitForMultirankCacheStatuses`、`PublishMultirankShard`、`CollectMultirankShards`：以 generation 隔离会话，用原子临时文件+rename 发布状态/分片，超时返回失败或可用分片，不修改持久缓存 JSON 格式。
- B06 `csrc/layers/tests/humming_search_cache_test.cpp` — 增加本 rank/peer 缓存快速命中、再生开关、会合 miss 与分片往返、peer 缓存共享的测试；冷启动 bucket 全覆盖和只读目录服务回退另列集成/边界验证，不把现有单测说成已覆盖。

### C. 调用链影响

- `HummingFusedWfp4Afp8MoeLayer::Preprocess` 由层初始化链触发；其 `search_or_load` 对 GEMM1（`n=inter*2,k=hidden`）和 GEMM2（`n=hidden,k=inter`）分别执行，最终调用 `HummingMoeSearchStatus::AddProfiledSchedule`，后续推理从该状态取调度表。
- `ProfileAllBuckets` 仅由本 W4A8 `Preprocess` 的完整/分片/补算路径调用；W4A16 有独立同名成员函数，不受签名变更影响。
- `HummingMoeSearchCache::TryLoadAnyRank` 仅由 W4A8 `Preprocess` 调用；文件会合五个接口也仅由该入口和新增缓存单测调用。`Save`、`TryLoad`、`CacheFilePath` 继续供既有缓存路径和其它使用者调用。
- `context_->global->GetTensorParallelSize()` 决定分片 rank 数；`rank_` 来自层初始化。无 `csrc/distributed/` 公开接口变更。

### E. 测试要点

- T01（澄清 §G）：TP4 冷缓存服务启动，GEMM1/GEMM2 日志能看到四个 rank 的分片搜索，所有 rank 取得可用完整调度表，请求成功；用 bucket 集合比较确认无遗漏/重复。仅日志出现 `multirank profiled` 不足以证明覆盖。
- T02：本 rank 和 peer 缓存命中分别验证 `TryLoadAnyRank` 的来源 rank、调度表内容及未创建 `.multirank`；只读且缓存完整时做服务级验证，确认不触发 profile，peer 复制写失败不阻塞。
- T03：设置 `HUMMING_SEARCH_CACHE=0` 时不读写缓存且走本地搜索；设置 `HUMMING_SEARCH_REGENERATE=1` 时旧缓存不命中、重新搜索。
- T04：两个 rank 进入同一 generation，均报告 miss、发布不同分片并可收集；最终 `Save` 的完整缓存应由原 `TryLoad` 加载。
- T05：会合目录不可写、分片缺失/超时、合并冲突分别触发可观测警告及补算或完整本地回退，不得接受部分调度表。
- T06：同模型、GPU、配置、缓存状态及计时口径对比原搜索与多卡搜索耗时，同时验证服务请求响应；仅记录环境相关实测，不设跨环境硬阈值。
- 增量测试目标：`humming_search_cache_test`（`csrc/layers/CMakeLists.txt` 注册）；其余 T01/T02 只读场景/T05/T06 需服务级或专项测试。

### G. 风险待办

- `TryLoadAnyRank` 目前只要求 `TryLoad` 成功且 `schedule.size_ms` 非空，`MergeProfiledSchedules` 也只拒绝冲突而未核对预期 bucket 数；外部提供校验自洽的部分调度表或空分片时，可能误当完整结果。评审需按澄清 E01/E03 判定是否为代码缺口。
- 会合文件依赖各 rank 共享本地目录；rank 0 generation 可见性、异常退出和 10 分钟等待可能使启动长时间阻塞。部署前提和故障注入需服务级复核。
- 当前新增单测验证文件协议往返，未覆盖蛇形 owner 的独立性质测试与只读目录的端到端路径；不得用单测通过替代 T01/T05 的结论。

### Env 执行环境提示

- 本次改动能否在编码环境内做语法/类型级自检？能；仓库 `build/` 已配置，可执行 `cd build && ninja -j64`。本次为已提交代码的文档回溯，不新增业务代码。
- 是否涉及需要容器内才能验证的行为？涉及 CUDA GPU、多 rank 文件会合和真实服务启动；本机有 GPU 条件，但容器侧 `ai-verify` 仍应独立编译和跑单测。
- 建议的增量单测目标：`humming_search_cache_test`；可用 `build/bin` 下实际生成路径定位并执行该目标。
- 是否预判需要集成测试：是，T01/T02 只读场景/T05/T06 依赖多 GPU 服务和故障注入；需人工触发、人工判定日志与请求结果，标记 `pending_integration_decision`。
