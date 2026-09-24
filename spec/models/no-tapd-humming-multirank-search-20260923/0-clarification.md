---
spec_version: "1"
spec_type: change
id: "no-tapd-humming-multirank-search-20260923"
status: draft
subdomain: models
cross_subdomains: [distributed]
complexity: L
work_type: feature
---

# Humming W4A8 MoE 多卡并行搜索与完整缓存快速复用

> 范围：当前 `humming-parallel-search` 分支相对 `upstream/master` 的提交 `1164de6fd`、`6acac3f6e`。复杂度按多 rank 协同、缓存兼容与失败回退分支定为 L。本文件回溯记录已实现功能的需求边界；测试建议不等于声称全部测试已覆盖。

### A. 工作类型（work_type）

`feature` — 新增 Humming W4A8 MoE 多 rank 协同搜索能力；缩短冷启动搜索耗时是主要动机。

### B. 目标（goal）

原搜索由每个 rank 独立遍历全部 token bucket，冷启动重复搜索耗时较长。新增按降序蛇形分配 bucket 的多卡并行搜索，各 rank 交换分片结果并取得可供后续推理使用的完整调度表；若任一 rank 已有可复用的完整本地缓存，则直接加载，避免再进入文件会合。**在保持原有搜索结果可用性和服务回退能力的前提下，缩短 Humming W4A8 冷启动搜索时间。**

此前同机 TP4 服务对比中，搜索耗时由 126.621 秒降为 32.641 秒，约减少 74.2%；这是该环境的一次实测证据，不是跨硬件、模型及配置的硬性时延承诺。

### C. 非目标（non_goals）

- 不移植 `humming-opt-1` 的其他探索性优化，不改变 Humming 内核的计算语义。
- 不扩展到 W4A16 或其他 MoE 后端；不引入新的跨节点通信协议，也不改变现有持久化缓存格式。

### D. 影响面（impact_surface）

- 主子域 `models`：`csrc/layers/humming_fused_wfp4afp8_moe_layer.h`、`csrc/layers/nvidia/humming_fused_wfp4afp8_moe_layer.cpp`，涉及 W4A8 MoE `Preprocess` 的 GEMM1/GEMM2 搜索、bucket 分片、调度表合并与本地回退。
- 关联子域 `distributed`：`csrc/layers/nvidia/humming_search_cache.h`、`csrc/layers/nvidia/humming_search_cache.cpp`，在各 rank 共同可见的缓存目录中用文件完成会合、缓存状态与分片交换；不是修改 `csrc/distributed/` 的通信接口。
- 测试：`csrc/layers/tests/humming_search_cache_test.cpp`；沿用 `HUMMING_SEARCH_CACHE`、`HUMMING_SEARCH_REGENERATE` 开关及既有持久缓存路径。

### E. 行为不变量（invariants）

- E01：单次完整搜索的 bucket 集合与原单 rank 路径一致；蛇形分配时每个 bucket 恰属一个 rank，合并后按 `size_m` 严格递增，每个参与 rank 使用完整调度表。
- E02：有效完整缓存命中时，搜索路径不执行 bucket profiling，也不创建 `.multirank` 会合文件；本 rank 缓存优先，跨 rank 缓存只在既有键、格式、校验与候选内核匹配时复用。
- E03：文件会合、分片发布/读取或合并失败时，不能把不完整调度表当成最终结果；应补算缺失分片，或退回本地完整搜索，使服务仍可继续启动。
- E04：`HUMMING_SEARCH_CACHE=0` 时不读写搜索缓存并沿用本地完整搜索；`HUMMING_SEARCH_REGENERATE=1` 时跳过旧缓存并重新搜索。最终持久缓存仍使用原格式与原路径。

### F. 功能分支（functional_branches）

- F01：同进程已有 GEMM 调度表 → 直接复用，不访问文件缓存或启动新搜索。
- F02：本 rank 有效缓存命中；或本 rank 未命中但可读取 peer rank 的有效缓存 → 直接加载完整调度表，必要时尝试保存到本 rank 路径；即使保存失败也不阻塞使用。
- F03：缓存未命中且 TP rank 数大于 1、缓存可用 → rank 0 发布新 generation，其余 rank 加入；各 rank 按降序蛇形仅 profile 自己的 bucket，发布分片后收集、合并、持久化完整调度表。
- F04：单 rank、缓存禁用、无候选内核或 rank 无效 → 保持本地完整搜索。
- F05：会合/状态等待或分片发布失败 → 本地完整搜索；缺失分片等待超时 → 补算缺失 owner；合并失败 → 本地完整搜索。失败路径应有警告日志。
- F06：缓存目录可读但不可写，且已有完整缓存 → 直接命中；缓存缺失或不可用时允许回退本地搜索，不要求产生新的缓存文件。

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: 多 rank 冷缓存，对 GEMM1/GEMM2 的 bucket 按蛇形分配并合并
  expect: 每个 bucket 恰由一个 owner profile，所有 rank 最终得到排序且覆盖原完整 bucket 集合的调度表；服务可响应请求
  covers: E01、F03
  check_type: sandbox
- id: T02
  scenario: 本 rank 或 peer rank 持久缓存命中，含只读缓存目录
  expect: 返回与缓存条目一致的调度表；不生成 `.multirank` 会合文件，也不触发 bucket profiling；peer 复制保存失败不阻塞
  covers: E02、F02、F06
  check_type: sandbox
- id: T03
  scenario: 缓存禁用或设置 `HUMMING_SEARCH_REGENERATE=1`
  expect: 禁用时走本地完整搜索且不读写缓存；强制重搜时旧缓存不被复用
  covers: E04、F04
  check_type: unit
- id: T04
  scenario: 多 rank 均未命中缓存，文件会合和分片轮转正常
  expect: 各 rank 加入同一 generation，分片均可读取，合并结果被保存到原持久缓存路径
  covers: F03
  check_type: unit
- id: T05
  scenario: 会合文件不可写、rank 分片缺失或合并失败
  expect: 输出警告并补算缺失分片或执行本地完整搜索；不以部分调度表继续推理
  covers: E03、F05、F06
  check_type: sandbox
- id: T06
  scenario: 同配置下分别运行原单 rank 全量搜索与 TP4 多 rank 冷缓存搜索
  expect: 记录同口径搜索耗时及服务请求结果；性能数据作为环境相关实测，不设置跨环境硬阈值
  covers: B、F03
  check_type: manual

### H. 资源/硬件约束（resource_constraints）

- 并行路径要求 TP 大于 1、各 rank 可访问同一缓存目录中的会合文件，并有足够 GPU 资源执行各自 profiling；缓存目录不设计为跨服务实例同时使用的共享存储。
- 正常运行时缓存可读可写；随 wheel 打包的缓存可能只读，但一般应包含完整缓存。只读且未命中时，回退搜索可能显著增加启动时间。
- 文件会合/分片等待使用 10 分钟超时；故障时服务启动可能因等待及本地补搜变慢。该流程不新增设备 collective。

### I. 回退方案（rollback）

- 运行时设置 `HUMMING_SEARCH_CACHE=0` 可禁用文件缓存及多 rank 协同，退回每个 rank 的本地完整搜索；代价是冷启动更慢且不写缓存。
- 若需恢复原分支行为，可回退 `6acac3f6e` 与 `1164de6fd` 两次提交；持久缓存格式未变，无需迁移既有缓存。

### J. 风险备注（risk_notes）

- 当前代码的跨 rank 快速命中以缓存解析成功且调度表非空为条件，未显式校验条目数等于完整 bucket 数；若外部提供校验自洽但内容不完整的缓存，可能把部分调度表误认作完整缓存，需在设计/评审阶段确认是否补校验。
- 文件会合依赖各 rank 对本地缓存目录的共同可见性；目录隔离、只读且无完整缓存，或进程中途退出，均可能导致等待超时及重复本地搜索。10 分钟超时是可用性与冷启动等待的权衡。
- 现有新增单测覆盖 peer 缓存命中与文件会合往返，但未直接证明蛇形分片的全 bucket 覆盖、只读目录故障回退以及所有 rank 完整调度表一致；T01/T05 仍需针对性验证。

### K. 需要人确认的点

- [x] [?] 多 rank 搜索、缓存快速复用及非目标范围 — 用户已确认。
- [x] [?] 主子域 `models`、关联子域 `distributed` — 用户已确认。
- [x] [AUTO?] 不设置跨环境性能硬阈值，以已有 126.621→32.641 秒对比作为本次环境证据 — 用户授权 AI 决定。
- [x] [AUTO?] 只读/写入失败时优先保持服务可用，允许回退本地完整搜索 — 用户授权 AI 决定。
