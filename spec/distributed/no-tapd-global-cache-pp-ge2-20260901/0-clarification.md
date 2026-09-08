---
spec_version: "1"
spec_type: change
id: "1020421996137800308"
status: draft
subdomain: distributed
cross_subdomains: [cache_manager, scheduler]
complexity: XL
work_type: feature
---

> 复杂度：按「GlobalCache key / 块布局整体换新（存储格式变更）」定为 XL。主子域 `distributed`（PP），交叉 `cache_manager`、`scheduler`。  
> 来源：会话口述后已建 TAPD [【feat】GlobalCache 支持 pipeline_para_size>=2（DSv4 3L 验收）](https://tapd.woa.com/tapd_fe/20421996/story/detail/1020421996137800308)。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增能力/配置/对外行为）

次要动机：PP≥2 下现有 key 会互相覆盖，属于正确性缺口，但本期是补齐能力而非修「已宣称支持」的 bug。

### B. 目标（goal）

问题 1：GlobalCache 的 block key 为 `kv_{hash}_tp{rank}_l{layer}_b{block}`，**没有 pipeline rank**；Put 还将 `layer_index` 写死为 0。`pipeline_para_size>=2` 时各 PP stage 只持有本段层，却共用同一套 key，会互相覆盖。DSv4 还带 SWA，覆盖后命中边界会错。

问题 2：现网/本地 GlobalCache 联调基本都在 `pipeline_para_size=1`。DeepSeek V4 要上 PP 时无法复用全局 KV，只能重算 prefill。

问题 3：PP 切层允许不均分（验收用 3L 的 **2+1**），各 stage 的块字节数本来就不同，旧「整块 + l0」布局无法在 PP 间对齐。

**让 GlobalCache 在 `pipeline_para_size>=2` 下可用：各 PP stage 只存取本段层且 key 带 `pp_rank` 不冲突；仅主 KV 时跨 stage 命中取 min；只要走 SWA 就必须全局统一对齐，否则整段全局命中放弃。key 整体换新格式。DSv4 3L、两机各 2 卡、PP=2 TP=2、切层 2+1 的 Put→Get 为必做 E2E 验收；全量 DeepSeek V4 不验收。**

### C. 非目标（non_goals）

- 不改 PD v2 RDMA KV 下发，也不做 **PD 分离 + PP** 叠加
- 不保证 **DP × EP × PP** 全组合；本期保 **PP≥2 + 现有 TP**（验收拓扑 TP=2）
- 不做 PP+GlobalCache 的吞吐/延迟优化
- 不改 Mooncake 部署方式（仍用 `ENABLE_GLOBAL_CACHE_HOOK` + `service_endpoint`）
- 不兼容、不迁移旧 key；不测旧 cache 可读
- 全量 DeepSeek V4（非 3L）不纳入本期验收门禁

### D. 影响面（impact_surface）

主路径：`csrc/global_cache_connector/`（新 key **含 `pp_rank`**、按 PP stage 区分存取）、`csrc/executor/global_cache_put_worker.*`（现 `layer_index=0`）、`csrc/batch_scheduler/`（`GlobalCacheFetcher` / `GlobalCacheQueryHook`：跨 PP 命中收口与 SWA 全局对齐）、必要时 `csrc/ipc/`（query/put 的 PP 字段）。

配置：现有 `ENABLE_GLOBAL_CACHE_HOOK`、`service_endpoint`、`pipeline_para_size` / `tensor_para_size`。不新增部署方式。

推理路径：event-driven scheduler + GlobalCache hook + `pipeline_para_size>=2`。训练路径不涉及。不改 `csrc/pd_v2/`、LinUCB、模型算子本身。

### E. 行为不变量（invariants）

- I1：未开 `ENABLE_GLOBAL_CACHE_HOOK` 或未配 `service_endpoint` 时，不构造 connector，请求路径与本期改动前一致
- I2：`pipeline_para_size=1` 也走**新** key 格式；Put/Get（含 SWA 稀疏选点与对齐）语义与换格式前一致，只是读不到旧 cache
- I3：`pipeline_para_size>=2` 时，每个 PP stage 只 Put/Get **本段层**；新 key **必须带 `pp_rank`**，不同 stage 不得冲突、不得互相覆盖
- I4：仅主 KV（无 SWA / SWA 未启用）时，各 PP stage 命中长度可以不同，全局采用 **min**；超出 min 的部分当没命中，不得写入本地当已命中
- I5：只要走 SWA：命中长度与 SWA 对齐必须 **全局统一**。任一 stage 无法得到同一结果时，**主 KV + SWA 的全局命中全部放弃**，回退本地 prefix cache，请求继续（冷预填），禁止「丢掉 SWA、主 KV 仍取 min」
- I6：SWA 对齐在全局做一遍，所有 PP stage 使用同一套对齐结果，禁止各 stage 本地对齐后再拼
- I7：层数不均分合法；验收切分 **2+1**（3L、PP=2）必须满足 I3～I6
- I8：新旧 key / 块布局不兼容（新格式含 `pp_rank`）；升级后旧 cache 全 miss；回滚代码后新 cache 作废。不做双写、不做迁移
- I9：回滚或关停时，未完成的 in-flight Put **不**做特殊收尾；残留块当垃圾

### F. 功能分支（functional_branches）

- F1：未开 hook / 无 endpoint → 无 GlobalCache，与现在一样
- F2：PP=1 + 新 key → Put/Get（含 SWA）正确；不要求旧 key 命中
- F3：PP=2、仅主 KV、两 stage 命中长度不同 → 用 min，多的当没命中
- F4：PP=2 + SWA，无法得到同一全局对齐长度 → 按 I5 全部放弃全局命中
- F5：PP=2 + SWA，全局对齐成功 → 各 stage 按同一命中长度 Get；2+1 层切分也要通
- F6：TP=2 与 PP=2 叠加（验收拓扑：两机各 2 GPU）

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: 未开 hook / 未配 service_endpoint
  expect: 不创建 connector，行为与改动前一致
  covers: I1、F1
  check_type: unit
  check_id: （design 阶段落到具体 gtest）

- id: T02
  scenario: PP=1，新 key，含 SWA 的 Put 再 Get
  expect: 命中长度与 SWA 对齐符合换格式前语义
  covers: I2、F2
  check_type: unit
  check_id: （design 阶段落到具体 gtest）

- id: T03
  scenario: PP=2，仅主 KV，两 stage 命中长度不同
  expect: 全局命中 = min；超出部分不得标成已命中
  covers: I4、F3
  check_type: unit
  check_id: （design 阶段落到具体 gtest）

- id: T04
  scenario: PP=2 + SWA，各 stage 无法得到同一全局对齐
  expect: 主 KV 与 SWA 全局命中全部放弃，回退本地 prefix
  covers: I5、I6、F4
  check_type: unit
  check_id: （design 阶段落到具体 gtest）

- id: T05
  scenario: PP=2 + SWA，全局对齐成功，层切分 2+1
  expect: 各 stage 同一命中长度；本段层 Get 正确、互不覆盖
  covers: I3、I6、I7、F5
  check_type: unit
  check_id: （design 阶段落到具体 gtest）

- id: T06
  scenario: DSv4 3L，两机各 2 卡，PP=2 TP=2，切层 2+1；冷 Put 后再请求 Get
  expect: 启动成功；主 KV + SWA 全局对齐命中；前缀在两 PP stage 一致
  covers: I3、I5、I6、I7、F5、F6
  check_type: manual
  check_id: 3L E2E 必做验收（全量 DeepSeek V4 不验收；不强制本期落 scripts/e2e 目录）

不测旧 key 可读（I8）。全量 DeepSeek V4 不作为本列表项。

### H. 资源/硬件约束（resource_constraints）

- 验收拓扑：2 进程/节点 × 每节点 2 GPU，共 4 卡；`pipeline_para_size=2`，`tensor_para_size=2`
- 模型：DSv4 3L；PP 切层暂时 **2+1**（允许不均分）
- Mooncake：两机共用现有 `service_endpoint`；部署方式不改；无额外显存/带宽 SLO
- 异构卡、Kunlun、Ascend 不在本期
- 单测不要求真 RDMA / 两机；**3L E2E 必须验收**（T06）；全量 DeepSeek V4 不验收

### I. 回退方案（rollback）

**回退 = 回滚本期代码。** 新格式 cache 作废，不做兼容读、不做开关级「只关 PP≥2 GlobalCache」。

关 `ENABLE_GLOBAL_CACHE_HOOK` / 清空 `service_endpoint` 仍可让运行时不走 GlobalCache（PP 本身仍可跑），但这不是本期的主回退手段。

### J. 风险备注（risk_notes）

- R1：Key / 块布局整体换新。升级后旧 cache 全 miss；回滚代码后新 cache 也作废。两边不能混读。
- R2：SWA 必须全局统一，否则整段放弃。跨 PP 若漏聚合、或某一 stage 仍按本地对齐，会出现「本该放弃却当命中」——正确性事故，不是性能问题。
- R3：验收拓扑脆。3L 切 2+1 + 两机 TP=2 + Mooncake。切层/建簇/endpoint 配错会表现成 Get 不中，需与功能 bug 分开排查。

### K. 需要人确认的点（待确认清单）

- [x] [BLOCK] 新建 TAPD 的 `workspace_id` 是否用现有项目 `20421996` — 确认：是
- [x] [?] 新 key 的具体字段 — 确认：采用 **`pp_rank`**（不采用全局 `layer_id` 作为本期选型）；块内是否仍打包本 stage 全部层 → **保持打包、`layer_index=0`，用 `pp_rank` 区分 stage**（由 change-plan 查实）
- [x] [?] 3L E2E 与全量模型 — 确认：**3L E2E 必须验收**；全量 DeepSeek V4 不验收；本期不强制落 `scripts/e2e/` 目录
- [x] [AUTO?] 全量 DSv4 Flash 是否进本期验收 — (N/A) → 确认：不进
- [x] [AUTO?] PD v2 / DP / EP 与 PP 叠加 — (N/A) → 确认：非目标，本需求不覆盖
