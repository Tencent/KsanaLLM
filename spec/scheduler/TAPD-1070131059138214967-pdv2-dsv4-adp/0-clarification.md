---
spec_version: "1"
spec_type: change
id: "1070131059138214967"
status: draft
subdomain: scheduler
cross_subdomains: [cache_manager, distributed, models]
complexity: XL
work_type: feature
---

# 需求澄清 — PDv2 支持 DeepSeek-v4 开启 ADP

> 按跨 4 个子域、影响调度/缓存/传输/模型状态等多个模块定为 XL。

### A. 工作类型（work_type）【必填，先于目标】

`feature` — 功能实现。主目标是新增 P/D 节点可分别配置 ADP 并适配多类 block/state 传输；性能提升是次要动机，不设量化性能门槛。

### B. 目标（goal）

现有 PDv2 普通模型已支持仅 FA block 场景的 `attn_data_para_size`，DeepSeek-v4 的 PDv2 基础传输与 SWA tail-only 优化也已存在，但尚未完整覆盖 P、D 节点采用不同 ADP 拓扑时 FA/SWA block 及 compressor state 的跨端映射。

**在事件调度（EDS）的 PDv2 DeepSeek-v4 路径中，允许 P、D 节点独立配置合法的 `attn_data_para_size`，按目标 D 侧 DP 拓扑正确重分片并传输 FA block、SWA block、c4、c4-indexer、c128 compressor state，使 D 侧获得完整且无重复的数据并正确续解码。**

### C. 非目标（non_goals）

- 不支持除 `1` 外的奇数 `attn_data_para_size`。
- 不把 PDv1 或非事件调度路径纳入本需求兼容与验收范围。
- 不新增吞吐、TTFT、TPOT 或端到端时延的硬性提升指标；仅要求无明显性能劣化。
- 不改变 ADP 的既有模型计算语义，也不在本需求中重构无关调度策略。

### D. 影响面（impact_surface）

- `csrc/batch_scheduler/event_driven_scheduler/`：请求 `attn_dp_group_id`、per-DP cache manager、PDv2 hook 的调度与目标 DP 选择。
- `csrc/pd_v2/decode/`、`csrc/pd_v2/prefill/`、`csrc/pd_v2/public/`、`csrc/pd_v2/wire/`、`csrc/pd_v2/mooncake/`：P/D 独立 ADP 元数据、source→target 映射、协议载荷、RDMA 分发与 barrier。
- `csrc/cache_manager/`：FA/SWA block 的分配、prefix 命中、SWA tail-only 裁剪及目标块语义。
- `csrc/models/deepseek_v4/`、`csrc/modules/attention/`：c4、c4-indexer、c128 compressor state 的 DP 归属、地址与恢复。
- 配置校验：P/D 各自对 `attn_data_para_size` 独立校验，并与对应 attention TP/world size 保持既有整除约束。

### E. 行为不变量（invariants）

- P、D 的 ADP 可独立取 `1` 或合法正偶数，分别通过各自既有整除约束；非法配置必须在启动阶段明确报错。
- 对每个请求和每类资源，D 侧目标分片合并后必须与 P 侧有效数据等价，不得缺失、重复、跨 DP 组写错或覆盖 prefix 共享块。
- Decode 的目标设备仍由 `decode_attn_dp_group_id * decode_attn_tp + rank_in_group` 唯一定位；P 侧源 rank 的选择不得错误复用 D 侧 ADP/attention-TP 假设。
- prefix cache 命中与未命中均正确；现有 SWA tail-only 优化仍生效，且 FA/SWA 的全局 block 索引绑定关系不变。
- c4、c4-indexer、c128 state 与其请求、compressor slot、目标 D DP 组保持一致，D 首步恢复后不得使用其他组或历史请求状态。
- 事件调度下既有 DeepSeek-v4 ADP、PDv2 普通模型 ADP、PDv2 DeepSeek-v4 `ADP=1` 行为保持不变。
- 映射或传输发现缺失、重复、尺寸不符时必须快速失败并阻止请求进入推理，不得静默降级为错误数据；state pool 探测失败不得负缓存为永久能力缺失，后续请求必须能够重试。

### F. 功能分支（functional_branches）

- ADP 关系：覆盖 `P=D`、`P>D`、`P<D`；两侧均可为 `1` 或合法偶数，但不要求奇数档位。
- 资源分支：FA block、SWA block、c4 state、c4-indexer state、c128 state 分别建立源到目标的传输/恢复映射；未启用的资源保持 no-op。
- cache 分支：prefix cache 命中时只传目标未命中数据且不覆盖共享块；未命中时完成全量目标分片传输。
- SWA 分支：保留 tail-only 传输优化，依据 FA 全局索引与目标窗口配对；无法安全裁剪时不得猜测目标位置。
- 兼容分支：普通模型继续复用现有仅 FA 的 PDv2 ADP 方案；DeepSeek-v4 `ADP=1` 保持现有传输行为。
- 失败分支：非法配置在启动期失败；运行期资源映射缺失、重复、尺寸或 rank 不一致时返回明确错误，日志包含资源类型、源/目标 rank、block/state 标识。

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: P/D 分别配置 `ADP=1` 或合法偶数，并输入不整除、零、负数、非 1 奇数等非法值
  expect: 合法配置启动成功；非法配置启动失败并指出 P/D 侧、配置值和违反的约束
  covers: E-独立配置校验、F-失败分支
  check_type: unit
- id: T02
  scenario: 对 `P=D`、`P>D`、`P<D` 各选至少一组合法配置，构造 FA block 的 source→target 映射
  expect: 每个目标 D 分片完整且无重复，设备 id 和 DP 组均正确
  covers: E-目标分片等价、F-ADP 关系
  check_type: unit
- id: T03
  scenario: 上述三类 ADP 关系下分别传输 SWA block，覆盖 prefix cache 命中、未命中和 tail-only 路径
  expect: SWA 按 FA 全局索引精确配对，只写目标窗口/未命中块，不覆盖共享块
  covers: E-prefix/SWA 不变量、F-cache/SWA 分支
  check_type: unit
- id: T04
  scenario: 上述三类 ADP 关系下传输 c4、c4-indexer、c128 state，并在 D 首步恢复
  expect: 三类 state 均写入请求所属 D DP 组与 slot，内容逐字节或数值等价且无跨请求污染
  covers: E-compressor state 归属、F-资源分支
  check_type: unit
- id: T05
  scenario: 人工构造目标映射缺项、重复项、尺寸不符或非法 rank
  expect: 请求进入推理前快速失败；错误日志包含资源类型、源/目标 rank、block/state 标识
  covers: E-快速失败、F-失败分支
  check_type: unit
- id: T06
  scenario: 事件调度端到端运行 DeepSeek-v4，组合覆盖 `P=D`、`P>D`、`P<D`、`ADP=1`，并切换 prefix cache
  expect: 输出与可信基线一致，无乱码、重复、hang 或状态串扰；性能无明显劣化
  covers: 全部功能与兼容分支
  check_type: sandbox
- id: T07
  scenario: PDv2 普通 FA 模型开启 ADP，以及事件调度下既有 DeepSeek-v4 ADP 路径回归
  expect: 传输映射、推理输出和既有行为不变
  covers: E-兼容不变量、F-兼容分支
  check_type: sandbox

### H. 资源/硬件约束（resource_constraints）

- P/D 节点的 TP/world size 可不同，但各自 ADP 必须满足既有 attention 并行整除约束；测试不要求奇数 ADP。
- 端到端验证需要可运行 DeepSeek-v4 的多卡环境及 PDv2 使用的 Mooncake/RDMA、控制面服务。
- 新增映射与校验不得造成显著传输放大或热路径性能劣化；不设置量化门槛。

### I. 回退方案（rollback）

- 配置回退：将 P、D 两侧 `attn_data_para_size` 均设为 `1`，回到现有 DeepSeek-v4 PDv2 传输路径。
- 代码回退：新增逻辑以 `PDv2 + use_dsv4_attn + ADP>1` 为边界；回退该分支后，普通模型 PDv2 ADP 与既有事件调度 ADP 路径不受影响。

### J. 风险备注（risk_notes）

- P/D 的 ADP 与 attention-TP 不同，若把目标设备公式误用于源侧，会出现静默跨组错写，必须通过映射唯一性/完备性校验拦截。
- FA/SWA 使用 block 语义，而 compressor state 使用 slot/stride 语义；强行共享同一种索引算法可能导致尺寸正确但状态归属错误。
- prefix cache 与 SWA tail-only 同时开启时，命中偏移、裁剪后的紧凑数组和 FA 全局索引并存，是最易产生漏传或覆盖共享块的组合。
- 快速失败校验若放入高频热路径可能引入性能开销，设计阶段需区分可在计划构建期一次性验证的条件与逐层传输检查。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [x] [BLOCK] 主类型采用 `feature`，性能提升为次要动机，不设硬性能指标 — 已确认
- [x] [BLOCK] 主子域为 `scheduler`，首要跨子域为 `cache_manager`，并跨 `distributed`、`models` — 已确认
- [x] [BLOCK] P/D 支持 `P=D`、`P>D`、`P<D` 的任意合法组合，不考虑除 1 外的奇数 ADP — 已确认
- [x] [BLOCK] 五类资源均按目标 D 侧 DP 拓扑重分片，保证完整且无重复 — 已确认
- [x] [BLOCK] prefix cache 命中/未命中与 SWA tail-only 路径全部覆盖 — 已确认
- [x] [?] 必须兼容事件调度既有 DSV4+ADP、PDv2 普通模型 ADP、PDv2 DSV4 ADP=1；PDv1 与非事件调度不验收 — 已确认
- [x] [?] 测试覆盖三类 P/D ADP 大小关系和 ADP=1 回归，不固定具体偶数值 — 已确认
- [x] [?] 数据缺失、重复、尺寸或映射不一致时快速失败并输出可定位日志 — 已确认
