---
spec_version: "1"
spec_type: change
id: "1070131059138320742"
status: draft
subdomain: cache_manager
cross_subdomains: [scheduler, distributed]
complexity: L
work_type: feature
---

> TAPD：[【[feat] SWA encoder replay：prefix 不对齐仍可命中 FA，全局只存 FA】](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059138320742)

按「跨 cache_manager + scheduler + distributed、新命中分支 + 带回滚开关」定为 **L**。`models` 接线在 `attention_meta` builder，不新增 CUDA、不升 XL。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增能力/配置/对外行为）

次要动机：提高 SWA 模型上 prefix / 全局 FA 命中率（perf）。主类型仍是 feature。

### B. 目标（goal）

问题 1：SWA 模型开 prefix cache 时，现网 `need_swa_align=true` 要求 FA 复用终点处 SWA 窗口全有效；SWA 对不齐会把已命中的主 KV（FA）整段丢掉。

问题 2：全局 cache 为对齐 SWA 会查/报/Put SWA；本功能改为只复用 FA、用 encoder replay 在本地重建尾部 SWA，全局再走 SWA 既贵且与近似语义冲突。

**提供独立开关（默认关）的 SWA encoder replay：开则按正确性一律走近似——不读不写 `SWACacheManager`；可跳过前缀 = 按 block 向下对齐的 `FA命中 − sliding_window`；末窗与未缓存 suffix 同一次 forward：末窗进 Q 只重建 SWA、compressor/indexer 不覆盖已缓存 FA，窗外 SWA 填 0；后续 chunk 的 SWA 仍按该步 extend 全长写（不实现 decoder bounded replay）；调度按 block 独立标记「SWA 是否保存」，本功能开启时全部不保存；全局 cache 只查/只报/只 Put FA。参考 DeepSeek V4.1 Flash encoder replay。**

### C. 非目标（non_goals）

- 不改 PD v2 的 SWA 传输 / Decode hook（本单不做 PD）
- 不改 DirectCache（未开 prefix）路径；启动校验失败则本功能保持关闭
- 不实现第二种近似算法（只留抽象 + encoder replay 独立开关）
- 不把窗外 SWA 填成非 0 的其它初值
- 不保证近似 SWA 与「精确 SWA 入库再命中」数值 bit-wise 一致
- 不回退或删除现网 SWA 对齐截断逻辑；关开关必须走现网
- 不实现 decoder SWA bounded replay（不把新 chunk 的 SWA 截成只算 window）
- 不新增 CUDA 算子；compressor 与 SWA 的差异只在包装层独立 skip 写 FA

### D. 影响面（impact_surface）

`csrc/cache_manager/prefix_cache_manager.cpp`、`csrc/cache_manager/swa_cache_manager.cpp`、`csrc/cache_manager/cache_manager_interface.h`、`csrc/batch_scheduler/`（命中长度、每 block 是否保存 SWA、`fa_cached_token_num` 生命周期）、`csrc/models/deepseek_v4/attention_meta/`（compressor/indexer 独立 skip，不改 MQA `cu_extend_lens`）、`csrc/global_cache_connector/`、`csrc/ipc/functions/global_cache_query.cpp`、`csrc/executor/global_cache_put_worker.*`、`csrc/configure/schedule_config_parser.*`、`examples/ksana_llm.yaml`（及 DSv4 示例 yaml）。

不新增 CUDA 算子，不升 `models`/XL。仅当 packing 证明必须改 `plan_prefill_compress` ABI 时再回 clarify 升档。

推理路径：prefix cache + SWA 模型 + 本开关。训练不涉及。

### E. 行为不变量（invariants）

- I1：开关默认关；关或启动校验失败强制关闭时，FA/SWA 对齐截断、全局 SWA 查/报/Put 与现网一致
- I2：开关成功开启后不读、不写 `SWACacheManager` 可共享内容（不 `SetSWABlockContentFixed` / 不进 LFU）；跨请求不能靠 manager 命中 SWA
- I3：开启后一律近似，不按「精确 SWA 更长/更短」在两条路径间取 max
- I4：可跳过、不进 forward 的前缀 token 数 = 将 `FA命中token − sliding_window` 向下对齐到 `block_token_num`；FA 命中以整 block 计
- I5：末窗 `sliding_window` 个 token 与未缓存 suffix 同一次 forward：Q/SWA 覆盖这段；compressor write_plan 丢掉 `position < fa_cached`；indexer/MQA 不改 extend，replay 段 Q 仍查已缓存 FA；该窗之前的 SWA 为 0
- I6：`fa_cached_token_num` 仅在新请求（或 retract 后再命中）的第一次 prefill 与 `kv_cached` 不同；之后的 chunk/decode 必须回退对齐。后续 chunk 的 SWA 按该步 extend 全长写，不截成只算 window
- I7：每个 SWA block 是否保存由调度独立打标；本功能开启时全部标不保存。抽象须允许其它近似算法按 block 另标
- I8：全局路径开启后不查询 SWA、不上报 `swa_aligned_hit_len`/SWA 填充列表、不 Put SWA
- I9：encoder replay 与其它近似算法各用独立开关；同时开超过一个则启动拒绝（本功能视为未开启，走现网）
- I10：启动校验不通过则不开本功能（服务继续启动，不因本功能 abort 进程）。校验至少要求 prefix cache 已开、SWA `sliding_window>0`、`block_token_num>0`。DSv4 启动会把 `block_token_num` 调到 256，单 block FA 命中已大于 window；更细的不等式先靠单测验证，不在澄清里写死

### F. 功能分支（functional_branches）

- F1：开关关或启动校验失败 → 现网 SWA 对齐；全局仍查/报/Put SWA
- F2：开关开、本地 prefix 仅 FA 命中 → I4 跳过前缀 + 末窗 SWA replay + 不入库
- F3：开关开、split-fuse / 多 chunk → 仅第一段把 prefix 末窗并进 extend 做 SWA replay + compressor skip；后续 chunk `fa_cached` 已回退，SWA/FA 都按正常 extend 写
- F4：开关开、请求结束后下一请求 → FA 仍可 prefix 命中，SWA manager 必未命中
- F5：开关开、全局 Get/Put → 只 FA；不得因「无 SWA 对齐」把 FA 全局命中整段丢掉
- F6：两个近似算法开关同时开 → 启动拒绝启用（等价 F1）
- F7：未开 prefix 或非 SWA 模型却打开本开关 → 启动校验失败，功能不开（F1）

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: 本开关关，SWA 模型 + prefix，FA 树命中但复用终点 SWA 窗口无效
  expect: 共享长度截断到现网 `last_swa_valid_idx`（可为 0），与合入前一致
  covers: I1、F1
  check_type: unit
  check_id: PrefixCacheManager 现网对齐用例（可复用 `need_swa_align=true`）

- id: T02
  scenario: 开关开，FA 命中 token 按 block 对齐且大于 `sliding_window`，manager 无有效 SWA
  expect: `shared_token_num` = align_down(FA命中 − window)；末窗 FA 仍绑定 cache；SWA 仅重建该窗；窗前 SWA 为 0
  covers: I3、I4、I5、F2
  check_type: unit
  check_id: 新增 PrefixCacheManager encoder-replay 命中用例

- id: T03
  scenario: 开关开，请求 A 结束后再查相同前缀的请求 B
  expect: B 可 FA prefix 命中；`IsSWABlockValid` 对 A 写过的路径为 false / 无 shareable SWA
  covers: I2、F4
  check_type: unit
  check_id: 新增「SWA 不入库」用例

- id: T04
  scenario: 开关开，split-fuse 两段 chunk；第一段含 prefix 末窗 + 新 suffix（含 c4 短 suffix）
  expect: 第一段 MQA extend 含末窗，compressor `extend_lens` 仍为 `GetInputIdsLength()`，write_plan 不含 `position < fa_cached`；第二段 `fa_cached` 已回退，write/extend 与 attention 一致
  covers: I5、I6、F3
  check_type: unit
  check_id: `deepseek_v4_attention_meta_test` 的 `CompressorPrefillPlanTest.C4ShortSuffixWritePlanSkipsFaCached`

- id: T05
  scenario: 开关开，全局 connector 查询与 Put
  expect: 无 SWA Get、无 SWA 上报字段、无 SWA Put；FA 命中不因缺 SWA 被清零
  covers: I8、F5
  check_type: unit
  check_id: 新增 Mooncake/mock connector 去 SWA 用例

- id: T06
  scenario: encoder replay 与另一近似算法开关同时为 true
  expect: 启动校验失败，本功能不启用，行为同 T01
  covers: I9、F6
  check_type: unit
  check_id: ScheduleConfigParser / 启动校验用例

- id: T07
  scenario: 打开本开关但 `enable_auto_prefix_cache=false` 或 `sliding_window=0`
  expect: 启动校验失败，功能不开，服务可启动
  covers: I10、F7
  check_type: unit
  check_id: 启动校验用例

### H. 资源/硬件约束（resource_constraints）

- 首步额外进 forward 的是整段末 FA block（DSv4 下 256 token，因 skip 按 block 对齐），不是只 replay 128 窗；后续 chunk 的 SWA 按该步 extend 全长，不再额外截窗
- 末窗 FA 不重算，不因 replay 加倍 FA 显存；SWA 块仍按请求分配，只是不进入 manager 共享池
- 全局不再上传 SWA，Mooncake 占用相对现网 SWA 稀疏 Put 下降
- 不引入新的跨节点带宽路径

### I. 回退方案（rollback）

将 encoder replay 独立开关设回默认 `false`（或启动校验失败保持关闭）并重启 serving。不改 yaml 则行为与现网一致，无需数据迁移。

### J. 风险备注（risk_notes）

- 窗外 SWA=0 只对「该层注意力严格只看 `sliding_window`」正确；若某层实际感受野更大，会静默出错误 token
- 开启后跨请求 SWA 复用为 0，短前缀重复请求的 SWA 算力相对现网「精确命中入库」更差，换的是 FA 长前缀不被 SWA 对齐拖死
- 现网全局 `AlignHitBoundaryBySwa` 与本功能互斥；开关语义必须在 fetcher 入口分叉，避免半开关（本地 replay、全局仍按 SWA 截断 FA）
- compressor packing：默认不切 `kv_score`、不改 `extend_lens`；`fa_cached` 只过滤 write_plan。只改 `extend_lens` 会让 `ragged_id` 错位并覆盖 FA
- `CopyTailToState` 读的是 SWA tail；encoder-replay 首步 skip 前缀无有效 SWA，必须跳过 tail-READ，不能假设「从已缓存 FA 末 block 抄 overlap」
- `prefix_cache_len` 必须与 skip/`kv_cached` 一致；写成 FA 长度会让 `GetInputIdsLength()` 裁掉末窗，SWA 无法 replay

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [x] [BLOCK] TAPD `workspace_id` — 确认：以后都用 `70131059`
- [x] [?] 启动校验精确不等式 — 确认：DSv4 启动将 `block_token_num` 调为 256，单 block 已大于 window；公式先写单测验证，澄清不写死
- [x] [?] yaml — 确认：`setting.batch_scheduler.enable_swa_encoder_replay`，默认 `false`
- [x] [?] 必须新算子时再追加 `models` 并升 XL — 确认：一次 fused forward，不新增 CUDA；compressor/indexer 用 `fa_cached` 过滤 write_plan，MQA 仍用同一 `cu_extend_lens`。仅 packing ABI 不够再回 clarify
- [x] [AUTO?] 多算法同时开 → 启动拒绝本功能
- [x] [AUTO?] DirectCache / 非 SWA → 校验失败不开
