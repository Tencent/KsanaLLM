## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5
- 关键结论数：11；待确认缺口数：1
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/7.3. ADP分层DP操作清单.md` — 直接描述 EDS、DSV4、PDv2 的 ADP 数据流 — Decode DP 组决定目标设备，Prefill DP rank 决定源设备，两侧拓扑独立。
- `ai_docs/code_wiki/9. PD分离与全局缓存.md` — 描述 PDv2 dispatcher/barrier/wire/Mooncake 全链路 — 分发计划按 epoch 隔离，传输失败必须由 barrier 上报。
- `ai_docs/code_wiki/9.1. Prefill与Decode分离.md` — 描述 EDS 的 `PdV2DecodeHook` 到 Prefill dispatcher 的协作 — PDv2 decode hook 是事件调度链上的入口。
- `ai_docs/code_wiki/6. KVCache缓存管理.md` — 描述 per-DP cache manager、FA/SWA 绑定和 DSV4 多布局 — DeepSeek-v4 主 KV、SWA 与 compressor 状态属于不同布局/资源语义。
- `ai_docs/modules.md` — 子域划分依据 — 本需求以 `scheduler` 为主，跨 `cache_manager`、`distributed`、`models`。
- `docs/technology/design/pd_v2.md` — PDv2 地址预投递、DecodeTarget、prefix/SWA/state 与 barrier 基建契约。
- `../.codebuddy/plans/deepseek-v4-pd-v2-swa-transfer_5a77599b.md` — DSV4 的 c128/c4/c4-indexer 三 state整 slot直传及 Decode 首步恢复设计。
- `../.codebuddy/plans/pdv2-dsv4-decode-prefix-cache-and-swa-tail-transfer_6fddbca5.md` — Decode prefix自查与 SWA tail-only演进背景；最终实现已从文档早期的尾对齐修正为按 FA全局 offset精确配对。

## B. 关键结论（供 go 编码遵守）【必填】
- Decode 目标设备必须按 `decode_attn_dp_group_id * decode_attn_tp + rank_in_group` 定位；P 侧源 rank 使用自身 `prefill_attn_tp_per_dp`，不可假设 P/D ADP 相同。
- EDS 中一 DP 对应一个 CacheManager，请求的 `attn_dp_group_id` 是调度、缓存池和 PDv2 目标地址共同依赖的归属键。
- SWA 目标配对必须保留 FA 全局索引语义；裁剪后的 SWA block id 是紧凑数组，不能直接以 FA offset 当数组下标。
- FA/SWA block 与 c4/c4-indexer/c128 slot state 的寻址语义不同，映射计划应分别验证完整性、唯一性和尺寸。
- prefix 命中即便跳过全部 block 写入，也必须完成 barrier 通知；任何部分提交失败不得让 Decode 读取半写数据或永久等待。
- 当前 `PdV2KvDispatcher::BuildDispatchPlans` 仅在 Decode physical device id 等于 Prefill global rank 时选择单个 target；`p_attn_tp < d_attn_tp` 会遗漏 target，endpoint 因此显式拒绝该拓扑。
- DSV4 主 KV/SWA layout 与 c128/c4/c4-indexer shape 未按 attention TP rank 切 head，可按完整 block/slot 从一个 P rank复制到一个或多个 D target；普通模型不可套用该假设。
- DSV4 目标 owner 采用 `d_rank % p_attn_tp`，覆盖一对一、P 多余、P 向 D 扇出三种关系；每个 D target恰有一个 source owner。
- Prefill source必须先由 `req->attn_dp_group_id` 限定 P侧 DP组，再按组内 owner选择；global source rank为 `prefill_dp_group * p_attn_tp + owner_in_group`，不可复用 Decode DP组。
- barrier 上报单位必须从 Decode target改为参与传输的 Prefill source rank，期望数为 `min(p_attn_tp,d_attn_tp)`；每源完成全部 targets后只上报一次。
- 同一请求所有 Decode target共享 engine地址，现有 `<decode_engine_inference_addr>.exec.r<target_device_id>` 契约足以逐 target定位，无需新增 per-target server wire字段。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- 同一 DSV4 Prefill attention-TP 组内各 rank的 FA/SWA/state内容等价性由当前 layout/shape代码推断，尚缺显式跨 rank数值测试 — 假设：各 rank持有完整副本 — 影响：`ai-go` 必须先以 layout/state shape和 routing单测固化，不成立则退回设计引入 producer/broadcast。

## D. 供 review 核对的约束清单【必填】
- P/D ADP 配置、source rank 与 target device 的计算必须相互独立，不得隐含两侧 ADP 相等。
- 五类资源都覆盖 `P=D`、`P>D`、`P<D`，D 侧合并后完整、无重复、无跨组写入。
- prefix 命中/未命中及 SWA tail-only 均保持 FA 全局索引与共享块保护语义。
- 普通模型 PDv2 ADP、DSV4 ADP=1、事件调度既有 ADP 行为不变；PDv1/非事件调度不作为验收范围。
- 缺失、重复、尺寸或 rank 映射异常必须在推理前失败，并输出资源与源/目标定位信息。
