## 0. Summary Card
- 检索是否命中：是；命中文档数：4
- 关键结论数：4；待确认缺口数：2
- 最近一次更新阶段：clarify（补录）

## A. 检索到的相关文档
- `ai_docs/code_wiki/9. PD分离与全局缓存.md` — PD 分离整体架构与 KV 传输链路 — Decode/Prefill 角色划分与传输路径背景
- `ai_docs/code_wiki/9.1. Prefill与Decode分离.md` — 本需求改动主体 `csrc/pd_v2/` 所在机制 — decode hook / kv dispatcher / wire 协议所在链路
- `ai_docs/code_wiki/6. KVCache缓存管理.md`（含 6.1/6.2） — prefix cache / block 分配回收与 SWA 布局 — DropUnbackedSwaBlocks、SetReclaimable 等接口的归属与语义
- `ai_docs/code_wiki/5.2. 采样算法与投机解码.md` — MTP/Dspark（mtp_step_num）机制 — 解释 BUG-2 仅在 mtp_step_num>0 复现的预留块数差异来源

## B. 关键结论（供 go 编码遵守）
- SWA 滑窗块数 W 的口径必须 Decode 与 Prefill 两端一致：统一走共享 helper `pd_v2::SwaWindowBlockNum()`（pd_v2_model_traits.h），公式与 cache manager 内部一致：`W = (sliding_window_size + block_token_num - 1) / block_token_num + 1`。
- `swa_kv_block_ids` 是紧凑数组（下标 0..n-1），与 FA 全局索引无对应关系；禁止用 FA offset 直接索引该数组（历史曾导致 SWA 全部漏传）。跨端配对一律携带 `swa_block_idx_offsets`（FA 全局索引）按索引相等精确配对。
- engine→executor 的 `DecodeTargetLite` 序列化是顺序字节流（SerializePod/DeserializePod 严格成对）：新增字段必须同步 4 处（结构体、wire MSGPACK_DEFINE_MAP、wire ToLite、schedule_output.cpp 序列化+反序列化）。
- 裁剪 SWA 只能放在 Decode 派发给远端 Prefill 之前（三条本地 bypass 分支之后、swa_c128 构造之前）；本地 prefill 请求 SWA 状态不能动。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- DSv4 之外启用 SWA 的模型（kimi 等）滑窗参数组合未实测 — 假设：W 公式对任意 block_token_num 成立 — 影响：若某组合下 W 计算与 cache manager 内部不一致，会出现漏写/多写。
- mooncake RDMA 连接器对 stage payload 大小上限的行为 — 假设：新增 offsets（≤W=2 个 uint32）体积可忽略 — 影响：极小，基本无风险。

## D. 供 review 核对的约束清单
- SWA 裁剪调用 `DropUnbackedSwaBlocks` 必须在路由确定 kRemotePeer 之后、`swa_c128.swa_kv_block_ids` 赋值之前。
- 裁剪失败仅 WARNING、退化为全量传输，不得阻断请求。
- Prefill 写 SWA 必须跳过头部 `swa_cached` 个共享命中块（不可覆写其它请求正在 decode 的滑窗 KV），且至多写 W 块。
- Prefill 配不上索引时 missing 计数并跳过（禁止猜位置写入），missing>0 打 WARNING 并输出 p_offsets/d_offsets。
- 被释放的 SWA block 必须同时解除与 FA block 的绑定；不得在 PD 链路上自行调 `SetSWABlockContentFixed`。
- `schedule_output.cpp` 序列化/反序列化字段严格成对对称；round-trip 单测覆盖新增三字段（cached_block_count / decode_prefix_cache_offset / swa_block_idx_offsets）。
