## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：4（3.2 与 4.1 内容同源合并计 1 条）
- 关键结论数：4；待确认缺口数：2
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草】
- `ai_docs/code_wiki/5.1. 执行器流水线.md` — ExecutorInferRequest → 设备侧 ForwardRequest 的装配位置 — 未记载 `GetForwardRequest` 增量更新机制（`5878d816` 落地后 wiki 未回写）。
- `ai_docs/code_wiki/3.2. 请求主链路与上下文.md` / `4.1. 调度流程与状态机.md` — `InferRequestSerializationSnapshot` 在 Launch 时刻深拷贝 `kv_cache_blocks` 等字段防 IPC 竞态 — 佐证块列表是引擎侧**可变字段**，executor 侧拿到的是某一时刻快照，后续仍可能被改写。
- `ai_docs/code_wiki/6.1. 缓存管理器与复用.md` — 新增 `InferRequest` 字段须五处同步的约束 — 本次新增 `synced_kv_block_ids_` 为 executor 内部状态、不经序列化链，**不在**该五处之列（防止 design 误加）。

## B. 关键结论（供 go 编码遵守）
- 增量同步的前提是「已同步前缀完好」；任何背离（收缩 / 同尺寸重写）必须整体重建 `kv_cache_ptrs` 与 `atb_kv_cache_base_blk_ids`，不得仅凭 size 判断。
- SWA 字段变化检测须全量比对 blocks + offsets，不能只比 size + front。
- ATB 块 ID 映射规则（DSA ×1 / MLA ×layer_num / 标准 K+V ×layer_num×2）不变，重建时按当前块列表从头重算。
- dp group 过滤语义不变：非本 dp 组的块仍跳过同步。

## C. 待确认缺口（ai_docs 未覆盖）
- wiki 未记载 prefix 失效会原地收缩运行中请求的 `kv_cache_blocks` — 假设：以 `2e1fd478` 测试注释为准（`PrefixCacheManager::AllocateRequestBlocksInternal` 入口 `resize`）。 — 影响：若实际还存在其它原地改写源，需同类防护。
- wiki 未记载增量 ForwardRequest 构建机制（`5878d816` 未回写 ai_docs） — 影响：design/go 需直接读代码，不能依赖 wiki。

## D. 供 review 核对的约束清单
- 前缀完好路径不得退化为全量重建（保留增量性能）。
- 背离路径必须先 clear 再由 `AppendBlockPtrs` / `AppendFlatKVCacheBlkIds` 重建，不得残留旧指针。
- `synced_kv_block_ids_` 须与实际同步进 `forward_request_` 的内容严格一致（背离时 assign 全量）。
- SWA 检测覆盖同尺寸同队首重写，空 ↔ 非空迁移行为不回退。
- 三条回归测试（shrink-regrow / 同尺寸替换 / SWA 重写）存在且断言当前值而非旧值。
