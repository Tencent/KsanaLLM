## 0. Summary Card【必读】
- 检索是否命中：否；命中文档数：0
- 关键结论数：4；待确认缺口数：2
- 最近一次更新阶段：design（补档：clarify+design 同批产出）

> ai_docs/ 未检索到 PD 分离 / DSv4 SWA 传输相关文档（本需求即该领域首批实践）；检索过程如实标注未命中，相关背景来自开发计划文档 `.codebuddy/plans/deepseek-v4-pd-v2-swa-transfer_5a77599b.md` 与 TAPD 方案链接（iwiki 4026011784，agent 无法访问，留人工参考）。

## A. 检索到的相关文档【clarify 起草，design 可追加】
（无命中。ai_docs/ 现有 38 篇均为其他模块文档，与 pd_v2/DSv4 无关联。）

## B. 关键结论（供 go 编码遵守）【必填】
- C128-state 传输链路是唯一现成范式：新状态池（c4/c4-indexer）一律严格对称复制该链路（PoolType → executor 注册/query_fn 分派 → engine 查询缓存 → wire 字段 → 序列化 → 打包 → dispatcher 整块写），不发明新写法（源自开发计划文档 §实现思路）
- 三份 compressor 状态共用同一 `decode_compressor_slot_id`，slot_stride 各自独立（= total_bytes / slot_pool_capacity）
- `PrepareTailIndices` 门控只能作用于第一个 tail-READ 循环（对 `kv_from_remote` 请求 continue）；第二个 tail-WRITE 循环必须对所有请求照常执行，否则漏写 SWA tail 破坏 decode attention
- pd_v2 P/D 两侧 `GetRequestStepBlockNumber` 必须同为合并取整（P 侧 continuous_batching_backend.cpp:532 已是合并式），否则 D 恒多 1 块 → dispatcher 对不齐 → hang

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- Mooncake tent 的 RDMA 写完成语义（batch 状态轮询）— 假设：fake tent 同步完成语义与真实 Mooncake 一致 — 影响：若真实传输存在部分完成态，barrier 轮询逻辑需扩展
- wire 滚动升级窗口内新旧版本 DecodeTarget 互操作性 — 假设：msgpack MAP 编码省略字段即默认值，旧版本可读 — 影响：若实际编解码器对缺失键报错，需补版本协商

## D. 供 review 核对的约束清单【必填】
- 非 DSv4/无 SWA 请求路径零改动（payload 空 = no-op）
- wire/序列化新增字段默认 0/空
- 三池复用同一 slot id；本地请求 slot 分配路径不变
- `kv_from_remote` 门控仅作用于 tail-READ 循环；tail-WRITE 不受影响
- P/D 两侧块预留取整方式一致（合并式）
- 判定基于 `use_dsv4_attn` 能力开关，禁止 `mc.type == "模型名"` 硬编码
- 失败路径必须通知 Decode（barrier fail-notify / reserve 失败返回），不得静默挂起
