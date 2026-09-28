## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5（另有低相关未列出）
- 关键结论数：9；待确认缺口数：0（实现风险见 change-plan §G）
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 子域：主 `cache_manager`，跨 `scheduler` + `distributed`
- `ai_docs/code_wiki/1.2. 核心特性与架构特点.md` — Prefix / Direct / 内嵌 SWA 的选型
- `ai_docs/code_wiki/6. KVCache缓存管理.md` — `need_swa_align=true` 时按有效 SWA 截断 FA 共享
- `ai_docs/code_wiki/6.1. 缓存管理器与复用.md` — `GetRequestPrefixBlockNumber` 与远程加载契约
- `ai_docs/code_wiki/9.2. 全局缓存与LinUCB路由.md` — 全局 Get 以本地 prefix 为起点，现网 SWA 有独立 key/`swa_aligned_hit_len`

未检索到名为 encoder replay 的 ai_docs（仓库内 hit 均为 CUDA graph replay，与本需求无关）。

## B. 关键结论（供 go 编码遵守）
- 现网本地命中：FA 与 SWA 对齐，窗口无效则截断 `cached_blocks`，会丢掉更长 FA
- SWA 入库靠 `SetSWABlockContentFixed` / `IsSWABlockValid`；本功能开启后禁止走这条共享路径
- 全局现网用 `AlignHitBoundaryBySwa`；本功能开启后禁止再因缺 SWA 清掉 FA
- `sliding_window` 来自 DSv4 模型配置并写入 `cache_manager_config`，窗口长度不得写死
- DSv4 启动会把 `block_token_num` 调到 256，单 block FA 命中已大于 window；启动校验先测再收紧，禁止写成 `block_token_num > window` 的反例（16 vs 128）
- `[design 补充]` 本地 `GetRequestPrefixBlockNumber` 必须拆：`shared_block_num=last_fa`，`shared_token_num=align_down(FA−window)`；调用方禁止再用乘法还原 skip
- `[design 补充]` Fetcher 的 `swa_enabled` 不能再用「有 SWA 块」推断，必须看 encoder replay 开关
- `[design 补充]` 一次 fused forward：attention/SWA/`GetInputIdsLength()`/compressor `extend_lens` 只用 `kv_cached`；`fa_cached` 只过滤 write_plan。禁止拆 `cu_extend_lens`、禁止默认两次完整 forward
- `[design 补充]` `fa_cached` 仅第一次 prefill 与 `kv_cached` 不同；后续 chunk/decode 必须回退。不实现 decoder bounded replay

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- Encoder replay 如何「FA 读 cache、只跑 SWA 层」— 已关闭：一次 fused forward；MQA 仍用 `kv_cached`/`cu_extend`；`fa_cached` 只过滤 compressor/indexer write_plan。`CopyTailToState` 读 SWA 不是 FA，首步跳过 tail-READ
- 每 block 保存标记 — `[design 补充]` 新增 `swa_block_persist`，不复用 `is_shareable` / `enable_non_contiguous_swa_mode`

## D. 供 review 核对的约束清单
- 关开关 / 校验失败时不得改变 `need_swa_align=true` 现网截断
- 开开关时不得把近似 SWA `SetSWABlockContentFixed` 进 manager
- 开开关时全局不得 Query/Report/Put SWA，且不得用缺 SWA 把 FA 命中打成 0
- 窗口长度必须读配置 `sliding_window`，测试里 128 只是示例
- 不允许 encoder replay 与其它近似算法开关同时生效
- `[design 补充]` `AppendFilledCachedBlock` 必须看 persist；encoder replay 全 0
- `[design 补充]` 禁止用 `enable_non_contiguous_swa_mode` 冒充本功能
- `[design 补充]` InferRequest→ForwardRequest→ExecutorInferRequest 必须拷贝 `fa_cached_token_num`
- `[design 补充]` compressor 禁止只改 `extend_lens`；默认不切 packed buffer；`fa_cached` 过滤 write_plan；首步跳过 tail-READ
- `[design 补充]` `prefix_cache_len` 必须等于 skip/`kv_cached`，禁止写成 FA 命中长度
