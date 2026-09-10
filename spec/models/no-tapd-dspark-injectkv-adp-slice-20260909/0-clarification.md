---
spec_version: "1"
spec_type: change
id: "no-tapd-dspark-injectkv-adp-slice-20260909"
status: draft
subdomain: models
cross_subdomains: []
complexity: M
work_type: bugfix
---

> 复杂度：单子域 `models`、影响面约 InjectKV 路径 1～2 个文件 + 单测、无新配置/无跨仓，定为 **M**。ADP 并行本身在 `distributed` 关键词下，但缺陷在模型前向写 KV，不改通信。
> 来源：会话口述。与 `no-tapd-dsv4-adp-wo-a-assert-20260824`（启动断言 / SWA 野写 / Batch finish id）和 `no-tapd-eds-dp-count-then-token-20260908`（EDS 进组）分开，不 `--redo`、不并单。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）

次要动机：修好后 TP4+ADP2 开 DSpark 的 DP 负载实验才有意义（DP1 命中率不能再当分配器差）。不把本单做成 perf 或调度需求。

### B. 目标（goal）
**修 DeepSeek-V4 DSpark `InjectKV`：在 `attn_data_para_size > 1` 且两 DP 同一步都有 token 时，按与 `Dsv4Mqa::Forward` 相同的 `[dp_token_offset, dp_token_offset + dp_total)` 切 hidden/wkv，再与本 DP 的 `raw_out_loc` / RoPE `positions` zip 写入 DSpark SWA。ADP=1、以及 `mtp_step_num=0` 关掉 DSpark 的行为保持不变。不改 EDS/Batch 进组，不改 rank0 采样与 world broadcast。**

期望：V4 + DSpark（yaml `mtp_step_num` 覆盖 `dspark_block_size`，checkpoint 有 DSpark 模块）+ `TP4+ADP2` 时，ACCESS 按真实 `dp_idx` 归组后，**非 0 号 DP 的条均 `draft_hit_rate` 不再系统性比 DP0 低一个数量级**；两边条均 TPOT 不再因脏 KV 差 2～3 倍。  
实际：主 60 层 ADP 切片 + AllReduce 后，全 rank 上 residual 是正确的 `[DP0 行 | DP1 行]`；`PrepareOutLoc` 只扫本 DP；`InjectKV` 却用 `num_tokens = kv_buffer.shape[0]`（全 batch）从行 0 起写。DP0 `offset=0` 碰巧对齐，条均 hit ~0.45–0.56；DP1 把 DP0 的 K 写入自己的 DSpark cache，条均 hit ~0.02–0.13。下游 `kDSpark` Attention 切片是对的，读的是这份脏 cache；GPU0 对全 batch 采 draft，主模型核对时 DP1 几乎全拒。

现场依据：
- 现象摘要：投机接受率按 DP 不对称（结果错误，非 FATAL）。不是服务起不来。日志里 `DSpark config: block_size: 5` + `DSparkDecoder created`，**无** `MTP decoder created`。`expert_para_size: 1`。executor 上 rank0/rank2 的 `Draft hit rate:` 行内容相同，是全局拷贝，不能当 per-DP。
- 触发条件：DeepSeek-V4-Flash；`tensor_para_size=4` `attn_data_para_size=2`；`mtp_step_num: 5`（解析器覆盖 DSpark block size，与 MTP 互斥）。**两 DP 同时有 token 时必现**（`dp_token_offset != 0`）。ADP=1 或关 DSpark（`mtp_step_num=0`，ACCESS `draft_hit_rate=-1`）不现。DP0 抽空后 DP1 的 offset 变为 0，InjectKV 偶然对齐，故定长 EDS 尾段 DP1 条均可到 ~0.17，定长 batch 两边一直满则 DP1 ~0.02。
- 现场材料：本地日志根目录 `/Users/layli/Documents/Computer_project/eds_vs_batch性能分析实验数据/DP负载测试/`（`0907/{混合,定长}{eds,batch}`，`0908/eds混长_{64,500,500_mtp0}`）。归属：EDS 用 engine `OnEventAddRequest dp_idx`；Batch 用 `BalanceReqs | [ Group N add … req id:`。与 ACCESS `request_id` + `draft_hit_rate` / `tpot_ms` join。二进制 commit **[待定]**。
  - 0907 混合 eds：DP0 0.520 / 64ms vs DP1 0.041 / 176ms
  - 0907 混合 batch：DP0 0.482 / 86ms vs DP1 0.036 / 202ms（末条 ACCESS 仅差 4 秒：14:39:17 vs 14:39:21）
  - 0907 定长 eds：0.455 / 54ms vs 0.170 / 98ms
  - 0907 定长 batch：0.445 / 49ms vs 0.024 / 124ms
  - 0908 混长_64：0.543 / 26ms vs 0.126 / 51ms
  - 0908 混长_500：0.560 / 58ms vs 0.074 / 170ms
- 与已知模式的关系：`ai_docs` 写了 DSparkForward（pad noise、step-major logits、`ForwardHead`）和主 Attention ADP 切片，**未见**「InjectKV 必须按 `dp_token_offset` 切 hidden」。阶段 3 已修的 `Dsv4Mqa` idle/切片（`no-tapd-dsv4-adp-wo-a-assert-20260824`）解释了关 DSpark 后 occupancy 能齐、主网 decode 能对；本缺陷是 DSpark 专用写 KV 没走同一刀。阶段 2 的 SWA 基址惰性初始化是另一条 InjectKV 相关崩溃，已修，与本次「写对了池、写错了行」不是同一 bug。调度进组（EDS count-then-token / Batch `BalanceReqs`）已排除：enqueue 人数均时 hit 仍按 DP 塌。

排除项（不要在 design 里再当根因）：
- GPU util / 两路 executor `CommonModel Forward, time cost` / 最后一条 ACCESS 时间接近（TP AllReduce 锁步 + batch 往轻的 DP 补位）。
- `enable_full_shared_expert` 清其他 DP residual（本实验未开 EP，`expert_para_size: 1`）。
- 「DP1 组自己采 5 个 token、GPU0 只盖章」：draft 在 `rank_==0` topk 后 broadcast；若 DP1 的 DSpark hidden 正确，GPU0 也可以采对。
- 到达奇偶当 DP、`decode_tok/decode_req≈5.5` 当接受率（那是 draft 长度）。

修复范围（澄清默认，design 可收窄）：
- 范围内：`DeepSeekV4DSparkLayer::InjectKV` / `InjectKVForward`（必要时 capture 仍保持全 batch，只在 inject 时切）。`num_tokens = dp_total`；hidden/wkv 从 `dp_token_offset` 起；loc 与 positions **已经是本 DP，不要再偏一次**。`dp_total==0` 的 idle rank 跳过 inject，避免对空 loc 按全 batch 长度写。ADP=1 时 offset=0 且 `dp_total==T`，应与现网字节级等价。
- 范围外：不改 `PrepareOutLoc` 改成全 batch；不改 EDS/Batch/`attn_dp_group_id` sticky；不改 `Sampler::SelectTopkTokens` 的 rank0 + NCCL broadcast；不改主 60 层 `Dsv4Mqa`；不把本单做成 EDS vs Batch 性能报告。

验收默认：
1. 单测或最小 kernel 级用例锁住「全 batch hidden + 仅本 DP loc」时必须带 offset 切片（现网 `deepseek_v4_dspark_test` 为 ADP=1，盖不住本 bug）。具体夹具由 design 定。
2. `TP4+ADP2` 开 DSpark 复跑与 0907/0908 同口径的 ACCESS×`dp_idx`：两 DP 条均 hit **同量级**（不再出现 DP1 系统性 ~0.04 vs DP0 ~0.50）。精确阈值 [待定]，以同负载关 DSpark 无此不对称、以及 ADP=1 开 DSpark 为回归对照。
3. `mtp_step_num=0` 与 `ADP=1` 回归：起服 + 短请求；不引入新 Xid / 断言。
