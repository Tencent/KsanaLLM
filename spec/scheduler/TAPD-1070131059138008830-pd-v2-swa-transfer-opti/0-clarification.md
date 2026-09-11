---
spec_version: "1"
spec_type: change
id: "1070131059138008830"
status: draft
subdomain: scheduler
cross_subdomains: [distributed, cache_manager]
complexity: L
work_type: perf
---

# 需求澄清 — PD 分离优化 SWA block 传输

> 补录说明：本需求在 dev-workflow 流程发布前已完成开发（分支 `pdv2_dsv4_swa_transfer_opti`，基线
> `95e52c5adc1dd4f97153c0d` 之后 7 个 commit）。本文档按 perf 模板（§A/§B）事后补录，内容提炼自
> TAPD 单（含总体思路/关键设计/BUG 修复记录/改动清单），非交互澄清产物。

### A. 工作类型（work_type）

`perf` — 性能优化（传输量/带宽，默认不改对外语义）。

（次要动机：落地过程中修复两个伴生缺陷——BUG-1 engine→executor 跨进程 IPC 漏传命中块数字段、
BUG-2 SWA 尾部配对错位导致 decode 乱码；均已包含在本次 diff 内，记录于 TAPD §4。）

### B. 目标（goal）

优化对象：DSv4 PD 分离（FA / SWA / compressor state 跨节点 RDMA 传输）中 Decode 侧的 KV 传输量。
现状两个问题：① Decode 对启用 SWA/compressor 的模型强制不复用 prefix cache（check_token_num=0），
每次全量传 KV；② SWA 按整请求块数全量传输，而 decode 滑窗实际只需最近 sliding_window_size
（DSv4=128 token，至多 W=2 块）对应的尾部 SWA KV，其余为无效传输。

目标：① Decode 开启 prefix cache 对齐查询自查命中，Prefill 只回传未命中 block；② SWA 传输收敛到
理论下限（至多 W=2 块，部分场景 1 块）；③ 保证 SWA 状态与 FA block 绑定关系正确，不引入脏命中乱码；
④ prefix cache / direct cache 两条路径均兼容，`enable_auto_prefix_cache` 可自由开关。**核心结论：把
「Decode 需要哪些 SWA block」在 Decode 派发前一次性收敛（裁剪尾部 ≤W 块 + 释放解绑其余块），并以
FA 全局索引语义让 Prefill 精确配对写入。**

范围边界：不改调度路由策略、不改 cache manager 分配计数口径（Prefill/Decode 分配侧差异见 TAPD §9
遗留说明，本次在传输层通过索引匹配解耦，不在本需求内统一）。
