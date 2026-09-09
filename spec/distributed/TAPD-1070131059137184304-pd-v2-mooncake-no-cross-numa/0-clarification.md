---
spec_version: "1"
spec_type: change
id: "1070131059137184304"
status: draft
subdomain: distributed
cross_subdomains: []
complexity: M
work_type: bugfix
---

> TAPD：[fix: 让 pd_v2 Mooncake 通讯不跨 NUMA](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059137184304)  
> 按「单子域 / 3 个文件 / 纠正已有错误行为」定为 M。`work_type=bugfix` 已与用户确认。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）

次要动机：顺带顶上 Mooncake 集成侧已提交社区的若干并发/脏数据 FIX，以及 `mlx5` 缺链导致的 dlopen 失败；主类型仍是 bugfix。

### B. 目标（goal）

Mooncake TENT 默认走多路径以均衡传输，过程中会出现跨 NUMA 的 RDMA。社区用 `numa_penalties`（如 `[1.0, 5.0, 100000.0]`）只降低跨 NUMA 概率并保留跨 NUMA 作容错，**不能杜绝**。在腾讯自研 H20 上，RDMA 一旦跨 NUMA，会触发 AMD 硬件问题导致**整机宕机**。

**期望**：pd_v2 Mooncake 路径上 RDMA 不跨 NUMA（硬限制，对应社区新增 `strict_local_numa: true`）。  
**实际**：仅靠权重，测试中仍会跨 NUMA 并频繁宕机。  
**本次范围（KsanaLLM 侧，社区 MR 尚未合入）**：临时 pin 个人 FIX 提交顶上社区补丁；本仓去掉已并入该提交的本地 `cmake/patches` 应用循环；`HostStagePool` 把 stage 页 `mbind` 到 NUMA0（失败只影响跨 NUMA 性能，不挡启动）；`pd_v2_connector_mooncake` 补链 `mlx5`，相关单测补链 `numa`。社区主分支合入后切回官方 ref，不在本单承诺。

**在 pd_v2 Mooncake TENT 路径上硬限制 RDMA 不跨 NUMA，并用临时 FIX pin 避免 H20 测试宕机。**

现场依据：
- 现象摘要：H20 + pd_v2 Mooncake TENT 多路径时 RDMA 跨 NUMA → 整机宕机（AMD 硬件问题）。无仓库内 FATAL/堆栈原文；TAPD 描述附图未拉取进本文。
- 触发条件：pd_v2 Mooncake TENT；腾讯自研 H20；社区默认 `numa_penalties` 未开硬限制。复现频率：测试过程中频繁宕机（TAPD 原文）。
- 现场材料：TAPD `#1070131059137184304` 描述；社区 MR [Mooncake#3468](https://github.com/kvcache-ai/Mooncake/pull/3468)（跨 NUMA 硬限制）、[#3470](https://github.com/kvcache-ai/Mooncake/pull/3470)（并发 meta 无锁读写）、[#3475](https://github.com/kvcache-ai/Mooncake/pull/3475)（链接失败读脏数据）、[#3476](https://github.com/kvcache-ai/Mooncake/pull/3476)（跨设备读写异常）。本仓对应提交 `84eeba4fc`（分支 `mr_cross_numa_mooncake`），pin `PD_V2_MOONCAKE_REF=6957e760a150fd07944be983b2ff1564c688903a`。具体 Venus/任务实例号、宕机前后日志：[待定]。TAPD 评论为空。
- 与已知模式的关系：`ai_docs` 未见「RDMA 跨 NUMA 导致宕机 / `strict_local_numa`」同类条目。wiki 只把 `HostStagePool` 记为 prefill 侧控制面暂存槽位池；NUMA 仅出现在编译绑核（`numactl --membind=0`），与本故障不是同一模式。
