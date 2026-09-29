---
spec_version: "1"
spec_type: change
id: "no-tapd-eds-lookahead-join-guard-20260921"
status: draft
subdomain: scheduler
cross_subdomains: []
complexity: M
work_type: perf
---

> 复杂度：单子域 `scheduler`，闸加在本 DP 的准入上；定为 **M**。不改 lookahead 组批/发射，不改 Batch，不把多 DP 拆成独立步。
> 来源：会话口述。用户确认：无 TAPD；`work_type=perf`；子域 `scheduler`。施工叠在已合入的 lookahead（`5a09d4ae`，MR !2067）上。2026-09-23 用 DP=1 / ADP=2 的 0.7 发压补充指标。

### A. 工作类型（work_type）【必填，先于目标】
`perf` — 性能优化（吞吐/时延/资源，默认不改对外语义）
（次要动机：lookahead 开口后「大块挤进已成形的小 prefill 计划」把未出首字的尾巴 TTFT 打高。不关 lookahead，不整格冻结。）

### B. 目标（goal）
压 EDS **同一 DP、未发射 planning** 上「已经有 prefill 的计划被后来更大的 prefill 块改写」的 TTFT。空拍第一次组批、大拍吃 leftover、decode 同拍 8K、跨 DP 放行都保持。

- **实际**：`M=1` lookahead 在 GPU 在途时仍改写下一格。24684 最后 108 已进 plan 后，10034 的 8K 因 `108+8192=8300<12288` 挤进同一未发射格，一拍约 546ms（空机 108 约 40ms），TTFT 2185 vs Batch 1678。Batch 下一轮 `running_reqs` 已有人则整格返回，挡住这一绑；回包后的 decode 拍仍放 8K。空拍第一次调度时，长请求最后一小块和 8K 若都还在等待队列里，Batch 与 EDS 都会绑在一起，本单不拆。
- **期望**：只挡 **这次 `Schedule()` 开头本 DP 已经有 prefill** 时，后来更大的 prefill 块。空拍同轮扫队仍混。新块更小或相当仍可 join。拍里只有 decode 时新 8K 仍可 join。别的 DP 不因本 DP 的小 prefill 被拒。不关 lookahead，不整格冻结，不把多 DP 拆出发射。
- **指标**：正例对齐 24684/10034「小尾巴不被后来满 8K 绑走」。不另定相对 Batch 的 P99 硬阈值。
  - 2026-09-23，DP=1、压力 0.7，各一轮。输入 6498 token，输出被 `--ignore_eos` 拉到约 514 token。EDS / Batch：平均延迟 3.373 s / 3.466 s（-2.67%），P99 延迟 15.204 s / 15.214 s（-0.06%），平均 TTFT 0.463 s / 0.480 s（-3.62%），中位 TTFT 0.328 s / 0.345 s（-4.89%），P99 TTFT 1.882 s / 1.890 s（-0.42%），平均 TPOT 5.68 ms / 5.82 ms（-2.41%），P99 TPOT 27.70 ms / 27.43 ms（+0.98%）。1% 以内当噪声。站得住的是平均延迟、平均和中位 TTFT、平均 TPOT，EDS 好约 2%–5%。P99 TTFT 差 8 ms，对齐。
  - 同档 ADP=2：平均和中位 TTFT 也好约 3%–4%，P99 TTFT 为 2.491 s 对 2.237 s，多 254 ms。换成 DP=1 后这条尾巴消失。254 ms 来自两个 DP 被收进同一次 `ScheduleOutput`（发射路径本单不改），不是本 DP 上拒掉更大 prefill 造成的。
- **范围外**：关 lookahead；`running_reqs.size()>0` 式冻整格；空拍第一次把最后一小块和 8K 拆开；decode-only 拒 8K；跨 DP 拒绝；把多 DP 拆成独立的一步；改 Batch / executor / `max_step` / per-dp 配额。

**结论：只挡本 DP 未发射格被后来者用更大 prefill 改写；同轮空拍混合、小进大、decode 同拍 8K、跨 DP 保持。多 DP 同一步的 P99 尾巴不在本单。**
