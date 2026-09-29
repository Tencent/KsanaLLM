# pd-v2-pp — Review 报告

> Source: TAPD 1070131059137245487 | Subdomain: distributed | Complexity: XL
> Date: 2026-09-14 18:35

## 0. Summary Card【必读】

- review_mode: **verify_informed** + **--reconcile**（SR-1 本轮闭环）
- model: **opus**（claude-opus-5）—— `meta.yaml.models.review` 一致
- 基于 `2-coding-snapshot.md` revision 8 + `3-verify-report.md` **revision 8**（compile=**pass 428 次真实构建**，unit=**pass 579/0**，integration=**not_run**）
- 评审对象：工作区 4 个未提交 csrc 改动（`HEAD=5717b7b9+dirty`，A10-1..A10-7）；`4471d651`/`9e120ea5` 已由 `20260914-1548-verify_informed.md` 覆盖，本轮不重复。
- **Findings：P0=0 / P1=0 / P2=0**
- **Spec Reconciliation：minor=0（SR-1 本轮执行闭环）/ major=0**
- ✅ **上轮所有 P1/P2 全部关闭**：
  - FIX-A9R-1（P1）：T19/T20 两例首跑 `[ OK ]`，非恒真性核对通过 → **CLOSED**
  - FIX-A9R-2（P2，A10-2）：`has_state_to_send || p.swa_broken` 落地，编译 + 邻域回归绿，第四条静默路径封堵 → **CLOSED**（无独立断言面，按设计）
  - FIX-A9R-3（P2，A10-3）：`VectorHeadTailStr` 边界正确（≤16 委托 `Vector2Str`；17 → head+elide+tail 索引无重叠无越界），共享 `Vector2Str` 未动（A10-3-static 证） → **CLOSED**
  - FIX-A9R-4（P2，A10-4）：`last_log_us.store(now_us)` 在无条件分支播种，`now_us` 上提两分支共用，31/31 零回归 → **CLOSED**
  - FIX-A9R-5（P2，A10-5）：`:667 ERR|` 运行日志实证，`:488/:534` 降级-不失败 WARNING 保留 → **CLOSED**
  - FIX-A9R-6（P2，A10-6）：区间重叠判定取代魔数 `< kSwaBaseVa`，T21 4/4 + T21-static 实质满足 → **CLOSED**
  - SR-2（A10-7）：T18 判据已换 master `aea19294` 逐 target 名集合对账，本轮验证 549+36−6=579 精确吻合 → **CLOSED**
  - SR-1（--reconcile）：`0-context-snapshot.md §D` 条 1 收窄 + 条 11 WARNING→ERROR，**本轮执行，见 §SR**
- ⚠️ **T17 仍 open**（A9-2 唯一端到端证据，infra 阻塞不变）：对端 29.226.50.79 sshd(9753) REFUSED、本机 ssh 客户端 OpenSSL 版本不匹配。不构成 finding，不消耗 verify_attempts；需人工恢复环境后跑 `pd-pp2-test`。

---

## A. 总览【必填】

- **Scope**：4 个未提交 csrc 文件（A10 工作区改动，`+279/−17`）。
  - `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp`：A10-2（`has_state_to_send || p.swa_broken`）/ A10-3（`VectorHeadTailStr` + 3 处调用）/ A10-5（WARNING→ERROR）
  - `csrc/executor/inflight_resource.cpp`：A10-4（`now_us` 上提 + 无条件分支播种 `last_log_us`）
  - `csrc/pd_v2/prefill/pd_v2_kv_dispatcher_split_fuse_fake_test.cpp`：A10-1（+197 行：T19/T20 + `ScopedSwaWindowConfig` + helpers）
  - `csrc/pd_v2/prefill/pd_v2_kv_dispatcher_topology_test.cpp`：A10-6（区间重叠断言 + 注释改写）
- **覆盖维度**：正确性（边界/失败路径）、可观测性（日志级别与体量）、测试有效性（非恒真性/耦合）、`0-context-snapshot.md §D` 约束逐条核对、L1/L1′/L2/L3 规范一致性。
- **未覆盖**：性能/吞吐（无热路径新增分配）、跨机行为（integration not_run）。

---

## C. P1 应改项

**（无）** — 上轮 P1-1 `d_begin > 0` 零覆盖已由 A10-1 关闭（T19/T20 通过，非恒真）。

---

## D. P2 建议项

**（无）** — 上轮 P2-1..P2-5 全部由 A10-2..A10-6 关闭，本轮 diff 无新发现。

一点纯观察（不计 finding，不影响判据）：

- `VectorHeadTailStr` 头段末尾输出 `", "` 后紧接 `"...(N total)"`，形如 `(0, 1, ..., 7, ...(17 total), 9, ..., 16)`。分隔符一致，可读，不需改动；此处仅记录格式以供未来维护者参考。
- A10-2 `has_state_to_send || p.swa_broken`：注释已说明"清空后仍算持有待发状态"，与 A9-6 在 gate 之后的独立 `swa_broken` 检查互斥覆盖两条层区间情形，逻辑自洽。仍无独立断言面（双故障叠加组合）；`ai-design` 可在后续轮次按需补 §B，不在本轮。

---

## E. 需求完整度【必填】

### E.1 `1-change-plan.md §B-A10` 改动点覆盖：**7/7 已关闭**

| 项 | 要求 | 判定 |
|---|---|---|
| A10-1 | `d_begin > 0` 两例单测（T19/T20） | ✅ PASS，非恒真，verify 行为证据 |
| A10-2 | `has_state_to_send \|\| p.swa_broken` | ✅ 编译 + 邻域 43 例全绿；无独立断言面（按设计） |
| A10-3 | `VectorHeadTailStr` 头/尾各 8，不改共享 `Vector2Str` | ✅ 边界正确；A10-3-static 证共享工具未动 |
| A10-4 | `now_us` 上提，无条件分支播种 `last_log_us` | ✅ 31/31 T22 |
| A10-5 | 层区间 gate WARNING→ERROR | ✅ `:667 ERR|` 运行日志实证 |
| A10-6 | T15(a) 区间重叠断言 | ✅ T21 4/4 + T21-static 实质满足 |
| A10-7 | manifest T18 判据换 master 基线 | ✅ 549+36−6=579 精确吻合（注：manifest 聚合子项 +35/−5 vs 实际 +36/−6 为已知文档笔误，总数正确，非 spec_drift，见 verify §B.4） |

### E.2 `0-clarification.md §E/§F` 业务规则 vs 实现

A10-1..A10-7 无 wire/IPC/msgpack/格式变更，§E/§F 约束不受影响，沿用上轮 E.2 结论（MATCH）。

### E.3 `0-context-snapshot.md §D` 约束清单逐条核对（11 条）

| # | 约束 | A10 后状态 |
|---|---|---|
| 1 | 范围红线（PP 不干涉 prefix cache） | A10 零 prefix-cache 触碰 ✅；§D 条文收窄见 §SR |
| 2 | PP=1/standalone 行为不变 | A10 无路由/调度逻辑变化 ✅ |
| 3 | 唯一寻址公式 | A10 未动 ✅ |
| 4 | `node_layer_num` 三路来源 | A10 未动 ✅ |
| 5 | 每请求一条 PrefillComplete；任一节点失败 ⇒ kFailed | A10-2 A10-5 新增失败源，正确接入 `any_failed` → `dispatch_failed=true` ✅ |
| 6 | 完成聚合 req_id + expected + 超时兜底 | A10 未动 ✅ |
| 7 | ScheduleOutput 序列化对称 | A10 未动 ✅ |
| 8 | element_size 交叉校验不静默 | A10 未动 ✅ |
| 9 | 无 decode_targets 双路径；wire↔Lite 对称 | A10 未动 ✅ |
| 10 | SWA FA 全局索引配对；`missing>0 ⇒ any_failed`；ERROR 含 swa_cached/W/offsets | A10-3 体积有界 ✅；逻辑未动 ✅ |
| 11 | 层切分不匹配日志 + `any_failed`；三源可区分 | A10-5 将层区间 gate 提升为 ERROR，三源同级别、文案可区分 ✅；§D 条文改写见 §SR |

---

## SC. Spec Check Report【必填】

```markdown
## Spec Check Report
- spec: 0-clarification.md ; 1-change-plan.md ; 0-context-snapshot.md ; 2-handoff-manifest.json
- spec_type: change + change-plan
- level_run: L1 + L1′ + L2 + L3
- result: PASS
- summary: A10-1..A10-7 全部关闭，compile=pass + unit 579/0（19/19）；SR-1 本轮 --reconcile 闭环；无新 P0/P1/P2；唯一剩余缺口是 T17（infra 阻塞，非代码问题）。

### Errors
（无）

### Warnings
- [R-TEST-MISSING / L3] T17 integration 仍未执行（infra：对端 sshd(9753) REFUSED + 本机 ssh 客户端 OpenSSL 版本不匹配）。A9-2 端到端证据、A10-2 `swa_broken` 真机行为观测面均缺失。非代码 bug，不计 finding，不消耗 verify_attempts；需人工恢复环境后跑 `pd-pp2-test`。

### Passed
- [R-TEST-PASS / L3] A10-1 T19/T20 行为证据充分（非恒真：D 块 0 为零 + D 块 1/2 独特填充字节双向排除两类伪通过）。
- [R-TEST-PASS / L3] A10-4 T22 31/31；A10-6 T21 4/4 + T21-static；compile=pass 428 次真实构建；T18 549+36−6=579 逐名对账无主增减。
- [R-DIFF-MATCH / L2] §B-A10 7/7 落地，4 文件 +279/−17，零设计外加码。
- [R-DIFF-MATCH / L2] A10-2 `swa_broken` 加入 `has_state_to_send` 正确；A9-6 在 gate 之后的独立 `swa_broken` 检查未动（两条覆盖互斥层区间情形）。
- [R-DIFF-MATCH / L2] A10-3 `VectorHeadTailStr` 文件局部（匿名 namespace），共享 `Vector2Str` 逐字节未动（A10-3-static）；边界：≤16 委托，≥17 head+elide+tail，无重叠无越界。
- [R-DIFF-MATCH / L2] A10-5 只改层区间 gate 那一条；`:488/:534` 降级-不失败 WARNING 保留，符合设计。
- [R-DIFF-MATCH / L2] A10-6 区间重叠 `overlaps = w.target_va < swa_lo + kSwaBlockSize && swa_lo < w.target_va + w.length` 正确；`kSwaBaseVa` 注释同步改写，不再声称依赖地址序。
- [R-PLAN-* / L1′] §B-A10 7 条每条有文件:行+判据；SR-1 --reconcile 本轮执行；无遗留 `stale=true` 计划项。
- [R-STRUCT-* / L1] `0-context-snapshot.md §D` 条 1 / 条 11 经 --reconcile 收窄，两处口径暂态不一致均闭环。
```

---

## SR. Spec Reconciliation【必填】

### SR-1 [minor] → **本轮闭环** — `0-context-snapshot.md §D` 条 1 收窄 + 条 11 WARNING→ERROR

**执行内容**：

**条 1（范围红线判据收窄）**：原文把 "`csrc/cache_manager/` 与 prefix 匹配路径无本需求改动" 作为判据，与 rev5 FIX-3 引入 degraded-slot 停靠位（`gdn_block_layout.h` `+1` 格，所有按 slot 下标寻址的 state buffer 同步加宽）字面冲突。实现合理（§D 末条自身要求的直接后果，不是 prefix cache 侵入）；表述过强。

修订为可判定的窄判据：
- `git diff <base> HEAD -- 'csrc/cache_manager/prefix_cache*' 'csrc/cache_manager/*cache_manager*'` 为空（prefix cache 路径无本需求改动）
- `cache_layout/` 下仅允许 degraded-slot 容量对齐（`GetStateSlotPoolCapacity`）类改动，且必须与 `CompressorSlotResource::Init` 使用同一 helper

**条 11（层区间 gate 日志级别）**：原文写 `KLLM_LOG_WARNING` + `any_failed`；A10-5 已改为 `KLLM_LOG_ERROR`，与另两条同后果 `any_failed` 源（`missing>0` / `swa_broken`）级别统一。§D 措辞同步改为 ERROR。

**已执行**：编辑 `0-context-snapshot.md §D` — 见下方落地文件记录。

---

## 待修复清单

**（无 open 项）**

所有上轮 finding（FIX-A9R-1..6 / SR-1 / SR-2）全部关闭。

剩余阻塞：T17（infra，`test_infra_issue`，非代码）。

---

## 附：本轮不计 finding 但须随 MR 声明的已接受风险（沿用）

1. **A9-1 撤回 clamp ⇒ master 既有过量准入回归**：`max_pp_batch_num == 1` 时高并发下 `ReserveCompressorSlot` 会真实失败/停靠 degraded slot。用户 2026-09-14 明确另开 MR，MR 描述须显式写明。
2. **P/D 必须成对部署与回滚**：A9-2 行为语义不兼容，单侧升级会覆写共享 KV。
3. **T17 通过前不得声称 SWA/compressor 跨 stage 路径已验证**（含 A10-1 的两个单测）。
4. **memory `pd-v2-pp-swa-rebase` 中 KLLM_PD_KVCHK 证据已失效**（全量传输 → 部分传输）。
