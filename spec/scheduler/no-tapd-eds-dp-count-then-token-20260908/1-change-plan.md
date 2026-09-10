### A. 问题分析与方案总述【必填】
- 问题分析：
  1. `BasicWorkloadBalancer::AddInferRequests`（`basic_workload_balancer.cpp:26`）在 `dp_num_>1` 时只累加各 DP 跨 PP 的 `preprocessing_reqs`/`prefilling_reqs`/`decoding_reqs` **条数**，按到达序把新请求分给最少条数组，平局用 `next_dp_idx_` 的 round-robin。新请求与在途请求的剩余 token 均不进入比较。
  2. `OnEventAddRequest`（`event_driven_schedule_processor.cpp:857`）在调用 balancer **之前**对每条请求执行 `ResetPrefillingTokens()`（把 `kv_cached_token_num` 置 0，**不写** `forwarding_tokens`）。因此新请求进组时 `forwarding_tokens` 通常为空，Batch waiting 口径会落到 `input_tokens.size()`。
  3. 同一 `requests` 向量在 balancer 返回后立刻交给 `PpBatchDistributor::DistributeRequests`。若在 `AddInferRequests` 里 **原地** `stable_sort` 该向量，PP 分批顺序会被带偏，等于在未改 PP 代码的情况下改变 PP 行为。
  4. `GetDpSchedulingOrderAndQuota` 与进组共用 `next_dp_idx_`；进组结果变化可能改 RR 起点，但该函数按 `running_step_token_num` 排序，负载互异时配额顺序不变。现有 `MultiDpAssignAndQuotaFollowLoadBalance` 的 quota 段负载为 6/2/4，互异，可只改进组期望。
- 方案总体思路：只改 `AddInferRequests` 函数体。在 cpp 匿名命名空间提供 `RemainingTokens`（Batch waiting 打标）。先扫在途得到 `dp_req_loads` 与 `dp_token_loads`，再对 **非空指针副本** `stable_sort`（token 降序）后逐条按「最少条数 → 最少 token 和 → RR」写入 `attn_dp_group_id`；**不重排调用方 `requests`**。不改配额/准入/Batch/ModelPerf/PP。

### B. 代码定位【必填】
- `csrc/batch_scheduler/event_driven_scheduler/workload_balance/basic_workload_balancer.cpp` — 重写 `AddInferRequests`；新增匿名命名空间 `RemainingTokens(const InferRequest&)`：`forwarding_tokens.size()>0` 则 `size - kv_cached_token_num`，否则 `input_tokens.size() - kv_cached_token_num`，结果 `<=0` 则返回 `1`。`dp_num_==1` / `requests.empty()` 保持现短路。`dp_num_>1` 时：
  1. 对每个 `dp_idx`、每个 PP `bid`：条数累加三队列 `size()`；token 累加三队列中非空请求的 `RemainingTokens`（`preprocessing_reqs` 为 `unordered_map`，遍历 `second`）。
  2. 收集 `requests` 中非空指针到局部 `vector`，`std::stable_sort` 按 `RemainingTokens` 降序；**禁止** `sort`/`stable_sort` 作用在入参 `requests` 上。
  3. 逐条选组：`count` 更小优先；`count` 相同则 `dp_token_loads` 更小优先；再相同则 `get_rr_distance` 更小优先。写入 `attn_dp_group_id` 后 `dp_req_loads[best]++`、`dp_token_loads[best]+=RemainingTokens(*req)`、`next_dp_idx_=(best+1)%dp_num_`。
  4. `GetDpSchedulingOrderAndQuota` / `IsRequestAcceptable` / `RecordInflightBatch` 字节级不改。
- `csrc/batch_scheduler/event_driven_scheduler/workload_balance/basic_workload_balancer.h` — **默认不改**公开接口；`RemainingTokens` 放 cpp，不进头文件。
- `csrc/batch_scheduler/event_driven_scheduler/workload_balance/basic_workload_balancer_test.cpp` — 映射 §E；`CreateInferRequest` 的 `planning_query_len` 即默认剩余 token（`input_tokens` 长度、`forwarding_tokens` 空）。T06 在创建后改 `forwarding_tokens`/`kv_cached_token_num`。T07 把 `MultiDpAssignAndQuotaFollowLoadBalance` 进组期望改为 `1,2,1,0`，quota 六条断言保持。

### C. 调用链影响【必填】
- `WorkloadBalancerInterface::AddInferRequests` — 生产调用方仅 `EventDrivenScheduleProcessor::OnEventAddRequest`（`event_driven_schedule_processor.cpp:877`）；其后 `PpBatchDistributor::DistributeRequests`（约 888）读已写好的 `attn_dp_group_id`，**依赖入参向量顺序不变**。
- 测试调用方：`basic_workload_balancer_test.cpp:67,109`；processor 测试里的 fake balancer（`event_driven_schedule_processor_test.cpp:192`）不走 `BasicWorkloadBalancer`，无需改。
- `ModelPerfWorkloadBalancer::AddInferRequests`（`model_perf_workload_balancer.cpp:12`）透传组号，**不改**。
- `ContinuousBatchingBackend` 只调 `GetDpSchedulingOrderAndQuota` / `IsRequestAcceptable`，进组算法不经过它。

### E. 测试要点【必填】
| # | 测试点（通过/不通过） | 类型 | 映射 / 目标 |
|---|------|------|-------------|
| E1 | `dp_num=1` 时不同长度请求全部 `attn_dp_group_id==0` | unit | T01 → 已有 `SingleDpBatchAssembleRespectsBatchLimits` 进组段，保持 |
| E2 | `dp_num=2`、在途空、本批两条等长 → 分到两个不同 DP | unit | T02 → 新增 `MultiDpEqualLengthSplitAcrossGroups` |
| E3 | `dp_num=2`、在途空、本批 token=32000 与 300（到达序短在前）→ 仍分到两个不同 DP（降序后先分长请求） | unit | T03 → 新增 `MultiDpMixedLengthPrefersLongerFirstAcrossGroups` |
| E4 | `dp_num=2`、DP0 已有 1 条大 token 在途、DP1 条数 0；本批一条短请求 → `attn_dp_group_id==1` | unit | T04 → 新增 `MultiDpCountImbalanceIgnoresTokenWhenCountsDiffer` |
| E5 | `dp_num=2`、两侧条数均为 1，DP0 在途剩余 token 大于 DP1；本批一条长请求 → 进入 DP1 | unit | T05 → 新增 `MultiDpTiedCountPicksMinInflightTokens` |
| E6 | 请求 `forwarding_tokens.size() < kv_cached_token_num`（剩余 ≤0）时按 1 参与排序/累加，可与另一条 token=1 的请求在空集群上按 RR 拆开 | unit | T06 → 新增 `MultiDpNonPositiveRemainingTokensCountAsOne` |
| E7 | `MultiDpAssignAndQuotaFollowLoadBalance`：进组期望 `incoming[0..3] → 1,2,1,0`；quota `dp_idx` 顺序 `1,2,0` ×2 及 small=2/large=4 **保持原断言** | unit | T07 → 修改既有用例 |
| E8 | `AddInferRequests` 后调用方 `requests` 下标顺序与调用前一致（短请求仍在 `[0]`） | unit | 本阶段补充；可并入 T03 对 `incoming[0]->req_id` 仍为短请求的断言 |

### G. 风险待办【必填】
- `next_dp_idx_` 被进组与 `GetDpSchedulingOrderAndQuota` 共用：若后续有测试在 **负载打平** 的 `PlanningBatch` 上紧接着查配额顺序，进组改动会改 RR 起点；本需求不改配额函数，T07 因负载互异不受影响。
- 在途 decode 的 `RemainingTokens`（size−cached）通常远小于未完成 prefill；条数并列时新长 prefill 会偏向 decode 更「轻」的 DP。这是口径，不是 occupancy 重平衡。
- wiki（`ai_docs/code_wiki/4. 批量调度与动态Batching.md`）仍写 EDS「负载感知」；实现不得据此抄 `BalanceReqsAlgo` 的 `workloads*total_tokens/n`。文档更新留给 reflect。

### Env 执行环境提示【必填】
- 本次改动能否在编码环境内做语法/类型级自检？**能做语法/类型审查**；`basic_workload_balancer_test` 是进程内 gtest、不依赖 GPU。完整编译跑测需要已配置的 CMake `build/`（`cpp_test(basic_workload_balancer_test …)` 在 `csrc/batch_scheduler/CMakeLists.txt:54`）。若编码环境无构建树，go 阶段不得声称已编译通过（F4）。
- 是否涉及需要容器内才能验证的行为？**单测不需要** GPU/外部服务。混长线上效果不在本需求自动化范围。
- 建议的验证范围（增量单测目标）：`basic_workload_balancer_test`（全文件，含 T01–T07/E8）。
- 是否预判需要集成测试：**否**；进组是纯 CPU 比较，不要求 EDS 集群冒烟作为合入门禁。
