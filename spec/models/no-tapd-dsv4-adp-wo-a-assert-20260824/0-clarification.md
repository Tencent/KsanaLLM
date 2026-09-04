---
spec_version: "1"
spec_type: change
id: "no-tapd-dsv4-adp-wo-a-assert-20260824"
status: draft
subdomain: models
cross_subdomains: [scheduler]
complexity: L
work_type: bugfix
---

阶段 1～3 按加载/MQA 单子域曾标 **M**。阶段 4 修 Batch 合并（`scheduler`）且崩溃面在 V4 compressor（`models`），跨 2 子域改为 **L**。仍同一条口述需求、同一个 MR，不另开目录。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）

次要动机：修好后才能继续 DeepSeek-V4-Flash 上 ADP 档的 EDS vs Batch 性能实验。不把本单做成 perf 需求。阶段 4 正是该实验在 Batch 侧踩到的后续缺陷，合入同一 MR。

### B. 目标（goal）
**修 DeepSeek-V4 在 `attn_data_para_size > 1` 时从启动到持续压测的 ADP 路径：阶段 1～3 打通启动与短推理正确性；阶段 4 修 Batch 调度丢掉非 0 号 DP 的 `finish_req_ids`，避免 compressor slot 泄漏把 serving 打死。ADP=1 与 EDS 路径行为保持不变。**

期望：`tensor_para_size=4` 且 `attn_data_para_size=2`（`attn_tp=2`）时，V4-Flash 权重加载成功，服务可起来并返回短请求。  
实际（三阶段）：
- 阶段 1（已修复）：四个 executor rank 在 PostProcess 反量化 `attn.wo_a` 后断言退出，进程被 Killed。
- 阶段 2（**已修复并验收通过**，2026-08-24 19:51）：根因为 SWA/tail 基址惰性初始化 × DSpark InjectKV 不经 PrepareMqa。修复 = `MqaSharedAttentionMeta::ResolveSwaBasePointers` 启动时主动解析（`ExecutorRuntime::Initialize` 注入）+ `InitSwaBasePointersIfNeeded` 兜底显式报错。验证：单测 5/5（含 `deepseek_v4_dspark_test`）；TP4+ADP2 开 DSpark 起服务，4 executor 均打印 `Resolved MQA SWA pool base at startup`，warmup 完整跑完（`19:51:37 End to do warmup run`），dmesg 无新 Xid。
- 调度器变量已排除（2026-08-24 16:3x 对照）：`deepseek-v4-flash-0731-default.yaml`（batch 调度）一轮"TP4DP2MTP5 全部正常"的实验**无效**——该 yaml 写的是 `setting.globals:`（带 s），解析器只读 `setting.global.*`（`schedule_config_parser.cpp:165`，默认 ADP=1），engine 日志证实实际为 `attention data parallel: 1`。附带收获：DSpark×ADP1 正常 → DSpark 路径本身健康，crash 严格需要 ADP>1（group 1 存在）。EDS vs batch 不再是变量。
- 阶段 3（**已修复并验收通过**，2026-08-25）：B-0 插桩四轮数据实锤根因 = idle rank（`dp_tokens==0`）把输入 x 当 attention 输出送进 wo_a/wo_b，且该 GEMM 链在 idle 卡上同输入产出随机结果（残留状态读取），随机垃圾经每层全 TP 组 all-reduce 污染全体 hidden、随机翻转 argmax。修复 = `Dsv4Mqa::Forward` 按 `attn_dp_group_offsets_` 切本组 token 段 + idle rank 归约 buffer 清零跳过 + wo_b 输出写入组内行偏移视图（对齐 V3 MLA）。验收：TP4+ADP2 关 DSpark 8/8、开 DSpark 8/8 全部答对，无新 Xid。对照实验（2026-08-24 16:1x，`1+1等于几`，temperature=0，连发 6 条）：输出严格按 2/1/2/1/2/1 交替——请求轮流落到两个 DP 组，**group 0 恒正确、group 1 恒错误**。
- 阶段 4（**已修复并验收通过**，2026-08-28 15:06）：阶段 1～3 之后开打 Batch ADP≥2 压测。**只有 Batch 炸，EDS 同模型同 ADP 不炸**。服务先大量 `POST /generate 200 OK`，随后 `CompressorSlotResource: free_slot pool exhausted (in-flight=128)`；客户端报 `TransferEncodingError`（进程已 abort）。伽利略 OTLP 与本崩溃无关。V4 compressor 按 `req_id` 租 GPU 状态行，`ProcessScheduleOutput` 只对下发 SO 里的 `finish_req_ids`/`recompute_req_ids` 做 `Free`。两条洞：① `MergeScheduleInfoForWorkers` 写死拷 `[0]`，DP1 写在 `[1]`，`ResetDataForWorkers()` 把源数据清掉——非 0 号 DP 的 finish id 全部静默丢弃，约一半请求 100% 漏槽。EDS 不走该合并，按 `finish_req_ids[dp_idx] = stopped_req_ids` 写，故不漏，这就是「只有 Batch 炸」的主因。② 槽池按 `max_batch_size` 定容（`slot_pool_capacity_ = max_batch_size * max_pp_batch_num`，无 DP 因子），但持有槽的请求集合比一步 batch 大：split-fuse 续块请求停在 `waiting_queue`（`continuous_batching.cpp:910` 是 `it++`），槽必须跨块保留却不占 batch 名额；而 `ProcessDecodingQueue` 先于 `ProcessWaitingQueue` 执行，decode 吃满 128 时续块请求被挤出本轮，Alloc 需要第 129 个槽。
  - 修 ① 后（2026-08-28 11:33 实测）：`running=128` 满载下 `waiting` 从 368 降到 244，124 次周转全过，证明系统性漏槽已消；随后仍崩一次，`in-flight=128` 与 `running_req_num=128` 是两个不同集合（后者不含续块请求），差的那一个即洞 ②。
  - 数据集 `requests_300-32k_filtered.csv` × `split_fuse_token_num: 8192` → 分块必然发生，洞 ② 前置条件成立。
  - 修 ② 后（2026-08-28 验收，两轮 `benchmark_throughput.py --prompt_num 500 --repeat_num_iters 4 --concurrency 1 --mode async --max_new_tokens 512 --ignore_eos`）：`TP4+ADP2`（14:15:12 起服，崩溃复现配置）与 `TP4+ADP1`（14:36:01 起服，纯 TP）均跑完，无 `free_slot pool exhausted`。洞 ② 与 ADP 无关（槽池容量无 DP 因子），故纯 TP 一轮同样是有效验证而非仅回归；洞 ① 在 ADP=1 时是空操作（`outputs.size()==1`，铺平单元素外层 vector 即等于拷 `[0]`），只由 ADP=2 那轮 + 单测覆盖。
    - 注（洞 ② 回退后重读，见下）：这两轮跑的是**含洞 ② 预留量**的二进制，而该预留量随后被证伪回退。它们能证明的是「修 ① 之后压测不再崩」——洞 ② 的预留量在这个负载下从未成为约束（`max_batch_size=128`、长度混杂），故这两轮对回退后的代码同样有效。
  - 二进制来源已核（避免重演 08-24 那种「测了个没生效的配置」）：`build/lib/libtorch_serving.so` mtime 14:10:03，晚于全部改动源文件（最晚 `continuous_batching.h` 12:24:49）；`nm -C` 查到 `T ksana_llm::ContinuousBatchingStrategy::GetSplitFuseHoldingReqNum() const`（该符号随洞 ② 回退已不再存在，此处仅作当时「二进制确实含改动」的证据留档）；进程 `/proc/<pid>/maps` 加载的 .so 同为 14:10。ADP 档位逐轮由 `inference_supervisor.cpp:57` 的 `Get tensor parallel: 4 attention data parallel: N` 确认，非靠 yaml 推断。
  - **该构建开了 gcov 插桩**（`nm` 有 `__gcov0.`/`__gcov_.`；`cmake/base.cmake:12` 对测试 target 加 `-fno-access-control -g -O0`）。调度器是纯 CPU 路径，插桩开销会盖掉预留名额那不到 1% 的影响，故本轮**不产出吞吐结论**，性能对照需另用关闭 gcov 的 release 构建。
  - **洞 ② 的修法已回退**（2026-08-28 17:0x，昆仑芯 CI `KsanaLLM + 昆仑芯正确性测试` 证伪）：预留量与准入处的 `step_batch_size.Increase(1)` 对**同一个**续块请求重复计数——续块请求既留在 `waiting_queue`（`continuous_batching.cpp:910` 是 `it++`）被预留量数到，又在准入时被 `Increase(1)` 数一次。`BatchSchedulerTest.SplitFuseWithoutPrefixCacheTest` 与 `SplitFusePressTest` 双双卡死至 60s 上限（`after_exe_num=0`，即 `CheckRequestsAfterExecution` 从未被调用）。该 fixture `max_batch_size=8`（`batch_scheduler_test.h:102`），10 条请求输入 17~60 token 而 `split_fuse_token_num=16`，故**每条都必然切块**：首轮 8 个名额全被填成续块请求，次轮 `split_fuse_holding_req_num_=8` 而 `decoding_queue` 为空使 `step_batch_size = 0 + 0 + 8`，闸门 `step_batch_size < dp_max_batch_size_` 即 `8 < 8` 恒假——**连续块请求自己也进不来**，永远拿不到下一块、永不释放，构成永久死锁。容器压测漏掉它是因为那边 `max_batch_size=128`、prompt 长度混杂且到达错开，一轮内不可能让整个 batch 同时都是续块请求。已删除 `GetSplitFuseHoldingReqNum`、两处预留、新增的第三个 `Barrier` 及对应单测，`CheckRunningQueueStepTokens` 与 `ProcessWaitingQueue` 的 `step_batch_size` 恢复到改动前**字节一致**。洞 ① 的修复完整保留——它才是那个每完成一个非 0 号 DP 请求就永久漏一个槽的单调泄漏。
  - **回退后崩溃立刻复现，证明洞 ② 的预留量在生产负载下是必需的**（2026-08-28 17:59:55，`free_slot pool exhausted (in-flight=128)`，四个 executor 同时报）。二进制来源已核死：`nm -C build/lib/libtorch_serving.so | grep GetSplitFuseHoldingReqNum` **无任何输出**（符号已随回退消失），`.so` mtime `17:32:01` 早于崩溃时刻，故这是**带着回退的二进制**复现，不是旧二进制的假象。三段对照因此闭合：洞①单修 → 崩（11:33）；洞①+洞②（重复计数版） → 500×4 两轮全过（14:15 / 14:36）；洞①+洞②回退 → 崩（17:59）。原先"洞②只是防假想问题"的判断错误。
  - **最终修法 = count-once**（2026-08-28 18:0x）：预留量保留（修超售），但准入处取 `holds_batch_slot = !req->kv_cache_blocks.empty()`，持槽请求 (a) **绕过** batch 上限闸门、(b) 准入时**不** `Increase(1)`、(c) 分配失败时**不** `Decrease(1)`（`:960` 的回滚原本无条件减 1，会把预留量减穿）。三者缺一不可：缺 (a) 则预留量顶满时续块请求把自己挡在门外（即上一条的死锁）；缺 (b) 则同一请求计两次而虚占名额；缺 (c) 则计数器减穿。`token` / `logits` / `block` 三个上限对持槽请求照旧生效——它确实要进本步 forward，那几个上限约束的是 buffer 尺寸而非资源池名额。
    - 上界仍成立：共享计数器 = decode 准入数 + k + 新准入数，而实际 batch = decode 准入数 + 持槽准入数 + 新准入数，且持槽准入数 ≤ k，故计数器恒 ≥ 实际 batch，是安全方向的**上估**；闸门保证计数器 ≤ `max_batch_size`，因此实际 batch 与持槽请求总数都不超池容量。
    - 推进性成立：持槽请求不受 batch 上限阻挡，必然能拿到下一块并最终转入 `decoding_queue`（此时 k 减 1、`decoding_queue` 加 1，总数不变），故 k 单调可降，不存在死锁。

现场依据：
- 现象摘要：`std::runtime_error`，`Assertion failed: o_local_groups * o_lora_rank != wo_a shape[0]`，路径 `csrc/models/deepseek_v4/deepseek_v4_weight_loader.cpp:950`（部署树为 `/usr/local/app/KsanaLLM/...:950`）。四卡各报一次后服务退出。启动日志里的 `You are using a model of type deepseek_v4 to instantiate a model of type deepseek_v3` 为 HuggingFace 提示，不是本断言原因。
- 触发条件：DeepSeek-V4-Flash；`CUDA_VISIBLE_DEVICES=4,5,6,7`（4 张 H20）；`serving_server.py --config_file .../deepseek-v4-flash-0731-eds.yaml --port 8088`。在 YAML 被引擎读到 `attn_data_para_size=2` 后 **必现**。`ADP=1`（`attn_tp==TP`）可启动。同机 DeepSeek-V2-Lite `TP2+ADP2` 可启动（V3 loader 按 `attn_tp` 切 Attention）。`TP8+ADP2` 按同一公式也会在本断言失败（切按 TP、验按 attn_tp）。
- 现场材料：启动命令与四段相同断言原文（会话口述）。服务器二进制 commit **[待定]**。日志目录曾出现 `/usr/local/trpc/log/ksana_log/`（与本地 eds 的 `ksana_log_eds` 不一致，以实际 `setting.log.log_dir` 为准）。配置坑：解析器只读 `setting.global.*`；`setting.globals` 或重复写 `attn_data_para_size: 1` 会让 ADP 静默为 1，那种「能起来」不能当本 bug 复现。
- 与已知模式的关系：阶段 1～3 见下。阶段 4：`ai_docs` `5`/`5.1` 写清 InflightResource 按 `finish_req_ids` 先 Free 再 Alloc；`4` 只写 `MergeScheduleInfoForWorkers`「多路合成一路」，**未见**「per-DP 写 `[attn_dp_group_id]`、合并拷 `[0]`」的约定或排查条。与阶段 1～3 的 group-1 不对称同类（ADP>1 才爆），但是调度合并漏通知，不是 MQA/权重。
- 阶段 2 现象（2026-08-24 下午三轮 serving 实测，断言修复部署后）：TP4+ADP2 与 TP8+ADP2 均必现，规律完全一致——
  - 崩溃的**永远是 `attn_dp_group_id=1` 的 rank**（TP4ADP2: rank2,3 → GPU b6/bb；TP8+ADP2: rank4-7 → GPU 84/9c/b6/bb）；group 0 从不崩（被 watchdog SIGTERM 带走）。
  - `dmesg` 三次均为 `Xid 31, MMU Fault, FAULT_PDE ACCESS_TYPE_VIRT_WRITE`，fault 地址恒为 **`0x637000`**（小地址 = 「偏移量被当指针用」形态）；控制台最后为 `deep_gemm::DGException: CUDA_ERROR_ILLEGAL_ADDRESS`（DeepGEMM 只是 context 中毒后第一个同步点，非肇事 kernel）。
  - 关键不对称：group-0 executor 日志在 warmup 首个 batch 打印 `deepseek_v4_mqa_builder:86 init MQA SWA pool base_ptr=...`；**group-1 executor 从未打印**。
  - 机制推断（代码对照）：`InitSwaBasePointersIfNeeded`（`deepseek_v4_mqa_builder.cpp:54`）惰性初始化，只有本 rank 的 dp 组有请求进入 `PrepareMqa` 才把 `layer_swa_kv_cache_ptr_tensor` 中的层偏移加上本机 SWA 池基址；`dp_reqs` 按组过滤（`attention_meta_creator.cpp:79,86`），warmup 期间 group-1 的 `dp_reqs` 为空 → `PrepareMqaFlash/Paged` 在 `:363/:406` 提前 return → group-1 的 SWA 指针表保持**原始偏移量**；随后某个不经该空检查但仍写 KV 的路径（最大嫌疑：**DSpark InjectKV**，fused paged-store 写 KV、全 rank 参与；次嫌疑：non-contiguous SWA pre/post-copy 路径 `dsv4_mqa.cpp:269` 取 `dp_reqs[0]->swa_block_base_addr`）在 group-1 rank 上以 `nullptr + 0x637000` 野写。
  - TP4+ADP1 回归通过（已实测：启动 + 32K/64K 输入 × 16 prompt 推理正常），佐证 bug 只在 ADP>1 的 group≥1 路径。

修复范围（澄清默认，design 可收窄/放宽）：
- 范围内（阶段 1，已完成）：V4 Attention 主投影（`wo_a`/`wq_b`/`wo_b`，已确认三张同改）按 `attn_tp` 切，片号 `dev_rank % attn_tp`，与 PostProcess / `o_local_groups` 一致。
- 范围内（阶段 2，已完成）：消掉 group≥1 rank 上 SWA KV 指针未初始化即被使用的时序 bug。
- 范围内（阶段 3，已完成）：`Dsv4Mqa::Forward` ADP token 段 + idle 零贡献，对齐 V3 MLA。
- 范围内（阶段 4）：(1) `MergeScheduleInfoForWorkers` 按 `attn_dp_idx` 拷 `finish_req_ids`/`recompute_req_ids`（与 `SyncStopRequest` 的 `attn_dp_group_id` 对齐），并在入队时给 `attn_dp_group_id` 打戳、`SyncStopRequest` 无条件记 finish id（waiting 队列的续块请求也可能占着槽）。不改 `SyncStopRequest` 写入语义、不改 EDS、不扩 slot 池。
  - (2) split-fuse 续块请求占住 batch 名额，使「持有槽的请求数 ≤ 槽池容量」重新成立：按 `!kv_cache_blocks.empty()` 数出 `waiting_queue` 里的续块请求，整轮取一次快照，种进 `step_batch_size` 共享计数器（跨 DP 汇总后再消费名额）；并按 **count-once** 保证每个持槽请求恰好计一次——准入时持槽请求绕过 batch 上限闸门、不 `Increase`、失败时不 `Decrease`。（曾于 17:0x 因重复计数导致单测死锁而整体回退，17:59 崩溃复现后改为 count-once 重新纳入范围，详见阶段 4 现场依据。）
- 范围外：不改 EDS 分配策略、不改 DeepEP、不改 V2/V3 loader、不把本单做成 EDS vs Batch 性能对比报告、不把 `setting.globals` 别名当成必修。阶段 1～3 曾写「不改调度」——**阶段 4 废止该条**，允许改合并函数与 batch 名额记账。
  - 已放弃的方案（2026-08-28 回退）：「running 被摘空后仍 merge + 有 id 时下发空 SO」。它治的是波尾 id 搭不上 SO 的假想问题，需要 executor 侧为空 batch 开专门分支，且实测反而更早崩；洞 ② 定位后不再需要。

验收默认：
1. ~~`TP4+ADP1` 回归：仍能启动。~~（已通过：启动 + 32K/64K × 16 prompt 推理正常）
2. `TP4+ADP2`：不再出现 `:950` 断言（已过）；warmup 不再出现 Xid 31（关 DSpark 时已过，开 DSpark 待修）；至少 1 条短请求返回**且两个 DP 组输出都正确**（当前 group 1 确定性算错，待修）。
3. `TP8+ADP2`：warmup 不再出现 Xid 31；服务可启动。
4. 单测覆盖 `wo_a` 在 `attn_tp != TP` 时的切片尺寸（已落地）。
5. 阶段 4（**除 TP8+ADP2 外均已通过**，2026-08-28）：
   - ~~`MergeScheduleInfoForWorkers` ADP=2 时 DP1 写在 `[1]` 的 id 出现在 `merged[1]`；ADP=1 仍拷 `[0]`。~~（已过：`schedule_output_process_test.MergeScheduleInfoForWorkers.FlattensNestedFinishIdsPerDp`）
   - ~~续块请求预留量判据；`split_fuse_token_num=0` 时恒为 0、行为不变。~~（已过：`continuous_batching_test.ContinuousBatchingTest.GetSplitFuseHoldingReqNumTest`）
   - ~~（count-once 的真正闸门）`BatchSchedulerTest.SplitFuseWithoutPrefixCacheTest` 与 `BatchSchedulerTest.SplitFusePressTest` 通过。~~（**已过**，2026-08-28 18:11：分别 2939 ms / 207 ms 通过，对比重复计数版的卡死至 60s 上限。二进制来源已核：`nm -C build/lib/libtorch_serving.so` 查到 `T ...GetSplitFuseHoldingReqNum() const`。）教训留档：上面那条单测只锁计数函数的算术，锁不住「预留量参与准入后调度仍能推进」，对死锁完全失明；只有这两条端到端用例能捕获。凡改动引入「参与准入决策的新量」，闸门必须是端到端推进型测试。
   - ~~`TP4+ADP2` 500×4 压测复跑，确认 `free_slot pool exhausted` 不再出现（17:59 那次是回退态复现，count-once 后需重验）。~~（**已过**，2026-08-28 18:3x：500 prompt × 4 轮全部跑完，无 `free_slot pool exhausted`。对照 17:59 回退态那次是第 0 轮跑完、第 1 轮约 1 分钟即崩，本轮四轮全过，故为有效复验。）
   - ~~`TP4+ADP2` Batch 跑 `requests_300-32k_filtered.csv` 500 条 × 4 轮不再出现 `free_slot pool exhausted`。~~（已过，见阶段 4 现场依据）
   - ~~`TP4+ADP1` 纯 TP 回归。~~（已过；洞 ② 与 ADP 无关，此轮为有效验证）
   - **待跑**：`TP8+ADP2` 同数据集 500 条。
   - ~~EDS 无回归。~~（**免测，按代码判定**：`MergeScheduleInfoForWorkers` 全仓唯一调用点是 `batch_scheduler.cpp:432`，EDS 在 `event_driven_schedule_processor.cpp:1125` 自行写 `finish_req_ids[dp_idx] = stopped_req_ids`；另两处改动都在 `ContinuousBatchingStrategy` 内，EDS 不用该策略。）
6. 阶段 4 附带风险（已排查，非 V4 专属）：`SyncStopRequest` 改为无条件记 finish id 后，从未跑过的请求 id 也会进 `finish_req_ids`，影响所有走 Batch 调度的模型。四个消费者均为按 id 的幂等清理，无位置索引依赖：`CompressorSlotResource::Free`（不在表即 return，`inflight_resource.cpp:62` 注明幂等）、`ExecutorRuntime::UpdateCachedRequests` 的 `EraseRequest`、`model_driver.cpp:365` 的 `req_ids_cache.erase`、`model_runner.cpp:518` 的 `evict_ids_host`（按 id 逐出，且仅 `ENABLE_KUNLUN` 编译；顺序敏感的 `cur_req_ids_host` 来自未改动的 `executor_running_reqs`）。~~**待跑**：非 V4 模型（如 V2-Lite）走 Batch 调度的一轮冒烟，用于兜底。~~（**已通过**，2026-08-28 16:0x：V2-Lite `deepseek-v2-lite-bactch.yaml` TP+Batch，端口 8089，正常请求服务存活；随后并发 8 条约 1.5 万字长输入 × `--max-time 3` 强制断连，人为制造 waiting 态 abort——8 条全部 Exit 28 断开后服务立即正常应答短请求，waiting_q 从 130 逐步消化至 40+ 无卡死；全日志 `free_slot pool exhausted` = 0、`Assertion failed` = 0，仅出现 block 打满时的设计内 PREEMPT 抢占 WARN。`Stopped req_id=` 未见输出系 `KLLM_LOG_SCHEDULER` 级别低于当前日志级别所致，非 stop 未发生。至此阶段 4 附带风险兜底完成，可合入。）
