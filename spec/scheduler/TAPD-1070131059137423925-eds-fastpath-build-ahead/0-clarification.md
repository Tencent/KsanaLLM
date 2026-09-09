---
spec_version: "1"
spec_type: change
id: "1070131059137423925"
status: ready
subdomain: scheduler
cross_subdomains:
  - cache_manager
  - distributed
  - models
complexity: XL
work_type: feature
---

# EDS Executor Build-Ahead 与非分桶流水线调度

### A. 工作类型（work_type）

`feature` — 给执行器增加可配置的 build-ahead（下文称 **BA**），并重整事件驱动调度器的流水线调度与采样 token 回传。

### 术语与记号

只保留阅读正文时反复出现的记号。其余一律写中文或全称。

| 记号 | 含义 |
|---|---|
| **BA** | Executor build-ahead：本拍 GPU Forward 还没结束时，提前准备下一拍的 CPU 元数据 |
| **PP / `P`** | 流水线并行。`P` = 实际 stage 数 = pipeline `world_size`。P=4 就是 4 张卡串成一条流水线 |
| **`M`** | `max_pp_batch_num`：引擎侧允许同时在途的调度快照个数，**不是** GPU 上 ModelInput 的块数 |

开关只有开/关，没有「深度 > 1」的多级 BA。关 BA 时默认 `M=P`，开 BA 时默认 `M=P+1`。YAML 里显式写了 `max_pp_batch_num` 则以显式值为准。

### B. 目标（goal）

现有流水线已经能异步形成调度计划，但 ModelInput 准备和采样 token 回填仍可能挡在 GPU Forward 的热路径上。旧的流水线分桶还会把请求钉死在某个 batch 里，split-fuse 和不同长度的请求无法按真实可运行状态跨拍组合。

本需求只拆三个量：

1. `P`：实际流水线 stage 数。
2. 一个 bool（是否开 BA）决定默认 `M=P` 还是 `M=P+1`。
3. 请求默认从全局队列按「这一拍是否真的可跑」来选，不再预先分桶。

执行器在不改本拍请求集合的前提下，提前形成下一拍的调度快照和 ModelInput。`P=1` 用本卡上的 token 环回传；`P>1` 只用主机侧的紧凑 token 交接。流水线 hidden 仍走 NCCL。

**把 CPU 元数据准备和采样 token 往返移出 GPU 有效计算热路径，同时保留原调度语义和 hidden 的 NCCL 通道。**

### C. 非目标（non_goals）

- 不把 BA 做成可扩展的整数深度（没有「提前两拍、三拍」）。
- 不新增流水线 device 通信协议；hidden 继续走 NCCL。
- **不交付 NVSHMEM / device put+signal 的 token 通路**（收益不稳定）。`scheduler_des.py` 里的 `nvshmem_*` 是历史仿真，不是交付物。
- 不放开多 token 预测、并行 token 预测、xgrammar、flexible cache、Prefill-Decode 分离与 BA 叠加。
- 不删除旧分桶实现（保留为灰度回归开关）。
- 不提供一次跑完全矩阵的总脚本。

### D. 影响面（impact_surface）

- 配置与启动门控：`csrc/configure/schedule_config_parser.*`、`csrc/runtime/fast_path_controller.*`、`examples/ksana_llm.yaml`。
- EDS 调度与请求状态：`csrc/batch_scheduler/event_driven_scheduler/`、`csrc/runtime/infer_request.*`、`csrc/runtime/schedule_output.*`。
- KV 生命周期：`csrc/cache_manager/` 及前缀缓存的 merge/recycle。
- 执行器与采样：`csrc/executor/model_runner*`、`model_executor.*`、`model_sampler.*`、`csrc/samplers/sampler.*`。
- 流水线时序：`csrc/executor/model_runner*`、`csrc/runtime/hidden_unit_buffer_pool.*`、采样 token 的进程间交接。
- 模型：`csrc/models/qwen3_moe/qwen3_moe_weight_loader.cpp`。
- 验证：LongBench 泊松到达矩阵。

### 流水线时序（先读这一节再看不变量）

#### 为什么要拆 `P` / `M` / ModelInput

旧实现把「几张卡」「几个在途计划」「几块 GPU 输入缓冲」揉成同一个数。结果是：要么请求被钉在分桶里，要么为了提前准备 ModelInput 就把 NCCL recv 也提前发出去。

- `P`：物理 stage。P=4 就是 4 张卡串成一条流水线。
- `M`：引擎侧允许同时飞着的调度快照个数，用来把流水线填满。关 BA 默认 `M=P`，开 BA 默认 `M=P+1`。YAML 显式 `max_pp_batch_num` 会覆盖自动值。
- ModelInput：执行器上的 GPU 双缓冲，**固定 2 块**，不随 `P`/`M` 增加。两块就够「本拍 Forward」和「下一拍把输入搬上 GPU」重叠；再加槽会线性吃显存。

开 BA 与旧分桶启动互斥。开了分桶就关掉 BA，`M` 打回 `P`。旧分桶内部的 `kMaxPipelineDepth=2` 只约束「关 BA + 显式分桶」那条回归路径，进不了 BA。

#### 一拍在执行器上的顺序

```
预处理：  收调度快照 → 建 ModelInput（开 BA 时可与上一拍 Forward 重叠）
         → 只入队 hidden recv 的元数据和等待器，不真正发起 NCCL recv
执行：    打开 hidden recv 门
            中间 stage：先等上一拍 send(N) 完成，再放行本拍 recv
            末 stage：先同步主计算流；若上一拍产出了 token 再等发布
          → 准备 BA 用的 token（P=1 等本卡 token 环 / P>1 等主机侧交接）
          → Forward
          → 中间 stage：释放 buffer 时挂上「发送完成」等待器，发送线程 ncclSend 并同步后通知
          → 末 stage：启动采样（必须先等上一拍后处理把采样缓冲腾出来）
后处理：  完成采样 → 把结果写入 generated_tokens
          → 若本拍产出了 token 则发布紧凑交接
          → 通知采样缓冲空闲，放行下一拍采样
```

**为什么 recv 不能在预处理就发出去：** NCCL 同一个 communicator 上操作按先进先出排队。中间 stage 若先 `recv(N+1)` 再 `send(N)`，后发的发送会被先发的接收堵住，P=4 比 P=2 更容易爆。从 `7a1893da` 起，中间 stage 在放行 recv(N+1) 之前，会等待 send(N) 的 `SendData` 完成（含发送流同步），不只是执行线程走到了下一拍。

**为什么下一拍采样一定要等上一拍后处理结束：** 采样缓冲是单份飞行的；开 BA 时占位 token 回填读的是上一拍已经写入的 `generated_tokens`，不是引擎调度那一刻的空字段。

#### 短例子

**P=1 且开 BA。** 一张卡，`M=2`，两个 ModelInput 槽。step 10 还在 Forward 时，预处理已经用另一个槽填好 step 11 的 ModelInput。token 走本卡环：step 10 采样后写入环，step 11 Forward 前按请求号把占位 token 换成真实 token。没有 NCCL hidden。

**P=2 且开 BA，一次 decode。** 卡 0 是首 stage，卡 1 是末 stage。`M=3`。

1. 引擎先发出第 n 份调度快照（真实 token 已知），再发出第 n+1 份（decode 末位是占位 token `-1`，依赖第 n 份）。
2. 末 stage 做完 Forward 和采样后发出紧凑 token，引擎按 `schedule_id` 送给首 stage。
3. 首 stage 执行第 n+1 份快照时，等到这枚 token 再 Forward。
4. 末 stage 下一拍的 hidden recv：先同步主计算流；因为上一拍产出了 token，再等发布。中间的 split-fuse chunk 不产出 token，只同步计算流，不等一个不存在的发布。

**P=4 的中间 stage（卡 1 或卡 2）。** 既要收上一卡的 hidden，又要发给下一卡。合法顺序是 `recv(N) → 计算 → send(N)`，然后才允许 `recv(N+1)`。实现：执行第 N 拍结束释放 buffer 时带上「发送完成」等待器；发送线程做完 `ncclSend` 并同步后通知；执行第 N+1 拍时先等这个等待器，再放行 recv。P=2 没有中间卡，测过 P=2 不能证明 P=4。

**结束步。** 若正在飞的那一步马上碰到 `max_new_tokens` / `max_token_len`，不要再 BA 一步去等它的 token。已经发出去的依赖步：结束步只要采出了 token（含结束符）就必须发布，引擎在删除调度快照前冲刷尚未取走的 token。

### E. 行为不变量（invariants）

- `M` 是在途调度快照槽位。未写 `max_pp_batch_num` 时，关 BA 得 `M=P`、开 BA 得 `M=P+1`；显式值覆盖。ModelInput 不跟 `M` 走。
- 默认不按 `multi_batch_id` 固定请求；该字段只是物理执行槽位。仅 `pp_multibatch_wb_strategy.enable=true` 走旧分桶。
- 分桶默认关，与 `enable_executor_build_ahead=true` 互斥：冲突则关掉 BA，进程继续，分桶生效。不是启动失败。
- split-fuse 中间 chunk 每个逻辑步都可以前进。decode 间隔 ≥ `P`。关 BA 必须等上一拍生成结果消费完；开 BA 可在结果未回、`generated_tokens` 仍空、在途不足 2 时，用源 `schedule_id` 的占位 token 再发出下一拍。
- 开 BA 时不得再发出依赖「即将结束之在途请求」的 decode：`generated_num + inflight_count >= max_new_tokens` 或触及 `max_token_len` 则跳过。
- 开 BA 不改变同一拍选出的真实请求集合。结束符可能在下一拍已经发出之后才返回：收尾路径仍须发布已采样 token 并冲刷待交接数据，首 stage 不得在等 token 上永久阻塞。
- `P=1` 走本卡 token 环；`P>1` 只走主机侧紧凑交接。没有 NVSHMEM 主路径，也没有「关掉 NVSHMEM 之后的主机回退」。hidden 仍是 NCCL。
- 任意 `P` 按 stage 角色工作，禁止 `P==2` 特判。首 stage 等精确 token；中间 stage 必须 `recv(N)→send(N)→recv(N+1)`，且 `recv(N+1)` 必须在 send(N) 的 NCCL 发送完成之后才发出。这条「先发完再收下一拍」对 **EDS 的中间 stage 一律生效**（包括关 BA 时的全局队列连续 chunk），不要求打开 BA；默认调度器保持原行为。末 stage 的 hidden recv 先同步主计算流，仅当上一拍产出 token 时再等发布。下一拍采样另外等后处理结束。
- 未填写 `max_pp_batch_num` 时，不得把 YAML 缺键当成「已显式配置」。只有 EDS 才自动推导 `M=P` / `P+1`；非 EDS 保持历史默认 `1`。
- 采样 token、调度快照、hidden 用 `schedule_id` 精确关联；乱序回流不得写错槽位或写错请求。
- 前缀缓存里仍在用的全量 / 滑窗 KV 块，在对应在途请求结束前不得回收；页边界上新分配的 block id 必须能被后续占位输入看到。
- Qwen3 MoE 只有单机或末 stage 加载 `lm_head`。
- 关闭 BA 或启动门控失败必须回到原路径，不得留下占位 token、额外的 NCCL recv 或悬挂的在途请求。

### F. 功能分支（functional_branches）

- B1：P=1，开 BA，token 走本卡环。
- B2：P=1，关 BA；与 master 基线分别测 rps=1/2/3。
- B3：P>1，开 BA；ModelInput 可提前准备，token 走主机侧交接。
- B4：P>1，关 BA + 默认全局队列。
- B5：P>1，关 BA + 显式打开旧分桶（灰度回归）。
- B6：master 基线；独立工作区编译，不混动态库。
- B7：单请求、混合 prefill/decode、split-fuse、不同长度、泊松突发、乱序回传。

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: 配置解析与启动门控覆盖 `P=1/2/4`、BA 开/关、分桶开/关
  expect: 未显式配置时 `M` 为 `P` 或 `P+1`，显式 `max_pp_batch_num` 覆盖；分桶与 BA 同时开时关掉 BA、进程继续、分桶生效；P>1 不写死为 2
  covers: E1/E2/E7、B1-B5
  check_type: unit
- id: T02
  scenario: EDS 单请求与泊松到达，混合 split-fuse/decode，注入乱序生成回传
  expect: 无提前分桶、无重复/丢失；分块可逐步推进；decode 间隔 ≥ P；物理槽位无覆盖
  covers: E2/E4/E8、B7
  check_type: unit
- id: T03
  scenario: P=1 LongBench ≥384 请求，三组配置，rps=1/2/3
  expect: 全部成功；token/结束语义一致；记录首 token 时延、每输出 token 时延的 mean/P50/P90/P99 与吞吐
  covers: B1/B2/B6
  check_type: manual
- id: T04
  scenario: P=2 LongBench ≥384，四组配置，rps=2/4/6
  expect: 无 warmup 死锁、core dump、非法访存、空 Forward；完整性能汇总
  covers: B3-B6
  check_type: manual
- id: T05
  scenario: P=4 LongBench ≥384，四组配置，rps=4/8/12
  expect: 中间 stage 的 NCCL 顺序正确，无未匹配的 recv、死锁或槽位复用
  covers: E7/E8、B3-B6
  check_type: manual
- id: T06
  scenario: 前缀缓存 / 滑窗 KV 页边界、结束/重计算/中止与延迟回收
  expect: block id 正确；无 use-after-free、泄漏或重复回收
  covers: E9/E11
  check_type: unit
- id: T07
  scenario: Qwen3 MoE 在 P=1/2/4 加载
  expect: 单机或末 stage 有 `lm_head`，非末 stage 无重复 `lm_head`，可 warmup
  covers: E10
  check_type: unit

### H. 资源/硬件约束（resource_constraints）

- 目标 SM90a；P=1/2/4 分别要 1/2/4 张空闲 GPU。
- 同一时刻只跑一个 case。
- 模型 Qwen3-30B-A3B FP8，split-fuse=256，LongBench ≥384，`max_new_tokens=128`；同一组泊松间隔按每秒请求数缩放，用 workload hash 复现。
- master 与开发分支分别编译、分别加载 `build/lib`；结果目录记录 commit、配置、GPU、日志、hash。

### I. 回退方案（rollback）

- 运行时关掉 `enable_executor_build_ahead`；若写过 `max_pp_batch_num` 一并去掉，回到自动 `M=P`。
- 只回退新的流水线调度时：关 BA，显式 `pp_multibatch_wb_strategy.enable=true`（灰度回归到旧分桶）。
- 代码按提交逆序：EDS 调度与交接顺序（`14e7d905`）→ 结束步 / 发送完成等待 → P>1 主机侧交接 → Qwen3 MoE → 非分桶调度 → P=1 BA。

### J. 风险备注（risk_notes）

- 主机侧 token 往返可能吃掉部分 BA 收益；「能跑」不等于性能达标。不以 NVSHMEM 作对照。本轮无硬性 P99 / 吞吐门槛，矩阵只提供对照。
- P=4 中间 stage 若 `recv(N+1)` 早于 `send(N)` 会造成队头阻塞；P=2 通过不能代替 P=4。实现用等待器把 recv 推迟到发送完成之后。人工矩阵里开发分支 P=4 的 BA / 全局队列均跑完 512 请求；master 在 rps=4 的 warmup 挂住，符合旧路径故障。发送和接收仍是既有双线程共用一个 communicator。
- 知识库曾有「EDS 固定分桶」「BA 仅 PP=1」的旧描述，已按本需求更新；旧段落不要当现行行为。
- 编码环境无完整 CUDA 编译；编译 / 单测 / 集成必须在 GPU 容器留真实结果。本轮远端 unit 与人工全量矩阵均已通过。

### K. 需要人确认的点

- [x] [BLOCK] `P` 是任意实际流水线 stage 数，不能限定为 PP=2。→ 用户已确认
- [x] [BLOCK] 旧分桶默认关，与 BA 冲突；分桶保留为灰度回归开关。→ 用户已确认
- [x] [BLOCK] 回归矩阵 P=1/2/4、指定每秒请求数、LongBench 泊松、每组 ≥384。→ 用户已确认
- [x] [?] 旧产物全部放弃，从 revision 1 起。→ 用户已确认
- [x] [?] 测试按编译/启动/单 case 压测/停止拆分。→ 用户已确认
- [x] [?] NVSHMEM token 通路因收益不稳定删除；P>1 只验收主机侧交接。→ 用户已确认
