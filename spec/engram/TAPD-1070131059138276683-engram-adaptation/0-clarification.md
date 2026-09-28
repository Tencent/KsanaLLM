---
spec_version: "1"
spec_type: change
id: "1070131059138276683"
status: draft
subdomain: main
cross_subdomains: []
complexity: M
work_type: feature
---

### A. 工作类型（work_type）
`feature` — 功能实现（新增 DeepSeek V4.1 Flash engram n-gram embedding 模块）

### B. 目标（goal）
当前 KsanaLLM 后端缺少 DeepSeek V4.1 Flash 的 engram 推理路径。engram 是一种基于哈希查找的多层 n-gram 嵌入技术，通过 ~203GB FP8 量化超大嵌入表做低延迟行查找，配合 warp-reduce gate 将结果融入 hidden-state 残差流（target layers: 1/14）。**接入后使 DeepSeek V4.1 Flash 的所有模型 layer 推理路径完整，不加载该模型的其余流程不受任何功能影响。**

### C. 非目标（non_goals）
- 不做完整 DeepSeek V4.1 模型适配（仅 engram 相关部分，共 8 个子模块）
- 不做 engram 在线训练/微调
- 不做 engram 的行剪枝或压缩
- 不做 embed_on_device 模式（当前仅 host gather 模式）
- 不做非 CUDA 后端的 engram 内核（仅 Nvidia GPU）

### D. 影响面（impact_surface）
| 层面 | 涉及文件/路径 |
|------|--------------|
| 新模型目录 | `csrc/models/deepseek_v4_1/`（config, parser, model, weight_loader） |
| 新模块目录 | `csrc/modules/engram/`（module, hash, meta, embedding_table） |
| 新 GPU 内核 | `csrc/layers/nvidia/engram_compute.cu`, `engram_gather.cu` |
| 新工具类 | `csrc/utils/safetensor_mmap.h` |
| 工厂注册 | `model_config_parser_factory.cpp`, `model_weight_loader_factory.cpp`, `model_instance.cpp`（各新增 `ARCH_DEEPSEEK_V4_1` 分支） |
| 配置解析 | `pytorch_config_parser.cpp`（展平 v4.1 的 `text_config`） |
| 模型架构表 | `model_arch.h`, `model_arch.cpp`（新增枚举值与双向映射） |
| 构建系统 | `csrc/models/CMakeLists.txt`, `csrc/modules/CMakeLists.txt`（新增 9 个测试目标 + gather 内核库链接） |
| 工具脚本 | `tools/gen_engram_meta.py`, `tools/verify_engram_allreduce.py` |

### E. 行为不变量（invariants）
- 非 DS V4.1 模型：engram 代码路径仅在 `model_type == "deepseek_v41"` 时触发，不移影响原有模型
- TP > 1：embedding 行分片 + NCCL AllReduce(SUM) 重建完整嵌入
- NCCL no-op 陷阱：TP > 1 且 ModelCommunicator 未设置（nullptr）时，AllReduceInPlace 返回 RET_RUNTIME_FAILED，禁止静默跳过
- Prefetch 重叠：gather 在 worker 线程执行，与 GPU decoder 层计算重叠，ApplyLayer 等待 gather 完成后通过事件 fence 到 compute stream
- 哈希一致性：C++ `ComputeHashIds` 输出与 Python `NgramHashState` 参考实现完全一致（XOR rolling hash + prime modulo + offset）
- FP8 反量化正确性：`e4m3_value * 2^(e8m0_byte - 127)`，block_size=32，结果在容差范围内与 Python 参考一致
- Gate 正确性：warp-reduced `h * q_weight * k_weight * key` + 带符号 sqrt sigmoid，与 Python 参考一致
- 无内存泄漏：所有 device 分配在生命周期内回收，`hash_caches_` 在 EndStep 中 clear，prefetch worker 异常通过 try-catch 捕获
- EndStep 幂等：连续两次调用不崩溃、不污染状态
- Step 隔离：连续两个完整 step（SubmitStep → ApplyLayer → EndStep）×2 结果独立，输入不串扰
- 错误传播：失败的 ApplyLayer 设置 step_error，阻止同 step 后续 ApplyLayer，但不楔死 step 循环（EndStep 仍可清理并开始新 step）
- compressed_tokens 重分配：历史 token 在主 token 之前写入，确保主 token 循环保存的 data() 指针不因 push_back 重分配而悬垂

### F. 功能分支（functional_branches）
```
Normal Path
├─ Init: 加载/生成 meta → 创建 hash_map → 启动 worker pool → 记录 tp_size
├─ AddLayer: 校验权重 shape（shape[0]==expected_rows, shape[1]==head_dim） → 注册 embedding table → 分配 per-layer gather buffers
├─ SubmitStep: token 压缩（Compress） → 哈希计算（ComputeHashIds） → 提交 gather 到 prefetch worker（异步）
├─ ApplyLayer: 等待 gather（prefetch_done.get + StreamWaitEvent） → 反量化（LaunchEngramDequant） → [TP>1: AllReduceInPlace] → wkv 投影 → gate 融合 → 写入 residual
└─ EndStep: 排空 prefetch → 清理 step_open/step_error/step_tokens → clear compressed_tokens/step_requests/hash_ids/hash_caches_

Error Paths
├─ Init: max_token_num=0 / layer_ids 为空 / meta 不覆盖 layer_ids / hidden_units=0 或 hc_mult<=0
├─ AddLayer: Init 前调用 / step 开着时调用 / 重复注册 layer_idx / embed_weight shape 不匹配 / embed_scale shape 不匹配 / q_weight/k_weight shape 不匹配
├─ SubmitStep: Init 前 / 无 layer / 上一步未关闭 / CUDA graph 捕获中 / token_ids 为 null / total_tokens > max_token_num
├─ ApplyLayer: step 未开 / step_error 已置 / layer_idx 不存在 / residual shape 不匹配 / hash_ids 为空
└─ AllReduceInPlace: model_comm 为 nullptr 且 tp_size>1

Destructor Path
├─ prefetch_done 有效 → wait_for(5s) + 告警（防 worker 写已释放内存）
├─ workers->Stop()
└─ [tp_size>1] EventDestroy(ar_ready_event_)
```

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: 非 DSV4.1 模型加载时不触发 engram 路径
  expect: 工厂不创建 DeepSeekV41Model 实例，原有模型正常工作
  covers: 非 DS V4.1 模型不变
  check_type: unit

- id: T02
  scenario: Init 参数校验（max_token_num=0, layer_ids 为空, 元数据不匹配, hidden_units=0）
  expect: 返回 RET_INVALID_ARGUMENT 或 RET_MODEL_INVALID
  covers: Init 错误路径
  check_type: unit

- id: T03
  scenario: AddLayer 参数校验（未 Init, step 开着, 重复注册, shape 不匹配）
  expect: 返回 RET_INVALID_ARGUMENT
  covers: AddLayer 错误路径
  check_type: unit

- id: T04
  scenario: SubmitStep 参数校验（未 Init, 无 layer, step 未关闭, token 超限, null token buffer, 图捕获中）
  expect: 返回 RET_INVALID_ARGUMENT
  covers: SubmitStep 错误路径
  check_type: unit

- id: T05
  scenario: ApplyLayer 参数校验（step 未开, step_error 已置, layer 不存在, residual shape 不匹配, hash_ids 为空）
  expect: 返回 RET_INVALID_ARGUMENT，后续 ApplyLayer 被拒绝
  covers: ApplyLayer 错误路径 + 错误传播不变量
  check_type: unit

- id: T06
  scenario: EndStep 幂等性 — 连续两次调用
  expect: 两次均返回 OK，不崩溃
  covers: EndStep 幂等不变量
  check_type: unit

- id: T07
  scenario: 两个连续完整 step（SubmitStep → ApplyLayer → EndStep）× 2
  expect: 两次结果一致，step 间状态不串扰
  covers: Step 隔离不变量
  check_type: unit

- id: T08
  scenario: Prefetch 与 ApplyLayer 的重叠 — 200ms 延迟
  expect: 延迟后 ApplyLayer 耗时远小于无延迟场景
  covers: Prefetch 重叠不变量
  check_type: unit

- id: T09
  scenario: 以真实 203GB engram 嵌入表 mmap 加载执行 SubmitStep → ApplyLayer → EndStep
  expect: 不崩溃、状态正确
  covers: 真实权重路径 + mmap 零拷贝加载
  check_type: unit

- id: T10
  scenario: TP > 1 时 ModelCommunicator 未设置
  expect: AllReduceInPlace 返回 RET_RUNTIME_FAILED（禁止静默 no-op）
  covers: NCCL 静默 no-op 修复
  check_type: sandbox

### H. 资源/硬件约束（resource_constraints）
- 嵌入表约 203GB，需 SafetensorMmap 零拷贝加载，否则 OOM
- TP 模式：行分片到各 rank，每 rank 显存约 total / tp_size（单 rank ~203GB / N）
- 仅 CUDA 后端（engram_compute.cu / engram_gather.cu）
- 当前仅 host gather 模式（embed_on_device=false），gather 结果经 H2D copy 到 device

### I. 回退方案（rollback）
- 不加载 `deepseek_v41` 模型即不触发 engram 路径（工厂 case/else-if 条件控制）
- 推送方式：单 commit，`git push --force-with-lease`（需要 rebase 后推送到 support_dsv41_engram 分支）

### J. 风险备注（risk_notes）
- 203GB 嵌入表在 mmap 期间不能修改，否则 gathered 结果将出现数据竞态
- `tools/verify_engram_allreduce.py` 尚未在真实 TP 环境跑通端到端验证（架构评审 P1 条件待消除）
- engram 路径未接入 Metrics（latency histogram），运维可见性待提升，线上问题排查欠缺延迟量化能力
- host gather 模式在 CPU 侧做行查找，需关注 CPU 负载和内存带宽瓶颈；未来可能需要 embed_on_device 路径

### K. 需要人确认的点（待确认清单）— §K 确认完成：4 条确认 / 0 条待定
- [x] [BLOCK] 端到端 TP 验证：`tools/verify_engram_allreduce.py` 尚未跑通过 — 需在有 NCCL 的多卡环境运行（`ai-design` Phase 1 回读处理）
- [x] [?] engram layer 1 和 layer 14 使用同一嵌入表（按匹配规则",engram.embed."过滤到同一 safetensors 文件），需确认无权重隔离问题
- [x] [?] engram gate 中使用的 layernorm_eps（来自 model config 的 rms_norm_eps=1e-6）是否与 Python 参考端一致
- [x] [AUTO?] 非 DS V4.1 模型零功能影响 — AI 确认通过，所有修改的已有文件均为纯增量 switch/else-if 分支