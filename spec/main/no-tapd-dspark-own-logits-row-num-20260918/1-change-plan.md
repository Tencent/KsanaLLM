# 1-change-plan — DSpark per-step 采样收窄 own_logits_row_num

### A. 问题分析与方案总述【必填】
- 问题分析（代码调研结论）：MR !2056（commit `40a089df0`）把采样口径拆成 `sampling_token_num`（逻辑）与 `own_logits_row_num`（物理行数），sampler 改为消费后者。DSpark 路径 `DSparkDecoder::ExecuteForward` 的时序是：
  1. `dspark_decoder.cpp:76` 设 `sampling_token_num = dspark_block_size_`（为整块 block forward）；
  2. `dspark_decoder.cpp:84` `BuildModelInput(kMain)` → `ReorderInferRequests`（`model_builder.h:90`）置 `own_logits_row_num = ComputeExecutionSamplingTokenNum(req)`，DSpark 请求无 `logits_custom_length` → 值 = `dspark_block_size`（此值 block forward 阶段**必须**保持，`model_input.cpp:1564` 断言依赖）；
  3. step 循环（`dspark_decoder.cpp:103` 起）只把 `sampling_token_num` 收窄为 `kStepGenerateTokenNum`(=1)，`own_logits_row_num` 仍为 `block_size`；
  4. `ModelSampler::Sampling` → `BuildSamplingRequest` 走 kDSpark **非 frozen 分支**（`executor_infer_request.cpp:388`，取 `ExecutorInferRequest` 现值）→ `Sampler::LaunchSampling`（`sampler.cpp:698` `bs += own_logits_row_num` → `bs = batch_size×block_size` 膨胀；`sampler.cpp:706-712` 容量检查/逐行索引从 `offset=i` 读 `block_size` 行，越过 per-step `[batch_size, V]` 区域）→ draft logits 错乱（低接受率）+ CUDA illegal memory access。
- 方案总体思路：**在采样消费点之前、与既有 `sampling_token_num` 收窄同点**补一行 `own_logits_row_num = kStepGenerateTokenNum`，恢复两口径同点同值的不变量。比选：不在 `BuildSamplingRequest`/sampler 侧按 run_mode 特判（会扩散 kDSpark 特例到公共路径、且 sampler 无 step 语义），不在 `ReorderInferRequests` 特判 DSpark（block forward 阶段确实需要 block_size 行）；step 循环内收窄是唯一同时满足"block forward 用大值、per-step 采样用小值"的最小改动点。

### B. 代码定位【必填】
- `csrc/runtime/speculative/dspark/dspark_decoder.cpp` — `DSparkDecoder::ExecuteForward` step 循环内（`sampling_token_num = kStepGenerateTokenNum` 之后、`frozen_logits_offsets[i] = i` 之前）新增 `reqs[i]->own_logits_row_num = kStepGenerateTokenNum;`，并附因果注释 — 涉及成员：`ExecutorInferRequest::own_logits_row_num`（`csrc/runtime/executor_infer_request.h:95`），常量 `kStepGenerateTokenNum`（`csrc/configure/environment.h:23`，=1）。
- （无其它改动点；一行赋值 + 8 行注释，commit `033c67a` 已落地）

### C. 调用链影响【必填】
- `ExecutorInferRequest::own_logits_row_num`（step 循环内被收窄） — 调用方/消费方：
  - `ExecutorInferRequest::BuildSamplingRequest` 非 frozen 分支（`executor_infer_request.cpp:388`）：per-step `ModelSampler::Sampling` 时拷贝到 `SamplingRequest.own_logits_row_num` → **本修复的生效路径**。
  - `Sampler::LaunchSampling`（`csrc/samplers/sampler.cpp:698,706-712,737`）：`bs` 累加、容量检查、逐行索引——修复后回到每请求 1 行。
  - **不受影响**：`GetForwardRequest`（`executor_infer_request.cpp:196`，Forward 前已按 block_size 拷贝进 `ForwardRequest`，收窄发生在 Forward 之后）；`model_input.cpp:509/1502-1569` 行登记与收尾断言（消费时点在收窄之前）；kMain/kNextN（MTP/EAGLE3）全部路径。
- `DSparkDecoder::ExecuteForward` — 调用方：`DSparkDecoderAdapter`（`dspark_decoder_adapter.cpp`），由 speculative 调度链在主 forward 后触发；本修复不改变其接口签名与外部可见行为（仅修正 per-step 采样的行读取语义）。

### E. 测试要点【必填】
- T1（unit，`dspark_decoder_test.cpp`）：step 循环执行后每个 req 满足 `own_logits_row_num == kStepGenerateTokenNum(=1)` 且 `sampling_token_num == 1`——现有 8 个用例（含 `SamplingTokenNumSetToBlockSize`）均未断言 `own_logits_row_num`，需补断言或经 mock sampler 采样间接验证；二元判定位：断言通过/失败。
- T2（unit，`sampler_test.cpp` 风格容量检查）：构造 DSpark 型输入（`logits_offset=i`、`own_logits_row_num=1`、batch_size≥2、block_size>1），验证不触发 `RET_SEGMENT_FAULT` 且 `bs == batch_size`；二元判定位：通过/抛错。
- T3（integration/manual，容器侧）：DSpark 开启（`dspark_block_size > 1`）端到端推理，草稿接受率恢复至 !2056 前基线、无 CUDA illegal memory access；二元判定位：接受率达标/不达标。

### G. 风险待办【必填，可为空】
- 风险：修复生效依赖"kDSpark run_mode 下 `BuildSamplingRequest` 走非 frozen 分支"（`executor_infer_request.cpp:380 vs 388` 的判定）——若后续重构使 kDSpark 改读 `frozen_forward_reqs`，本修复点失效且无编译期保护。触发条件：`ModelSampler::Sampling` 的 run_mode 分支重构；影响范围：仅 DSpark per-step 采样。待办：该依赖已记入 `0-context-snapshot.md §C`，供后续重构 review 检索。

### Env 执行环境提示【必填，本项目新增】
- 本次改动能否在编码环境内做语法/类型级自检？**不能**——编码环境为 macOS，无昆仑芯 C++ 工具链（依赖 xmlir 等），仅能语法级目测（commit 已落地）。
- 是否涉及需要容器内才能验证的行为？是：C++ 编译 + sampler 行为 + CUDA/昆仑芯 device 侧越界。
- 建议的验证范围（增量单测目标）：`csrc/runtime/speculative/dspark/dspark_decoder_test.cpp`（T1）、`csrc/samplers/sampler_test.cpp`（T2）；容器侧 compile → 上述单测。
- 是否预判需要集成测试：**是**（T3，DSpark 端到端接受率回归）；建议的自动化程度：需人工触发（依赖昆仑芯环境与模型），结果可由接受率指标自动判定 + 人工复核 IMA 消失。
