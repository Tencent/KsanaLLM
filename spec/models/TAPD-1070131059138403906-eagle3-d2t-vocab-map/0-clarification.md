# 0-clarification — EAGLE3 draft 词表映射（d2t）权重加载与采样后映射

---
spec_version: "1"
spec_type: change
id: "TAPD-1070131059138403906-eagle3-d2t-vocab-map"
status: approved
subdomain: models
cross_subdomains: []
complexity: M
work_type: feature
---

### A. 工作类型（work_type）

`feature` — 功能实现：为 EAGLE3 draft 模型新增「hot-token 裁剪词表」支持（d2t 映射表加载 + draft 采样后 token id 映射），属 kimi-k2.6 EAGLE3 完整能力的收尾缺口（主体框架已由 `no-tapd-kimi-k2-6-eagle3-20260820` 完成）。

### B. 目标（goal）

**现状问题**：kimi-k2.6 的 EAGLE3 draft 权重存在两个发行版——nvidia 版（`draft_vocab_size=163840`，与 target 同词表，无映射表）与 kunlun 定制版（`draft_vocab_size=32000`，hot-token 裁剪词表，携带 `d2t: (32000,) int64` 与 `t2d: (163840,) bool` 两个映射张量）。当前 Ksana_kunlun 的 EAGLE3 实现按「无映射」假设构建：加载器遇 `d2t`/`t2d` 直接报错（`eagle3_draft_weight_loader.cpp:77-81`），且配置强制 `draft vocab_size == target vocab_size`（`eagle3_draft_config.h:131-135`），kunlun 定制版 draft 无法加载。

另有一个同链路正确性缺陷：`Sampler::SelectTopkTokens` 路径对所有采样固定使用 target 的 `max_vocab_size`（`sampler.cpp:704`，163840），draft lm_head 输出仅 32000 维——一旦放开词表校验，draft 采样会把 32000 列以外的垃圾内存当候选，采出越界 token。该缺陷现被「强制词表相等」掩盖。

**改动目标**：支持 kunlun 定制版 draft 权重——按差值语义加载 `d2t` 构建 `hot_token_id`（`hot_token_id[i] = d2t[i] + i`，与 xsglang 一致），`t2d` 跳过；draft 采样输出后用 `IndexSelect1D`（in-place）将 32000 空间 token id 映射回 163840 target 词表；同时修正 draft 采样路径的 vocab 维度为 `draft_vocab_size`。**draft 复用 target embedding（163840 全词表查表），映射只需 d2t 单向，无需 t2d 反向映射。**

### C. 非目标（non_goals）

- 不实现 `t2d`（target→draft 反向映射）：draft 步进输入的 token id 已是 target 空间（上一步映射后的 id），查 target embedding 直接可用
- 不实现 nvidia/ascend/zixiao 平台的 `IndexSelect1D`：留接口、报未实现
- 不实现 EAGLE3 topk>1 树状 draft（kimi-k2.6 场景为 topk=1 链式）
- 不改 EAGLE3 主体框架（aux capture、draft KV pool、verify、调度——前一需求已完成并验收）

### D. 影响面（impact_surface）

`csrc/models/eagle3/eagle3_draft_weight_loader.cpp`、`csrc/models/eagle3/eagle3_draft_weight_loader.h`、`csrc/models/eagle3/eagle3_draft_config.h`、`csrc/models/eagle3/eagle3_draft_runtime.cpp`、`csrc/models/eagle3/eagle3_draft_runtime.h`、`csrc/models/deepseek_v3/deepseek_v3_model.cpp`、`csrc/models/common/common_model.cpp`（draft lm_head 输出宽度相关）、`csrc/samplers/sampler.cpp`（`SelectTopkTokens` 映射调用 + `vocab_size_padded` draft 维度）、`csrc/kernels/index_select_1d.h`、`csrc/kernels/kunlun/index_select_1d.cpp`（新增 uint32 实例化）

参考实现：`xsglang/python/sglang/srt/models/llama_eagle3.py:379-385`（d2t 差值加载、t2d 跳过）、`xsglang/python/sglang/srt/speculative/eagle_worker_v2.py:353-400`（映射调用点）

参考文档：`docs/design/speculative_decoding/kimi-k2-6-eagle3.md`（前需求设计文档）、`一念适配方案/kimi-k2.6/EAGLE3/IndexSelect1D.md`（kernel 接口设计）、`一念适配方案/kimi-k2.6/EAGLE3/kunlun_eagle_model.txt`（权重清单）

> [reconcile 修订，2026-10-08] 实际影响面以 `1-change-plan.md` Phase A-F §B 为准：上表中 `csrc/kernels/index_select_1d.h` 与 `csrc/kernels/kunlun/index_select_1d.cpp` 的 uint32 实例化已按 rev2 取消（复用 int32 实例化 + `reinterpret_cast`，kernels 零改动）；Phase D（rope / `attention_layer.cpp`）、Phase E（`model_input` / modules ATB draft KV 路由）、Phase F（真机联调批次：`model_builder` / `inference_executor` / kunlun layers[concat/copy] / file_loader 等 40+ 文件）为后续增补改动面，见 change-plan rev5。

### E. 行为不变量（invariants）

- INV1（零回归）：无 `d2t` 的 draft 权重（nvidia 版，`draft_vocab_size == vocab_size == 163840`）加载与推理行为与改动前完全一致，不启用映射
- INV2（隔离）：词表映射仅作用于 draft 采样输出（`RunMode::kNextN` / draft step 循环），target 主模型采样输出不受任何影响
- INV3（加载校验）[rev2 修订，原单调/值域校验已移除]：pruned draft 必须同时携带 `d2t` 与 `t2d`（双存在性校验，缺失报错拒载）；`hot_token_id` 长度跟随 d2t 自身 shape（防越界读，非防御检查）；embed 复用校验（存在时 shape 必须与主模型一致）+ draft lm_head 行数 == `draft_vocab_size`（头宽不变量）。任一校验失败必须报错拒载，禁止带病启动。~~d2t 值域/单调性运行时校验~~ 已按 rev2 用户 review 决策移除（信任模型正确性；差值语义已经 T09 真机闭环证实，见 §J）
- INV4（值域）：映射后 draft token id ∈ `hot_token_id` 集合 ⊂ `[0, 163840)`，后续 verify、KV 写入、tokenizer 解码不会越界
- INV5（vocab 维度）：draft 采样的 topk/softmax 候选维度 = `draft_vocab_size`（32000），不读 32000 以外的列
- INV6（TP 一致）：TP>1 时映射在 rank0 采样后、采样结果广播/同步前完成，各 rank 看到一致的 target 空间 id
- INV7（t2d 处置）：`t2t` 存在时跳过加载并打 INFO 日志，不报错、不占用 device 内存

### F. 功能分支（functional_branches）

- BR1：draft 权重含 `d2t` → 加载、构建 `hot_token_id`（host uint32）→ H2D 常驻 → 启用采样后映射（kunlun 定制版路径）
- BR2：draft 权重无 `d2t`/`t2d` → 保持现状路径，不启用映射（nvidia 版，INV1 零回归）
- BR3 [rev2 修订]：pruned draft 缺 `d2t` 或缺 `t2d`（双存在性校验）、embed shape 与主模型不符、lm_head 行数 ≠ `draft_vocab_size` → 报错拒载（原「长度不符 / `hot_token_id` 非单调递增 / 值 ≥ `target_vocab_size`」子项已随校验移除而删除，用例 `RejectsInvalidD2tValues` 同步删除）
- BR4：`t2d` 存在 → 跳过 + INFO 日志（INV7）
- BR5：`draft_vocab_size == target vocab_size` 且无 `d2t` → 现有校验通过，走 BR2
- BR6：`draft_vocab_size != target vocab_size` 且无 `d2t` → 报错（词表不一致又无映射表，无法工作）
- BR7：非 kunlun 平台构建 → `IndexSelect1D` 声明可见、调用报「未实现」（编译不破坏多平台构建）

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: d2t 差值语义加载（合成小张量：d2t=[5,0,3] → hot_token_id=[5,1,5] 类构造，转 uint32）
  expect: `hot_token_id[i] == d2t[i] + i`；校验通过后 device 副本与 host 副本一致
  covers: BR1 / INV3
  check_type: unit
- id: T02
  scenario: d2t 校验失败拒载 [rev2 修订：pruned draft 缺 d2t / 缺 t2d / embed 头宽不符 / lm_head 行数不符；原「非单调 / 值越界」子项随校验移除而删除]
  expect: 加载返回错误（含具体原因），进程不加载坏权重
  covers: BR3 / INV3
  check_type: unit
- id: T03
  scenario: 权重集同时含 d2t 与 t2d
  expect: 加载成功；t2d 未加载；出现跳过日志
  covers: BR4 / INV7
  check_type: unit
- id: T04
  scenario: nvidia 版 draft 权重集（无 d2t/t2d，vocab 相等）
  expect: 加载产物与改动前完全一致；映射未启用（hot_token_id 为空）
  covers: BR2/BR5 / INV1
  check_type: unit
- id: T05
  scenario: IndexSelect1D uint32 实例化（kunlun kernel 测试：随机 index 查表，含 in-place output==index）
  expect: 输出与 host 参考实现一致；in-place 无副作用
  covers: BR1 / INV4
  check_type: unit
- id: T06
  scenario: draft 采样 vocab 维度（draft step 下构造 SamplingDeviceParameter）
  expect: `vocab_size_padded == draft_vocab_size`（32000），target 主采样仍为 max_vocab_size
  covers: INV2 / INV5
  check_type: unit
- id: T07
  scenario: 词表不匹配且无 d2t（draft_vocab_size=32000、无映射表）
  expect: 配置解析阶段报错，明确提示需要 d2t
  covers: BR6
  check_type: unit
- id: T08
  scenario: 映射端到端链路（sandbox：draft 采样输出 draft 空间 id → 映射 → 校验值域）
  expect: 全部输出 id ∈ [0, 163840) 且 ∈ hot_token_id 集合
  covers: INV4 / INV6
  check_type: sandbox
- id: T09
  scenario: 昆仑真机 kimi-k2.6 EAGLE3 端到端推理
  expect: 服务正常出 token；draft token id 全部合法；投机接受率与基线（无投机 / xsglang）同量级；输出文本质量正常
  covers: INV1~INV6 整体
  check_type: manual

### H. 资源/硬件约束（resource_constraints）

- `hot_token_id` 常驻 device 32000×uint32=128KB + host 副本 128KB，显存/内存开销可忽略
- 每 draft step 每请求 1 次 `IndexSelect1D`（bs 个元素），kernel 开销可忽略；必须在 compute stream 上异步执行，不引入 host-device 同步
- 依赖昆仑 XPU 的 `XpuIndexSelect` 底层能力（已有 int32/int64 模板，补 uint32 实例化）

### I. 回退方案（rollback）

- 启用方式为自动探测（`d2t` 存在才生效），无新增配置项；nvidia 版路径零行为差异，回退即 revert 代码
- kunlun 定制版 draft 在改动前本来就无法加载（报错），无「回退后变坏」的路径

### J. 风险备注（risk_notes）

- ~~**d2t 差值语义未经实测**~~ [已闭环，T09 真机]：差值结论来自 xsglang 源码注释 + `IndexSelect1D.md` 交叉印证，**真机已证实**——kimi-k2.6 EAGLE3 单请求 draft_hit_rate ~42%（`f99f8b4ce` 实测入库；若为直接索引语义接受率应近 0）。rev2 起单调性校验已移除，语义错误不再有加载期兜底，只能经真机验收发现；dump 前 10 项人工对比未单独留档（T09 补档项，见 3-verify-report.md §C）
- **Sampler 是 target/draft 共用组件**：`SelectTopkTokens` 插入映射必须严格限定 draft 路径（需可靠的 draft 上下文传递通道，如 RunMode / 全局 draft step 标志 / SamplingDeviceParameter 扩展字段），误入主采样路径会污染所有正常请求——这是最大回归风险点
- **draft logits buffer 宽度机制未确认**：`logits_buf = model_instance->GetLogitsPtr()` 的 buffer 按什么宽度分配（max_vocab_size 还是 lm_head 实际输出宽）未查证；若是按 163840 宽分配，draft lm_head 32000 输出之后的列是未初始化内存，除修 `vocab_size_padded` 外还须确认 buffer 内的行步长语义，design 阶段必须核实
- **非 greedy 采样路径未覆盖**：当前验收场景为 greedy verify（逐 token argmax 比较）。若走 rejection sampling，draft 概率分布是 32000 维、target 是 163840 维，概率对齐可能需要 `t2d` 或其它机制；本需求假设不需要（kimi-k2.6 EAGLE3 部署为 greedy），design 阶段核实 Ksana verify 实现后闭环

### K. 需要人确认的点（待确认清单）

- [x] ~~[BLOCK] work_type=feature~~ 已确认
- [x] ~~[BLOCK] d2t 差值语义 + t2d 跳过~~ 已确认
- [x] ~~[BLOCK] 仅 kunlun 平台实现~~ 已确认
- [x] ~~[BLOCK] draft 采样 vocab 维度修复纳入本需求~~ 已确认
- [x] **d2t 真实权重 dump 验证** → 已闭环（真机）：单请求 draft_hit_rate ~42% 证实差值语义（直接索引语义下应近 0）；dump 前 10 项人工对比未单独留档 [待定]（T09 补档项）。原「T02 单调性校验兜底」已随 rev2 校验移除失效
- [x] **非 greedy 采样是否需要 t2d** → 不需要：Ksana verify 为逐 token 比较（`mtp_decoder_adapter_test.cpp:96-120`，draft_tokens 与 sampling_result_tokens 逐位比对），draft 概率分布不参与 verify；若未来实现概率型 verify 需扩展 t2d（由 change-plan 查实）
- [x] **draft logits buffer 分配宽度** → `logits_tensor` 固定 `[max_logits_num, target vocab_size_pad_]` 单一宽度（`forwarding_context.cpp:356`）；方案为 draft step 按 `[bs, draft_vocab_pad]` 紧凑布局写入起始区域，`UpdateAfterForward` 以 run_mode 唯一开关读自身 `draft_vocab_size_` 成员切换（由 change-plan 查实、rev2 定稿）
- [x] **hot_token_id 注入 Sampler 的机制** → 定稿：`Sampler::SetDraftTokenMap(dev_ptr, len)` 常驻持有 + `LaunchSampling` 链路以 run_mode 参数线程化传递（复用 `model_output->run_mode` 传播通道，`model_executor.cpp:50-52`）；draft_vocab_pad 由 `ModelSampler` 构造期从 `env_->GetBaseModelConfig()->eagle3` 读取（由 change-plan 查实、rev2 定稿）
