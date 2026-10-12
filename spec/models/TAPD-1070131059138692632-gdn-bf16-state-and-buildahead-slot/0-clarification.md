---
spec_version: "1"
spec_type: change
id: "TAPD-1070131059138692632-gdn-bf16-state-and-buildahead-slot"
status: reviewing
subdomain: models
cross_subdomains: [cache_manager]
complexity: L
work_type: feature
---

### A. 工作类型（work_type）【必填，先于目标】

`feature` — 功能实现。

本需求包含 build-ahead 双槽 meta 与共池修复，主体是 GDN 状态池的存储形态变更与常驻显存合并，故主类型取 `feature`。调度器空闲推进修复已移出本 MR。

### B. 目标（goal）

现状有三个互相独立的问题：

**问题一：GDN recurrent state 池按 fp32 存储，是 conv state 的 2 倍宽。**
conv state 已是 bf16（`sizeof(uint16_t)`），而 rec state 仍是 `sizeof(float)`。
27B 每 slot 因此为 39223296 B，其中 rec 占 37748736 B。该池按 `max_batch_size × max_pp_batch_num + 1` 个 slot 常驻。

**问题二：build-ahead 启用第二个 ModelInput 槽时，该槽拿到的是基类 meta。**
通用注入 `CommonModel::InitRunConfig`（`csrc/models/common/common_model.cpp:112-116`）只对 `GetModelInput()`（= active slot）做 creator 替换；
第二个槽仍是基类 `SharedAttentionMeta`，而 GDN 路径按派生类 `Qwen35SharedAttentionMeta` 布局解读 ⇒ 越界。
此外两槽若各持一份 state 池，GDN state 跨 forward 累积、按 `mamba_slot` 索引，而两槽相邻两拍轮换使用 ⇒ 请求会读到另一个槽的空池。

**问题三：`attn_gate_buffer` 每个 FA 层各一份。**
`MultiHeadAttention` 的私有成员，27B 的 16 个 FA 层各一份 `{max_step_token_num, query_dim}`。
64K 配置下 16 × 384 MiB = 6144 MiB。该 buffer 的生命周期只覆盖单层 `Forward`。

**目标：把 rec state 池降为 bf16、统一 GDN 几何的取值来源、补齐第二个 ModelInput 槽的 meta 注入并让两槽共池、把 `attn_gate_buffer` 收敛为一份跨层共享。**

### C. 非目标（non_goals）

- 不改 conv state 的 dtype（本来就是 bf16）。
- 不改 GDN 的池容量公式（`max_batch_size × max_pp_batch_num + 1`）与 `swa_block_num_ratio` 的配比语义。
- 不改 MTP 算子语义与 state 版本布局；本次仅修正快照元数据的 FA 块寻址。
- 不引入 CUDA graph、不改 decode 的 kernel 发射路径。
- 不动 flash-attn 的 namespace 加载修复与任何 profiling 埋点（这两项另行处理，不进本改动）。

### D. 影响面（impact_surface）

**GDN 生成侧（cubin）**：`3rdparty/LLM_kernels/csrc/kernels/nvidia/others/vllm/main/gdn/dtype_contract.py`、`gdn/cubin_gen/chunk_h.py`、`gdn/cubin_gen/fused_recurrent_fwd.py`、`gdn/cubin_gen/packed_decode.py`、`gdn/tools/gen_gdn_cubins.py`

**cache 布局**：`csrc/cache_manager/cache_layout/gdn_block_layout.h`

**kernel 封装**：`csrc/kernels/nvidia/gdn_kernel_wrapper.h`、`csrc/kernels/nvidia/gdn_kernel_wrapper.cpp`、`csrc/kernels/nvidia/triton_wrapper.cpp`

**layer / module**：`csrc/layers/gated_deltanet_layer.h`、`csrc/layers/nvidia/gated_deltanet_layer.cpp`、`csrc/modules/attention/gated_deltanet_attention.cpp`

**模型配置**：`csrc/configure/model_structures.h`、`csrc/models/qwen3_5/qwen3_5_config.h`、`csrc/models/qwen3_5/qwen3_5_config_parser.cpp`

**模型与 meta（双槽）**：`csrc/models/qwen3_5/qwen3_5_model.cpp`、`csrc/models/qwen3_5_moe/qwen3_5_moe_model.cpp`、`csrc/models/qwen3_5/attention_meta/qwen3_5_attention_meta_creator.h`、`csrc/models/qwen3_5/attention_meta/qwen3_5_attention_meta_creator.cpp`、`csrc/models/qwen3_5/attention_meta/qwen3_5_attention_meta.h`、`csrc/models/qwen3_5/attention_meta/qwen3_5_attention_meta_builder.cpp`

**常驻 buffer**：`csrc/models/base/forwarding_context.h`、`csrc/models/base/forwarding_context.cpp`、`csrc/modules/attention/multihead_attention.h`、`csrc/modules/attention/multihead_attention.cpp`

**配置解析**：`csrc/configure/schedule_config_parser.cpp`

**测试**：`csrc/cache_manager/cache_layout/gdn_block_layout_test.cpp`、`csrc/kernels/nvidia/gdn_kernel_launch_test.cpp`、`csrc/layers/gated_deltanet_layer_test.cpp`、`csrc/models/qwen3_5/qwen3_5_config_parser_test.cpp`、`csrc/models/qwen3_5/qwen3_5_test.cpp`

### E. 行为不变量（invariants）

- **I-1**：rec state 池的 slot 元素宽度与 `_SSM_bf16` cubin 的编译期 dtype 一致；三者（layout 的 `RecSlotBytes`、wrapper 的 `"SSM"` 键值、cubin 名末段）任一处不同即服务启动期加载失败或数值错误。
- **I-2**：`h0` 与 `ht` 指向同一池行，必须同 dtype（kernel 对两者加同一个整数偏移，元素宽度不同则步进字节数不同）。
- **I-3**：`RecRowStride()` 仍以**字节**为单位对外，元素单位由 `RecRowStrideElems()` 提供；kernel 侧收到的 `rec_row_stride_elems` 是 bf16 元素数。
- **I-4**：**池几何**（conv/rec slot bytes、layer/slot stride、`gdn_layer_idx`、`num_slots`）只有一处来源 `GdnBlockLayout`；`gated_deltanet_attention.cpp` 不再自算这些量。
  （不含 module 自身的张量形状量 `conv_dim_` / `value_dim_` / `num_value_heads_`——它们服务投影输出宽度而非池寻址，本次未动，改动前即由 module 自算。）
- **I-5**：build-ahead 下两个 `ModelInput` 槽的 `shared_attention_meta` 均为 `Qwen35SharedAttentionMeta`，且 `state_buffer` 指向同一块显存（Tensor 拷贝共享 `reference_`）。
- **I-6**：secondary 槽不再为 state 池做一次性分配（只为读几何建 meta）。
- **I-7**：`attn_gate_buffer` 的尺寸仍为 `{max_step_token_num, head_num_per_tp × size_per_head}`；有 gate 的模型在 `Forward` 内独占到 attention 消费结束，无 gate 的模型不申请该 scope。
- **I-8**：GDN 快照在最终 FA 块末发布，发布与恢复的块号为 `pos / block_token_num - 1`；kernel 的计算 chunk 固定为 64，与 FA 块大小解耦。
- **I-9**：linear-attn 在 blocked multi-token KV forwarding **未生效**时 `block_token_num` 仍为 64（不可因本次改动而变）。

### F. 功能分支（functional_branches）

- **F-1 非 MTP（`state_versions == 1`）**：rec 行距 = slot_stride（bf16 元素）；conv 行距同。
- **F-2 MTP（`state_versions > 1`）**：conv 列宽加宽 `+mtp`，rec 行距 = rec_slot_bytes；MTP 本机不可用，仅保证几何自洽与编译通过。
- **F-3 双槽（`HasDoubleModelInput() == true`，即 build-ahead 开）**：secondary 槽注入 creator + 共池。
- **F-4 单槽（build-ahead 关）**：不注入 secondary、不共池，行为与改动前一致。
- **F-5 非 GDN 模型（`use_linear_attn == false` 或不带 `attn_output_gate`）**：`attn_gate_buffer` 尺寸为 0，`MultiHeadAttention` 不创建 gate proj，走原路径。
- **F-6 linear-attn + blocked multi-token KV 生效**：`block_token_num` 校正为 256（开关可能由 MLA/MTP 分支自动置位）；快照随 256-token FA 块末发布与恢复，GDN 计算 chunk 仍为 64。

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: GDN layout 的小几何手算对拍（nk=2, nv=2, K=2, V=2, KW=4, L=2, N=4）
  expect: rec_slot=16 / layer_stride=88 / slot_stride=176 / total=5×176=880（bf16 口径）
  covers: I-3
  check_type: unit
  check_id: gdn_block_layout_test

- id: T02
  scenario: MTP（versions=2, CSL'=4）几何
  expect: layer_stride=640 / slot_stride=1280
  covers: F-2
  check_type: unit
  check_id: gdn_block_layout_test.MtpGeometryMatchesHandCalc

- id: T03
  scenario: 三个 GDN kernel（chunk_h / packed_decode / fused_recurrent_fwd）按 `_SSM_bf16` 名解析并 launch
  expect: 全部 launch 成功；解析不到应 KLLM_THROW 而非静默跳过
  covers: I-1, I-2
  check_type: unit
  check_id: gdn_kernel_launch_test

- id: T04
  scenario: build-ahead 开（`max_pp_batch_num=2`）起 27B 服务
  expect: 正常 ready；无越界崩溃；两槽 state 池 byte 数不翻倍
  covers: I-5, I-6, F-3
  check_type: manual

- id: T05
  scenario: 本次改动的模型在 PC on 口径下的 220 bench（27B dense / 35B MoE）
  expect: 27B exact 47-62 / lev 0.219-0.243 / rouge_w 0.73-0.75 / fm 135-160；35B exact 31-33 / lev 0.31-0.32 / rouge_w 0.66-0.68
  covers: I-1, I-2, I-5
  check_type: manual

- id: T06
  scenario: linear-attn 且 blocked multi-token KV **关闭**时的 `block_token_num`
  expect: 64（不被本次改动影响）
  covers: I-9, F-6
  check_type: unit
  check_id: schedule_config_parser_test

- id: T07
  scenario: FA 块大小 64/256 下的快照任务与 MTP 跨块
  expect: 64 保持原行为；256 下处理 64 token 不发布、256 token 发布块 0、命中整块前缀恢复块 0；MTP 从 254 到 256 时发布第 1 行
  covers: F-6, I-8
  check_type: unit
  check_id: qwen3_5_test

### H. 资源/硬件约束（resource_constraints）

- bf16 rec state 池与 fp32 相比 slot 减半：27B 由 39223296 B/slot 降至同值（conv+rec 均 bf16 后的合计），池总量随之下降。
- `attn_gate_buffer` 在 64K 配置下由 6144 MiB 降至 384 MiB（每层 384 MiB → 共一份）。
- cubin 名带 `_SSM_bf16`，与旧缓存不复用；不重建 cubin 的环境会因解析失败而 KLLM_THROW（非静默）。

### I. 回退方案（rollback）

整组改动随分支整体回退（`git revert`）。无独立开关：rec state 的 dtype 是编译期常量（`dtype_contract.STATE_DTYPE`），运行期不可切换。
若只回退 bf16 部分，须同时回退 layout / wrapper / cubin 生成三侧，否则违反 I-1。

### J. 风险备注（risk_notes）

- **数值风险**：rec state 由 fp32 降 bf16 会损失尾数。bf16 与 fp32 指数位同宽（8 位），不会溢出；只损精度。数据集实测差异在历史波动内（220 bench 四指标全落区间），但**长上下文累加误差未单独评估**。
- **cubin 缓存风险**：`triton_kernel_files/gdn/` 的 ensure 是幂等的（cubin 存在即跳过）。若某环境的 cubin 是 dtype 变更前生成的，名称不含 `_SSM_bf16`，解析会失败并 KLLM_THROW —— 这是有意为之（宁可显式失败也不静默错算），但会给运维一个"启动即失败"的现场。
- **双槽共池的生命周期**：`secondary->state_buffer = primary->state_buffer` 依赖 `Tensor::operator=` 的 reference 共享语义；若将来有人改成深拷贝，会静默变成两份池而不报错。

### K. 需要人确认的点（待确认清单）

- [ ] [?] 本需求的产物为**回溯补齐**（代码先于流程完成），`status_history` 的时间戳是补记的，非真实阶段推进时刻 —— 是否可接受，或需要改为真实时间。
- [ ] [?] rec state 降 bf16 的精度影响只覆盖了 220 bench（短输入）与 0.3 档 Mavis（6.5k 上下文）；**是否需要补长上下文（≥32k）的精度对拍**。
- [ ] [AUTO?] `spec/` 目录是否随 MR 一起提交 —— 本条目已落盘到工作区，但尚未 commit。
- [ ] [AUTO?] TAPD 未同步（`tapd_sync.skipped: user`），如需要请在推送前补。
