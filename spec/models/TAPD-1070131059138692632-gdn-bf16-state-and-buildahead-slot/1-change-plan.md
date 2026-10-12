### A. 问题分析与方案总述【必填】

- **问题分析**（代码层面，不含 §B 业务背景）：

  1. **dtype 的两侧各写各的**。`gdn_block_layout.h:161,163` 用 `sizeof(uint16_t)` 算 conv、用 `sizeof(float)` 算 rec；而 `dtype_contract.py` 里 `("chunk_h","h0")` 明确列在 `FP32_PARAMS`。两侧各自硬编码、无任何交叉校验，只能靠 cubin 名对上。
  2. **几何公式被抄了两份**。`gated_deltanet_attention.cpp` 的构造函数里有一整段（约 45 行）自算 GDN 几何的 lambda——`conv_slot_bytes` / `rec_slot_bytes` / `layer_stride` / `slot_stride` / `num_gdn_layers` / `gdn_layer_idx` 全部重算一遍，而 `GdnBlockLayout::Initialize()` 里有一份同源实现。两份的 rec 宽度还都写死 `* 4`。改 dtype 必须同时改两处，漏一处不报错、只错算。
  3. **第二个 ModelInput 槽拿不到派生类 meta**。`common_model.cpp:113` 用 `forwarding_context_->GetModelInput()`（内部是 `model_inputs_[active_slot_]`）注入 creator，只覆盖 active slot。build-ahead 启用 slot 1 后，该槽的 `shared_attention_meta` 是基类实例，而 GDN 侧一律 `static_cast<Qwen35SharedAttentionMeta*>` 解读 ⇒ 读到对象尾部之外的字节。
  4. **state 池在双槽下会各持一份**。`Qwen35SharedAttentionMeta::InitGdnStatePool` 在建 meta 时就 `Tensor(LOCATION_DEVICE, TYPE_BYTES, {TotalBytes()})` 分配；两个槽各建一次 meta ⇒ 各一块池。而 GDN state 跨 forward 累积、按 `mamba_slot` 索引、两槽相邻两拍轮换使用 ⇒ 请求会读到另一个槽的空池。
  5. **`attn_gate_buffer` 是每层私有的**。`MultiHeadAttention` 的成员，16 个 FA 层各一份，而它只在**单层 `Forward` 内**存活（写入在 `attn_gate_proj_->Forward`，消费在 `attentions_->Forward`，下一层开始前已失效）。
  6. **`block_token_num` 的判断早于开关定稿**。`schedule_config_parser.cpp:554` 按 yaml 原值判断 `enable_blocked_multi_token_forwarding_kv`，而该键的真实值在 `:672` 才解析、并在 `:676`(MLA) 与 `:686`(MTP/EAGLE3) 被**自动置位**。linear-attn + MTP 时早读取到 false ⇒ 取 64，而实际要走的 FA2 paged 路径要求 `%256==0`。

- **方案总体思路**：

  1. **dtype 收敛为单一真源**：`dtype_contract.py` 新增 `STATE_DTYPE = bfloat16` 与 `STATE_DTYPE_TOKEN = "bf16"`，新增 `SSM_PARAMS` 集合把"指向 rec state 池的参数"显式列出（h0/ht 同池同行，必须同 dtype）；`resolve()` 优先查该集合。cubin 名末段加 `_SSM_{token}`，让 dtype 进入文件名 ⇒ 旧缓存天然失效，不会静默复用。
  2. **几何只留一份**：删掉 `gated_deltanet_attention.cpp` 的自算段，改为从 `GdnBlockLayout` 取。C++ 侧同步把 `sizeof(float)` 改为 `sizeof(uint16_t)`，并把"字节行距 ÷ 元素宽度"的除法收敛为 `RecRowStrideElems()` / `ConvSlotStrideElems()` 两个 accessor，避免 3 处调用各除一次。
  3. **双槽改为共用一份实现 + 共用一块池**：新增共用自由函数 `AttachQwen35SharedMetaToAllSlots()`（dense 与 MoE 两个模型原本各抄一份）；`Qwen35AttentionMetaCreator` 加 `allocate_state_pool` 开关，secondary 槽只借几何、不分配池，池由 primary 槽通过 `Tensor` 浅拷贝共享（`reference_` 语义）。
  4. **gate buffer 上收一层**：`attn_gate_buffer` 挪进 `ForwardingBuffers`，跨层共享一份；仅有 gate 时建立 `TensorBufferScope`，生命周期覆盖到 attention 消费结束。
  5. **`block_token_num` 改为在开关定稿后守不变量**：linear-attn 默认仍 64；在开关（可能被 MLA/MTP 自动置位）定稿之后统一校正——`if (use_linear_attn && 开关为真 && block_token_num % 256 != 0) → 256`，并同步四处派生副本。

  **比选**：方案 3 曾考虑直接改 `CommonModel::InitRunConfig` 让基类遍历全部槽（reuse 面更大，可顺带补齐 kimi_k3 / glm5_next / deepseek_v3 的同类缺口），**放弃原因**：那会改变另外 6 个模型的初始化行为，而本机无法验证它们。故只把重复的实现收敛为共用函数，注入点保持原样。

  **比选**：方案 5 曾考虑无条件取 256（更简单），**放弃原因**：那会改掉"开关未开时"的行为（64→256），超出本次范围。

### B. 代码定位【必填】

**Phase A — dtype 与 cubin（先做，下游都依赖它）**

- `3rdparty/LLM_kernels/csrc/kernels/nvidia/others/vllm/main/gdn/dtype_contract.py` — 新增 `STATE_DTYPE` / `STATE_DTYPE_TOKEN` / `SSM_PARAMS`；从 `FP32_PARAMS` 删 `("chunk_h","h0")`；`resolve()` 先查 SSM — 涉及函数：`resolve(kernel, param, model_dtype)`
- `.../gdn/cubin_gen/chunk_h.py` — `h0`/`ht` 的 dtype 改走 `resolve()`；加 `h0/ht 同 dtype` 断言；cubin 名加 `_SSM_{STATE_DTYPE_TOKEN}`
- `.../gdn/cubin_gen/fused_recurrent_fwd.py` — state pool 改 `resolve()`；cubin 名加 `_SSM_`
- `.../gdn/cubin_gen/packed_decode.py` — 同上
- `.../gdn/tools/gen_gdn_cubins.py` — 3 处手写 cubin 全名加 `_SSM_{SSM_TOKEN}`

**Phase B — C++ 侧几何与 dtype**

- `csrc/cache_manager/cache_layout/gdn_block_layout.h` — `rec_slot_bytes_` 的 `sizeof(float)` → `GetTypeSize(TYPE_BF16)`；`conv_slot_bytes_` 同改；新增 `ConvSlotStrideElems()` / `RecRowStrideElems()`；补 `#include "device/device_types.h"`
- `csrc/kernels/nvidia/gdn_kernel_wrapper.cpp` / `.h` — 3 个 kernel 的 key map 加 `{"SSM","bf16"}`；注释 fp32→bf16
- `csrc/kernels/nvidia/triton_wrapper.cpp` — **3 个** GDN kernel 的 key 表末尾加 `"SSM"`（`gdn_chunk_gated_delta_rule_fwd_kernel_h_blockdim64` / `fused_recurrent_gated_delta_rule_packed_decode_kernel` / `fused_recurrent_gated_delta_rule_fwd_kernel`；键序须与 `gen_gdn_cubins.py` 一致）
- `csrc/layers/gated_deltanet_layer.h` / `csrc/layers/nvidia/gated_deltanet_layer.cpp` — `float* rec_state` → `void* rec_state`（两处：`ForwardT` / `ForwardTDecode`）
- `csrc/modules/attention/gated_deltanet_attention.cpp` — **删除自算几何段**，改从 `GdnBlockLayout` 取；`* / sizeof(uint16_t)` 改用新 accessor
- `csrc/models/qwen3_5/attention_meta/qwen3_5_attention_meta.h` / `_builder.cpp` — `RecRowStride()/sizeof(uint16_t)` → `RecRowStrideElems()`
- `csrc/configure/model_structures.h` / `csrc/models/qwen3_5/qwen3_5_config.h` / `qwen3_5_config_parser.cpp` — 删 `ssm_dtype` 字段与 `mamba_ssm_dtype` 配置读取（池恒 bf16，不再可配）

**Phase C — build-ahead 双槽**

- `csrc/models/qwen3_5/attention_meta/qwen3_5_attention_meta_creator.h` / `.cpp` — 新增自由函数 `AttachQwen35SharedMetaToAllSlots(ForwardingContext*)`；`Qwen35AttentionMetaCreator(config, allocate_state_pool=true)`；`InitGdnStatePool(..., bool allocate_state_buffer=true)`
- `csrc/models/qwen3_5/qwen3_5_model.cpp` / `csrc/models/qwen3_5_moe/qwen3_5_moe_model.cpp` — 构造函数调共用函数；`LayerForward` 加 meta 未初始化的保底断言

**Phase D — gate buffer**

- `csrc/models/base/forwarding_context.h` — `ForwardingBuffers` 加 `TensorBuffer* attn_gate_buffer`
- `csrc/models/base/forwarding_context.cpp` — `CalculateBuffersShape` 算 `{max_token_num, attn_gate_dim}`（不适用给 0）；`Init` 里建一份
- `csrc/modules/attention/multihead_attention.h` / `.cpp` — 删私有成员；`Forward` 按需建立 gate scope

**Phase E — block_token_num 校正**

- `csrc/configure/schedule_config_parser.cpp` — linear-attn 默认 64；开关定稿后校正为 256 并同步 `device/host allocator` + `cache_manager` + `attn_backend` 四处副本
- `csrc/models/qwen3_5/attention_meta/qwen3_5_attention_meta_builder.cpp` — 快照发布与恢复按最终 FA 块大小寻址，kernel chunk 保持 64

**依赖关系**：A → B（B 的 cubin 名依赖 A 的 token）；C / D / E 相互独立，可在 B 之后任意顺序。

### C. 调用链影响【必填】

- `GdnBlockLayout::RecSlotBytes()` / `RecRowStride()` — 调用方：`qwen3_5_attention_meta_builder.cpp`（h0_offsets 计算）、`gated_deltanet_attention.cpp`（layer 参数）、`gdn_block_layout_test.cpp`。**语义不变（仍返回字节）**，只改数值。
- `GdnBlockLayout(..., bool is_snapshot, bool quiet)` — 调用方：`gated_deltanet_attention.cpp`（`quiet=true` 取几何）、`mamba_cache_layout.h`（注册）。`quiet` 只抑制 geometry 日志。
- `Qwen35SharedAttentionMeta::InitGdnStatePool(...)` — 调用方：`qwen3_5_attention_meta_creator.cpp:41`（唯一）。新增的 `allocate_state_buffer` 默认 true，**既有调用点行为不变**。
- `ForwardingBuffers::attn_gate_buffer` — **新增**字段。消费方：`multihead_attention.cpp` 的 `Forward`。`ForwardingBuffers` 是每模型一份、跨 2 个 ModelInput 槽共享（`common_model.h:209` 的 `model_buffers_`）。
- `MultiHeadAttention::attn_gate_buffer_` — **删除**该成员；`Forward` 通过按需建立的 scope 取得 gate tensors，无 gate 时向 attention 传 nullptr。

### D. 数据兼容【真实无变更时整节删除】

- **cubin 产物名变更 ⇒ 旧缓存不复用**。`triton_kernel_files/gdn/` 下的旧 cubin 名不含 `_SSM_` 段，新代码按新名解析 ⇒ 解析失败即 `KLLM_THROW`（`triton_wrapper.cpp`）。
  **这是有意的**：宁可启动期显式失败，也不静默用旧 dtype 的 cubin 错算。
  **迁移方式**：删掉 `triton_kernel_files/gdn/` 下受影响的 cubin + json + ptx 三件组，让 ensure 重新生成（refer `gdn-cubin-ensure-idempotent-trap`）。
- **rec state 的 dtype 由 fp32 变 bf16 ⇒ 池内已落盘的历史 state 不再是同一种表示**。但该池是进程内常驻、不落盘、不跨版本复用，故无跨版本迁移问题。
- **`mamba_ssm_dtype` 配置项删除**：checkpoint 的该字段不参与运行时配置；解析日志显示生效的 `rec_state_dtype=bf16`。

### E. 测试要点【必填】

- **T01**（映射 §G T01）：`gdn_block_layout_test` 的手算几何用例按 bf16 口径更新期望值（rec_slot 32→16、layer_stride 104→88、slot_stride 208→176、total 1040→880）⇒ 通过 / 不通过。
- **T02**（映射 §G T02）：MTP 几何用例（layer_stride 800→640、slot_stride 1600→1280）⇒ 通过 / 不通过。
- **T03**（映射 §G T03）：`gdn_kernel_launch_test` 的 chunk_h / packed_decode / fused_recurrent_fwd 三个用例按 `_SSM_bf16` 名 launch 成功；**判据是"PASSED 而非 SKIPPED"**（SKIP 说明产物没找到，等于没验到）。
- **T04**（映射 §G T06）：`schedule_config_parser_test` 全过；特别是 linear-attn + 开关关闭时 `block_token_num` 仍为 64。
- **T05**（映射 §G T07）：`qwen3_5_test` 的 64/256 快照任务用例，覆盖 prefill 发布/恢复及 MTP 跨块；CUDA 单测需在 GPU 环境执行。
- **T06**（映射 §G T05）：220 bench PC on 口径，27B 四指标落区间 `47-62 / 0.219-0.243 / 0.73-0.75 / 135-160`；35B 落 `31-33 / 0.31-0.32 / 0.66-0.68`。
- **T07**（本阶段补充）：`gated_deltanet_layers_test` 全过（覆盖 layout 参数从 `GdnBlockLayout` 取之后 layer 的初始化路径）。
- **T08**（本阶段补充）：`qwen3_5_config_parser_test` 全过（覆盖 `mamba_ssm_dtype` 字段删除后解析器与测试同步）。
- **T09**（映射 §G T04）：build-ahead 开（`max_pp_batch_num=2`）下起 27B 服务 ⇒ 正常 ready / 无越界崩溃 / 两槽 state 池 byte 数不翻倍。剔除调度器改动后的双槽验证由用户执行，尚未确认结果。

### F. 灰度回滚【真实无变更时整节删除】

- **灰度**：无独立开关。dtype 是编译期常量，随二进制整体生效。
- **回滚**：整分支 revert。**不建议只回退 bf16 部分** —— 那会打破不变量 I-1（layout / wrapper / cubin 三处必须同改），留下一个"名字是 bf16、实际按 fp32 步进"的错配。
- **分阶段**：Phase A~E 之间无运行时开关，但 A→B 必须同批（cubin 名与 C++ 解析名必须同时生效）；C/D/E 可单独 revert 而不影响 A/B。

### G. 风险待办【必填，可为空】

- **R-1（精度）**：rec state 由 fp32 降 bf16，长上下文下递归累加的误差未单独评估。已知 220 bench（短输入）与 Mavis 0.3 档（6.5k 上下文）四指标全落区间；**≥32k 上下文的精度对拍未做**。
- **R-2（构建环境）**：本分支 rebase 到新 master 后，构建要求 triton 3.7.1 + humming-kernels 0.1.13；沿用旧的 `DISABLE_FORCE_INSTALL_HUMMING=1` 会让 configure 直接失败。这是**环境问题不是代码问题**，但会让 review 者在本机复现构建时踩坑。
- **R-3（未验证路径）**：本次的 cubin 是 dtype 变更**之后**、triton 3.7.1 **之前**生成的。triton 升 3.7.1 后没有重新生成过 GDN cubin（cubin 是 AOT 二进制、运行时由 driver 加载，不走 triton）。**"用 3.7.1 重新生成 GDN cubin"这条路径本次未被验证**。

### Env 执行环境提示【必填，本项目新增】

- **本次改动能否在编码环境内做语法/类型级自检？** **能做局部 C++ 自检**。当前本地没有 CUDA；8×H20 是历史验证环境，当前 CUDA 编译与 GPU 单测需在该类环境执行。
- **是否涉及需要容器内才能验证的行为？** **是**——GDN cubin 的加载与 launch 需要 GPU + 已生成的 cubin；220 bench 需要起真实服务。
- **建议的验证范围（增量单测目标）**：
  `gdn_block_layout_test`、`gdn_kernel_launch_test`、`gated_deltanet_layer_test`、`gated_deltanet_layers_test`、`qwen3_5_test`、`qwen3_5_config_parser_test`、`schedule_config_parser_test`
- **是否预判需要集成测试？** **是**，理由：bf16 化的影响最终体现在生成质量上，单测只覆盖几何与 launch，覆盖不到数值；且 gate buffer 共享、双槽共池的正确性只有在真实多请求并发的服务里才能暴露。
  建议的自动化程度：**可全自动**（220 bench 脚本化，判据是与 torch 参考 CSV 比落区间）。
