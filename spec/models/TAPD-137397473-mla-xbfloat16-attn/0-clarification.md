---
spec_version: "1"
spec_type: change
id: "no-tapd-mla-xbfloat16-attn-20260821"
status: draft
subdomain: models
cross_subdomains:
  - cache_manager
complexity: L
work_type: feature
---

### A. 工作类型（work_type）

`feature` — 功能实现（新增能力/配置/对外行为）

次要动机：性能优化（xbf16 attention kernel 在昆仑硬件上预期比 bf16 快），但本次以"新增 xbf16 计算路径 + runtime_config 开关"为交付物，归为 feature。

### B. 目标

**现状背景**：Ksana_kunlun 的 MLA（Multi-head Latent Attention）路径当前仅支持 bf16/fp16 两种 dtype 派发（通过 `DISPATCH_BY_DTYPE_AND_KVTYPE(inter_data_type_, kv_cache_dtype_, ForwardT, ...)` 宏）。而 xsglang 已通过 `ENABLE_FAST_BFP16_ATTN` + `ENABLE_FAST_BFP16` 环境变量实现了 xbfloat16（昆仑硬件特有的 2 字节浮点格式，与 float16 位数一致但编码不同）的 attention cast 路径，在 KV cache 写入、RoPE、attention kernel 等关键位置做 bf16↔xbf16 cast，以利用昆仑硬件对 xbf16 的加速。

**改动目标**：在 Ksana_kunlun 的 MLA attention 路径（prefill no-prefix / prefill chunked-prefix / decode 三路径）中新增 xbfloat16 计算路径，通过 `runtime_config.enable_fast_bfp16_attn` 单一开关控制（默认关闭），在 RoPE、KV cache 写入/读取、flash/paged attention kernel、absorb 路径 bmm、输出 cast 等关键位置做 bf16↔xbf16 cast。底层 xBLAS/xflashinfer/xfa SDK 已原生支持 `xbfloat16` 模板参数，本次只需打通 Ksana 侧的类型派发和 wrapper 层。

**一句话结论**：**为 MLA attention 三路径（prefill/prefill-chunked/decode）+ absorb bmm 新增 xbf16 计算路径，通过 runtime_config 单开关控制，默认关闭天然回退 bf16。**

### C. 非目标

- 不新增 `TYPE_XBFLOAT16` 到 `DataType` 枚举，不侵入 `DISPATCH_BY_DTYPE_AND_KVTYPE` 宏（避免波及全项目所有 layer）
- 不改动标准 MHA 路径（`MultiheadAttention` + `FlashAttention` + `PagedAttention`），本次仅限 MLA
- 不支持 DSA（DeepSeek Sparse Attention / Indexer，`use_dsa_=true`）路径，DSA 路径仍走原有 bf16
- 不修改 buffer 分配逻辑（xbf16 与 bf16 共享 `uint16_t` 存储，`reinterpret_cast` 安全）
- 不做 o_proj（int8 gemm）的 xbf16 适配，o_proj 输入仍为 bf16
- 不做 fused_lora_a_proj / q_b_proj / rmsnorm_split_col 的 xbf16 适配，这些投影输出仍为 bf16

### D. 影响面

涉及的模块/接口/配置/推理路径：

**Kernels 层（类型派发 + wrapper）**：
- `csrc/kernels/kunlun/basic_kernel_wrapper.h` — 新增 `xbfloat16_t` 类型别名 + `XdnnType<xbfloat16_t>` 特化
- `csrc/kernels/kunlun/attention_kernel_wrapper.h` — 新增 cast helper / cast 版 KV cache wrapper 声明
- `csrc/kernels/kunlun/attention_kernel_wrapper.cpp` — 新增 xbf16 trait 特化 + 显式模板实例化 + cast helper 实现

**Layers 层（attention 前向分支）**：
- `csrc/layers/attention_layer.h` — 新增 `enable_fast_bfp16_attn_` 成员变量
- `csrc/layers/kunlun/attention_layer.cpp`（或对应 Init） — 从 runtime_config 读取开关
- `csrc/layers/kunlun/flash_mla_attention_layer.cpp` — `ForwardT` + `ForwardMlaChunk` 新增 xbf16 分支
- `csrc/layers/kunlun/paged_mla_attention_layer.cpp` — `ForwardT` 新增 xbf16 分支

**Modules 层（attention 编排）**：
- `csrc/modules/attention/multihead_latent_attention.cpp` — 构造函数读取 runtime_config，传递开关给子 layer；absorb bmm（w_uk_t / w_uv）的 xbf16 适配

**配置层**：
- `csrc/configure/schedule_config_parser.h` — `RuntimeConfig` 新增 `enable_fast_bfp16_attn` bool 字段
- `csrc/configure/schedule_config_parser.cpp` — 解析开关（从 yaml/env 读取，具体接入方式见 design 阶段）

### E. 行为不变量

- 开关关闭时（`enable_fast_bfp16_attn=false`），MLA attention 行为与改动前完全一致（走原 bf16 路径），数值结果不变
- 开关开启时，attention 输出（`o`）的 dtype 必须与开关关闭时一致（最终都回到 bf16 交给 o_proj），不能把 xbf16 泄漏到 o_proj 及下游
- KV cache 存储格式由开关决定：开启时存 xbf16，关闭时存 bf16；同一推理过程中不能中途切换（开关在模型初始化时固定）
- xbf16 路径不影响 DSA 路径（DSA 模型 dispatch 到专门 layer，不会进入 `FlashMlaAttentionLayer`，无需额外守卫）
- buffer 内存布局不变：xbf16 复用 bf16 的 `uint16_t` 存储，`reinterpret_cast` 在指针层面是 no-op，不新增/不扩大 buffer 分配
- absorb bmm（w_uk_t / w_uv）在 xbf16 路径下通过 tensor dtype dispatch 混合类型：xbf16 数据标记 `dtype=TYPE_FP16`，bf16 数据标记 `dtype=TYPE_BF16`。w_uk_t 输入 bf16 输出 xbf16，w_uv 输入 xbf16 输出 bf16。`Bmm` 类不改，`BatchedMatMulLayer::Forward` 根据 `a.dtype != output.dtype` 判断混合类型

### F. 功能分支

- **分支1（主路径）**：`enable_fast_bfp16_attn=true` + 非 DSA 模型 → 走 xbf16 路径
  - prefill (no prefix)：RoPE bf16 → cast q/k/v bf16→xbf16 → KV cache write（内部 dispatch fused cast+write） → flash attention xbf16 → merge bf16 → 输出 bf16
  - prefill (chunked prefix)：gather xbf16 → kv_b_proj → self-attn xbf16 + cross-attn xbf16 → merge bf16 → 输出 bf16
  - decode：q bmm bf16→xbf16（混合类型，含 rope 预留） → RoPE v2（query out-of-place bf16→xbf16, key inplace bf16） → KV cache write（fused cast+write） → paged attention xbf16 → 输出保持 xbf16
  - absorb bmm：w_uk_t 输入 bf16 输出 xbf16、w_uv 输入 xbf16 输出 bf16（通过 Bmm 类封装的混合类型 dispatch）
- **分支2（兼容路径）**：`enable_fast_bfp16_attn=false` → 走原 bf16 路径（不变）
- **分支3（互斥路径）**：DSA 模型不会 dispatch 到 `FlashMlaAttentionLayer`（有专门的 DSA layer），无需额外守卫
- **失败路径1**：开关开启但底层 SDK 某个 kernel 不支持 xbf16 模板 → 编译期报错（显式实例化缺失）或运行时报错（wrapper 返回非 0）
- **失败路径2**：xfa `flash_attention_context_vllm<xbfloat16>` 缺少 SDK 实例化 → 链接期 undefined symbol

### G. 建议测试点

- id: T01
  scenario: 开关关闭时，MLA attention（prefill + decode）输出与改动前基线一致
  expect: 输出 tensor 与 bf16 基线逐元素误差 ≤ 1e-3（fp16 精度量级）
  covers: invariant-1（开关关闭行为不变）
  check_type: unit
  check_id: mla_attn_bf16_baseline

- id: T02
  scenario: 开关开启时，MLA attention 三路径（prefill no-prefix / prefill chunked-prefix / decode）输出 dtype 为 bf16，数值合理
  expect: 输出 dtype=bf16；与 bf16 基线误差在 xbf16 精度范围内（xbf16 尾数位宽不同，允许较大误差但应 < 1e-2）
  covers: invariant-2（输出 dtype 不泄漏 xbf16）、functional_branch-1（主路径）
  check_type: unit
  check_id: mla_attn_xbf16_dtype_and_value

- id: T03
  scenario: DSA 模型 + 开关开启 → DSA 路径仍走 bf16，不触发 xbf16 代码
  expect: DSA 路径行为与开关关闭时一致；不调用 xbf16 kernel wrapper
  covers: invariant-4（DSA 互斥）、functional_branch-3（互斥路径）
  check_type: unit
  check_id: mla_dsa_force_bf16

- id: T04
  scenario: absorb bmm（w_uk_t / w_uv）在 xbf16 路径下，输入 xbf16 输出 bf16
  expect: bmm 输出 buffer dtype=bf16，数值与 int8×int8 反量化结果一致
  covers: invariant-6（absorb bmm dtype 约定）
  check_type: unit
  check_id: absorb_bmm_xbf16_in_bf16_out

- id: T05
  scenario: KV cache 在开关开启时存储 xbf16，decode 读取 xbf16 参与计算
  expect: KV cache 写入后数据为 xbf16 编码；decode 读取后 attention 数值正确
  covers: invariant-3（KV cache 格式由开关决定）、functional_branch-1（decode 路径）
  check_type: sandbox
  check_id: kv_cache_xbf16_roundtrip

### H. 资源/硬件约束

- 仅限昆仑硬件（`ENABLE_KUNLUN` 编译宏），其他后端（nvidia/ascend/zixiao）不涉及
- 依赖 xBLAS / xflashinfer / xfa SDK 已支持 `xbfloat16` 模板参数（设计文档已确认支持情况，除 `dpsk_prefill_rotary_embedding` / `dpsk_decode_rotary_embedding` 两个 RoPE kernel 的混合类型支持待确认）
- 额外显存开销：无（xbf16 复用 bf16 存储，不新增 buffer）；额外 launch 开销：prefill 约 2-3 次 cast，decode 约 1-2 次 cast

### I. 回退方案

- `enable_fast_bfp16_attn` 默认 `false`，不显式开启时全部走原有 bf16 路径，零行为变化
- 回退操作：将配置项设为 false 或移除配置项即可，无需重新编译（runtime_config 级别开关）
- 若发现 xbf16 路径有正确性问题，可通过配置项一键回退到 bf16，不影响已部署模型

### J. 风险备注

- **风险1（RoPE 混合类型）**：xsglang 的 `dpsk_decode_rotary_embedding_v2` 支持 query(bf16) → output(xbf16) 的 out-of-place 操作，而 Ksana 的 `XpuDpskDecodeRotaryEmbedding` 当前只支持单一类型 `T`。若 SDK 的 `infer_ops::dpsk_decode_rotary_embedding` 不支持混合类型模板参数，需在 RoPE 前额外做一次 bf16→xbf16 cast（多一次 launch）。影响：decode 路径性能略降，但不阻塞正确性。
- **风险2（int8 GEMM 输入类型）**：absorb bmm（`attn_w_uk_t_bmm_` / `attn_w_uv_bmm_`）底层走 int8 quant + int8×int8 bmm。当前 `XpuInt8ScaledMM` 是否支持 xbf16 输入（`quant2d` 能否把 xbf16 量化为 int8）需在 design 阶段确认。若不支持，需在 bmm 前 cast 回 bf16（多一次 launch）。
- **风险3（buffer 别名安全）**：xbf16 和 bf16 共享 `uint16_t` 存储，同一 buffer 可能在不同阶段被按不同类型解释。若 RoPE inplace 操作把 bf16 数据原地改写为 xbf16，而后续路径仍需 bf16 数据，会破坏数据。需确保 cast 是 out-of-place 或在 kernel 内部完成，且 inplace 操作的 buffer 后续不再以 bf16 读取。
- **风险4（xsglang 路径差异）**：xsglang 的 absorb 路径用 `mla_int8_bmm`（query 量化为 int8 再 bmm），Ksana 的 `attn_w_uk_t_bmm_` / `attn_w_uv_bmm_` 底层实现可能不同。对标 cast 位置时需确认 Ksana bmm 的输入输出 dtype 控制方式，不能盲目照搬 xsglang 的 cast 时序。

### K. 需要人确认的点

- [x] [BLOCK] 工作类型确认为 `feature`（已确认）
- [x] [BLOCK] 改动范围包含 absorb 路径 bmm（w_uk_t / w_uv）（已确认包含）
- [x] [BLOCK] 开关方案改为 runtime_config 配置项 `enable_fast_bfp16_attn`（已确认单 bool）
- [x] [BLOCK] 仅 MLA attention，不包含标准 MHA（已确认）
- [x] [BLOCK] 不支持 DSA 路径（已确认，DSA 强制走 bf16）
- [x] [BLOCK] 回退方案为开关默认关闭（已确认，无需编译期开关）
- [x] [?] runtime_config 的解析入口：是从 yaml 配置文件读取，还是从环境变量读取后写入 runtime_config？当前 `enable_o_proj_out_of_dp` 走的是 `std::getenv` → `runtime_config_` 路径，建议沿用同样模式。 → **沿用 `std::getenv` → `runtime_config_` 模式，环境变量名 `KLLM_ENABLE_FAST_BFP16_ATTN`（由 change-plan Phase B 查实）**
- [x] [?] 是否需要在 `examples/` 的 yaml 示例中补充 `enable_fast_bfp16_attn` 配置项说明？ → **需要在 `examples/ksana_llm_kimi_k26_kunlun.yaml` 和 `examples/ksana_llm_kimi_k26_kunlun_light.yaml` 中补充配置说明（用户明确要求，由 change-plan Phase B 查实）**
- [x] [AUTO?] 现有单测文件 `tests/` 是否有 MLA attention 的对比测试框架可复用？ → **需新建测试文件 `kunlun_mla_xbf16_test.cpp`，现有 `tests/` 仅有 `kunlun_attention_kernel_test.cpp` 且不直接覆盖 MLA xbf16 路径（由 change-plan Env 节查实）**
