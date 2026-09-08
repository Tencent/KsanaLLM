---
spec_version: "1"
spec_type: change
id: "no-tapd-gdn-kunlun-triton-flat-20260831"
status: draft
subdomain: models
cross_subdomains: []
complexity: M
work_type: feature
---

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增能力/配置/对外行为；本需求同时携带昆仑编译兼容与 Triton 版本锁两项修复，以 FlatKernel 直连为主体）

### B. 目标（goal）
现状：refact/qwen35-cache 上 GDN 侧积压三块未合入的改动——①昆仑 XPU 上 qwen3_5 模型代码无法编译（裸 CUDA 调用、cublasHandle_t 类型、GDN 计算 kernel 只实现于 NVIDIA）；②Triton 3.6 的 value-1 arg specialization 会从 kernel signature 中 strip 恒为 1 的参数，使后续参数槽位错位，C++ 侧按固定槽位传参会拿到错位数据（fused_moe 曾出乱码），而 vendored GDN kernel 依赖固定 ABI；③GDN prefill 六链 kernel 链每层 80-105μs（27B/35B），FlashInfer sm_90a FlatKernel 已探明可直连（AOT 探针 82s 编译通过、C wrapper 与 python API ULP 级一致）。

目标：一次 commit 落地三块——①昆仑 XPU 编译兼容（设备抽象层化 + 非 CUDA 平台排除 model 实现，CI 编译跑通）；②Triton 版本锁 [3.2, 3.6)（`_compat.py` 启动断言 + generator 生成期参数类型自检）；③FlashInfer FlatKernel sm_90a AOT 直连（`gdn_flat_bridge.{h,cu}` + `KLLM_GDN_PREFILL_BACKEND=auto/flat/six` dispatch + 独立 `gdn_flat_kernel` cmake target），27B/35B prefill 提速 1.5-1.85× 且 220 bench 无回归。

### C. 非目标（non_goals）
- 不含 FlatKernel 默认翻转决策本身：auto 模式的默认行为（SM90+形状满足即用 flat）已随本 commit 落地，但"是否在正式发布配置默认开启"由用户后续拍板（见 §K）
- 不含自研融合 kernel v0.3（in-house 备选，custom_fuse_gdn_core 项目，二期 CUDA fork 参考）
- 不含 C++ 数值对拍单测（bridge 输出 vs 六链逐位对比）——已由 220 bench + flat profile 双验证替代，单测补写待拍板
- 不含昆仑侧运行时验证（昆仑 CI 无 GPU runner，平台侧决策；本 commit 只保证昆仑编译兼容）

### D. 影响面（impact_surface）
- 昆仑编译兼容（5 文件）：
  - `csrc/layers/gated_deltanet_layer.h`：全局命名空间 `struct cublasContext; typedef cublasContext* cublasHandle_t;`（昆仑无 cublas_v2.h，cublasHandle_t 自声明，与 cublas_v2.h typedef 同型不冲突）
  - `csrc/layers/gdn_forward_driver.{h,cpp}`：`CopyGdnSlot`/`ClearGdnSlot` 的 `cudaStream_t` → `void*`（昆仑 `GetPrimaryComputeStream().Get()` 返回 `XPUStream` 不能转 cudaStream_t；实现内 cast 回）
  - `csrc/models/qwen3_5/qwen3_5_common.cpp`：两处裸 `CUDA_CHECK(cudaMemcpyAsync/cudaMemcpy2DAsync)` → 设备抽象层 `MemcpyAsync`/`Memcpy2DAsync`（照 k3 模式）
  - `csrc/models/qwen3_5/qwen3_5_model.cpp`、`qwen3_5_moe/qwen3_5_moe_model.cpp`：`cudaStream_t stream` → `auto stream`（NVIDIA/昆仑双平台）
  - `csrc/models/CMakeLists.txt`：非 CUDA 平台从 glob 中排除 `qwen3_5(_moe)?_(model|mtp_layer|mtp_draft_model)\.cpp`（保留 config_parser/weight_loader 供昆仑 CPU 测试）
- Triton 版本锁（2 文件）：
  - `3rdparty/LLM_kernels/.../gdn/_compat.py`：`assert (3, 2) <= version.release[:2] < (3, 6)`（vendored GDN cubin 的 C++ 传参契约依赖 [3.2, 3.6) 的 ABI；3.3.1 实测显式槽位与 3.2 逐位一致、仅尾部 scratch 追加数不同，TRITON_ARGS 固定 +2 对 0/1/2 都安全）
  - `3rdparty/LLM_kernels/.../gdn/cubin_gen/fused_conv_post_c1.py`：generator 断言从 `_runtime_param_count` 精确计数改为 type-sequence validation（前 N 槽逐位同型 + 尾部全为 scratch 指针；3.x 尾部会追加 0~2 个 u64.ptr scratch，精确计数必挂）
- CI 编译修复与测试对齐（4 文件，CI 反馈轮）：
  - `csrc/layers/nvidia/gated_deltanet_layer.cpp`：`if (use_flat)` 是普通 if——宏未定义（无 flashinfer 构建）时编译器仍对其分支做名字查找，`gdn_flat_prefill` 未声明致 CI 编译失败（本地 ENABLED 配置掩盖）；修复=flat 调用块整段包进 `#if defined(KLLM_GDN_FLAT_ENABLED)`，六链体在宏未定义时独立成块；另删死变量 `L`
  - `csrc/layers/CMakeLists.txt`：桥启用条件从"非空"加固为"非空 + 目标头 EXISTS"（防 cache 被外部 -D 污染时 ENABLED 但编译失败）
  - `csrc/models/qwen3_5/qwen3_5_test.cpp`、`qwen3_5_moe/qwen3_5_moe_test.cpp`：孤儿测试（未注册进 CMakeLists，bin/ 产物为 8-28 遗留）对齐 unordered_set API——`gdn.layer_types`（vector<char>，字段已随 master 定案删除）→ `gdn.IsFullAttentionLayer(layer_idx)`
- FlatKernel 直连（6 文件）：
  - `csrc/layers/nvidia/gdn_flat_bridge.{h,cu}`（新增）：`gdn_flat_prefill(...)` C ABI——FlashInfer `flat::launch_delta_rule_prefill_kernel_gbai` 的 AOT 直连，g→α=exp(g) 适配 + state 池 gather/scatter + h0_offsets 寻址在桥内（stream-ordered，无宿主同步）
  - `csrc/layers/nvidia/gated_deltanet_layer.cpp`：`KLLM_GDN_PREFILL_BACKEND` dispatch（auto/flat/six + `IsSm90()` 单次缓存探测 + flat_shape_ok 约束检查 + `KLLM_GDN_FLAT_TIMING=1` 耗时埋点）+ 桥未编入时的强制 flat 报错/自动回退告警
  - `csrc/layers/CMakeLists.txt`：`gdn_flat_kernel` STATIC target（CUDA 20 + sm_90a + FLAT_SM90A_ENABLED + flashinfer 自带 CUTLASS 4.5 include 隔离）；flashinfer data/include 探测失败时桥自动禁用（`KLLM_GDN_FLAT_ENABLED` 不定义），不影响常规构建

本次**不涉及**：六链 kernel 本体、state 池布局、模型 forward 主链路（bridge 只替换 prefill 的 chunk 段）。

### E. 行为不变量（invariants）
- 六链路径在任意 triton ∈ [3.2, 3.6) 下生成的 cubin 显式参数槽位与 3.2 逐位一致（13 个 GDN kernel 已用隔离 TRITON_CACHE_DIR 逐位对比 PTX .param 验证）；[3.2, 3.6) 之外启动即断言失败，不静默生成错误 cubin
- `KLLM_GDN_PREFILL_BACKEND` 语义：`flat`=强制 flat（非 SM90/形状不满足/桥未编入时报错）、`six`=强制六链、`auto`=SM90 且 head_k==head_v(≤128,%8==0)+num_v_heads 为 num_k_heads 整数倍+bf16 时用 flat，否则六链——任何输入都落到合法路径，不产生未定义行为
- bridge 输入输出边界与六链一致（o_delta 出，g/beta 输入），数值等价性由 220 bench（exact 32/lev 0.3076/rouge_w 0.6638，达标区间内）+ flat profile（27B 1.85×/35B 1.50×，与 vllm FlatKernel 打平）实证
- 昆仑平台：qwen3_5 model 实现不参与编译（非 CUDA glob 排除），config_parser/weight_loader 保留（昆仑 CPU 测试在用），权重操作全部走设备抽象层
- NVIDIA 平台行为与合入前一致（六链路径零改动；flat 仅在 env 显式开启或 auto 条件满足时生效）

### F. 功能分支（functional_branches）
- `KLLM_GDN_PREFILL_BACKEND` 未设置 → auto（默认）；SM90+形状满足 → flat，否则六链 + 日志说明
- 桥未编入（构建时缺 flashinfer data/include）→ `KLLM_GDN_FLAT_ENABLED` 未定义：SM90 上告警一次回退六链；env=flat 时报错（提示用 env-ksana 重建）
- 形状不满足 flat 约束（head_k != head_v / >128 / 非 %8 / bf16 以外 dtype / v_heads 非 k_heads 整数倍）→ auto 回退六链，flat 强制报错
- 非 SM90（H20 之外 arch，如昆仑/旧卡）→ 恒六链；env=flat 时报错
- Triton 版本断言失败 → `_compat.py` import 即抛 AssertionError（cubin 生成与 ensure 均被阻断），不产生带病 cubin

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: env-ksana（triton 3.3.1）下 ensure 重新生成 13 个 GDN kernel cubin
  expect: generator type-sequence 断言通过（前 N 槽同型 + 尾部 scratch ptr），gated_deltanet_layers_test 1/1 PASSED
  covers: E-invariant-1 / F-triton-lock
  check_type: unit
- id: T02
  scenario: gdn_block_layout_test（ClearGdnSlot 免零化契约等 13 例）
  expect: 13/13 通过（stream void* 化不改变语义）
  covers: E-invariant-4
  check_type: unit
- id: T03
  scenario: 35B 服务 + 220 bench（tag 331，tp2，triton 3.3.1）
  expect: exact 32/220、lev 0.3076、rouge_w 0.6638——全部落在 35B 判定区间（exact 31-33 / lev 0.31-0.32 / rouge_w 0.66-0.68；lev 低于下限 0.0024，历史达标记录 0.304-0.311 同区间）
  covers: E-invariant-3
  check_type: integration
- id: T04
  scenario: 27B/35B flat profile（KLLM_GDN_PREFILL_BACKEND=flat，nsys 同口径）
  expect: 27B GDN core 99.87→53.90μs/层（1.85×）、35B 80.54→53.78μs/层（1.50×），vs vllm FlatKernel 打平（±0.5%）
  covers: E-invariant-3
  check_type: integration
- id: T05
  scenario: 非 SM90 / 形状不满足时 auto 回退
  expect: 日志标明回退六链，输出正确（与合入前一致）
  covers: F-non-sm90 / F-shape-fallback
  check_type: manual

### H. 资源/硬件约束（resource_constraints）
- FlatKernel cubin 为 sm_90a 特化，仅 SM90（H20）可加载；其他 arch 必须走六链
- triton 版本断言依赖 env-ksana（[3.2, 3.6)）；其他环境跑 GDN cubin 生成会启动即失败（有意为之）
- 220 bench 需 8×H20 空闲卡（本次 GPU 0/1）+ 真实 35B checkpoint；flat profile 需 nsys 抓取环境

### I. 回退方案（rollback）
- MR 级回退：revert `de7aa5f0` 即回到合入前（六链路径未动，回退后行为与之前逐位一致）
- 运行时回退：`KLLM_GDN_PREFILL_BACKEND=six` 强制六链，无需改代码
- 构建级回退：删掉/绕过 `gdn_flat_kernel` target 即回到无 bridge 构建（dispatch 侧 `KLLM_GDN_FLAT_ENABLED` 未定义自动回退六链）

### J. 风险备注（risk_notes）
- flat 路径的数值等价性只由 220 bench + profile 间接验证（无 C++ 对拍单测）——bridge 对 g/β 的 exp 适配若在极端长度/长尾衰减上偏差，单测缺失会延迟暴露（已由 220 全量 220 条覆盖兜底）
- Triton 版本锁是硬断言：未来升级 triton ≥3.6 必须先解 ABI（scratch 追加数 + value-1 strip）才能放开——这是有意收紧，防止 8-26 服务乱码类事件复发
- 昆仑侧只验证了编译兼容（本机 NVIDIA 编译 + 单测）；昆仑实际编译/运行需 CI 平台验证，存在残余不确定性
- flashinfer data/include 依赖环境探测：换环境后若 flashinfer 未装，flat 桥静默禁用（有日志），六链兜底——性能回退而非错误

### K. 需要人确认的点（待确认清单）
- [x] [BLOCK] 需求目录补写模式：为已合入 commit `de7aa5f0` 补 spec/ 需求目录以满足 CI 文档规范（源分支相对目标分支在 spec/ 下新增目录 + 0-clarification.md + 4-reviews/）——已确认（2026-08-31，用户指示"安装 skill 重新写 spec 后 amend push"）
- [ ] [?] FlatKernel 是否作为正式发布默认（auto 已默认 flat on SM90）——待用户拍板（当前 auto 语义已随 commit 落地）
- [ ] [?] C++ 数值对拍单测（bridge vs 六链逐位对比）是否补写——待用户拍板
- [ ] [?] 昆仑 CI 是否有 GPU runner（repo 无 CI 配置，平台侧决策；repo 已就绪）——平台侧待定
