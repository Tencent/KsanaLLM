---
spec_version: "1"
spec_type: change
id: "no-tapd-upgrade-humming-0.1.13-20260914"
status: draft
subdomain: models
cross_subdomains: []
complexity: L
work_type: feature
---

# 需求澄清：升级 humming-kernels 0.1.5 → 0.1.13

> 素材来源：`upgrade-humming-0.1.13` 分支（基于 upstream/master）的 4 个 commit（bb9ce4302 / feaccdeb2 / c86871a22 / 2d1dd5d46），口述澄清补档。
> 复杂度定档说明：单子域单仓，但改动性质维度（修改安装方式、kernel 签名、cache key 格式等对外接口）且需向后兼容（新旧 cubin 缓存混存）命中 L 档，按"就高不就低"定为 L。

### A. 工作类型（work_type）【必填，先于目标】

`feature` — 功能实现（依赖升级带来的能力/对外行为适配：新 API 适配、cache key 版本化、安装方式变更）

- 主动机：跟随上游演进（0.1.5 已落后多个版本，且旧版启发式需本地 `_fix_block_k_divisibility` 兜底等历史负担）
- 次要动机：安装链道治理——`requirements.txt` pin PyPI wheel 替代 CMake 构建期 `pip install git+...`，摆脱构建期网络依赖

### B. 目标（goal）

现状：本仓 humming 集成（FP4 W4A16/W4A8 MoE GEMM 的 JIT 方案）vendored 自 humming-kernels 0.1.5（pin git commit `d596b9f`，由 `preprocess/CMakeLists.txt` 构建期自动 `pip install git+https://...`，依赖网络且与 requirements 管理脱节）。

**目标：将 humming-kernels 从 0.1.5 升级到 0.1.13（PyPI wheel，pin 于 `requirements.txt`；CMake 改为配置期版本校验），适配 0.1.13 的 API 变化（`WeightScaleType` 枚举、`KernelRuntime` 初始化流程、TMA B 描述符布局、fp8 quant kernel 签名），并通过 cache_key 嵌入 `hv<版本>` 前缀实现 cubin 缓存版本化隔离——升级后旧缓存无需手动清理，新旧缓存可安全混存。**

### C. 非目标（non_goals）

- 不启用/不适配 SM100/SM120 新路径：`mma/mxmma.cuh`、`mma/all.cuh`、`datatype/dequant_native.cuh`、`memory/g2s_loader/loader_bs2.cuh` 等随包 verbatim 同步，但 KsanaLLM SM90 WGMMA 路径不使用
- W4A16 不做 GEMM2 配置注入：0.1.13 上游 `select_indexed_a16` 已覆盖（bn=512 宽 tile 实测 profiling 胜出），注入会误删上游低 M 候选；W4A8 保留注入（上游无 indexed-A16 策略）
- 不手动清理/迁移旧 cubin 缓存：`hv<版本>` 前缀自动隔离
- 不改变 17 个 kernel 的运行时参数 ABI 及 C++ launcher 对外接口

### D. 影响面（impact_surface）

- `requirements.txt` — 新增 `humming-kernels==0.1.13` pin
- `3rdparty/LLM_kernels/cmake/nvidia.cmake` — 默认 triton 版本 3.2.0 → 3.7.1（`KSANA_REQUIRED_TRITON_VERSION`）
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/others/humming/`（主要影响面）：
  - `jit/humming_tool.py`、`jit/humming_tool_test.py` — API 适配主体（枚举 GROUP_TENSOR→GROUP、monkey-patch 新增 `current_context`、fallback 重写为合法 INDEXED 配置、variant stages 去 S2、warp_n cap、移除 `_fix_block_k_divisibility`、GEMM2 注入仅 W4A8）
  - `jit/humming_jit_compiler.cpp`、`jit/humming_jit_compiler.h` — cache key 版本前缀（`kHummingTargetVersion`）等
  - `launcher/launcher.cu` — `BuildTmaB` 适配 0.1.13 新布局（innermost pack_size_k、middle bn*bits/32）
  - `preprocess/CMakeLists.txt` — 自动安装改为配置期版本校验（`HUMMING_KERNELS_VERSION`）；`preprocess/pack_weight.cu` — `pack_weight_kernel` 增加 num_elements 参数、grid 改 ceil
  - `include/humming/` — 57 个 `.cuh` 同步（0.1.5 的 52 个 → 0.1.13；56 个逐字节一致 + `hadamard_quant.cuh` 保留 SM120 本地补丁）；nvcc flags 加 `--diag-suppress 1444`
  - `MIGRATION_TRACKING.md`、`include/README.md` — 迁移文档同步
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/moe/humming_triton_fp8_quant/generate_triton_fp8_quant.py` — 适配 0.1.13 kernel 签名（新增 flag 固定为 legacy 等价值、`launch_pdl`/`USE_PDL`）
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/flash_mla/CMakeLists.txt`、`flash_sparse_mla/CMakeLists.txt` — 移除 ptxas `-v`（verbose 输出）
- 推理路径：FP4 W4A16 / W4A8 MoE（`HummingFusedWfp4A16MoeLayer` / `HummingFusedWfp4Afp8MoeLayer`，经 layer 工厂选择，上层调用方无需改动）

### E. 行为不变量（invariants）

- cubin cache_key 以 `hv0.1.13` 为前缀，Python `_make_cache_key` 与 C++ `kHummingTargetVersion` 两侧拼接一致；0.1.5 时代旧缓存目录与新版互不命中
- fp8 quant cubin 为 6 个运行时参数布局（x/xq/scale 指针、stride_x、num_blocks、M_ROWS）：`M_ROWS` 是 0.1.13 的**运行时参数**（非 constexpr），C++ launcher（triton_wrapper.cpp `InvokeHummingFp8Quant`）补传该槽位（传 `num_tokens`，6 显式 + 2 隐式 Triton scratch = 8，与 cubin KPARAM_INFO 8 槽严格相等）；其余新签名 flag（M_MAJOR/MX_PACK/HAS_GLOBAL_SCALE=False、SCALE_DTYPE=float32、global_scale_ptr=None）烘焙为 legacy 等价的编译期常量。（SR-1 回写 2026-09-20，原表述 "5 个运行时参数 + 全部烘焙" 对 M_ROWS 的性质描述有误；对应修复 FIX-1 已由 85f226af3 落地）
- heuristic 候选在全 M 范围（含 FP8 small-K large-N，如 K=384、N>4096）均满足 `size_k % block_k == 0` 且可编译；variant 非法 override 由 `_validate_config`（`check_shape` 断言）丢弃，不产生某 M 范围无 kernel 可选的空洞
- 生成的配置均满足 0.1.13 合法性断言：stages ∈ {3,4,5}（WGMMA 断言 ≥3）、四 warp 组（`warp_shape[1] = min(base, bn//4)`）、INDEXED 配置禁 tma_a/c
- W4A16 路径 GEMM2 候选全部来自上游 heuristic（无注入）；W4A8 路径保留 stream-K + block_n=256 + 多 block_m 注入（M 分档）
- humming 路径仅 SM90a（H200）启用，非 SM90 构建不受影响
- CMake 配置期校验 `humming.__version__ == 0.1.13`，不符即 FATAL_ERROR；`DISABLE_FORCE_INSTALL_HUMMING` 跳过校验（不再承担安装职责）

### F. 功能分支（functional_branches）

- 缓存命中路径：`hv0.1.13` 前缀缓存已存在 → 直接 `cuModuleLoad`，不调 Python
- 缓存未命中路径：`humming_tool.py` 首次 JIT 生成（monkey-patch 环境：`humming.ops` stub、`prepare`/`init_sm_version`/`current_context`）
- 新旧缓存混存路径：同一缓存根目录下不同 `hv` 前缀目录隔离、互不干扰
- heuristic 兜底路径：profiling 未启用/未命中时按范围匹配 heuristic（0.1.13 上游 `build_sm90_seed_config` 全分支 K 整除）
- fallback 重写路径：heuristic config 非法时重写为合法 INDEXED 配置（禁 tma_a/c + 四 warp 组）
- variant 丢弃路径：不合法 variant（S2 stages、非整除 block_k、warp>block）构造 `HummingKernel` 抛异常即丢弃
- GEMM2 注入分流：W4A8 注入 / W4A16 跳过（由上游 `select_indexed_a16` 覆盖）
- fp8 quant PDL 路径：`USE_PDL` 烘焙 griddepcontrol 协议，C++ 以 `allow_pdl=true` 启动
- CMake 版本校验失败分支 → FATAL_ERROR，提示 `pip install -r requirements.txt`

### G. 建议测试点（suggested_tests）

> 定位（用户确认）：**仅记录已执行的验证**（commit bb9ce4302 记载，非待执行计划）。

- id: T01
  scenario: 默认测试套件 / V4Pro × heuristic+extend 两种模式全量跑（1684 cubin）
  expect: 全部通过
  covers: E2/E4（全 M 范围可编译、0.1.13 合法性断言）、F1/F2/F4/F5/F6
  check_type: sandbox
  check_id: wfp4_moe_layers_test
- id: T02
  scenario: 搜索缓存相关 14 个单测
  expect: 全部通过
  covers: E1（cache key 一致性）
  check_type: unit
  check_id: humming_tool_test
- id: T03
  scenario: 两轮 save→hit 一致性（首轮生成、次轮全缓存命中）
  expect: 两轮结果一致，第二轮全部命中缓存
  covers: F1（缓存命中路径）
  check_type: sandbox
- id: T04
  scenario: 新旧（0.1.5 / 0.1.13）cubin 缓存目录混存
  expect: key 隔离安全，互不误命中
  covers: E1、F3（兼容分支）
  check_type: sandbox

### H. 资源/硬件约束（resource_constraints）

- humming 路径仅 SM90a（H200）；CUDA 12.x nvcc JIT（`sm_90a` 硬编码）
- 无其它新增显存/通信/异构约束（用户确认）

### I. 回退方案（rollback）

- `git revert` 本分支 4 个 commit（upgrade-humming-0.1.13），四处版本引用（`requirements.txt`、`preprocess/CMakeLists.txt` `HUMMING_KERNELS_VERSION`、`humming_jit_compiler.h` `kHummingTargetVersion`、`include/README.md` 版本表）随 revert 同步回退
- 旧 0.1.5 cubin 缓存目录仍存在且可被回退后版本命中（`hv` 前缀隔离使然），无需清理
- triton 版本回退需同步 `KSANA_REQUIRED_TRITON_VERSION`（nvidia.cmake）

### J. 风险备注（risk_notes）

- **版本引用四处一致性**：漏改任一处会导致 CMake 校验失败或 C++ fallback cache key 与 Python 侧不一致（错误缓存命中/永不命中）
- **57 个 .cuh 同步覆盖本地副本**：`include/humming/` 若存在本地二次开发 diff，同步（rsync --delete）后必须 `git diff` review 重新应用——本次同步有 1 处需保留的本地修改（`kernel/hadamard_quant.cuh` 的 SM120 guard，0.1.5 时代 MR !2005 引入），已正确重新应用；未来升级必须走此流程并勿丢失该补丁
- **H200 启发式行为**：H200 走通用 `Sm90Heuristics`（block_m 最大 176），0.1.13 heuristic 重构为 `sm90_policies.py` 后输出变化，本次已过默认套件，但新形状/新卡迁移时需 `query-configs` 验证
- **USE_PDL 烘焙进 fp8 quant cubin**：C++ launcher 必须以 `allow_pdl=true` 启动，否则 griddepcontrol 协议不匹配；未来改 launcher 或再升级 humming 时需保持此契约

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [x] [?] 合入前是否补跑 H200 `query-configs` 整除抽查 — **已确认：不需补跑**（默认套件已覆盖主要形状，2026-09-14 用户确认）
- [x] [?] triton 3.2.0 → 3.7.1 对 `nvidia.cmake` 注释所列三个 Triton 生成脚本（fused_moe / fused_moe_kernel_gptq_awq / fused_moe_gptq_int4_fp8_kernel）的兼容性是否已在别处验证 — **已确认：已验证**（2026-09-14 用户确认）
- [x] [AUTO?] 上层调用方（`csrc/layers/nvidia/humming_fused_wfp4a16_moe_layer.cpp` 等、`humming_fp4_moe_layer.cpp`）无需改动（本次 diff 未触及，对外接口未变）— (N/A) → AI默认，用户已确认
- [x] [AUTO?] `cross_subdomains` 为空（改动虽涉及仓库根 `requirements.txt` 与 `3rdparty/LLM_kernels`，但均服务于 models 算子域，未触及 distributed/cache_manager/scheduler）— (N/A) → AI默认，用户已确认
