### A. 问题分析与方案总述【必填】
- 问题分析（代码调研确认的现状）：
  - **CMake 层**：`cmake/nvidia.cmake` 与 `3rdparty/LLM_kernels/cmake/nvidia.cmake` 无 SM120/120a 架构分支；顶层 `CMakeLists.txt` 的 FA3 Hopper 判定用 `_sm_first_char STREQUAL "9"` 判断，数值解析下 "120a" 会被当作 120 误判为 Hopper，在 SM120 机器上白跑 FA3 auto-build；libcurl/libzmq/tbb 子项目以 ExternalProject 方式构建，主工程 C 编译器未透传（默认 gcc 找不到 CUDA 工具链头文件）。
  - **内核层**：`blockwise_gemm.cu` 仅有 SM90/90a（wgmma）实现；SM120 无 tcgen05/wgmma，需 CUTLASS SM120 路径；`hadamard_quant.cuh` 与 `tensorrt-llm/dev/utils/quantization.cuh` 使用 `cvt.rn.satfinite.e2m1x2.f32` 内联汇编，SM120 无该指令会编译失败。
  - **注意力层**：`flash_attn_cpp_wrapper.cpp` 的 FA3 分支（`sm >= 90 && sm < 100`）与 FA2 分支（`sm >= 80`）在 SM120 上无 kernel image（FA3 依赖 Hopper wgmma）；`flash_attention_backend.cpp::DetermineAllLibraries` 的 FA3 条件 `>= 90 && < 100` 与 wrapper 分派口径不一致。
  - **DeepGEMM**：`blockwise_matmul_layer.cpp` 的 DeepGEMM 仅 SM90/90a + CUDA≥12.8 + BF16 可用，SM120 上必须禁用（`ENABLE_DEEPGEMM` 条件编译已有，需验证 SM120 构建时不误开）。
- 方案总体思路：改动已在分支 `dev_260821_pro5000_cmake` 上实现（commit `94ba76e9` 主体 + `a0099789` 清理 cmake log + `515b9180` CodeCC），本 plan 将其映射为可施工地图：**CMake 按架构变量（HAS_SM120/HAS_SM120A）条件编译**，不引入新设备宏（SM120 仍属 `ENABLE_CUDA` 后端）；**SM120 专属内核以 `ENABLE_BLOCKWISE_GEMM_SM120` 宏隔离**在 `3rdparty/LLM_kernels/`；**注意力在 SM120 上跳过 FA3/FA2 走 FA4 Python 兜底**（`flash_attn.cute.interface.flash_attn_varlen_func`，pybind 进程内调用，运行时检测可选依赖）；**无 `cvt .e2m1x2` 的量化路径加架构防护禁用 FP4/E2M1 硬件转换**。落地方式：一次合入（编译适配 + 内核 + 注意力 + 样例），真机验证矩阵见 §E。

### B. 代码定位【必填】
**Phase A — CMake/编译适配（SM120 架构支持）**
- `cmake/nvidia.cmake` — 新增 `HAS_SM120`/`HAS_SM120A` 变量（`_sm STREQUAL "120"/"120a"` 分支），供条件编译下游使用 — 涉及函数：SM arch 解析循环
- `3rdparty/LLM_kernels/cmake/nvidia.cmake` — 同上（LLM_kernels 独立 cmake 体系）
- `CMakeLists.txt`（顶层） — FA3 Hopper 判定改为字符串精确匹配 `if(_sm_val STREQUAL "90" OR _sm_val STREQUAL "90a")`，杜绝 "120a" 数值解析为 120 的误判 — 涉及函数：FA3 auto-build 判定段
- `cmake/external/libcurl.cmake`、`cmake/external/libzmq.cmake`、`cmake/external/tbb.cmake` — **参数块重构 + C/CXX 编译器条件透传**（`--reconcile` SR-3 修订，2026-08-25）：把散落的 ExternalProject `CMAKE_ARGS` 提升为 `<SUB>_CMAKE_ARGS` 变量，再 `if(CMAKE_C_COMPILER) list(APPEND ... -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER})`，并**同样透传** `-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}`。
  - 原描述「透传 C 编译器（2 行）」低估了范围：实际 libcurl.cmake 改 57 行、libzmq.cmake 改 31 行，主体是变量提升的搬移
  - `if(CMAKE_C_COMPILER)` 的条件判断是必需的：主工程 `project(... LANGUAGES CXX CUDA)` 未启用 C，`CMAKE_C_COMPILER` 可能为空，无条件透传会给子构建传一个空值
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/blockwise_gemm/CMakeLists.txt` — SM120 时 `target_compile_definitions(llm_kernels_nvidia_kernel_blockwise_gemm PRIVATE ENABLE_BLOCKWISE_GEMM_SM120=ON)`；移除调试 log（a0099789）
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/moe/CMakeLists.txt` — 构建条件扩展为 `HAS_SM90 OR HAS_SM90A OR HAS_SM120 OR HAS_SM120A`

**Phase B — SM120 原生 FP8 blockwise 内核**
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/blockwise_gemm/blockwise_gemm_sm120.cuh`（新增） — CUTLASS SM120 blockwise FP8 GEMM：`DispatchCutlassGemmBlockwiseSm120Fp8<cutlass::half_t|bfloat16_t>`（FP8 权重 + FP16/BF16 激活）+ `GetCutlassGemmBlockwiseSm120Fp8Workspace`
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/blockwise_gemm/blockwise_gemm.cu` — `#elif defined(ENABLE_BLOCKWISE_GEMM_SM120)` 分支接入 sm120 内核与 workspace；非 90/120 架构报错提示保持
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/others/tensorrt-llm/dev/utils/quantization.cuh` — SM120 架构防护：禁用 `cvt.rn.satfinite.e2m1x2.f32`（FP4/E2M1 硬件转换路径，SM120 无该指令），留 TODO 软件回退
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/others/humming/include/humming/kernel/hadamard_quant.cuh` — 同上防护（第 53~56 行，`cvt.rn.satfinite.e2m1x2` 内联汇编）

**Phase C — 注意力：SM120 走 FA4 Python 兜底**
- `csrc/kernels/nvidia/flash_attn_cpp_wrapper.cpp` — ① `HasFA4()`（py::module::import("flash_attn.cute.interface")，运行时检测，静态缓存）；② `CallFA4Varlen()` + `InvokeFa4VarlenOnce()`（调 `flash_attn_varlen_func`，支持 SPLIT_BATCH/CONTIGUOUS env 开关）；③ 分派三分支：FA3 条件改 `sm >= 90 && sm < 120`（varlen 与 kvcache 两处，约 614/696 行）、FA2 条件改 `sm >= 80 && sm < 120`、`sm >= 120` 走 FA4 — 涉及函数：`InvokeMhaVarlenFwd`、`mha_fwd_kvcache_*`、`mha_varlen_fwd_*`、`IsUsingFA3`
- `csrc/utils/attention_backend/flash_attention_backend.cpp` — `DetermineAllLibraries` FA3 条件 `>= 90 && < 100` → `>= 90`（与 wrapper 分派口径对齐：SM120 枚举 FA3 但不执行，由 wrapper 层按 SM 分流）
  - 📌 **真实动机补记**（`--reconcile` SR-2，2026-08-25）：原描述「口径对齐」是**事后合理化**，掩盖了真正的因果链——
    ① 放宽枚举上界 → `DetermineAllLibraries` 在 SM120 上把 FA3 收进可用库列表 → ② `IsUsingFA3()`（当时无架构判定）在 SM120 返回 `true` → ③ 于是 `flash_mla_attention_layer.cpp:321` 的 **FA3-only 门禁被放行** → ④ DeepSeek-V2 才能通过 `Init()`。
    **这条改动的实际功能是「让 MLA 在 SM120 初始化成功」，不是「口径对齐」**；它是 T04 当时能启动的必要条件（rev2 由实测确证）。
  - ⚠️ **本条已被 Phase E-1 推翻**（review rev2 P1-1）：放宽为 `>= 90` 会让 SM100 重新分派到不可执行的 FA3，且使 `IsUsingFA3()` 在 SM120 说谎（其消费方会据此跳过 FP8 KV cache 的反向拷贝，静默产出错误结果）。见下方 Phase E
  - 🔒 **强约束（供后续改动者遵守）**：**恢复 FA3 枚举上界的任何改动，必须同批修改 MLA 的 Init 门禁**，否则 ③ 的放行条件消失 → MLA 模型在 SM120 直接 Init 抛错。E-1 与 E-3 正是为此成对落地，不得拆分提交

**Phase D — 层与样例**
- `csrc/layers/nvidia/blockwise_matmul_layer.cpp` — DeepGEMM 仅 `#if ENABLE_DEEPGEMM` + BF16 + `DISABLE_DEEPGEMM` env 兜底（SM90/90a 限定，SM120 构建不定义 ENABLE_DEEPGEMM）
- ~~`examples/ksana_llm.yaml`（修改） — TP 2→1、移除 `max_pp_batch_num`/`pp_multibatch_wb_strategy` 配置~~ → **不是交付物**（`--reconcile` SR-1 修订，2026-08-25 用户拍板）：该改动经查为本地调试残留，**已 `git checkout --` 回滚**，本 MR 不含 `examples/ksana_llm.yaml` 的任何改动
- ~~`examples/ksana_llm_0.6.yaml`、`examples/ksana_llm_base.yaml`、`examples/ksana_llm_thinking.yaml`、`examples/ksana_llm_thinking_fp8.yaml`（新增）~~ → **本地验证配置，不随 MR 提交**（同上）：这 4 个文件是跑 T02/T03/T06/T07 用的机器本地配置（含内嵌构建号的绝对路径），**保持 git untracked，不提交、不清理**。既然不进 MR，「本地路径」与「缺 DeepSeek-V2-Lite 样例」都不再是交付物问题
  - 连带影响：原 review 的 **P2-3 与 FIX-6 已 withdrawn**；§I 回退方案里「examples yaml 为新增样例」一句同步失效（见 `0-clarification.md §I`）

**Phase E — review 修复补充【rev2 新增，2026-08-24，由 `4-reviews/20260824-1532-verify_informed.md` 的 P1-1/P1-2/P1-4 驱动】**

> 补记依据：ai-go 约束 2「不得施工设计中未列的改动」。以下 4 点中 E-1/E-2 属 Phase C 既有改动点的**修正**（§B Phase C 已把 `IsUsingFA3` 列为受影响函数，§G 风险 4 已建议"集中为单一判定函数"），E-3/E-4 为**新增**改动点，故在此显式补记后再施工。

- E-1 `csrc/utils/attention_backend/flash_attention_backend.h`（新增静态判定）+ `flash_attention_backend.cpp:164` — 新增 `static bool FlashAttentionBackend::IsFa3ArchSupported(int compute_capability)`（`>= 90 && < 100`），库枚举改为调用它，**恢复 FA3 枚举上界**；`flash_attn_cpp_wrapper.cpp` 的 varlen/kvcache 两处分派同样改为调用它，消除第三处独立判定。修复 P1-1（SM100 回归，违反 clarification §E 不变量 5 / context-snapshot §D 约束 2）
- E-2 `csrc/kernels/nvidia/flash_attn_cpp_wrapper.cpp` — ① 新增 `GetCachedSmVersion()` 收敛原先分散在两个函数里的 `static int cached_sm`（用 magic static 一次性初始化，顺带消除既有的非原子写竞争）；② `IsUsingFA3()` 增加架构判定，使其语义从"配置选了 FA3"更正为"**FA3 会被真正分派执行**"。修复 P1-2(b)：SM120 上该函数返回 true 会让 `attention_kernel_wrapper.cpp:213/373` 的 FP8 KV cache 路径跳过 `InvokeReverseCacheCopy` 并错误地做 FA3 专属的 Q 量化，静默产出错误结果 — 涉及函数：`IsUsingFA3`
- E-3 `csrc/kernels/nvidia/flash_attn_cpp_wrapper.{h,cpp}` + `csrc/layers/nvidia/flash_mla_attention_layer.cpp:321`（**新增改动点**） — 新增 `bool IsMlaAttentionAvailable()`：MLA 走非 paged varlen 路径（`block_table` 恒 `nullopt`），FA3 与 FA4 均可服务，故门禁改为「FA3 可执行 **或** FA4 可用」，并保持 `sm∈[80,120)` 上仍拒绝（该区间 varlen 优先落 FA2/vLLM，二者不服务 MLA），非 SM120 行为不变。**必须与 E-1 同批提交**：E-1 恢复上界后 `IsUsingFA3()` 在 SM120 变 false，若不改门禁会把已实测跑通的 T04（DS-V2-Lite BF16）打回 Init 抛错 — 涉及函数：`FlashMlaAttentionLayer::Init`
- E-4 注释与失效断言修正（**新增改动点**，无行为影响） — `csrc/kernels/nvidia/attention_kernel_wrapper.cpp:366-367` 与 `csrc/layers/nvidia/flash_mla_attention_layer.cpp:211-212` 的「FA3 只适用于 Hopper，无需检查 compute capability」注释在本 MR 后已失实（正是该假设导致 P1-2），改为说明由 `IsUsingFA3()` 承担架构判定；`csrc/kernels/nvidia/flash_attn_cpp_wrapper_test.cpp:1730-1739` 的「强制 FA3 模式 → `IsUsingFA3()` 必为 true」断言在新语义下仅在 Hopper 成立，改为架构感知（该测试目标当前在 `csrc/kernels/nvidia/CMakeLists.txt:44-45` 被注释禁用，修正为避免日后启用即失败）

**Phase F — MLA paged decode 架构护栏【rev3 新增，2026-08-25，由 VER-6 运行期实测发现的 P1-6 驱动，用户 2026-08-25 拍板「你加上」】**

> 补记依据：ai-go 约束 2「不得施工设计中未列的改动」。P1-6 由 `module_mla_test` 实跑暴露（记录见 `2-coding-snapshot.md` / `4-reviews/20260824-1532-verify_informed.md` 的「VER-6 实测记录」），根因早于本 MR，但**症状正落在本 MR 的核心目标「Pro5000 完成普通推理」上**，且是**静默降级**（违反 `0-context-snapshot.md §D`），故补记后施工。
>
> **本 Phase 只加响亮报错护栏，不实现 SM120 的 paged MLA decode 内核**。真修需要 SM120 版 FlashMLA（现内核用 sm90a 专属 `wgmma`），属独立 MR 量级。

- 问题事实链（实测证据，非推理）：
  1. `3rdparty/LLM_kernels/cmake/nvidia.cmake:181-183` 仅 `if(HAS_SM90A)` 才 `set(ENABLE_FLASH_MLA "TRUE")`；SM120 配置下 configure 实测输出 `-- ENABLE_FLASH_MLA: `（空）+ `-- Flash MLA disabled (requires SM90a)`
  2. `3rdparty/LLM_kernels/csrc/kernels/nvidia/flash_mla/flash_mla.cu:246` 起的 `#else` 分支把 `SetFlashMlaAttribute` / `InvokeGetMlaMetadata` / `GetNumSmParts` / `InvokeFlashMla` **全部定义为空函数体 `{}`** 并显式实例化全部 9 个模板组合
  3. `nm -C --print-size` 实测：`flash_mla.cu.o` 与**已链接的** `lib/libtorch_serving.so` 中每个 `InvokeFlashMla<...>` 符号大小均为 **1 字节**（纯 `ret`）
  4. `csrc/layers/nvidia/paged_mla_attention_layer.cpp:76` **无条件调用** `InvokeFlashMla`，无架构判断、无 `#ifdef`、无 `KLLM_THROW`
  5. 运行期后果：`MlaTest.ForwardWithFlashMlaTest` 的 decode forward 6 元素相对误差 35.1/24.8/80.0/446.5/245.7/8.3（阈值 0.05）；同测试两个 prefill forward 通过（走 FA4 varlen，不经此函数）→ 精确隔离到 decode

- ⚠️ **实现方式的关键约束（施工前已核实，避免踩坑）**：`-DENABLE_FLASH_MLA` 由 `flash_mla/CMakeLists.txt:9` 的 `add_definitions()` 定义，**是目录作用域**，只对 `flash_mla/` 子目录内的 TU 生效。实测 `build/csrc/layers/CMakeFiles/layers.dir/flags.make` 中**不含**该宏 → **在 `paged_mla_attention_layer.cpp` 写 `#ifndef ENABLE_FLASH_MLA` 会在包括 Hopper 在内的所有架构上误报错**，绝不可用。故护栏必须做成 flash_mla 模块自己导出的查询函数。

- F-1 `3rdparty/LLM_kernels/csrc/kernels/nvidia/flash_mla/flash_mla.h`（新增声明） — 新增 `bool IsFlashMlaSupported();`，语义为「本次构建**是否真的编译进了** FlashMLA 内核实现」。放在此处是因为该宏在本模块内可见，能诚实作答，且调用方无需感知宏
- F-2 同目录 `flash_mla.cu`（两个分支各加一处定义） — `#ifdef ENABLE_FLASH_MLA` 分支返回 `true`；`#else` 分支（空实现分支，`:246` 起）返回 `false`。与既有 4 个空函数并列，风格一致
- F-3 `csrc/layers/nvidia/paged_mla_attention_layer.cpp` — 在 `PagedMlaAttentionLayer::Init`（`:108-117`）内、`SetMlaMetadataKernelAttribute` 调用**之前**加护栏：`if (!llm_kernels::nvidia::IsFlashMlaSupported()) KLLM_THROW(...)`。选 `Init` 而非 `ForwardT` 的理由：① 启动即失败，不等到推理中途；② 每 token 每层都走 `ForwardT`，热路径不加分支；③ 与 P0-1 / `FlashMlaAttentionLayer::Init:327` 的「不支持就在 Init 响亮报错」处理同构。报错文案须点明：需要 SM90a（Hopper）、当前构建未编译该内核、以及这不是配置错误
- **不改动** `nvidia.cmake` 的 `HAS_SM90A` 门控本身：SM120 确实没有可用的 FlashMLA 内核，把宏强开只会把静默错误换成编译错误或 illegal instruction，护栏才是本 MR 该做的终态

**F-4 / F-5 — 稀疏 MLA（DSA）同源缺陷【施工 F-3 时发现，同批修复】**

> 施工 F-1~F-3 后枚举 FlashMLA 全部调用方时发现：`flash_sparse_mla` 是 `flash_mla` 的**同源兄弟模块**，由**同一个** `ENABLE_FLASH_MLA` 宏门控（`flash_sparse_mla/CMakeLists.txt:7-9`），其 `#else` 分支（`flash_sparse_mla.cu:392` 起）同样把 `InvokeFlashSparseMlaWithKVCache` / `GetNumSmParts` / `GetDecodingSchedMetaSize` 定义为空体或 `return 0`，而 `csrc/layers/nvidia/paged_sparse_mla_attention_layer.cpp:17-19` 的 `Init` **只转发给基类、无任何守卫**，`:122` 无条件调用空函数 → **与 P1-6 完全同构的静默输出垃圾**。
>
> 判断：属 P1-6 的同一缺陷类，修法与 F-1~F-3 逐字对称，代价 4 行。**不修则等于只堵了一半的洞**，故同批施工。

- F-4 `3rdparty/LLM_kernels/csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.{h,cu}` — 新增 `bool IsFlashSparseMlaSupported()`，`#ifdef` 分支返回 `true`、`#else` 分支返回 `false`（与 F-1/F-2 同构，同样因宏是目录作用域而必须做成函数）
- F-5 `csrc/layers/nvidia/paged_sparse_mla_attention_layer.cpp::Init` — 加同款 `KLLM_THROW` 护栏，文案点明 DSA/稀疏 MLA
- **可达性与验收关系**：`use_dsa` 仅由 `deepseek_v32` / `glm_moe_dsa` / `deepseek_v4` 三个 model_type 置真（`deepseek_v3_config_parser.cpp:109-111`），**均不在本 MR 的 T02~T09 验收矩阵内**（矩阵只含 Qwen3-0.6B 与 DS-V2-Lite，后者 `model_type=deepseek_v2` → `use_dsa=false` 走稠密路径）。故 F-4/F-5 属**预防性对称修复**，无对应验收用例，回归面同样只有 Hopper（恒 `true`，零行为变化）

- 影响面（逐档）：Hopper/SM90a 构建 `IsFlashMlaSupported()` 恒 `true` → **零行为变化**；其余架构（sm80/sm89/sm100/sm120）此前就拿不到可用内核，本改动把「静默输出垃圾」变为「Init 响亮抛错」→ **是修复，不是新限制**

### C. 调用链影响【必填】
- `flash_attn_cpp_wrapper.cpp` 导出接口（`InvokeMhaVarlenFwd`、`mha_fwd_kvcache_*`、`mha_varlen_fwd_*`、`IsUsingFA3`） — 调用方：`csrc/kernels/nvidia/attention_kernel_wrapper.cpp`（主链路）、`csrc/layers/nvidia/paged_attention_layer.cpp`（paged 路径）；另有测试 `csrc/kernels/nvidia/flash_attn_cpp_wrapper_test.cpp`。FA3/FA2 分支条件收紧（`< 120`）只影响 SM120 运行时，非 SM120 行为不变
- `flash_attention_backend.cpp::DetermineAllLibraries` — 调用方：attention backend 库枚举/选择逻辑。SM120 下 FA3 仍入列表但执行层分流 FA4，无副作用；需保证与 wrapper 分派口径一致（§G 风险 3）
- `blockwise_gemm.cu::BlockwiseGemmKernel`（含 sm120 分支） — 调用方：`csrc/layers/nvidia/blockwise_matmul_layer.cpp`（FP8 blockwise 路径，经 `BlockwiseGemmKernel` 分发）；`ENABLE_BLOCKWISE_GEMM_SM120` 仅在 SM120 构建定义，非 SM120 编译产物不含新代码
- `moe_kernel_wrapper.cpp` 引用 wrapper 头 — 编译面受影响（接口未变），无行为变化
- SM120 专属内核文件（`blockwise_gemm_sm120.cuh`、quantization/hadamard 防护） — 调用方：仅在 `ENABLE_BLOCKWISE_GEMM_SM120` 编译路径下可见，非 SM120 构建完全隔离
- **`flash_mla.h::IsFlashMlaSupported()`（rev3 Phase F 新增导出接口）** — 调用方：仅 `csrc/layers/nvidia/paged_mla_attention_layer.cpp::PagedMlaAttentionLayer::Init` 一处。新增接口无既有调用方，不存在破坏面；`PagedMlaAttentionLayer::Init` 的调用方是 MLA 模块的 layer 构建流程（`csrc/modules/attention/multihead_latent_attention.cpp`），护栏抛错落在**模型加载期**而非推理期 → 非 MLA 模型完全不触及此 layer，零影响

### E. 测试要点【必填】
（来自 clarification §G T01~T09 逐条映射；全部 check_type=manual，真机验证）
- T01 → 全量编译：SM120 架构配置下 cmake + build 全目标通过；非 SM120（如 H20）配置编译不受影响（回归）
- T02 → Qwen3-0.6B BF16 单卡推理，与 NVIDIA 卡同权重 local_diff 近似
- T03 → Qwen3-0.6B FP8（开源原生 FP8 权重）单卡推理，走 SM120 blockwise_gemm 路径，local_diff 近似
- T04 → DeepSeek-V2-Lite BF16 单卡推理，local_diff 近似
- ~~T05 → DeepSeek-V2-Lite FP8 单卡推理~~ → **已剔除（2026-08-24 决策，clarification §C）**：`kv_a_proj_with_mqa` n=576 不满足内核 128 对齐，该配置在 SM120 上不支持，预期为守卫响亮报错，不作为验收项
- T06 → 多卡 TP=2/PP=1 编译 + 推理，输出与单卡 local_diff 尽量一致
- T07 → PD 分离能启动并推理出合理结果（"说人话"），不强制逐 token 一致
- T08 → SM120 注意力走 FA4：验证 `HasFA4()` 命中 + 日志显示 FA4 fallback；配置约束 `enable_blocked_multi_token_forwarding_kv=false`（FA4 无 paged-KV 支持，wrapper 会显式报错）
- T09 → 非 SM120 架构（H20）回归：FA3/FA2 路径行为不变，FA3 Hopper 判定修复（90/90a 精确匹配）不引入回归
- 补充（本阶段调研新增）→ SM120 无 FA4 环境时：`HasFA4()` 返回 false 仅告警不崩溃（`KLLM_LOG_WARNING`），推理失败路径可预期
- **T10（rev3 新增，对应 Phase F 护栏）** → SM120 上加载 MLA 模型（DeepSeek-V2-Lite）应在**模型加载期**收到 `PagedMlaAttentionLayer::Init` 的响亮报错（文案含 "requires the FlashMLA kernels" / "only built for SM90a"），**不得**出现「能启动、能出 token、但结果是垃圾」的旧行为。验证方式：① 本地 `module_mla_test` 的 decode 用例由「数值断言失败」变为「抛出可读异常」；② 真机起服务加载 DS-V2-Lite BF16 观察启动日志
  - ⚠️ **T04 的语义随之变更**：原 T04（DS-V2-Lite BF16 单卡推理 + local_diff）在 SM120 上**预期不再可达**——decode 走 paged MLA，护栏会在加载期拒绝。T04 由「验证推理正确」降级为「验证响亮拒绝」，与 T05 的处理同构。**先前 `benchmark_results.md` 记录的 DS-V2-Lite BF16 1917 tok/s 不构成"该模型在 SM120 可用"的证据**（VER-6 已证明其 decode 数值错误，吞吐来自空函数不报错）
- **T11（rev3 新增，Phase F 回归）** → Hopper（H20/H800，SM90a）上 `IsFlashMlaSupported()` 恒 `true`，MLA 模型加载与推理行为与改动前**逐字节一致**；这是 Phase F 唯一需要回归的架构（并入 T09 机型执行）

### F. 灰度回滚【必填】
- 全部改动以架构条件隔离：`HAS_SM120/HAS_SM120A` 与 `ENABLE_BLOCKWISE_GEMM_SM120` 仅在 SM120/120a 构建生效；非 SM120 构建产物与改动前一致（除 FA3 判定 `>=90` 枚举口径与 CMake 精确匹配，行为等价）
- 回滚方式：删除/还原 SM120 条件分支与新增文件（`blockwise_gemm_sm120.cuh`）即可，无数据迁移、无配置兼容负担；FA4 兜底可用 `KSANA_FA4_CONTIGUOUS`/`KSANA_FA4_SPLIT_BATCH` env 或卸载 flash-attn-4 关闭
- ~~样例 yaml 为独立新增文件，可单独删除；`ksana_llm.yaml` 调整（TP、pp_multibatch）需评审确认是否合入~~ → **本条已失效**（`--reconcile` SR-1，2026-08-25）：样例 yaml 不进 MR（本地验证配置，保持 untracked），`ksana_llm.yaml` 的改动已回滚，故二者都不构成回退负担

### G. 风险待办【必填】
- SM120 blockwise FP8 内核正确性未真机验证：`blockwise_gemm_sm120.cuh` 依赖 CUTLASS SM120 支持与开源 FP8 权重 blockwise 格式匹配，是正确性最高风险点；**T03** 前不得宣称完成（原 T05 已剔除）。已实测 shape 支持面：`n % 128 == 0 && k % 128 == 0`，Qwen3-0.6B 全满足；DeepSeek-V2-Lite 仅 `kv_a_proj_with_mqa`（576）不满足 → 其 FP8 已剔除
- FA4 依赖未声明进仓库（requirements.txt/setup 无 flash-attn-4）：`HasFA4()` 运行时检测，缺失时仅告警无兜底；部署/CI 环境需预装 flash-attn-4，否则 SM120 推理必失败——待办：评估是否在 requirements/文档补充声明
- FA4 能力限制：无 paged-KV（`enable_blocked_multi_token_forwarding_kv` 必须 false）、单序列 per-call 实测路径、contiguous 布局要求（`KSANA_FA4_CONTIGUOUS` 默认开启）——SM120 上若业务开启 paged-KV 或 multi-token forwarding 会显式报错，需在验证矩阵中覆盖该配置组合
- 两处架构判定口径需保持一致：CMake（字符串精确匹配 90/90a）与 wrapper 运行时（`sm>=90 && sm<120`）；后续新增架构（如 SM130）时易漏改，建议集中为单一判定函数
- FP4/E2M1 软件回退未实现：`quantization.cuh`/`hadamard_quant.cuh` 仅做 SM120 禁用（TODO 注释），SM120 上 FP4 量化路径不可用；若业务需要 FP4 属后续迭代
- DeepGEMM 在 SM120 上依赖 `ENABLE_DEEPGEMM` 未定义：若外部构建环境误开宏，SM120 上 DeepGEMM 不可用需明确报错而非静默降级（验证 T06 覆盖）
- **【rev3 新增】SM120 上 MLA 模型（DeepSeek-V2/V3 系）decode 不可用，本 MR 只做响亮拒绝（Phase F）**：根因是 FlashMLA 内核为 sm90a `wgmma` 专属，SM120 无对应实现。prefill 经 FA4 已实测数值正确，缺口只在 paged decode。后续若要在 Pro5000 上真正跑 MLA 模型，需实现 SM120 版 paged MLA decode 内核（独立 MR），可选路径：① CUTLASS SM120 重写 splitkv_mla；② 退化为非 paged varlen decode 走 FA4（牺牲 paged KV 的显存收益）；③ 用现有 Triton/vLLM MLA 后端兜底。与 P1-5（FP8 KV cache + MLA）同属「SM120 MLA 能力补齐」这条后续线
- **【rev3 新增】`ENABLE_FLASH_MLA` 是目录作用域宏，易被误用**：`flash_mla/CMakeLists.txt:9` 用 `add_definitions()` 定义，只在该子目录内可见。后续任何人若想在 `csrc/layers/` 或 `csrc/modules/` 里用 `#ifdef ENABLE_FLASH_MLA` 判断都会**静默走错分支**（在 Hopper 上也判为未启用）。已通过 `IsFlashMlaSupported()` 提供正确的跨模块查询手段，并在 `flash_mla.h` 注释中写明原因 —— 待办：若后续新增同类跨模块能力查询，沿用此模式，勿再直接判宏

### Env 执行环境提示【必填】
- 本次改动能否在编码环境内做语法/类型级自检？**不能全量自检**——本环境无 CUDA toolkit 12.8 与 Pro5000 GPU（SM120 目标需要真机 nvcc + 硬件）；C++ 语法级自检仅对非 SM120 路径有意义
- 是否涉及需要容器内才能验证的行为？**是**——GPU 推理（T02~T07）、FA4 Python 依赖（flash-attn-4 预装）、SM120 编译（CUDA 12.8）
- 建议的验证范围（增量单测目标）：`csrc/kernels/nvidia/flash_attn_cpp_wrapper_test.cpp`（FA 分派逻辑可编译级验证）；`blockwise_gemm` 编译目标（真机）；`csrc/utils/attention_backend/` 相关单测（非 SM120 回归）
- 是否预判需要集成测试：**是**——本需求本质是硬件适配，编译 + 推理验证全部依赖真机；自动化程度：**需人工触发 + 人工判定结果**（local_diff 对比需人工评估）
