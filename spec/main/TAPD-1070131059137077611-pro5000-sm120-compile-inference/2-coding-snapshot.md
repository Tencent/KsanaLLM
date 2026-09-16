## Summary Card【必读】
- **revision: 3**（`ai-go --redo` 第 2 轮修复；revision 1 已归档 `revisions/2-coding-snapshot-r1-20260824-1730.md`。revision 2 内容在本文件内以「修复历史」小节保留，未单独归档——revision 3 是在 revision 2 之上**纯追加** 6 个文件的护栏，未回退或改写 revision 2 的任何一行）
- 改动范围（implementation_scope）：change-plan §B 全部 16 个改动点已在分支 `dev_260821_pro5000_cmake` 实现（commit `94ba76e9` 主体 + `a0099789` cmake log 清理 + `515b9180` CodeCC）。**revision 2 在此之上追加 7 个文件的未提交工作区改动**（修复 review 报告的 P1-1/P1-2）；**revision 3 再追加 6 个文件**（§B Phase F 的 F-1~F-5 护栏，修复运行期实测发现的 P1-6）。**工作区合计 13 文件 / +141 −27**（详见「修复历史」两节）。受影响模块：CMake 构建体系（顶层 + cmake/external + LLM_kernels）、SM120 blockwise FP8 内核（3rdparty/LLM_kernels）、注意力后端（flash_attn_cpp_wrapper / flash_attention_backend）、blockwise_matmul 层、**FlashMLA / 稀疏 FlashMLA 内核模块与其 layer 层**、examples 样例
- 调用链摘要（call_chain_summary）：attention_kernel_wrapper.cpp / paged_attention_layer.cpp / flash_mla_attention_layer.cpp → flash_attn_cpp_wrapper.cpp（FA 三分支分派）→ flash_attention_backend.cpp（库枚举）。**revision 2 后三处 FA3 架构判定合一**，统一走 `FlashAttentionBackend::IsFa3ArchSupported(sm)`（`sm∈[90,100)`，即仅 Hopper）；FA2 判定仍为各自的 `sm∈[80,120)` 字面量（本轮未动，零行为差异，见「已知不确定项」）；FA4 为 `sm>=120` 兜底。blockwise_matmul_layer.cpp → blockwise_gemm.cu（`ENABLE_BLOCKWISE_GEMM_SM120` 分支）→ blockwise_gemm_sm120.cuh
- 兼容风险（compat_risks）：全部改动以架构条件隔离（HAS_SM120/HAS_SM120A/ENABLE_BLOCKWISE_GEMM_SM120），非 SM120 构建产物行为不变；FA4 为运行时检测可选依赖（缺失仅告警）；SM120 上 `enable_blocked_multi_token_forwarding_kv` 必须 false。**revision 2 的运行期改动刻意构造为非 SM120 逐档不变**（对照表见「修复历史」E-3）
- 测试前置（test_prep）：真机（4×Pro5000、CUDA toolkit 12.8、Driver 580.82.07、预装 flash-attn-4）+ NVIDIA 卡参考输出 + local_diff 脚本（内部工具，人工评估）；首轮验证关注点：T01 全量编译 → T02/T03 单卡 BF16/FP8
- **验收范围变更（用户 2026-08-24 决策）**：DeepSeek-V2-Lite **FP8** 在 SM120 **不支持**，T05 剔除出验收范围，不再测试。原因见 `4-reviews/20260824-1532-verify_informed.md §B`（MLA 的 `kv_a_proj_with_mqa` 输出维 576 不满足 SM120 blockwise 内核 128 对齐要求）。该配置的正确终态即内核入口现有的响亮报错，**无需任何代码改动**。DS-V2-Lite **BF16**（T04）仍在验收范围内
- 需回源（needs_reread）：1-change-plan.md §B（施工清单）、§E（T01~T09 验证矩阵）；0-clarification.md §H（资源约束）

## Verification Handoff【必填，本项目新增】
- 本地自检能力：**有编译条件，已过编译**（revision 1 曾记为「无编译条件」，**该结论已作废**——本会话复核发现 `/work/KsanaLLM` 与 `/data_dev/home/zezhao/work/KsanaLLM` 为同一目录（inode `3303617911`），环境内有 nvcc、4 张 GPU，`CMakeCache.txt` 已配置 `SM=120a`）
  - 证据 1：`make -j64 torch_serving` 退出码 **0**，输出 `[100%] Built target torch_serving`；`lib/libtorch_serving.so` 于 **2026-08-24 17:40** 重链接（2740350408 bytes）
  - 证据 2：4 个被改动的 translation unit 均在源文件之后重新编译（源 17:34–17:37 → `.o` 17:38–17:39）：`utils.dir/attention_backend/flash_attention_backend.cpp.o`(17:38)、`kernels.dir/nvidia/flash_attn_cpp_wrapper.cpp.o`(17:39)、`kernels.dir/nvidia/attention_kernel_wrapper.cpp.o`(17:39)、`layers.dir/nvidia/flash_mla_attention_layer.cpp.o`(17:39)
  - 证据 3：兄弟目标 `make -j64 llm_kernels_nvidia_kernel_triton` 退出码 **0**（17:46:20），在**另一套编译选项/include 路径**下重新编译了 `attention_kernel_wrapper.cpp` 与 `flash_attn_cpp_wrapper.cpp`，无 error
  - ⚠️ **口径限定**：以上仅为 **SM120a 单一架构配置**下的编译通过。**非 SM120 架构（sm80/sm90/sm100）未编译、未运行**——本环境只有 Pro5000。因此 revision 2 声称的「非 SM120 逐档不变」是**代码推理结论，无实测背书**（这正是 T09 存在的理由，见覆盖缺口）
  - ⚠️ 编译通过 **不代表**运行期正确：revision 2 改的是运行期分派判定，其效果只能靠真机推理（T02~T08）验证
  - **revision 3 补充：已有运行期单测证据（不再是零运行期验证）** —— `module_mla_test` 实跑，见「VER-6 实测记录」与「revision 3」两节。口径限定：这是**单测级**（模块内 layer 直调）证据，**不是**起服务的端到端推理证据；T02~T08 仍需真机
- 增量单测范围（unit_test_targets）：
  - `llm_kernels_nvidia_kernel_blockwise_gemm` — 编译目标（STATIC 库，SM120 配置下含 `ENABLE_BLOCKWISE_GEMM_SM120` 分支的 blockwise_gemm_sm120.cuh 编译验证）
  - `llm_kernels_nvidia_kernel_triton` — 编译目标（**revision 2 新增**；含 `flash_attn_cpp_wrapper.cpp` / `attention_kernel_wrapper.cpp`，是本轮改动最集中的两个 TU 的第二套编译口径）
  - `full_build_sm120`（即 `make torch_serving`）— 全量编译验证（对应 T01），覆盖 CMake 适配（nvidia.cmake、libcurl/libzmq/tbb、moe/blockwise_gemm 子目录、FA3 判定修复）
  - **`module_mla_test`（revision 3 起为可运行单测目标，已实跑）** — 需 `cmake . -DWITH_STANDALONE_TEST=ON -DWITH_TESTING=ON`（两个开关必须同开，见 VER-6 一节的陷阱记录）。含 `MlaTest.ForwardWithFlashMlaTest` / `MlaTest.ForwardWithFlashMlaKvFP8Test`，是本 MR 唯一可运行的 MLA 单测。**预期结果为 2 FAILED 且失败原因是护栏抛错**（见 revision 3「预期结果口径」），不是绿灯
  - **`llm_kernels_nvidia_kernel_flash_mla` / `llm_kernels_nvidia_kernel_flash_sparse_mla`** — 编译目标（revision 3 新增改动所在模块，SM120 配置下走 `#else` 空实现分支）
  - ⚠️ `flash_attn_cpp_wrapper_test` 在 `csrc/kernels/nvidia/CMakeLists.txt:44-45` 被注释**禁用**（非本 MR 改动），**不存在可运行的单测目标**；revision 2 在该文件内补了一条架构感知断言（E-4c），但**该断言不会被执行**，只是为将来启用时留下正确口径。FA 分派逻辑只能靠真机推理验证（T02~T08）
- 覆盖缺口对照（change-plan §E 逐条）：
  - T01 全量编译 → 已覆盖（上述证据 1，本地实测）
  - T02/T03 → 真机 manual（GPU 推理 + local_diff 人工评估）。**已有吞吐证据但无 local_diff 输出比对**，故 §E 不变量 1 仍未验证
  - **T04 语义已变更（revision 3）** → DS-V2-Lite BF16 在 SM120 上**预期为加载期响亮拒绝**，不再是「推理正确 + local_diff 近似」。原因见「revision 3」一节；`benchmark_results.md` 的 1917 tok/s 已被证伪，不得作为该模型可用的证据
  - ~~T05~~ → **已剔除**（见 Summary Card 验收范围变更）
  - T06（TP=2）/ T07（PD 分离）/ T09（非 SM120 回归）→ **not_run**
  - **T10（Phase F 护栏必须响亮触发）→ 单测级已覆盖（本地实测）**，起服务级 not_run（见 revision 3 证据 4）
  - **T11（Hopper/SM90a 回归，Phase F 唯一需回归的架构）→ not_run**，本机只有 Pro5000，必须在 H20/H800 上执行
  - **T09 的机型要求已变更**：原 §G 只写「如 H20」（sm90），但 revision 2 修的 P1-1 唯一受影响架构是 **SM100**，sm90 前后行为一致抓不到回归 → **T09 必须把 SM100（B100/B200/GB200）纳入回归机型**，否则该修复无实测背书
- 是否需要集成测试：**是**；`pending_integration_decision` — 验证依赖真机 GPU + 内部 local_diff 工具，自动化程度需人工触发 + 人工判定结果（见 1-change-plan.md Env）
- 已知不确定项（供容器侧失败归因参考）：
  - **OPEN-1（revision 2 施工时发现，中）**：`csrc/layers/nvidia/flash_mla_attention_layer.cpp:211-237` 的 FP8 分支**只由 `if constexpr (KV_DTYPE == kFp8E4M3)` 守卫，不含任何后端判定**；而 `q/k/v_descale` 仅在 `CallFA3Varlen`（`flash_attn_cpp_wrapper.cpp:284`）/ `CallFA3Kvcache`（`:340`）中被透传，**FA4 路径从不接收 descale**。故 **SM120 + `kv_cache.dtype: fp8_e4m3` + MLA 模型**会把 fp8 张量交给不接收 descale 的 FA4 → 数值错误。已在 L215-216 留 `TODO(zezhao)`。**本轮未修**：修法（Init 期显式拒绝该组合 / 补齐 FA4 fp8 支持）属 `1-change-plan.md §B` 未列的新改动点，按 ai-go 约束 2 不得擅自加码 → 须回 `ai-design` 补 §B。
    **可达性（收尾核查后修正，比初判更高）**：① 生产路径需非默认 yaml 设置（现有 yaml 该项均为注释态，默认 `auto`），不在已执行用例内；② **但存在现成的复现用例** —— `csrc/modules/attention/multihead_latent_attention_test.cpp` 的 `MlaTest.ForwardWithFlashMlaKvFP8Test` 正是「MLA + FP8 KV cache」组合，且其 skip 门禁 `IsHopperSupported()`（`>= 90` 无上界）在 SM120 上返回 true → **该测试在 Pro5000 上不会 skip，会真的走到这条路径**。当前不可达仅因 `WITH_STANDALONE_TEST:BOOL=OFF` 未编译该 target；一旦有人开启该开关（或 CI 默认开启），OPEN-1 就会被立即触发。**这既提升了 OPEN-1 的优先级，也给出了零成本的验证手段**
  - FA2 判定未收敛（低）：`flash_attn_cpp_wrapper.cpp:665`/`:744` 的 FA2 条件仍是字面量 `cached_sm >= 80 && cached_sm < 120`，未抽成函数。**刻意保留**——抽取会改动与本轮 finding 无关的代码，且字面量语义正确、零行为差异
  - `blockwise_gemm_sm120.cuh` 编译风险（**已消解**）：CUTLASS 对 SM120 的支持边界——SM120a 全量编译已通过（`3-verify-report.md §A` 的 `nm` 符号实证 + 本轮复编），不再是风险
  - FA4 依赖缺失（高）：容器/真机环境未预装 flash-attn-4 时 `HasFA4()` 返回 false → **SM120 上 MLA 会在 Init 抛错**（revision 2 后错误信息已含 FA4 提示），非 MLA 模型走 FA2 分支不受影响（编译不受影响）
  - FA4 路径非确定性 `too many resources requested for launch`（中）：`build/benchmark_results.md §4` 记录 DS-V2-Lite BF16 首启复现过一次，复测后稳定。这是本 MR 新引入的 FA4 兜底路径上的**已观测 flake**，非理论风险 → 容器侧若撞到，先复测再归因
  - FP4/E2M1 禁用路径（低）：quantization.cuh/hadamard_quant.cuh 的 SM120 防护为条件编译，非 SM120 编译不受影响 → 不影响本 MR 编译

## 修复历史（仅 --redo 重入时追加，每次完整自包含）

### revision 2 — 2026-08-24 17:46（触发源：**review 报告，非 verify 失败**）

**归因引用（诚实说明）**：本轮 `--redo` **不是**由 `3-verify-report.md` 的失败归因触发的。该报告（对应 revision 1 代码、commit `515b9180`）的结论是 **compile=pass / unit=pass 2/0 / integration=not_run，无 `failure_attribution`**。真正的触发源是 `4-reviews/20260824-1532-verify_informed.md`（verify_informed 模式，rev2/rev3）的 findings：**P1-1、P1-2、P1-4**，以及用户对 P0-1 的 scope 决策。
⚠️ **`3-verify-report.md` 现已 stale**：它的 compile/unit 结论覆盖的是 revision 1 代码，不含本轮 7 个文件的改动，须重跑 `ai-verify`。

**改动清单（7 文件，`git diff --stat`：+88 −27；HEAD=`515b9180a4cce47d5cbdb474f9ec6a9c88bcbfd3`；diff sha256 前 16 位 `65aafd1bebe27e1c`）**

| 编号 | 修复的 finding | 文件:行 | 改动 |
|---|---|---|---|
| **E-1a** | P1-1 | `csrc/utils/attention_backend/flash_attention_backend.h:43-56` | 新增 `static bool FlashAttentionBackend::IsFa3ArchSupported(int compute_capability)`，返回 `>= 90 && < 100`。含注释说明「上界 `< 100` 是必需的」及历史误改的两个后果 |
| **E-1b** | P1-1 | `csrc/utils/attention_backend/flash_attention_backend.cpp:163-164` | 库枚举条件 `compute_capability >= 90` → `IsFa3ArchSupported(compute_capability)`，**恢复被误删的上界** |
| **E-2a** | P1-2 | `csrc/kernels/nvidia/flash_attn_cpp_wrapper.cpp:39-46` | 新增 `static int GetCachedSmVersion()`，用 C++ magic static（`static const int cached_sm = []{...}()`）替换原先散落两处的 `static int cached_sm = -1; if (cached_sm < 0) {...}` 惰性初始化（后者在多线程下有竞态） |
| **E-2b** | P1-2 | 同上 `:48-57` | `IsUsingFA3()` 首条语句加架构门禁 `if (!IsFa3ArchSupported(GetCachedSmVersion())) return false;`；补注释把语义正式定为「**FA3 会被真正分派执行**」而非「配置里选了 FA3」 |
| **E-2c** | P1-1 | 同上 `:651`/`:656`、`:728`/`:733` | `InvokeMhaVarlenFwd` 与 `InvokeMhaFwdKvcCache` 两处分派：删掉重复的 5 行 `cached_sm` 惰性块 → `const int cached_sm = GetCachedSmVersion();`；FA3 条件 → `IsFa3ArchSupported(cached_sm) && is_rope && !need_blocked`。**生产分派路径上的三处 FA3 判定至此合一**（限定见下方「第四处判定」） |
| **E-3a** | P1-2(a) | 同上 `:126-133` | 新增 `bool IsMlaAttentionAvailable()`：`IsFa3ArchSupported(sm)` → 返回 `IsUsingFA3()`；`sm∈[80,120)` → 返回 `false`；否则返回 `HasFA4()` |
| **E-3b** | P1-2(a) | `csrc/kernels/nvidia/flash_attn_cpp_wrapper.h:382-390` | 声明 `IsMlaAttentionAvailable()`；给 `IsUsingFA3()` 补语义注释 |
| **E-3c** | P1-2(a) | `csrc/layers/nvidia/flash_mla_attention_layer.cpp:327` | MLA Init 门禁 `if (!IsUsingFA3())` → `if (!IsMlaAttentionAvailable())`；报错文案改为「MLA 只支持 FA3（Hopper）或 FA4（SM120 兜底）：请在配置中启用 FlashAttention 3，或安装 flash-attn-4」 |
| **E-4a** | SR-2 | `csrc/kernels/nvidia/attention_kernel_wrapper.cpp:366-368` | 修正失实注释：删去「FA3 只适用于 Hopper，无需检查 compute capability」，改为说明架构判定已由 `IsUsingFA3()` 承担（该函数确在 L374 被调用，已核） |
| **E-4b** | SR-2 / **OPEN-1** | `csrc/layers/nvidia/flash_mla_attention_layer.cpp:211-216` | 同一句失实注释在此处**不能**同样处理——该分支只由 `KV_DTYPE` 守卫、不调 `IsUsingFA3()`。改为准确描述 + `TODO(zezhao)` 记录 FA4 不接收 descale 的残留（= OPEN-1） |
| **E-4c** | R-TEST-signal | `csrc/kernels/nvidia/flash_attn_cpp_wrapper_test.cpp:1735-1744` | 强制 FA3 模式下的断言由 `EXPECT_TRUE(IsUsingFA3())` 改为 `EXPECT_EQ(using_fa3_forced, fa3_arch)`，与新语义一致。⚠️ 该 target 被禁用，断言不会执行 |

**FIX-1 与 FIX-2 同批提交（满足 review 的硬约束）**：review 报告明确警告「修 P1-1 时若只恢复枚举上界而不动 MLA 门禁，会把一个当前已实测通过的用例（T04 = DS-V2-Lite BF16）打回 Init 抛错」。E-1（恢复上界）与 E-3（MLA 改按能力门禁）在同一轮落地，未出现中间破坏态。

**非 SM120 行为不变性论证（`IsMlaAttentionAvailable()` 刻意复刻真实分派顺序）**

| 架构 | 改动前 `IsUsingFA3()` 门禁结论 | 改动后 `IsMlaAttentionAvailable()` | 一致？ |
|---|---|---|---|
| sm80/sm86/sm89 | false（FA3 未加载） | `sm∈[80,120)` → false | ✅ 一致 |
| sm90 + FA3 可用 | true | `IsFa3ArchSupported` → `IsUsingFA3()` = true | ✅ 一致 |
| sm90 无 FA3 | false | 同上 → false | ✅ 一致 |
| sm100 | false（改动前上界 `<100` 挡住加载） | `sm∈[80,120)` → false | ✅ 一致（且 E-1b 恢复上界后 FA3 不再被误加载） |
| **sm120** | true（**说谎**：实际执行 FA4） | → `HasFA4()` | ⚠️ **有意变更**：语义由「FA3 在跑」更正为「有后端能服务 MLA」，T04 仍放行 |

反例说明为何不能简写成 `IsUsingFA3() \|\| HasFA4()`：那样会在 **sm80** 上只要装了 flash-attn-4 就放行 MLA，而 sm80 的分派实际走 FA2（不支持 MLA）→ 引入新回归。

**⚠️ 第四处架构判定（收尾核查时发现，未纳入本轮合一）**

`csrc/modules/attention/multihead_latent_attention_test.cpp:705-724` 有一个测试局部的 `bool IsHopperSupported()`，内含**独立的 `compute_capability >= 90` 字面量**（无上界），用于 `GTEST_SKIP_` 门禁。所以准确表述是：**生产分派路径（库枚举 + 两处 wrapper 分派）三处已合一，`IsFa3ArchSupported` 之外无残留；但测试代码里另有一处独立判定**。

- **本轮未动的理由**：它属 `1-change-plan.md §B` 未列的文件，且不参与生产分派 → 按 ai-go 约束 2 不擅自加码
- **它当前不被执行**：`module_mla_test` 由 `csrc/modules/CMakeLists.txt:30` 的 `if(WITH_STANDALONE_TEST)` 门控，本构建 `CMakeCache.txt` 中 `WITH_STANDALONE_TEST:BOOL=OFF` → **该 target 未配置、未编译、未运行**
- **但它是本 MR 唯一可用的真单测杠杆**（区别于已被注释禁用的 `flash_attn_cpp_wrapper_test`：本 target 在 CMakeLists 里是**启用状态**，只是被开关门控）。用 `-DWITH_STANDALONE_TEST=ON` 重新 configure 即可获得两个可运行的 MLA 测试：
  - `MlaTest.ForwardWithFlashMlaTest`（fp16）→ 可直接验证 **FIX-2** 的 `IsMlaAttentionAvailable()` 在 SM120 放行
  - `MlaTest.ForwardWithFlashMlaKvFP8Test`（**MLA + FP8 KV cache**）→ **正是 OPEN-1 的复现路径**
- **注意其 `>= 90` 无上界在 SM120 上的后果**：`IsHopperSupported()` 在 Pro5000 上返回 **true**，所以这两个测试在 SM120 上**不会被 skip**，会真的跑起来（跳过消息写的却是 "requires FA3 support or Hopper architecture"，而 SM120 上 FA3 并不可用、实际由 FA4 承担 → 消息与事实不符，属相邻的口径遗留）
- **本轮已替用户执行（用户 2026-08-24 指示「你开开测测」）**：已开启该开关并实跑，结果见本文件末「VER-6 实测记录」一节。
  - ⚠️ **踩到一个静默假通过陷阱，务必记录**：只加 `-DWITH_STANDALONE_TEST=ON` **不生效**——`cpp_test()` 的整个函数体被 `if(WITH_TESTING)` 包住（`cmake/base.cmake:9`），而本构建 `WITH_TESTING:BOOL=OFF`。首次 reconfigure 后 `make help` 里**没有** `module_mla_test`，而 `make -j64 module_mla_test` 却**瞬间返回 exit 0**（GNU make 对不存在的目标在某些生成布局下不报错）。**exit 0 完全不代表 target 被构建**。正确命令是两个开关同开：`cmake . -DWITH_STANDALONE_TEST=ON -DWITH_TESTING=ON`，并用 `make help | grep mla_test` 确认 target 真实存在
  - ⚠️ **环境副作用**：开 `WITH_TESTING` 使 `cpp_test()` 内的 `add_compile_options(-fno-access-control -g -O0)`（`cmake/base.cmake:12`）在各 test 目录生效 → 触发大范围 CUDA 重编（实测数十分钟级）。容器侧若不需要运行期单测信号，可不开此开关

**架构门禁的初始化安全性（加门禁前已核）**：`FlashAttentionBackend::GetCudaComputeCapability()`（`flash_attention_backend.cpp:97-111`）只在「机器无 GPU」时抛错，在非 CUDA 构建下返回 `-1`（此时 `IsFa3ArchSupported(-1)` = false，落 FA4/报错路径，不误判）。`IsUsingFA3()` 的全部消费点都已在 GPU 上下文中，且 `HasFA3()` 非空本身就意味着 `Initialize()` 已查过 SM → 新门禁不引入 init-order 风险。

**同批 resolved 但非本轮代码编辑的项**
- **FIX-3 / P1-4**（`csrc/kernels/nvidia/basic_kernel_wrapper.cpp:517-519` 热路径调试日志 + `cudaGetLastError()` 吞粘滞错误）→ 已于 **17:05** `git checkout --` 还原；本轮 `git status` 已无该文件，工作区无调试残留。⚠️ 但 `benchmark_results.md` 中 **DS-V2-Lite BF16 的 1917 tok/s 仍不可作基线**（该数据由带日志的二进制产出，`out_ds-v2_bf16.csv` 16:33:47 晚于 `.so` 重链接 16:30）
- **FIX-0 / P0-1**（`kv_a_proj_with_mqa` n=576 padding 到 640）→ **撤销，不实施**。用户决策剔除 T05，现有响亮报错即正确终态

**未按 review 建议改动的项及理由**
- P2-1/P2-2/P2-4（FIX-4/5/7）、P2-3（FIX-6，yaml）→ 本轮只修 P1，P2 未动。**2026-08-24 更新**：FIX-6/P2-3 已 **withdrawn**（用户拍板：4 个 yaml 是本地测试配置、不上传）
- OPEN-1 → 见「已知不确定项」，需回 `ai-design` 补 §B 后才能施工。**2026-08-24 更新**：已定级为 **P1-5**（用户决策：有计划在 SM120 跑 FP8 KV cache MLA，但不急于本 MR → 遗留项，不阻塞合入）

## VER-6 实测记录（2026-08-24 19:55，用户指示「你开开测测」）

**本 MR 迄今第一份运行期单测证据。** 完整分析见 `4-reviews/20260824-1532-verify_informed.md` 的「VER-6 实测记录」一节，此处记结论与复现要点。

**复现命令**
```bash
cd /work/KsanaLLM/build
cmake . -DWITH_STANDALONE_TEST=ON -DWITH_TESTING=ON   # 必须两个开关同开
make help | grep mla_test                              # 必须核对 target 真的存在
make -j64 module_mla_test                              # 18:27:41 → 18:44:11
SP=/data/miniconda3/envs/env-3.10/lib/python3.10/site-packages
PYTHONPATH=$SP:$SP/nvidia_cutlass_dsl/dsl_packages ./bin/module_mla_test \
  --gtest_filter='MlaTest.ForwardWithFlashMla*'
```
第二条 `PYTHONPATH`（`nvidia_cutlass_dsl/dsl_packages`）不能省：`tests/test.cpp:16` 的 `py::initialize_interpreter()` 不处理 `.pth`，缺它 `HasFA4()` 报 `No module named 'cutlass'`，看起来像「FA4 没装」，实则装了。

**结论**

| 判定 | 结果 |
|---|---|
| E-3 的 `IsMlaAttentionAvailable()` 在 SM120 放行 MLA | ✅ **实测确认**，且门禁两个方向都验到：FA4 缺失 → `flash_mla_attention_layer.cpp:328` 响亮抛错；FA4 就位 → 放行并实际走 FA4 varlen（`flash_attn_cpp_wrapper.cpp:672` 日志两次）。**证明这道门禁不是死代码** |
| SM120 上 MLA **prefill** 经 FA4 数值正确 | ✅ 两种 prefill（无 prefix / 带 prefix cache）均在 5% 容差内通过 |
| SM120 上 MLA **decode** 数值正确 | ❌ **失败**，6 元素相对误差 8.3~446.5（阈值 0.05）→ 新增 **P1-6** |
| P1-5（MLA + FP8 KV cache）实际终态 | ⚠️ **响亮失败**，非静默算错：FA4 CuTe 自身断言 `FP8 is only supported on SM100`，经 `flash_attn_cpp_wrapper.cpp:262-264` 原样上抛。**P1-5 原判的「静默数值错误」不成立，已在 review 报告更正** |

**新增 P1-6（不是本轮改动引入，但影响本 MR 核心目标）→ ✅ 已于 revision 3 加护栏，见文末「revision 3」一节**：`InvokeFlashMla` 在非 SM90a 架构被编译成**空函数体**（`ENABLE_FLASH_MLA` 由 `HAS_SM90A` 门控，见 `3rdparty/LLM_kernels/cmake/nvidia.cmake:180-182` 与 `flash_mla.cu:246` 起的 `#else` 分支），而 `paged_mla_attention_layer.cpp:75` **无条件调用**它 → SM120 上 MLA decode 输出 buffer 不被写入，**静默输出垃圾**。`nm` 实测：已链接的 `libtorch_serving.so` 中每个 `InvokeFlashMla<...>` 符号大小 **1 字节**。这是真正的静默降级（违反 `0-context-snapshot.md §D`），且落在 BF16 主路径上，不需要任何非默认配置。**它也解释了 T04「有吞吐」为何不代表算得对。** 建议最小护栏：`#ifndef ENABLE_FLASH_MLA` → `KLLM_THROW`。**本轮未改**：该文件与 CMake 门控均不在 `1-change-plan.md §B` 内，按 `ai-go` 约束 2 不擅自加码。

## 修复历史 — revision 3 — 2026-08-25 10:44（触发源：**VER-6 运行期实测发现的 P1-6**，用户 2026-08-25 拍板「你加上」）

**归因引用（诚实说明）**：本轮 `--redo` 的触发源**既不是** `3-verify-report.md` 的失败归因，**也不是** review 报告的原有 findings，而是 **revision 2 落盘后新做的运行期实测（VER-6）暴露的 P1-6**（记录见本文件「VER-6 实测记录」与 `4-reviews/20260824-1532-verify_informed.md` 同名一节）。用户就该项明确指示「你加上」，故施工。

**施工前已补 §B**：P1-6 涉及的文件（`flash_mla.{h,cu}`、`paged_mla_attention_layer.cpp`）与 CMake 门控原本**都不在** `1-change-plan.md §B` 内。按 ai-go 约束 2，已先在 `1-change-plan.md` 补出 **Phase F**（含事实链、实现方式约束、F-1~F-5、影响面逐档表）与 §C/§E（T10/T11）/§G（两条新风险），再动代码。

**改动清单（6 文件，工作区累计 13 文件 / +141 −27；HEAD=`515b9180a4cce47d5cbdb474f9ec6a9c88bcbfd3`；`git diff | sha256sum` 前 16 位 `f63643d237f65e2f`）**

| 编号 | 修复的 finding | 文件:行 | 改动 |
|---|---|---|---|
| **F-1** | P1-6 | `3rdparty/LLM_kernels/csrc/kernels/nvidia/flash_mla/flash_mla.h`（`SetFlashMlaAttribute` 声明之前） | 新增 `bool IsFlashMlaSupported();`，语义为「本次构建**是否真的编译进了** FlashMLA 内核实现」。附 11 行注释说明：内核需 SM90a、其余架构编译为空体、**以及为何必须做成函数而非让调用方判宏**（宏是目录作用域） |
| **F-2** | P1-6 | 同目录 `flash_mla.cu:109`（`#ifdef` 分支）与 `:262`（`#else` 空实现分支） | 两个分支各加一处定义：`return true;` / `return false;`。与该分支既有的 4 个空函数并列，风格一致 |
| **F-3** | P1-6 | `csrc/layers/nvidia/paged_mla_attention_layer.cpp:112-121`（`Init` 内，`AttentionLayer::Init` 之后、`parameters[25]` 读取之前） | `if (!llm_kernels::nvidia::IsFlashMlaSupported()) KLLM_THROW(...)`。文案点明三件事：需要 SM90a(Hopper)、本构建未含该内核、**这不是配置错误**。选 `Init` 不选 `ForwardT` 的理由见 §B Phase F F-3 |
| **F-4** | P1-6（同源） | `3rdparty/LLM_kernels/.../flash_sparse_mla/flash_sparse_mla.h:38-42` + `flash_sparse_mla.cu:~50`/`~396` | 同构新增 `bool IsFlashSparseMlaSupported()`，注释交叉引用 `IsFlashMlaSupported()` |
| **F-5** | P1-6（同源） | `csrc/layers/nvidia/paged_sparse_mla_attention_layer.cpp:19-28`（`Init` 原为裸转发基类，现前置护栏） | 同款 `KLLM_THROW`，文案点明 DSA/稀疏 MLA 与三个受影响 model_type |

**F-4/F-5 的发现过程（不是设计里就有的）**：施工 F-3 后枚举 FlashMLA 全部调用方时才发现 `flash_sparse_mla` 是同源兄弟模块、由**同一个** `ENABLE_FLASH_MLA` 宏门控、`#else` 分支同样空体、且其 `Init` 连基类之外的任何守卫都没有 → 与 P1-6 完全同构。**只修 F-1~F-3 等于只堵一半的洞**，故同批补 §B 后施工。

**⚠️ 施工中避开的一个会造成全架构误报的坑（必须记录，勿重犯）**

最初的建议修法是在 `paged_mla_attention_layer.cpp` 直接写 `#ifndef ENABLE_FLASH_MLA → KLLM_THROW`。**该修法是错的**：`-DENABLE_FLASH_MLA` 由 `flash_mla/CMakeLists.txt:9` 的 `add_definitions()` 定义，**只作用于该子目录**。实测 `build/csrc/layers/CMakeFiles/layers.dir/flags.make` 中该宏出现 **0 次** → 若照此实现，**Hopper 上也会抛错**，直接把 MLA 打死。改为由 flash_mla 模块自己导出查询函数后规避。已同步写入 `flash_mla.h` 注释与 `1-change-plan.md §G`。

**编译与符号实证（不是"应该"，是实测）**

| 项 | 结果 |
|---|---|
| `make -j64 llm_kernels_nvidia_kernel_flash_mla` | exit **0**（2 s） |
| `make -j64 torch_serving module_mla_test`（F-1~F-3 后） | exit **0**，10:33:01 → 10:36:08 |
| `make -j64 torch_serving module_mla_test`（F-4/F-5 后） | exit **0**，→ 10:44:37 |
| `nm -C --print-size lib/libtorch_serving.so` | `IsFlashMlaSupported()` size **3**、`IsFlashSparseMlaSupported()` size **3**（均已进最终链接产物） |
| `objdump -d` 两个符号 | 均为 `xor %eax,%eax; ret` → **本 SM120 构建上返回 false**，护栏会真的触发（不是死代码） |

**运行期实证（F-3 护栏）**

```
INFO| FA4 (flash-attn-4) detected, will use as fallback for SM120     ← E-3 的 FA4 门禁仍完好
ERR | MLA paged decode requires the FlashMLA kernels, which are only built for SM90a (Hopper).
      ... (/work/KsanaLLM/csrc/layers/nvidia/paged_mla_attention_layer.cpp:120)
C++ exception with description "MLA paged decode requires the FlashMLA kernels..." thrown in the test body.
```

`MlaTest.ForwardWithFlashMlaTest` 与 `MlaTest.ForwardWithFlashMlaKvFP8Test` **两个用例都在护栏处停下**，行为由「算出 6 元素相对误差 8.3~446.5 的垃圾」变为「一条可读的异常」。**这正是 P1-6 要的终态。**

**⚠️ 预期结果口径（给容器侧/后续 agent：看到 2 FAILED 不要当成回归）**

`module_mla_test --gtest_filter='MlaTest.ForwardWithFlashMla*'` 在 SM120 上的**正确预期是 `2 FAILED`**，且失败原因必须是上述护栏异常。理由：这两个用例断言的是 paged MLA decode 的**数值正确性**，而该能力在 SM120 上不存在——测试本身没有架构门禁（其 `IsHopperSupported()` 是 `>= 90` 无上界，在 SM120 上返回 true，见「第四处架构判定」）。判定规则：

- ✅ 2 FAILED + 失败信息是 `paged_mla_attention_layer.cpp:120` 的护栏 → **符合预期**
- ❌ 2 FAILED + 失败信息是数值断言（相对误差） → **护栏失效，是回归**
- ❌ 任何编译/链接错误 → 回归
- ⚠️ 2 PASSED → 只可能出现在 Hopper 上（届时应确认与改动前逐字节一致，即 T11）

**未做的事（明确边界）**
- **不实现** SM120 版 paged MLA decode 内核。现内核用 sm90a 专属 `wgmma`，真修属独立 MR 量级；三条候选路径已记入 `1-change-plan.md §G`
- **不改** `nvidia.cmake` 的 `HAS_SM90A` 门控。强开宏只会把静默错误换成编译错误或 illegal instruction
- **不改** `multihead_latent_attention_test.cpp` 的 `IsHopperSupported()` 无上界问题（第四处架构判定）——仍不在 §B 内，且它现在只影响「测试是否 skip」，护栏已挡住真正的危害

**影响面逐档**

| 架构 | 改动前 | 改动后 | 性质 |
|---|---|---|---|
| SM90a（Hopper，H20/H800） | 内核真实存在，正常工作 | 两个 `Is*Supported()` 恒 `true`，护栏不触发 | ✅ **零行为变化**（待 T11 实测背书） |
| SM120/120a（Pro5000） | **静默输出垃圾** | 加载期响亮抛错 | ✅ 修复（**不是**新增限制） |
| sm80/sm89/sm100 | 同样静默输出垃圾（此前就无可用内核） | 同样响亮抛错 | ✅ 顺带修复 |

**新增遗留（OPEN，不阻塞本 MR）**
- `paged_sparse_mla_attention_layer.cpp` 的护栏**无验收用例**：`use_dsa` 仅由 `deepseek_v32` / `glm_moe_dsa` / `deepseek_v4` 置真，均不在 T02~T09 矩阵内 → F-4/F-5 属**预防性对称修复**，只有编译 + 符号实证，无运行期证据。回归面同为 Hopper（恒 true，零变化）

## P1-6 的端到端证据（2026-08-25 补记，用户复核确认）

前文对 P1-6 的举证是**单测级**的（decode 6 元素相对误差 8.3~446.5）。这里补上**服务级**的直观证据——它一眼就能看懂，且直接推翻「DS-V2-Lite BF16 在 SM120 上能推理」这个说法。

**证据来源**：`build/out_ds-v2_bf16.csv`（773 行，2026-08-24 16:33，即产出 `benchmark_results.md` 中 1917 tok/s 那次真机跑的实际输出）。

**实际输出摘录（原文，未加工）**
```
 topNav: <U+FFFD>a-，<｜end▁of▁sentence｜>
 恩，安 -file 恩德<｜end▁of▁sentence｜>
" topNav Machine监视iPhone topNavuDavos 时间護 “The0 aN的城市。
…用用离离离离离离离离<U+FFFD>×10离离离离离离…（单行连续数百个「离」直到截断）
```

**同一次跑的对照组** `out_qwen3-0.6B_bf16.csv`（Qwen3 不走 MLA，不受影响）：
```
   - 采用高分辨率的便携式设备（如便携式卫星电话或专用通讯系统）进行数据采集和传输，确保信息的清晰和可靠性。
**1. 观察细节的精准捕捉**
```

**关键判读**
1. **不是"精度略差"，是完全不可用**：输出为语义无关的 token 碎片 + 大段单字重复，`hexdump` 可见 `EF BF BD`（U+FFFD 替换字符）——说明采样出的 token id 连合法 UTF-8 都拼不出，是**读未初始化显存**的典型症状，与「输出 buffer 未被写入」的根因完全吻合。
2. **症状与根因逐点对应**：开头偶尔尚成句（prefill 走 FA4，数值正确，单测亦证 prefill 通过）→ 一进 decode 立刻崩坏（paged MLA → 空函数体 `InvokeFlashMla`）→ 越往后越发散。**精确隔离到 decode**，与单测结论互证。
3. **「能出 token」≠「能推理」**：1917 tok/s 是**高速产出乱码**的速度。空函数不报错 → 调度器认为每步都成功 → 吞吐统计正常。**这正是静默降级最危险的地方：所有可观测指标都正常，只有内容是错的。**

**对验收结论的影响**
- 用户 2026-08-25 复核后确认：**「DS-V2-Lite 无法正常推理，因为它不能说人话」**。T04 由「验证推理正确」改判为「验证响亮拒绝」，依据充分，不再是推理性结论。
- ⚠️ **不要拿这份 csv 去跑 `local_diff.py`**：该脚本算的是 Levenshtein + ROUGE-W 文本相似度，对乱码必然给出极低分，但那个低分的含义是「该路径根本没实现」，**不是**「精度差需要调优」。误读会把一个能力缺失问题引向错误的调优方向。
- 反向印证护栏价值：不加护栏 → 安静跑完 + 漂亮吞吐 + 一堆垃圾；加护栏 → 加载期明确报错。**后者才是正确终态。**
