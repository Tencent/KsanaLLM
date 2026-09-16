# pro5000-sm120-compile-inference — Review 报告

> Source: TAPD 1070131059137077611  |  Subdomain: main  |  Complexity: L
> Date: 2026-08-24 15:32
> **rev2 更新（2026-08-24 17:10）**：并入真机推理证据 `build/benchmark_results.md`（T02~T05 部分执行）。同模式内就地迭代（F6），不新开报告。本轮变更：P1-3 → **P0-1（已复现）且触发点更正**；P1-2 拿到实测确证；新增 P1-4（调试残留污染证据）；P2-3 已 resolved。
>
> **rev3 更新（2026-08-24 17:50）**：并入用户 scope 决策与 `ai-go --redo` 第一轮修复结果。本轮变更：
> - **P0-1 关闭（scope 决策，非代码修复）**：用户决定 DS-V2-Lite FP8 在 SM120 **不支持、剔除出验收范围**，T05 作废，FIX-0 撤销。已同步 `0-clarification.md §B/§C/§E/§G/§J/§K`、`1-change-plan.md §E/§G`
> - **FIX-1 / FIX-2 / FIX-3 → resolved**（见 §待修复清单，代码见 `2-coding-snapshot.md` revision 2）。三处 FA3 架构判定收敛到单一函数 `IsFa3ArchSupported()`，MLA 门禁改为能力判定 `IsMlaAttentionAvailable()`；FIX-1/FIX-2 同批落地，满足 rev2 的硬约束
> - **§D 约束 4 由 ⚠️ 升为 ✅**（判定单一来源，优于约束原文）；**约束 1、约束 2、§E 不变量 5 由 ❌/⚠️ 降级为「代码已修、待实测」**
> - **SR-2 部分 resolved**（snapshot 与代码注释已改准，`1-change-plan.md §B` 仍待 `--reconcile`）；**SR-4 resolved**
> - **SC 报告**：`[R-QUAL-accuracy]`（snapshot:22 失实）resolved；**新增一条 `[R-QUAL-accuracy]`**——revision 1「本地无编译条件」是误判（F4 反向失效，本机实有 nvcc + 4×Pro5000 + `SM=120a`），已随 revision 2 改记「有编译条件，已过编译」；`[R-TEST-02]` **反转为隐患**（待验证代码在未提交工作区，`produced_by_commit` 校验会验错对象）
> - **新增 OPEN-1**（ai-go 施工 E-4b 时发现：SM120 + fp8 KV cache + MLA → fp8 张量交给不接收 descale 的 FA4，静默错误）。**本轮未修**，须回 `ai-design` 补 §B；**定级待你拍板** → **rev4 已定级为 P1-5**
> - **验证侧新增 VER-0（重跑 `ai-verify`，最高优先）与 VER-5（T04 复测）**
> - ⚠️ 本报告的验证基线（`3-verify-report.md`）已被 `--redo` 标记 **stale**（该文件顶部已加横幅）：其 compile/unit 结论对应 revision 1 代码，rev3 的修复尚未纳入该基线，须重跑 `ai-verify`
> - ⚠️ **rev3 的代码改动全部在未提交工作区**（7 文件 / +88 −27 / diff digest `65aafd1bebe27e1c`），HEAD 仍为 `515b9180`。用户未要求提交，故不提交、不建 MR
>
> **rev4 更新（2026-08-24 18:30）**：并入用户三项决策与 **VER-6 实测结果**。同模式内就地迭代（F6）。本轮变更：
> - **OPEN-1 → P1-5（遗留项，不阻塞本 MR）**：用户决策「有计划在 SM120 上启用 FP8 KV cache 跑 MLA，但不急于在一个 MR 内实现」→ 定 P1、非 P0
> - **SR-1 resolved / P2-3 与 FIX-6 withdrawn**：用户决策「4 个 examples yaml 是本地测试配置，不需要上传」→ 实现侧无 gap，错在 spec 的交付物清单（待 `--reconcile`）
> - **VER-6 已执行**（用户「你开开测测」）：开启 `WITH_STANDALONE_TEST` + `WITH_TESTING` 并实跑 `module_mla_test`，结果见 §VER-6 实测记录
> - **发现 VER-6 的一个前置陷阱**：只开 `WITH_STANDALONE_TEST=ON` **不够**——`cpp_test()`（`cmake/base.cmake:9`）整个函数体被 `if(WITH_TESTING)` 包住，而本构建 `WITH_TESTING:BOOL=OFF`，故首次 reconfigure 后 `module_mla_test` target **根本没生成**（`make help` 无该目标，且 `make module_mla_test` 因 Makefile 无此目标而**瞬间"成功"返回**——一个静默假通过）。必须 `-DWITH_STANDALONE_TEST=ON -DWITH_TESTING=ON` 两个开关同开。该陷阱已回写 `2-handoff-manifest.json`
> - **Summary Card 计数、§收敛状态 已按上述重算**
>
> **rev5 更新（2026-08-25）**：并入用户 5 项决策（H20 走回归流水线 / SM100 无环境不考虑 / local_diff 工具路径 / T04 定案不能说人话）+ Phase F 护栏落地 + `--reconcile` 执行完毕。本轮变更：**SR-1/2/3/4 全部 closed（minor open = 0）**；T04 语义定案；P1-6 → resolved；新增 §rev5 收敛状态（分工拍板表）。详见该节。
>
> **rev6 更新（2026-08-26）**：并入 **VER-0 重跑结果** + 用户 TP=2/PD 两项决策。同模式内就地迭代（F6）。本轮变更：
> - **验证基线刷新**：`3-verify-report.md` **revision 2** 落盘（旧版归档），对象为 rev4 代码（三重校验 `produced_by_commit` + `diffstat` + `diff_digest f63643d237f65e2f`）。**compile=pass / unit=pass 5-1 / integration=partial / 归因=无**；`status: pending_verification → verifying`，`verify_attempts` 未递增
> - **VER-0 → done**；**VER-2（T06 TP=2）→ pass**（用户实测，Qwen3-0.6B）；**VER-3（T07 PD 分离）→ not_run，本 MR 不验证**（用户决策，已按「零证据、不得记为通过」显式记账）
> - **护栏获得三项实证背书**（此前为纸面推理）：`ENABLE_FLASH_MLA` 实测为空；`objdump` 证明两个 `IsXxxSupported()` 在 SM120a 编译为 `return false`；FA4 检出日志仍在 → Phase F 未连带封掉 MLA prefill 的 FA4 路径
> - **新记一项代价**：P1-5 的原失败签名（`FP8 is only supported on SM100`）已被更早的 Init 护栏遮蔽，本轮出现 0 次 → **P1-5 此后不可经 `module_mla_test` 复现**。分层正确的副作用，非新缺陷，但后续修 P1-5 会少一个复现入口
> - **验收侧余量由 7 项压到 2 项**：仅剩 VER-1（AI 侧，缺 N 卡基准 csv）与 VER-4/VER-5（用户/流水线侧）
>
> **rev7 更新（2026-08-26）**：**VER-1 完成 → AI 侧验收待办清零**。同模式内就地迭代（F6）。本轮变更：
> - 用户提供 N 卡 BF16 基准 `build/out_qwen3_0.6B_H20.csv`，同批决策「**FP8 的 N 卡暂时先不要了**」
> - **T02 → pass（有保留）**：判据不是绝对分数，而是**跨平台差异未超出平台内噪声地板**（lev 跨平台 0.535 vs 同卡换精度 0.532；最终答案一致率跨平台 20.9% 落在平台内 16.8%~36.8% 区间内）+ 输出健康度全项正常（**U+FFFD 零出现**）
> - **T03 → not_verifiable（本 MR 内）**：§E 的 FP8 跨平台口径**永久无证据，记为缺口不是通过**；仅有间接旁证为正
> - **T06 的 local_diff 部分顺带收掉**（单卡 vs TP=2 = `0.443 / 0.834`，最接近的一档）；**T08 证据由「间接」强化**
> - **排除三处误导陷阱**：`<|im_end|>` 后处理口径不一致（值 0.106 rouge）、CoT 语言分叉导致的低分（仅 2/220）、idx=6 退化（7 个其他跑法均未复现 → 一次性）
> - ⚠️ **结论边界**：是「**未检出差异**」不是「数值等价」——无同配置重复跑，运行间方差与平台差异不可分离（→ VER-5）
> - 完整判据与局限：`3-verify-report.md` **§C.1**（新增章节）
>
> **rev8 更新（2026-08-27）**：**本轮是首次对「提交侧 Phase A~D」做逐文件代码评审**——此前七轮的 Findings 采集集中在工作区 diff（Phase E/F），而 Phase A~D 已在 `94ba76e9`/`a0099789`/`515b9180` 里，`git diff` 看不到。同模式内就地迭代（F6）。本轮变更：
> - **新增 P2-6/P2-7/P2-8**：`IsMlaAttentionAvailable()` 的 `sm<80` 落空区、`HasFA4()` 的双 bool 竞态（**E-2 明确修掉的同类竞态在紧邻函数里原样留着，且 E-3 还给它加了调用方**）、`BlockwiseGemmKernel` 非 90/120 分支的静默 skip
> - **P2-1 证据补强但维持 P2、不升 P1**：本轮查实 `quantization.cuh` 是 **6 处**静默 `return 0`（非 1 处），且 `:817` 的 `__trap()` 管不到 `moe_kernels.cu:935` 这个外部调用方。**一度准备升 P1，最终否决**——`dev/CMakeLists.txt:9` 把整个子树门控在 `HAS_SM90 OR HAS_SM90A`，单架构 SM120a 构建下这些 TU 根本不编译，叠加 FP4 本就不在本 MR 范围，可达性双重受限。**本轮无新增 P1**
> - **新增 SR-5/SR-6（minor）→ 同轮 `--reconcile` 已 closed，minor open 归零**：`.gitignore` 改动未在任何 spec 声明；`0-clarification.md §D 影响面`自 rev2 起未同步，**9 个实际改动文件不在清单内**
> - **T11 的链接期风险排除**（此前只有 Hopper 流水线能答）：实测两个 guard 函数在 `#ifdef` 与 `#else` **两个分支里都落在 `llm_kernels::nvidia`** 命名空间内 → 不存在「Hopper 上链接失败」这一类失败模式，流水线只需验运行期语义
> - **新增 L3 缺口：SM120 的 MoE 构建面零验收** —— Phase A 把 `fused_moe`/`fused_batched_moe` 扩到 `HAS_SM120`，但验收矩阵里唯一的 MoE 模型 DS-V2-Lite 已被 Phase F 护栏在加载期拦下 → 这条构建改动**没有任何运行期证据**
> - **`0-context-snapshot.md §D` 八条约束逐条核对完毕**（此前各轮只核对了其中 4 条），结果见 rev8 §8.7
> - **清单已同步**：`FIX-4` 扩大范围（1 处 → 6 处 + 外部调用方 + 可达性边界），新增 `FIX-10`/`FIX-11`/`FIX-12` 对应 P2-6/P2-7/P2-8；验证侧新增 **VER-7**（多架构构建 `-DSM=90a,120a` —— 本 MR 新增的 9 处 `__CUDA_ARCH__ < 1200` 守卫在已验证的单架构构建里根本不参与编译，需补建或显式声明出范围）与 **VER-8**（SM120 MoE 路径零运行期证据，留观）

## 0. Summary Card【必读】

**编号前缀速查表（rev4 新增）**

| 前缀 | 含义 | 谁来处理 | 来源 |
|---|---|---|---|
| **P0 / P1 / P2** | Findings 严重度（P0 阻塞合入 / P1 重要 / P2 建议） | — | review 模板 |
| **FIX-n** | 一条**代码修复**动作 | 回 `ai-go` 改代码 | review 模板 |
| **VER-n** | 一条**验证/跑测试**动作（不改代码） | 回 `ai-verify` 或真机执行 | **本报告自定义** |
| **SR-n** | Spec Reconciliation：**文档写错了、代码没错** | `ai-review --reconcile` 改 spec | review 模板 |
| **T01~T09** | `0-clarification.md §G` 的测试点 | — | clarification |
| **E-n** | `2-coding-snapshot.md` 的改动条目编号 | — | coding-snapshot |
| **R-XXX-yyy** | spec-check 规则 ID（如 `R-DIFF-coverage`） | — | `shared/spec-check-rules.md` |
| **F4 / F6 / F8** | 工作流失败模式编号 | — | `references/failure-modes.md` |
| **OPEN-n** | 新发现、**尚未定级**的问题（定级需 opus 评审模型） | 定级后转为 P0/P1/P2 | **本报告自定义**（rev4 起已无 open 条目） |

> 一句话区分：**FIX = 改代码 → 回 `ai-go`；VER = 跑测试 → 回 `ai-verify`；SR = 改文档 → `--reconcile`**。

- review_mode: **verify_informed**
- model: **opus**（本仓库无 `meta.yaml`，`models.review` 缺省按 `opus`，见 SC Warnings）
- 验证基线：~~compile=**pass**；unit=**pass** 2/0（均为编译级目标，无运行期断言）；integration=**partial**。**rev3：该基线已 stale**，对应 revision 1 代码~~ → **rev6 已刷新（2026-08-26，VER-0）**：新基线 `3-verify-report.md` **revision 2**，对象是 rev4 代码（`diff_digest f63643d237f65e2f`，三重校验通过）。**compile=pass**（六目标 exit 0）；**unit=pass 5/1**（唯一 fail 的 `module_mla_test` 2 FAILED 经 triage 判定为 SM120 正确预期）；**integration=partial**；**归因=无**。旧基线归档 `revisions/3-verify-report-r1-20260824-1748.md`
- Findings（**rev8**）：**P0=0 / P1=2 open（P1-5 遗留项 + P1-6 已由 Phase F 护栏关闭）/ P2=7 open**
  - ⚠️ **rev4 曾最重要的一条：P1-6** —— VER-6 实测发现 SM120 上 **MLA decode 静默输出垃圾**（`InvokeFlashMla` 在非 SM90a 被编译成空函数体、调用点无守卫）。**rev8 确认已关闭**：Phase F 护栏有 objdump（`xor %eax,%eax; ret`）+ 单测（两用例停在 `Init()` 护栏、数值断言 0 次）双重实证
  - rev2 记为 P0=1 / P1=3 / P2=4；rev3 变化：P0-1 由 scope 决策关闭（非代码修复），P1-1/P1-2/P1-4 已修，新增 P2-5（第四处 FA3 架构判定，在测试辅助函数内）
  - **rev4 变化**：OPEN-1 定级为 **P1-5**（用户决策：有计划但不急 → 遗留项，不阻塞合入）；**P2-3 withdrawn**（yaml 为本地测试配置，不上传）→ P2 由 5 open 降为 4 open（FIX-4/5/7/9）
  - **rev8 变化**：P2 由 4 → 7（新增 P2-6/P2-7/P2-8，全部来自**首次评审的提交侧代码**）；**P2-1 证据大幅补强但不升级**（见 rev8 §8.1：曾考虑升 P1，因可达性双重受限而维持 P2）；**无新增 P1**
- Spec 偏离：**minor=0 open / major=0**（SR-1~SR-4 早前 closed；**rev8 新增的 SR-5/SR-6 已于 2026-08-27 同轮 `--reconcile` 关闭** —— 二者均为「代码没错、spec 没跟上」，修法是补 `0-clarification.md §D` 并立下 clarification↔design 的回写口径约定）
- **运行期单测信号（rev4 新增）**：**已获得** —— `module_mla_test` 已开启并实跑，见 §VER-6 实测记录。此前三轮报告的「本 MR 零运行期单测信号」结论至此失效

**真机验证进度（对照 §G 九个测试点）**

| 测试点 | 状态 | 证据 |
|---|---|---|
| T01 全量编译 | ✅ pass | `3-verify-report.md §A`（`HAS_SM120A=TRUE`、`BUILD_EXIT=0`、`nm` 符号实证） |
| T02 Qwen3-0.6B BF16 | 🟡 **能推理，正确性未验** | 2002.0 tok/s，220 prompts 无异常；**未做 local_diff 对比** |
| T03 Qwen3-0.6B FP8 | 🟡 **能推理，正确性未验** | 1935.6 tok/s；**未做 local_diff 对比** |
| T04 DeepSeek-V2-Lite BF16 | 🔴 **rev5 定案：SM120 上无法正常推理，语义改为"护栏必须报错"** | 1917.2 tok/s；**rev5（用户 2026-08-25 复核输出后确认）**：`out_ds-v2_bf16.csv` 实为垃圾（含 U+FFFD、单行数百个「离」），Qwen 同批对照组正常 → 排除环境共因。1917 tok/s 是**高速产出乱码**的速度。T04 新预期 = **加载期收到 Phase F 护栏的响亮报错**，与 T05 同构；**不要拿该 csv 跑 local_diff** |
| ~~T05 DeepSeek-V2-Lite FP8~~ | ⬛ **不适用（已剔除）** | rev3：用户决策剔除出验收范围，见 P0-1 与 `0-clarification.md §C` |
| T06 多卡 TP=2 | ✅ **pass（2026-08-26 用户实测）** | **Qwen3-0.6B，TP=2 正常**。**rev7**：与单卡的 local_diff 已补做 = `0.443 / 0.834`，最接近的一档 |
| T07 PD 分离 | ⏸️ **not_run —— 本 MR 不验证**（2026-08-26 用户决策「PD 就先不测了」） | **零证据，不得记为通过**。§B「部署形态覆盖 PD 分离」与 §E 对应不变量本 MR 无背书。与 SM100 性质不同：那是无环境的客观不可验证，这是**有环境但主动缓验** |
| T08 SM120 FA4 兜底 | 🟡 间接通过 | T02~T04 能出结果即 FA4 路径可用；但见 P2-4（非确定性崩溃）。rev3 后 FA4 兜底多了一道显式门禁 `IsMlaAttentionAvailable()`，**未复测** |
| T09 非 SM120 回归 | ⛔ not_run → **用户回归流水线执行**（2026-08-25） | rev3 前：**P1-1 只能靠这项抓到，且 §G 指定的机型（sm90）抓不到**；rev3 后：改为**验证 FIX-1/FIX-2 的不变性**。**rev5**：Hopper/H20 部分并入用户的回归测试流水线；**SM100 部分永久 n/a**（用户 2026-08-25：无此环境）→ P1-1 记为**已知无法实测项**，仅有代码推理背书 |
| T10 SM120 护栏必须触发（rev3 新增） | 🟡 单测级 pass，服务级 not_run | `module_mla_test` 两用例已停在 `paged_mla_attention_layer.cpp:120` 的 `KLLM_THROW`；真机起服务加载 DS-V2-Lite 观察启动日志 = not_run |
| T11 Hopper 护栏不得误触发（rev3 新增） | ⛔ not_run → **并入 T09 流水线**（2026-08-25） | 判据：日志中**不出现** `requires the FlashMLA kernels` 即通过；出现即为回归（宏目录作用域问题重现） |

⚠️ **口径提醒**：`benchmark_results.md` 测的是**吞吐**，不是**输出正确性**。§E 不变量 1/2 与 §G T02~T04 的验收口径是「与 N 卡同权重输出经 local_diff 近似」。所以 T02/T03/T04 目前的结论只能是「**跑得通、不崩、有合理吞吐**」，**不能**记为验收通过。另：性能评估是 §C 明确的非目标，这批吞吐数字宜作为"能推理"的旁证，不作为性能基线（且 DS-V2-Lite 那组已被 P1-4 污染）。

⚠️ **rev3 追加提醒**：上表 T02/T03/T04 的 🟡 是 **revision 1 二进制**的结果。rev3 修改了运行期 FA 分派与 MLA Init 门禁后**只重编未重跑推理**，因此这三行的证据严格来说**不覆盖当前代码** → 见 VER-0 / VER-5。

⚠️ **rev6 更正（2026-08-26，VER-0 已重跑）**：上一条提醒**只有一半被消掉**。VER-0 确实重编并跑了单测（compile=pass / unit=pass，见新 `3-verify-report.md`），但它**没有重跑服务级推理**——T02/T03/T04 的吞吐与输出 csv 仍然产自 revision-1/2 二进制。故：**「编译与单测覆盖当前代码」已成立，「服务级推理证据覆盖当前代码」仍不成立** → 缺口收窄到 VER-5（用户侧）。T06 是唯一在当前代码之后由用户实跑的服务级证据（TP=2，Qwen3-0.6B）。

## A. 总览【必填】
- Scope：提交侧 **16 文件 / +664 −71**（`94ba76e9` 主体 + `a0099789` cmake log + `515b9180` CodeCC）；工作区剩 4 个未跟踪 examples yaml + 1 个调试残留（P1-4）
- 覆盖维度：架构条件隔离正确性、运行时分派一致性、静默错误路径（silent-wrong vs loud-fail）、跨架构回归面、验收模型 shape 可行性、CMake 作用域、交付物卫生、**真机证据可信度（rev2 新增）**
- 未覆盖：BF16/FP8 输出**数值正确性**（需 local_diff，尚未执行）；TP=2 与 PD 分离形态；非 SM120 回归

## B. P0 必改项

> **rev3：本节唯一条目 P0-1 已关闭**，关闭方式是**缩小验收范围**而非修代码。用户 2026-08-24 决策：DS-V2-Lite FP8 在 SM120 **不支持**，不再测试，T05 剔除，FIX-0（padding 方案）撤销不实施。
> 该配置的**正确终态**就是内核入口现有的响亮报错——错误信息已含可执行提示（"quantize the layer per-tensor or pad it to a multiple of 128"），符合 `0-context-snapshot.md §D` 的「不得静默 skip / 静默降级」约束，故无需任何代码改动。
> 下方分析全文保留，作为该决策的证据与日后若要支持时的实施依据。

### ~~P0-1~~ DeepSeek-V2-Lite FP8 在 SM120 无法启动 —— MLA 的 `kv_a_proj_with_mqa` 输出维 576 不满足 blockwise 内核的 128 对齐要求（**已复现；rev3 已由 scope 决策关闭**）

`3rdparty/LLM_kernels/csrc/kernels/nvidia/blockwise_gemm/blockwise_gemm_sm120.cuh:195-203` 抛出：

```
terminate called after throwing an instance of 'std::runtime_error'
  what():  SM120 blockwise FP8 GEMM requires n % 128 == 0 and k % 128 == 0,
           got m=4 k=2048 n=576.
```

触发点是 warmup prefill（m=4）第一次执行 `kv_a_proj_with_mqa`，27 层全部如此 → **T05 直接失败，两个权重目录（`-FP8-20301` / `-block-fp8-20292`）均复现**。

**逐权重核对（读 safetensors header 实测，两个目录结论一致）**

| 权重 | shape | scale_inv | 128 对齐 |
|---|---|---|---|
| `layers.0.self_attn.kv_a_proj_with_mqa.weight` | **[576, 2048]** | [5, 16] | ❌ **576 = 4.5×128** |
| `layers.0.mlp.gate_proj / up_proj.weight` | [11008, 2048] | [86, 16] | ✅ 11008 = 128×86 |
| `layers.0.mlp.down_proj.weight` | [2048, 11008] | [16, 86] | ✅ |
| `layers.1.mlp.experts.0.*`（-20292） | [1024, 2048] | [8, 16] | ✅ 1024 = 128×8 |
| `layers.1.mlp.experts.0.*`（-20301） | [1408, 2048] | [11, 16] | ✅ 1408 = 128×11 |

**更正 rev1 的判断**：rev1 预测触发点是 dense MLP、并给出 `intermediate_size = 10944`（%128=64）。实测两个权重目录的 `intermediate_size` 都是 **11008 = 128×86，是对齐的**。dense MLP 不是阻塞点，**也不存在"修完 576 还会撞第二处"的问题**——按权重索引全量核对，`kv_a_proj_with_mqa` 是唯一不对齐的算子。576 = 512(`kv_lora_rank`) + 64(`qk_rope_head_dim`)，是 MLA 结构决定的固定值。

**修复方向（rev3：不实施，仅留档）**

scale 张量已经是 **ceil 形状 [5, 16]**，即 `ceil(576/128)=5` 行 × `2048/128=16` 列 —— 换算过来正好覆盖一个 **640×2048** 的权重（640/128=5）。所以把 `kv_a_proj_with_mqa` 权重沿 n 方向 zero-pad 到 640、GEMM 后截取前 576 列：**scale 无需任何改动、无需重新量化**，padding 行量化值为 0 故贡献为 0。这条路径与你在 `benchmark_results.md §3` 给的第一个方案一致，实测确认可行。
备选：`BlockwiseMatMulLayer` 对非对齐 shape 走反量化 + cuBLAS BF16 GEMM（仅影响 27 个 `kv_a_proj_with_mqa`，吞吐影响可忽略）。
**不建议**改成静默 skip —— `blockwise_gemm_sm120.cuh:185-190` 已论证 skip 会让 `out` 保留脏数据。

## C. P1 应改项

### ~~P1-1~~ `csrc/utils/attention_backend/flash_attention_backend.cpp:164` — 去掉 `< 100` 上界，使 SM100（数据中心 Blackwell）从 FA2 回归为调用不可用的 FA3 —— **rev3 已修**

> **rev3 修复结果**：新增 `static bool FlashAttentionBackend::IsFa3ArchSupported(int)`（`>= 90 && < 100`，`flash_attention_backend.h:43-56`），库枚举（`flash_attention_backend.cpp:164`）与 wrapper 两处分派（`flash_attn_cpp_wrapper.cpp:656`/`733`）全部改为调用它，**三处判定合一**，本 finding 建议的方案已落地。详见 `2-coding-snapshot.md` revision 2 的 E-1。

`< 100` 这个上界原本**正是**挡住 FA3 在 SM100/SM120 上被加载的机制。改动前后对照：

| | 库枚举（本文件 L164） | wrapper 分派（`flash_attn_cpp_wrapper.cpp:621`） | SM100 实际走 |
|---|---|---|---|
| 改动前 | `>= 90 && < 100` | `>= 90`（无上界） | FA3 未加载 → `HasFA3()`=false → 落 FA2 ✅ |
| 改动后 | `>= 90` | `>= 90 && < 120` | FA3 **已加载** 且 100∈[90,120) → **调用 FA3** ❌ |

```cpp
-  if (compute_capability >= 90 && compute_capability < 100) {
+  if (compute_capability >= 90) {
```

FA3 是 `wgmma`（sm90a）内核。本 MR 自己的注释（`flash_attn_cpp_wrapper.cpp:618`）已写明 FA3 在非 Hopper 上是 "no kernel image for device"，该结论同样适用 SM100。

- **违反的既有约定**：`0-clarification.md §E` 不变量 5；`0-context-snapshot.md §D` 约束 2
- **为何 T09 抓不到**：§G T09 的回归机型写的是「如 H20」= Hopper/sm90，sm90 前后行为一致，**唯一受影响的 SM100 不在回归清单里**；且 T09 本身 not_run
- **建议**：库枚举恢复上界并与分派层同源，例如统一成一个 `IsFa3ArchSupported(sm)`（`sm >= 90 && sm < 100`）供两处调用，消除第三处独立判定
- **严重度说明**：若团队存在 SM100（B100/B200/GB200）部署，应按 **P0** 处理；无 SM100 部署时为 P1

### ~~P1-2~~ 同一处改动使 `IsUsingFA3()` 在 SM120 上说谎：FP8 KV cache 路径静默跳过反向拷贝 —— **rev3 已修**

> **rev3 修复结果**：`IsUsingFA3()` 前置架构判定（`flash_attn_cpp_wrapper.cpp:55-57`），语义正式更正为「FA3 会被真正分派执行」；MLA 门禁另立 `IsMlaAttentionAvailable()`（同文件 L126-133），按本 finding 的建议接受 FA3 或 FA4，且刻意复刻分派顺序使 `sm∈[80,120)` 仍拒绝 → 非 SM120 结论与改动前逐档一致，T04 不回退。与 P1-1 同批提交（满足下方"硬约束"）。详见 `2-coding-snapshot.md` revision 2 的 E-2/E-3。

调用链（已逐跳查证）：

```
DetermineAllLibraries(120) → 枚举 FA3（改动后 120>=90 成立）
  → flash_attention_backend.cpp:362  LoadSingleFunction(... mha_fwd_fa3_)  // 绑定成功
    → flash_attn_cpp_wrapper.cpp:37  HasFA3() == true
      → flash_attn_cpp_wrapper.cpp:50-51  IsUsingFA3() == true   // AUTO 模式直接返回 HasFA3()
```

而 SM120 上实际执行的是 FA4（`flash_attn_cpp_wrapper.cpp:621` 的 `< 120` 把 FA3 排除，落到 L636 `CallFA4Varlen`）。两个消费点因此拿到错误前提：

**(a) 承重但未记录 —— rev2 已获实测确证** `csrc/layers/nvidia/flash_mla_attention_layer.cpp:321`
```cpp
if (!IsUsingFA3()) {
  KLLM_THROW("MLA只支持FA3，请在配置中启用FlashAttention 3");
}
```
**DS-V2-Lite BF16 在 SM120 跑通（1917 tok/s，`benchmark_results.md` 第 3 行）本身就是这道门禁被放行的证据**——DS-V2 是 MLA 模型，Init 必过 L321。也就是说这处 `>= 90` 是 DS-V2 能在 SM120 启动的必要条件，但 `2-coding-snapshot.md:22` 写成「风险低 / 语义互补 / 非 SM120 行为不变」，与事实相反。
⚠️ **对修复顺序的硬约束（rev2 强化）**：修 P1-1 时若只恢复枚举上界而不动 MLA 门禁，**会把一个当前已实测通过的用例（T04）打回 Init 抛错**。FIX-1 与 FIX-2 必须同批提交。

**(b) 有害** `csrc/kernels/nvidia/attention_kernel_wrapper.cpp:211-218`
```cpp
const bool skip_reverse_cache_copy_for_fa3_fp8 = [&]() {
  if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3) {
    return IsUsingFA3() && !alibi_slopes.has_value();   // SM120 上错误地为 true
  }
  return false;
}();
if (use_cache && !enable_blocked_multi_token_forwarding_kv && !skip_reverse_cache_copy_for_fa3_fp8) {
  InvokeReverseCacheCopy<...>(...);                      // 被跳过
}
```
跳过的前提是「FA3 FP8 路径会自己做 FP8-native 拷贝（`InvokeFP8WithPrefixReverseCacheCopy`）」。SM120 上 FA3 不执行，那份拷贝也就不存在 → **k/v 张量保留残留数据，静默产出错误结果**（不报错、不崩溃）。

- **可达性（诚实界定）**：需 `kv_cache.dtype: fp8_e4m3`；已核现有 yaml 均为注释态（默认 `auto`），本轮实测也未启用 → **不在已执行的用例内**，但它是文档化的用户可选项，而本 MR 主题正是 Pro5000 上的 FP8
- **建议**：让 `IsUsingFA3()` 反映真实分派（补 `cached_sm < 120`），并为 MLA 另立能力门禁（如 `IsMlaAttentionAvailable()`，接受 FA3 或 FA4）

### ~~P1-4~~【rev2 新增】`csrc/kernels/nvidia/basic_kernel_wrapper.cpp:517-519` — 热路径调试日志未还原，已进入二进制，且会清掉 CUDA 粘滞错误 —— **rev3 已修**

> **rev3 修复结果**：已 `git checkout --` 还原（2026-08-24 17:05），回滚前 diff 存档 `/tmp/ksana_llm.yaml.local-debug.patch` 同批的 `basic_kernel_wrapper` 改动亦不再存在；`git status` 现无该文件。**DS-V2-Lite BF16 的 1917 tok/s 仍不可作为基线**（那次数据由带日志的二进制产出，需重编后复测才可用）。

工作区仍有未提交改动（`git status` 显示 ` M`）：

```cpp
  cudaError_t pre_err = cudaGetLastError();
  KLLM_LOG_INFO << "[DEBUG] InvokeGatedActivation m=" << m << " n=" << n
                << " pre_err=" << (pre_err == cudaSuccess ? "ok" : cudaGetErrorString(pre_err));
  CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::InvokeGenericActivation<...>(...));
```

两个实际危害，不只是"噪音"：

1. **`cudaGetLastError()` 会清除粘滞错误状态**，而它紧挨着下一行的 `CUDA_CHECK_LAST_ERROR` —— 等于把上游遗留的 CUDA 错误吞掉，改变错误归因。这与 `benchmark_results.md §4` 记录的那次「`too many resources requested for launch` 非确定性崩溃」正好在同一诊断路径上（见 P2-4）。
2. **INFO 级日志落在 `InvokeGatedActivation` 热路径**（每次 MLP/专家 gated activation 都打一条），MoE 模型上放大尤其严重。

**该二进制确实被用来跑了测试**（`benchmark_results.md` 记「未重编译」与实际不符）：

```
16:11:42  out_qwen3-0.6B_bf16.csv        ← 干净二进制
16:14:22  out_qwen3-0.6B_fp8.csv         ← 干净二进制
16:29:04  basic_kernel_wrapper.cpp 被修改
16:29:34  build/csrc/kernels/CMakeFiles/kernels.dir/nvidia/basic_kernel_wrapper.cpp.o 重编
16:30     build/lib/libtorch_serving.so 重链接
16:33:47  out_ds-v2_bf16.csv             ← 带调试日志的二进制
```

- **影响面**：Qwen3 两组数据干净；**DS-V2-Lite BF16 那组（1917 tok/s / TPOT 60.22 ms）不可作为基线**。「能推理」的结论不受影响（崩不崩与日志无关）
- **建议**：`git checkout -- csrc/kernels/nvidia/basic_kernel_wrapper.cpp` + 重编；若要保留 DS-V2-Lite 的吞吐数字，重编后复测一次。**未回滚前不要提交**

## D. P2 建议项

- **P2-1** `3rdparty/LLM_kernels/.../tensorrt-llm/dev/utils/quantization.cuh:258-279` — SM120 上 `fp32_vec_to_e2m1()` 走 `#else` 分支 `return 0;`（`static_assert(false)` 被注释掉），**静默返回全零 FP4**。姊妹文件 `humming/include/humming/kernel/hadamard_quant.cuh:60-63` 同场景用 `asm("trap;")` **响亮失败**——同一 MR 内两种失败语义不一致。`return 0` 早于本次改动存在（本次只把上界收窄到 `< 1200`），但等于把静默零扩展到 SM120。FP4/E2M1 不在本 MR 范围，故不可达；建议对齐成 trap 或补上 TODO 中的软件回退
- **P2-2** `blockwise_gemm_sm120.cuh:129-133` — `cudaGetDevice()` 失败时 `return 0`，注释称「Let CUTLASS fall back to its own query」。需确认所用 CUTLASS 版本在 `hw_info.sm_count == 0` 时是否真的自查询；若否，persistent tile scheduler 可能算出空 grid → **`out` 完全不被写入**，与本文件 L185-190 自陈的「绝不静默跳过」原则相悖。另 `static int sm_counts[kMaxDevices]` 在 TP 多线程下有非原子写竞争（同值写入/按 device 分索引，实践上良性）
- ~~**P2-3【rev2 新增】** `examples/` 4 个未跟踪 yaml 指向内嵌构建号的机器本地路径~~ → **withdrawn（2026-08-24，用户拍板 SR-1）**：这 4 个 yaml 是**本地测试配置，不上传**。既然不进 MR，本地路径与「缺 DeepSeek-V2-Lite 样例」都不再是交付物问题（跑 T04/T07 时按需本地建即可）。FIX-6 随之撤销
- **P2-4【rev2 新增】** `benchmark_results.md §4` 记录 DS-V2-Lite BF16 首启出现过一次非确定性 `too many resources requested for launch`（疑 FA4/triton JIT 编译时序），复测后稳定。这是 FA4 兜底路径（本 MR 新引入）上的**已观测 flake**，不是理论风险：launch 资源超限通常是 block 尺寸/共享内存/寄存器压力问题，"复测就好"往负载更高时可能复发。建议记入 §J 风险备注并留观；排查时注意 P1-4 的 `cudaGetLastError()` 会干扰归因

- **P2-5【rev3 新增】第四处 FA3 架构判定，且它在 SM120 上把两个 MLA 测试从"应 skip"变成"会真跑"** —— `csrc/modules/attention/multihead_latent_attention_test.cpp:705-724` 的测试局部 `IsHopperSupported()` 自带 `compute_capability >= 90`（**无上界**），与 rev3 收敛后的 `IsFa3ArchSupported()`（`>=90 && <100`）口径不一致。两个后果：
  - **skip 消息与事实不符**：`GTEST_SKIP_("Test requires FA3 support or Hopper architecture (SM >= 9.0)")`，但在 SM120 上 FA3 **不可执行**，MLA 实际由 FA4 承担 → 该函数名与消息都在说 Hopper，判定却放行了 Blackwell
  - **`MlaTest.ForwardWithFlashMlaKvFP8Test` 会在 SM120 上真的执行 MLA + FP8 KV cache 组合**，即 **OPEN-1 的复现路径**
  - ~~**当前不可达**：`module_mla_test` 由 `csrc/modules/CMakeLists.txt:30` 的 `if(WITH_STANDALONE_TEST)` 门控，本构建 `WITH_STANDALONE_TEST:BOOL=OFF` → 未配置未编译~~ → **rev4：已开启，见 VER-6 实测记录**。**注意这与 `flash_attn_cpp_wrapper_test` 的情况不同**：后者是被**注释掉**的，前者只是被开关门控。⚠️ rev4 实测更正：需**同开两个开关**（`WITH_STANDALONE_TEST` + `WITH_TESTING`），因 `cpp_test()` 整个函数体被 `if(WITH_TESTING)` 包住（`cmake/base.cmake:9`）
  - **双重意义**：既是 P2 级的口径遗留（建议改用 `IsFa3ArchSupported` 或明确写成「FA3 或 FA4 可服务 MLA」），**又是本 MR 目前唯一可用的真单测杠杆** → 见 VER-6
  - **未在本轮修**：该文件不在 `1-change-plan.md §B` 清单内，按 `ai-go` 约束 2 不擅自加码

- **P2-6【rev8 新增】** `csrc/kernels/nvidia/flash_attn_cpp_wrapper.cpp:136-145` — `IsMlaAttentionAvailable()` 的 `return HasFA4()` 兜底把**注释未覆盖的第四个区间 `sm < 80`**（以及非 CUDA 构建下的 `sm == -1`）也放行了。sm70/75 若装了 flash-attn-4，MLA `Init()` 门禁会从「明确拒绝」变成「放行后在 FA4 内部失败」——改动方向是**放宽**，与 E-3 自述的「非 SM120 行为不变」及 §E 不变量 5 相抵触。修法一行：`if (sm >= 120) return HasFA4(); return false;` + 补注释。详见 rev8 §8.2
- **P2-7【rev8 新增】** 同文件 `:108-124` — `HasFA4()` 的 `g_fa4_checked` / `g_fa4_available` 双 bool 非原子：**先置位再 import**，窗口内其它线程读到 `checked=true` 却拿到尚未写入的 `available=false` → **误报 FA4 不可用** → SM120 上 MLA 假性 `Init()` 抛错。**值得单独点名**：E-2 的改动说明写着「顺带消除既有的非原子写竞争」（指 `cached_sm`），同文件紧邻的下一个函数里同款模式原封不动，而 E-3 还给它**新增了一个调用方**。修法与 E-2 逐字对称（magic static，2 行）。详见 rev8 §8.3
- **P2-8【rev8 新增，观察项】** `3rdparty/.../blockwise_gemm/blockwise_gemm.cu:80-84` — 非 90/120 分支只 `std::cerr` 一句就返回，`out` 保留上一层残留数据（与 P1-6 同构的静默污染）；文案 typo `prefision`。本 MR 只动了消息文本，缺陷早于本 MR，受影响架构 sm80/86/89 不在验收范围 → 记观察项。**但它与本 MR 自己在 `blockwise_gemm_sm120.cuh:188-190` 写下的论证直接矛盾**（同一 PR 里把「skip 会让 out 留脏数据、错误伪装成合理数字」讲得很清楚并据此实现了响亮抛错，却没回头处理隔壁同款 `#else`）。改成 `throw` 约 3 行。详见 rev8 §8.4

> **P2-1 的状态更新（rev8）**：证据面由 1 处扩到 **6 处**，并查实 `:817` 的 `__trap()` 管不到 `moe_kernels.cu:935` 这个外部调用方。**曾拟升级为 P1，最终否决并维持 P2** —— 构建门控（`dev/CMakeLists.txt:9` 为 `HAS_SM90 OR HAS_SM90A`，单架构 SM120a 下 TU 不编译）与功能门控（FP4 不在验收范围）双重受限。完整论证与「为什么不升」见 rev8 §8.1

### 已解决

- ~~**P2（rev1）** `examples/ksana_llm.yaml` 调试残留（删除整个 `moe_backend:` 节、`pp_multibatch_wb_strategy` 块、`hpc` 文档行；翻转投机解码为 `asr_custom`；`tensor_para_size 2→1`；本地 `model_dir`）~~ → **resolved（2026-08-24 17:05，`git checkout --` 回滚；回滚前的 diff 已存 `/tmp/ksana_llm.yaml.local-debug.patch`）**

## E. 需求完整度【必填】

**`1-change-plan.md §B` 改动点覆盖（16 点）**
- 代码/CMake 类：**已全覆盖**，与提交一一对应（CMake 架构变量、顶层 FA3 字符串精确匹配、libcurl/libzmq/tbb 编译器透传、blockwise_gemm/moe 子目录、SM120 内核、FP4 架构防护、FA4 兜底、DeepGEMM 条件编译）
- examples yaml 类（1 改 + 4 新）：**未进入任何提交**；rev2 起 `ksana_llm.yaml` 已回滚，剩 4 个未跟踪 → 见 SR-1

**`0-clarification.md §E/§F` 业务规则 vs 实现**（rev3 已按 scope 决策 + 修复结果更新）
- §F 精度分支（BF16/FP8 blockwise）：⚠️ 编译与符号 ✅；运行期 Qwen3 FP8 ✅ 跑通。**rev3：DS-V2-Lite FP8 已剔除出验收范围**（§C 明列为不支持配置，响亮报错即正确终态）→ 该分支的验收口径现仅覆盖 128 对齐的 shape，**已满足**；遗留的是「Qwen3 FP8 未做 local_diff 比对」，归入不变量 1/4
- §F 注意力分支：⚠️→**部分改善**。wrapper 三分支 ✅ 且 FA4 实测可用（T02~T04 出结果）；**rev3：第三处判定不一致已修**（三处统一 `IsFa3ArchSupported`）。但修复后的分派**未经真机复测**（本轮只重编未重跑推理），故仍不能记 pass
- §F 部署形态分支：⛔ 仅验证单卡（TP=1）；TP=2 与 PD 分离未验
- §F 编译开关分支 `ENABLE_DEEPGEMM`：✅ 已核 CMake 赋数值 `1`/`0`（`deepgemm/CMakeLists.txt:4,6,16`），SM120 实测 `-DENABLE_DEEPGEMM=0`，`#if` 语义正确（曾疑虑 `=ON` 风格误关，**已排除**）
- §F 架构分支（`cvt .e2m1x2` 防护）：✅ 已加防护，但失败语义不一致 → P2-1
- §E 不变量 1（BF16/FP8 输出与 N 卡近似）：⛔ **未验证**——已有证据是吞吐，不是 local_diff 输出对比
- §E 不变量 2（多卡一致性）：⛔ 未验证（实测 TP=1）
- §E 不变量 3（PD 分离能出合理结果）：⛔ 未验证
- §E 不变量 4（FP8 走 SM120 blockwise 不引入精度回归）：⚠️ 仍未验证。**rev3**：不变量适用范围已按 §C 收窄为「n、k 均 128 倍数的 shape」，DS-V2-Lite FP8 不再是缺口；剩下的缺口是 **Qwen3-0.6B FP8 能跑但未与 N 卡比对** → 并入 VER-1。**rev7 定案**：用户 2026-08-26 撤掉 FP8 的 N 卡基准 → 该不变量**在本 MR 内永久无跨平台证据，记为缺口不是通过**。仅有间接旁证（以 H20-BF16 为共同参照，SM120-FP8 的 `0.560` 与 SM120-BF16 的 `0.538` 仅差 0.022，远小于同卡 BF16↔FP8 固有差异 `0.532` → FP8 未引入超出精度本身的偏差），但旁证参照系是 BF16，替代不了同精度跨平台比对
- §E 不变量 5（非 SM120 保持原行为）：⚠️ **rev3：代码层面已修复**（`IsFa3ArchSupported` 恢复 `< 100` 上界，SM100 不再被误分派到 FA3；逐档不变性对照表见 `2-coding-snapshot.md` revision 2）。**但仍无实测背书**——修复方与验证方都只有 SM120a 机器，sm80/sm90/sm100 未编译未运行 → 由 ❌ 降为 ⚠️，**须 T09 补测（含 SM100）才能记 ✅**

**`0-context-snapshot.md §D` 约束清单逐条核对（5 条）**

| # | 约束 | 结论 |
|---|---|---|
| 1 | SM120 改动须条件编译/架构判断隔离，不影响 ascend/zixiao/其它 NVIDIA 架构 | ⚠️→**rev3 已改善**。CMake/内核侧隔离到位（`HAS_SM120*` / `ENABLE_BLOCKWISE_GEMM_SM120`），ascend/zixiao 零改动 ✅；`flash_attention_backend.cpp:164` 的无条件运行时改动已恢复架构上界（`IsFa3ArchSupported`），SM100 不再受波及 ✅。**唯一有意保留的跨架构语义变更**是 SM120 上 MLA 门禁由「FA3 在跑」改为「有后端能服务 MLA」——该变更按构造对 sm80/sm90/sm100 零差异 |
| 2 | FA3 判定修复后非 SM120 架构行为不变 | ⚠️ **rev3：代码已修**（❌→⚠️）。逐档对照见 `2-coding-snapshot.md` revision 2「非 SM120 行为不变性论证」表；但 sm90/sm8x/sm100 **均无实测背书**（T09 未跑，且本 MR 的开发与验证机器只有 Pro5000）→ 结论为「推理正确，待实测」 |
| 3 | local_diff 需同权重/同 prompt/同 seed | ⛔ **仍无法核对**——rev2 的真机证据是吞吐压测（220 prompts，`--stream`），未产出与 N 卡的逐样本对比 |
| 4 | 两处架构判定口径须一致（CMake 90/90a 精确匹配 ↔ wrapper `>=90 && <120`） | ✅ **rev3 基本解决，且优于约束原文**。rev2 指出约束漏列了第三处（库枚举 `>=90`）；rev3 把**生产分派路径上的三处 FA3 判定收敛到单一函数** `FlashAttentionBackend::IsFa3ArchSupported()`（`flash_attention_backend.h:53`）→ 口径不一致的根因被消除，而非仅对齐。**遗留两处**：① FA2 的 `sm∈[80,120)` 仍是两处字面量（零行为差异，已列为已知项）；② **实际是第四处判定**——`csrc/modules/attention/multihead_latent_attention_test.cpp:705-724` 的测试局部 `IsHopperSupported()` 内有独立的 `>= 90`（无上界）→ 见新增 P2-5。**建议 `--reconcile` 把本约束原文从「两处」改为「FA3 判定单一来源（含测试辅助函数）」** |
| 5 | SM120 上 `enable_blocked_multi_token_forwarding_kv` 必须 false，报错须清晰 | ✅ 守卫到位且信息可执行：`flash_attn_cpp_wrapper.cpp:153-158` 明确抛错并给出「设为 false」的修复指引，kvcache 侧 L728+ 同样有守卫；`ksana_llm_0.6.yaml:126`、`ksana_llm_thinking.yaml:126` 已显式 `false` ✅；rev2 实测未撞该报错，间接印证 |

## SC. Spec Check Report【必填】

```markdown
## Spec Check Report
- spec: 0-clarification.md ; 1-change-plan.md ; 2-coding-snapshot.md ; 3-verify-report.md ; build/benchmark_results.md
- spec_type: change | change-plan
- level_run: L1+L1′+L2+L3
- result: PASS_WITH_WARNINGS
- summary: 文档结构与质量合规，无 error 级结构缺失；L2 发现声明的 yaml 改动点未落提交，L3（rev2 更新）发现验收口径与已执行证据错位——吞吐压测不等于 local_diff 输出对比，且 T05 已实测失败、T06/T07/T09 未执行。**rev3 更新**：T05 已由用户决策剔除出验收范围（不再是缺口）；`2-coding-snapshot.md` 的两条失实陈述已随 revision 2 重写 resolved；新增两项 L3 隐患——① 待验证代码在未提交工作区，`produced_by_commit` 校验会误判为已覆盖（R-TEST-02）；② 本轮修的是运行期分派语义却只重编未重跑推理，`3-verify-report.md` 已标 stale（R-TEST-signal）。**验收口径与已执行证据的错位仍是本需求最大缺口**：VER-1（local_diff）/ VER-2（TP=2）/ VER-3（PD）/ VER-4（非 SM120 含 SM100）四项全部 not_run。

### Errors
- （无结构/质量 error）

### Warnings
- [R-STRUCT-meta] 本仓库沿用单文件约定，**不存在 `meta.yaml`**（已比对 spec/scheduler 既有需求确认）。skill 依赖的 `models.review` / `artifacts.reviews[]` / `status_history` 无落点，本轮记于本报告 Summary Card 与 clarification frontmatter
- ~~[R-QUAL-accuracy]~~ `2-coding-snapshot.md:22` 对 `flash_attention_backend.cpp` FA3 枚举条件的风险陈述（「低 / 语义互补 / 非 SM120 行为不变」）与事实相反：该改动既是 SM120 行为变更（且承重于 MLA Init，rev2 已由 T04 实测确证），又引入 SM100 回归 → **resolved（2026-08-24 17:46）**：`2-coding-snapshot.md` 已重写为 revision 2（旧版归档 `revisions/2-coding-snapshot-r1-20260824-1730.md`），该失实条目删除，调用链摘要改为记录「三处 FA3 判定合一」，并新增「非 SM120 行为不变性论证」逐档对照表
- [R-QUAL-accuracy]【rev3 新增】`2-coding-snapshot.md` revision 1 声称「**本地无编译条件，未验证**」与事实不符：本环境实有 nvcc、4×Pro5000、`CMakeCache.txt` 已配 `SM=120a`（`/work/KsanaLLM` 与 `/data_dev/home/zezhao/work/KsanaLLM` 为同一目录，inode `3303617911`）。该误判导致 revision 1 放弃了本可执行的本地编译自检 → **resolved 于同次重写**：revision 2 已改记「有编译条件，已过编译」并附三条可复核证据。⚠️ 这是 F4「诚实降级」的**反向失效**——把有的能力报成没有，同样损害交接质量，值得在 `ai-reflect` 记一条
- [R-PLAN-scope] `1-change-plan.md §B` 的 libcurl/libzmq/tbb 改动点描述为「CMAKE_C_COMPILER 透传」，实际 diff 还把参数块重构为变量并新增 `-DCMAKE_CXX_COMPILER` 透传 → SR-3
- [R-DIFF-coverage] §B/§D 声明的 5 个 examples yaml 交付物在 3 个提交中**完全缺席** → SR-1 → **rev3 resolved**：用户拍板这些是本地测试配置、不上传，故实现侧无 gap，错在 spec 的交付物清单（待 `--reconcile` 修订）
- [R-DIFF-hygiene] ~~工作区含**代码级**调试残留（`basic_kernel_wrapper.cpp`，热路径 INFO 日志 + 清 CUDA 粘滞错误）→ P1-4~~ → **resolved（2026-08-24 17:05）**；4 个 yaml 仍带机器本地路径 → P2-3 **open**。**rev3 补记**：工作区现有 7 个 `M` 文件全部是 rev3 的 P1 修复（见 `2-coding-snapshot.md` revision 2 改动清单），已逐一核对**无调试残留、无临时打印、无注释掉的代码**
- [R-TEST-signal] `3-verify-report.md §B` 的 2 个 "unit target" 均为**编译目标**而非可运行测试；`flash_attn_cpp_wrapper_test` 在 `csrc/kernels/nvidia/CMakeLists.txt:44-45` 被注释禁用。故 unit=pass 不携带运行期正确性信号；rev2 的真机证据部分补上了这一层，但只到"跑得通"，未到"算得对"。**rev3：仍 open 且更突出**——本轮修的正是运行期分派语义，而 rev3 只重编未重跑推理，`3-verify-report.md` 已标 stale。rev3 已把该禁用测试内的断言改成架构感知口径（`EXPECT_EQ(using_fa3_forced, fa3_arch)`，`flash_attn_cpp_wrapper_test.cpp:1738`），**但该 target 仍禁用、断言不会执行**——这是留给将来启用时的正确口径，不构成本轮的测试信号。启用该 target 不在本 MR 范围（`CMakeLists.txt:44-45` 的注释非本 MR 所加）
- [R-TEST-coverage]【rev2 更新】`3-verify-report.md §C` 的 `integration: not_run` 已过时，实际为 partial：T02/T03/T04 能推理但未做 local_diff、T05 fail、T06/T07/T09 not_run。建议重跑 `ai-verify` 把这批证据正式落入 §C，或由本报告 Summary Card 的进度表代管
- [R-TEST-criteria]【rev2 新增】已执行的验证与 §G 的 `expect` 口径错位：§G T02~T05 要求「local_diff 近似」，实际执行的是吞吐压测。**不宜把 T02~T04 记为 pass**
- [R-TEST-gap] §G T09 的回归机型仅列「如 H20」（sm90），**未覆盖唯一受本次改动影响的 SM100**，且该测试点尚未执行
- [R-TEST-integrity]【rev2 新增】DS-V2-Lite BF16 的数据由带调试日志的二进制产出（时间线见 P1-4），不可作为基线

### Passed
- [R-STRUCT-01] frontmatter 七字段齐全（spec_version/spec_type/id/status/subdomain/complexity/work_type）
- [R-STRUCT-02] `work_type=feature` 所需 §A~§K 全节到位
- [R-QUAL-01] §E 不变量、§F 功能分支均为可判定表述，非空话
- [R-QUAL-02] §K 9/9 已勾选，含 design 阶段反向回写标注
- [R-PLAN-01] §A/§B/§C/§E/§F/§G + Env 必填节到位；§D 数据兼容节按"真实无变更"整节删除，符合模板规定
- [R-PLAN-02] §B 改动点均带文件路径 + 函数/条件描述，可直接施工
- [R-TEST-01] compile=pass 证据充分且可复核（`HAS_SM120A=TRUE`、`BUILD_EXIT=0`、`nm` 检出 SM120 CUTLASS 符号）
- [R-TEST-02] `produced_by_commit 515b9180` 与容器侧 HEAD 一致，版本校验通过。⚠️ **rev3 反转为 Warning 级隐患**：rev3 的待验证代码在**未提交工作区**，`produced_by_commit` 仍等于 HEAD → F5 版本校验会**通过却验错对象**。`2-handoff-manifest.json` 已补 `working_tree` 块（7 文件 + `diff_digest 65aafd1bebe27e1c`）要求容器侧改按 diff 摘要校验；`3-verify-report.md` 顶部已加 STALE 横幅点明此坑
- [R-TEST-03] ~~`2-coding-snapshot.md` 诚实标注本地无编译条件~~、诚实标注单测目标被禁用（F4 合规）→ **rev3 部分撤销**：「无编译条件」的标注本身是**误判**（见上方新增 R-QUAL-accuracy），不属 F4 合规范例；「单测目标被禁用」的诚实标注 ✅ 仍成立，revision 2 亦保留并强化（明确指出新增断言不会被执行）
- [R-TEST-04]【rev2 新增】`benchmark_results.md §3` 对 DS-V2-Lite FP8 失败的根因分析准确（576 = kv_lora_rank + qk_rope_head_dim、per-block 128×128 量化、scale ceil 形状），修复方向可执行；§4 主动披露了调试残留与非确定性崩溃，符合诚实降级原则
```

### SC-rev8 增量【2026-08-27，L2 scope 补全后重跑】

> **本轮 L2 的 scope 与前七轮不同**：前七轮只对照工作区 `git diff`（13 文件），本轮 = **工作区 diff + 提交侧 `0117f2ad..515b9180`（16 文件 / +628 −73）**。下列条目全部由新增的提交侧 scope 产生。

```markdown
## Spec Check Report（rev8）
- spec: 0-clarification.md ; 1-change-plan.md ; 2-coding-snapshot.md ; 3-verify-report.md ; 0-context-snapshot.md
- spec_type: change | change-plan
- level_run: L1 + L1′ + L2 + L3
- diff_scope: working_tree(f63643d237f65e2f, 13 files) + commits 0117f2ad..515b9180 (16 files, +628 −73)
- result: PASS_WITH_WARNINGS
- summary: 无 error 级结构缺失，L1/L1′ 结构与质量全项通过。L2 在**首次纳入的提交侧代码**里发现 3 项新 P2、1 项既有 P2 的证据补强（P2-1，曾拟升 P1 后否决）与 2 项 SPEC_DRIFT(minor)，全部有严格可达性边界，均不阻塞合入；**无新增 P0/P1**。L3 新增一项缺口：SM120 的 MoE 构建面零运行期证据。`0-context-snapshot.md §D` 八条约束本轮首次逐条核对完毕，5 条 MATCH、3 条偏离且全部指向同一条「静默降级禁令」。

### Errors
- （无结构/质量 error）

### Warnings（rev8 新增）
- [R-DIFF-coverage] `0-clarification.md §D 影响面`自 rev2 起未随 design 的两次 --redo 同步，**9 个实际改动文件不在清单内** → SR-6。后果不止于文档：§D 是 L2 覆盖度检查的基准，基准残缺意味着前几轮的「覆盖完整」结论建立在不完整清单上
- [R-DIFF-coverage] `.gitignore` 改动在 §D 与 §B 均无声明 → SR-5
- [R-DIFF-consistency] 同一 MR 内对同一问题（SM120 无 `cvt .e2m1x2`）给出两种相反的失败策略：`hadamard_quant.cuh` 用 `asm("trap;")`，`quantization.cuh` 6 处用静默 `return 0` → **P2-1（证据补强，维持 P2）**，抵触 §E 不变量 1
- [R-DIFF-consistency] E-2 的改动说明声称「顺带消除既有的非原子写竞争」，但同文件紧邻的 `HasFA4()` 保留了完全同类的双 bool 竞态，且 E-3 还为它新增了调用方 → P2-7
- [R-DIFF-scope] E-3 自述「非 SM120 行为不变」，实测 `IsMlaAttentionAvailable()` 的兜底分支放宽了 `sm<80` 与 `sm==-1` → P2-6，与 §E 不变量 5 相抵触
- [R-TEST-coverage] Phase A 把 moe 构建条件扩到 `HAS_SM120`，但验收矩阵唯一的 MoE 模型 DS-V2-Lite 已被 Phase F 护栏在加载期拦下 → **该构建改动仅有编译期证据、零运行期证据**（详见 rev8 §8.6）
- [R-TEST-coverage] P2-1 涉及的那批 `< 1200` 守卫是为**多架构构建**（`-DSM=90a,120a`）写的，而 T01 只构建了单架构（`HAS_SM90A=FALSE HAS_SM120A=TRUE`）。**守卫的目标配置从未被构建过** —— 缺陷与验收缺口互为镜像
- [R-QUAL-accuracy] `blockwise_gemm.cu` 的 `#else` 分支消息含 typo `prefision`（应为 `precision`），且该分支静默 skip 与本 MR 自己在 `blockwise_gemm_sm120.cuh:188-190` 写下的论证互相矛盾 → P2-8

### Passed（rev8 新增/复核）
- [R-STRUCT-01/02] `0-clarification.md` frontmatter 七字段齐全、§A~§K 全节到位（本轮重新核对，未因多轮 reconcile 破坏结构）
- [R-QUAL-02] §K 10/10 全部 `[x]`，含 design 阶段反向回写标注
- [R-PLAN-01/02] `1-change-plan.md` §A/§B/§C/§E/§F/§G + Env 必填节到位；Phase A~F 六个阶段的改动点均带文件路径 + 函数/条件描述
- [R-DIFF-01] 顶层 `CMakeLists.txt:240-241` 的 FA3 判定确为字符串精确匹配 `"90"`/`"90a"`，与 §B Phase A 声明逐字一致 → MATCH
- [R-DIFF-01] `blockwise_gemm/CMakeLists.txt` 的 SM120 分支 + `ENABLE_BLOCKWISE_GEMM_SM120` 宏、`moe/CMakeLists.txt:12` 的条件扩展，均与 §B Phase A 声明一致 → MATCH
- [R-DIFF-01] `blockwise_gemm_sm120.cuh` 的 `CheckSm120GemmBlockwiseSupported()` 满足 `0-context-snapshot.md §D` 约束 8（响亮失败 + 可执行提示） → MATCH
- [R-CTX-D] `0-context-snapshot.md §D` 八条约束**本轮首次逐条核对完毕**（此前仅覆盖 4 条），结果表见 rev8 §8.7
- [R-TEST-signal] Phase F 护栏的链接期正确性由结构核对静态排除（两个 guard 在 `#ifdef`/`#else` 两分支均位于 `llm_kernels::nvidia` 内），T11 的流水线判据可收窄为纯运行期语义 → 见 rev8 §8.5
```

## SR. Spec Reconciliation【必填】

### SR-1 [minor] `0-clarification.md §D` / `1-change-plan.md §B`：声明的 examples yaml 交付物未进入提交
- **偏离描述**：spec 写 `examples/ksana_llm.yaml`（修改）+ 4 个新增 yaml 为本 MR 交付物；实际 `ksana_llm.yaml` 的改动已确认为本地调试残留并回滚，4 个新 yaml 仍未跟踪且带机器本地路径
- **判定理由**：从内容看更像**本地联调配置**而非交付物。若如此，实现侧是合理的（不该提交），错在 spec 把它们列为交付物
- **建议**：minor → `--reconcile` 把 §D/§B 的 yaml 条目改为「本地验证配置，不随 MR 提交」；**若确实要交付**，则升级为 CODE_GAP，须先按 P2-3 清理（去本地路径、补 DeepSeek-V2-Lite 样例）后再提交
- **rev3 状态：resolved（2026-08-24，用户拍板）** —— 用户确认「**本地测试配置，不需要上传**」。故：
  - 判定为 **SPEC_DRIFT / minor**（实现侧正确：不该提交；错在 spec 把它们列为交付物），**不升级为 CODE_GAP**
  - 4 个 yaml **保持未跟踪状态**，本 MR 不提交、不清理本地路径（既然不上传，内嵌构建号的本地路径就不是问题）
  - **P2-3 与 FIX-6 随之撤销**（见下方）
  - 待办：`--reconcile` 把 `0-clarification.md §D` / `1-change-plan.md §B` 的 yaml 交付物条目改记为「本地验证配置，不随 MR 提交」
- **rev4 状态：closed（2026-08-25，`--reconcile` 已执行）** —— 三处已改：`0-clarification.md §D`（yaml 条目划掉并注明不进 MR）、`0-clarification.md §I`（删除「examples yaml 为新增样例」）、`1-change-plan.md §B Phase D`（两条 yaml 条目划掉）+ `§F`（回退方案里的 yaml 一句作废）。spec 交付物清单现与实现一致

### SR-2 [minor] `1-change-plan.md §B` / `2-coding-snapshot.md`：FA3 枚举放宽的真实动机（MLA Init 门禁）未记录
- **偏离描述**：spec 写「FA3 枚举口径对齐 / 语义互补 / 非 SM120 行为不变」，实际该改动的功能是让 `flash_mla_attention_layer.cpp:321` 的 FA3-only 门禁在 SM120 放行，是 DeepSeek-V2 能初始化的必要条件（rev2 由 T04 实测确证）
- **判定理由**："让 MLA 在 SM120 跑起来"本身是合理设计意图，问题在**记录缺失 + 描述失实**，而非该意图错误（其副作用另计 P1-1/P1-2）
- **建议**：minor → `--reconcile` 在 §B 补记因果链与「修 P1-1 时须同步改 MLA 门禁」的强约束；同时修正 `2-coding-snapshot.md:22` 的风险等级陈述
- **rev3 状态：部分 resolved**
  - ✅ `2-coding-snapshot.md` 侧已解决：revision 2 完整记录了因果链（E-3a 的判定顺序论证 + 逐档不变性对照表），失实的 `:22` 已随重写删除
  - ✅ 代码侧注释已解决：E-4a/E-4b 把两处「FA3 只适用于 Hopper，无需检查 compute capability」的失实注释改准（`attention_kernel_wrapper.cpp:366-368`、`flash_mla_attention_layer.cpp:211-216`）
  - ⬜ **`1-change-plan.md §B` 仍未补记** —— 该文件的改动点描述至今没有「FA3 枚举放宽的真实动机是放行 MLA Init 门禁」这条因果链。**仍需 `--reconcile`**
- **rev4 状态：closed（2026-08-25，`--reconcile` 已执行）** —— `1-change-plan.md §B Phase C` 的 `flash_attention_backend.cpp` 条目下补了「📌 真实动机补记」四步因果链（枚举放宽 → `IsUsingFA3()` 返回 true → MLA FA3-only 门禁放行 → DS-V2 才能 Init），并加「🔒 强约束」：恢复枚举上界的改动必须与 MLA 门禁改动同批提交（E-1/E-3 不得拆分）。SR-2 三处（snapshot / 代码注释 / change-plan）现已全部闭合

### SR-3 [minor] `1-change-plan.md §B`：libcurl/libzmq cmake 改动范围大于声明
- **偏离描述**：spec 写「CMAKE_C_COMPILER 透传（2 行）」，实际 libcurl.cmake 改 57 行、libzmq.cmake 改 31 行——主体是把参数块提升为 `LIBCURL_CMAKE_ARGS` 变量的搬移，并**额外新增** `-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}` 透传
- **判定理由**：重构 + 补 CXX 透传是正确的（主工程 `LANGUAGES CXX CUDA` 导致 `CMAKE_C_COMPILER` 为空，代码注释已准确论证），且 compile=pass 已验证；错在 spec 低估了范围
- **建议**：minor → `--reconcile` 修订 §B 该条为「参数块重构 + C/CXX 编译器条件透传」
- **rev4 状态：closed（2026-08-25，`--reconcile` 已执行）** —— `1-change-plan.md §B Phase A` 该条已改为「参数块重构 + C/CXX 编译器条件透传」，并补记实际行数（libcurl 57 行 / libzmq 31 行，主体为变量提升的搬移）与 `if(CMAKE_C_COMPILER)` 条件判断的必要性（主工程 `LANGUAGES CXX CUDA` 未启用 C，无条件透传会传空值）

### SR-4 [minor] `0-clarification.md §J` / §G：内核 shape 支持面是对着非验收模型校核的
- **偏离描述**：§J 把 SM120 blockwise FP8 内核列为最高正确性风险、§G T03/T05 指定 Qwen3-0.6B / DeepSeek-V2-Lite；但内核注释（`blockwise_gemm_sm120.cuh:192-194`）的 shape 可行性论证对象是 Qwen3-Omni-30B-A3B。**rev2 实测证实了这个偏离的代价**：DS-V2-Lite FP8 的 MLA 投影正好落在守卫外（P0-1）
- **判定理由**：内核实现本身合理（守卫明确、失败响亮）；偏离在于验收矩阵与实际校核对象不一致，导致 P0-1 未被提前发现
- **建议**：minor → `--reconcile` 在 §J 补记两个验收模型的 128 对齐实测结论（Qwen3-0.6B ✅；DS-V2-Lite 仅 `kv_a_proj_with_mqa` 576 ❌，dense 11008 与 MoE 1024/1408 均 ✅）
- **rev3 状态：resolved（2026-08-24 17:30）** —— 已写入 `0-clarification.md:105`（§J 风险条目补记全部 shape 实测结论 + 「原 T05 已剔除」）、`0-clarification.md:41`（§E 不变量 4 补「适用范围：n、k 均为 128 倍数」）、`1-change-plan.md:69`（§G 同步）。验收矩阵与内核校核对象的口径现已一致

### SR-5 [minor] `.gitignore` 的改动在任何 spec 中都没有声明【rev8 新增】
- **偏离描述**：提交侧改了 `.gitignore`（新增 `python/ksana_llm.egg-info/`）。`0-clarification.md §D 影响面` 与 `1-change-plan.md §B` **都没有**「构建产物忽略规则」这一改动点
- **判定理由**：改动本身完全合理（egg-info 是 setuptools 生成物，本就不该进版本库），零行为风险；错在 spec 的影响面清单没覆盖到它。属 SPEC_DRIFT 而非 CODE_GAP
- **建议**：minor → `--reconcile` 在 `0-clarification.md §D` 补一条「构建产物忽略规则：`.gitignore`」。**不建议**为此回退代码
- **状态：closed（2026-08-27，`--reconcile` 已执行）** —— `0-clarification.md §D` 已补「构建产物忽略规则：`.gitignore` 新增 `python/ksana_llm.egg-info/`」一条，代码未回退

### SR-6 [minor] `0-clarification.md §D 影响面` 自 rev2 起未同步，9 个实际改动文件不在清单内【rev8 新增】
- **偏离描述**：§D 影响面清单最后一次实质更新是 rev2（`--reconcile` SR-1 时只划掉了 examples 条目）。此后 Phase E / Phase F 落地的改动**从未回写进 §D**。逐一比对 16 个提交侧文件 + 13 个工作区文件后，**以下 9 个实际改动文件不在 §D 清单中**：

  | 文件 | 所属 | 已记录在 |
  |---|---|---|
  | `3rdparty/.../flash_mla/flash_mla.h` / `.cu` | F-1 / F-2 | 仅 `1-change-plan.md §B Phase F` |
  | `3rdparty/.../flash_sparse_mla/flash_sparse_mla.h` / `.cu` | F-4 | 同上 |
  | `csrc/layers/nvidia/paged_mla_attention_layer.cpp` | F-3 | 同上 |
  | `csrc/layers/nvidia/paged_sparse_mla_attention_layer.cpp` | F-5 | 同上 |
  | `csrc/layers/nvidia/flash_mla_attention_layer.cpp` | E-3 / E-4 | 仅 `1-change-plan.md §B Phase E` |
  | `csrc/kernels/nvidia/attention_kernel_wrapper.cpp` | E-4 | 同上 |
  | `csrc/utils/attention_backend/flash_attention_backend.h` | E-1（新增文件级改动） | 同上 |
  | `csrc/kernels/nvidia/flash_attn_cpp_wrapper_test.cpp` | E-4 | 同上 |
  | `.gitignore` | — | **无任何记录** → SR-5 |

- **判定理由**：这些改动都在 `1-change-plan.md §B` 的 Phase E/F 里有完整记录，**施工是有据的**，问题纯粹是 clarification 的影响面清单没跟着 design 的两次 `--redo` 一起更新。属 SPEC_DRIFT / minor
- **为什么仍要记**：`0-clarification.md §D` 是 L2（Spec↔Diff）覆盖度检查的基准之一。基准漏了 9 个文件，意味着**过去几轮的 L2「覆盖完整」结论是在一个残缺清单上得出的**——这也是本轮 scope 补全后才暴露的（见 §8.0）
- **建议**：minor → `--reconcile` 把上表 9 项补进 `0-clarification.md §D`，并在该节注明「Phase E/F 改动点以 `1-change-plan.md §B` 为准」以免下次再脱节
- **状态：closed（2026-08-27，`--reconcile` 已执行）** —— `0-clarification.md §D` 末尾新增「2026-08-27 `--reconcile` SR-5/SR-6 补记」小节，按 Phase E-1/E-2、E-3/E-4、F-1~F-5、`.gitignore` 四类归入全部 9 个文件，并写明**口径约定**：Phase E/F 改动点清单以 `1-change-plan.md §B` 为准，本节只做影响面归类；后续 design `--redo` 新增 Phase 须同步回写。**这条约定是本次 reconcile 的实质产出** —— 光补 9 行清单挡不住下次脱节，脱节的根因是 clarification 与 design 之间没有回写义务

## 待修复清单

- [x] ~~FIX-0 [**P0**] `3rdparty/LLM_kernels/.../blockwise_gemm_sm120.cuh` + `csrc/layers/nvidia/blockwise_matmul_layer.cpp` — 支持 `kv_a_proj_with_mqa` 的 n=576~~ — 状态: **withdrawn（2026-08-24，用户 scope 决策）**。DS-V2-Lite FP8 在 SM120 判定为**不支持配置**，T05 剔除出验收范围；不实施 padding，内核入口现有的响亮报错即正确终态。**无代码改动**。已同步 `0-clarification.md §B/§C/§E/§G/§K`、`1-change-plan.md §E/§G`
- [x] ~~FIX-1 [P1] `csrc/utils/attention_backend/flash_attention_backend.cpp:164` — 恢复 FA3 枚举上界并与 wrapper 同源判定，消除 SM100 回归~~ — 状态: **resolved（2026-08-24 17:46，未提交工作区，HEAD=`515b9180`，diff digest `65aafd1bebe27e1c`）**。新增 `FlashAttentionBackend::IsFa3ArchSupported()`（`flash_attention_backend.h:53`，`>=90 && <100`），库枚举（`flash_attention_backend.cpp:164`）与 wrapper 两处分派（`flash_attn_cpp_wrapper.cpp:656`/`:733`）**三处判定合一**；`IsFa3ArchSupported` 之外已无 FA3 架构字面量（grep 确认）。顺带用 magic static 消除了原 `static int cached_sm = -1` 惰性初始化的多线程竞态。⚠️ **SM100 无实测背书**（见 VER-4）
- [x] ~~FIX-2 [P1] `csrc/kernels/nvidia/flash_attn_cpp_wrapper.cpp:50` + `csrc/layers/nvidia/flash_mla_attention_layer.cpp:321` — `IsUsingFA3()` 补 `sm < 120`；MLA 另立接受 FA3/FA4 的能力门禁~~ — 状态: **resolved（2026-08-24 17:46，同批）**。`IsUsingFA3()`（`:55`）前置架构门禁，语义正式定为「FA3 会被真正分派执行」；新增 `IsMlaAttentionAvailable()`（`:126`）刻意复刻真实分派顺序（`IsFa3ArchSupported` → `IsUsingFA3()`；`sm∈[80,120)` → false；否则 `HasFA4()`），MLA 门禁改用它（`flash_mla_attention_layer.cpp:327`）。**硬约束已满足**：与 FIX-1 同批落地，无中间破坏态，T04 的放行条件保持成立（未重跑推理复测）
- [x] ~~FIX-3 [P1] `csrc/kernels/nvidia/basic_kernel_wrapper.cpp:517-519` — 还原调试日志 + 重编~~ — 状态: **resolved（2026-08-24 17:05，`git checkout --`）**。`git status` 已无该文件；`torch_serving` 已于 17:40 重编重链。⚠️ **DS-V2-Lite BF16 的 1917 tok/s 仍不可作基线**（数据由带日志的二进制产出），要用需复测
- [ ] **P1-5 [P1，rev3 新增，原 OPEN-1，2026-08-24 已定级]** `csrc/layers/nvidia/flash_mla_attention_layer.cpp:211-237` — MLA 的 FP8 分支**只由 `if constexpr (KV_DTYPE == kFp8E4M3)` 守卫，不含任何后端判定**，而 `q/k/v_descale` 仅在 `CallFA3Varlen`（`flash_attn_cpp_wrapper.cpp:284`）/ `CallFA3Kvcache`（`:340`）中透传，**FA4 路径从不接收 descale** → **SM120 + `kv_cache.dtype: fp8_e4m3` + MLA 模型会把 fp8 张量交给不接收 descale 的 FA4，静默产出数值错误**。发现于 ai-go rev2 施工 E-4b；已留 `TODO(zezhao)` 于 `:215-216` — 状态: **open，本轮未修，不阻塞本 MR**
  - **定级依据（用户 2026-08-24 决策）**：团队**有计划**在 SM120 上启用 FP8 KV cache 跑 MLA，**但不急于在本 MR 实现** → 定为 **P1 遗留项**，不升 P0、不阻塞本 MR 合入
  - **为何未修**：修法属 `1-change-plan.md §B` **未列的新改动点**，按 `ai-go` 核心约束 2「不得发明设计中未列的改动」不可擅自加码 → **须回 `ai-design --redo` 补 §B**，或留给后续 MR
  - **建议的最小护栏（后续 MR）**：Init 期显式拒绝 `(MLA, fp8 KV cache, 非 FA3)` 组合并响亮报错——与 `0-context-snapshot.md §D` 的「不得静默 skip / 静默降级」一致，也与 P0-1 的处理方式同构（不支持就响亮报错）。要真正支持则需补齐 FA4 的 fp8 + descale 路径
  - **可达性（收尾核查后修正，比初判更高）**：① 生产路径需非默认 yaml 设置（现有 yaml 该项均为注释态，默认 `auto`）；② **但存在现成复现用例** —— `MlaTest.ForwardWithFlashMlaKvFP8Test` 正是「MLA + FP8 KV cache」组合，且 `IsHopperSupported()` 的 `>= 90` 无上界使其在 SM120 上不会 skip
  - ⚠️ **【rev4 实测更正，务必读】失败模式与本条原判不同**：VER-6 已实跑该用例，实际是 **响亮失败**，不是静默数值错误 ——
    ```
    FA4 varlen call failed: AssertionError: FP8 is only supported on SM100
    (compute capability 10.x) for FA4 CuTe.    [flash_attn/cute/interface.py:731]
    ```
    FA4 CuTe **自己就断言拒绝** SM120 的 FP8；`flash_attn_cpp_wrapper.cpp:262-264` 捕获后 `KLLM_LOG_ERROR` + `throw` 原样上抛，前向直接终止。故 descale 缺口虽真实存在（`:211-237` 的 fp8 分支确实无后端判定），但**先被 FA4 断言挡住，到不了「静默算错」**
  - **更正后的性质与优先级**：不再触碰「不得静默降级」红线，终态已是响亮报错（与 P0-1 同构）→ **维持 P1 遗留、不阻塞合入的定级不变**。但**报错信息很差**：用户看到「FP8 only supported on SM100」会误以为需要换卡，真实结论是「该组合在 SM120 不支持」。故建议的护栏性质从「修正确性 bug」降为「**改善错误信息**」，可与 P1-6 的护栏一并做
  - **真正的静默降级在 decode 侧** → 见 **P1-6**（那条才触碰红线）
- [ ] **P1-6 [P1，rev4 新增，实测复现，本 MR 最强证据的一条]** SM120 上 **MLA decode 静默输出垃圾** —— `InvokeFlashMla` 在非 SM90a 架构上被编译成**空函数体**，调用点无任何架构守卫 — 状态: **open**
  - **证据链（全部可复核）**：
    1. `3rdparty/LLM_kernels/cmake/nvidia.cmake:180-182`：`if(HAS_SM90A) set(ENABLE_FLASH_MLA "TRUE")` —— **只认 SM90a**。本构建 configure 日志实测输出 `-- ENABLE_FLASH_MLA: `（空）+ `-- Flash MLA disabled (requires SM90a)`
    2. `3rdparty/LLM_kernels/csrc/kernels/nvidia/flash_mla/flash_mla.cu:246` 起的 `#else` 分支把 `InvokeFlashMla` / `SetFlashMlaAttribute` / `InvokeGetMlaMetadata` / `GetNumSmParts` 全部定义为 **`{}` 空体**
    3. `nm -C --print-size` 实测：`flash_mla.cu.o` 与**已链接的 `lib/libtorch_serving.so`** 中，每个 `InvokeFlashMla<...>` 实例的符号大小均为 **1 字节**（纯 `ret`）
    4. `csrc/layers/nvidia/paged_mla_attention_layer.cpp:75` **无条件调用**它，无 `#ifdef ENABLE_FLASH_MLA`、无架构判断、无 `KLLM_THROW`
    5. 实测后果：`MlaTest.ForwardWithFlashMlaTest` 的 decode forward 输出未被写入 → 6 个元素相对误差 `35.1 / 24.8 / 80.0 / 446.5 / 245.7 / 8.3`（阈值 0.05）。同一测试的两个 **prefill** forward 通过（走 FA4 varlen，不经此函数），**精确隔离出 decode 路径**
  - **为何比 P1-5 严重**：这是**真正的静默降级** —— 空函数不报错、不返回状态、输出 buffer 保持未初始化内容，直接违反 `0-context-snapshot.md §D`「不得静默 skip / 静默降级」。而 P1-5 实测是响亮失败。**且它落在 BF16/fp16 主路径上**（不需要 FP8 KV cache 这种非默认配置），凡 SM120 上跑 MLA 模型的 decode 阶段就会命中 —— 与本 MR 的核心目标「Pro5000 上完成普通推理」直接冲突
  - **与 T04 的关系（重要）**：T04（DS-V2-Lite BF16）此前记「能推理、有 1917 tok/s 吞吐」，正是因为**空函数不报错**——它照常出 token、照常有吞吐，只是 decode 注意力结果是垃圾。**这解释了为什么吞吐测试无法替代 local_diff**，也把 §E 不变量 1 的缺口从「未验证」升级为「已知不成立」→ VER-1 的优先级应随之提高
  - **为何不在本轮修**：① 该文件与该 CMake 门控**不在 `1-change-plan.md §B` 清单内**，按 `ai-go` 约束 2 不得擅自加码；② 真修需要 SM120 的 paged MLA decode 内核（FlashMLA 用 `wgmma`，sm90a 专属，非移植即可），**工作量远超本 MR**
  - **建议的最小护栏（强烈建议进本 MR 或紧随其后）**：在 `paged_mla_attention_layer.cpp` 的 Init 或调用点加 `#ifndef ENABLE_FLASH_MLA` → `KLLM_THROW("MLA paged decode 需要 FlashMLA（SM90a），当前架构未编译该内核")`。**代价极小、彻底消除静默错误**，与 P0-1「不支持就响亮报错」的处理方式完全同构。若加，须先回 `ai-design` 补 §B
  - **对验收口径的影响**：**T04 目前的 🟡「能推理」应下调**——能出 token 但 decode 注意力数值不可信。建议在 §G 明确：SM120 上 MLA 模型（DeepSeek 系）的 decode 尚不可用
- [ ] FIX-4 [P2] `3rdparty/LLM_kernels/.../quantization.cuh` — 静默 `return 0` 对齐为 trap/static_assert，与 hadamard_quant 一致 — 状态: **open**。**rev8 扩大范围**：实际是 **6 处**（`#else` @258/@287/@316 为注释掉的 static_assert + `return 0`；@402/@480/@565 为裸 `return 0`），非原记的 1 处；且 `:817` 的 `__trap()` **不构成兜底**（`cvt_warp_fp16_to_fp4` 在 `moe_gemm/moe_kernels.cu:935-936` 被该 kernel 之外调用）。可达性双重受限（`dev/CMakeLists.txt:9` 门控 `HAS_SM90 OR HAS_SM90A` + FP4 不在验收范围）→ 维持 P2，见 rev8 §8.1
- [ ] FIX-5 [P2] `blockwise_gemm_sm120.cuh:131-133` — 确认 CUTLASS 在 `sm_count==0` 时是否自查询；否则改为抛错 — 状态: **open**
- [x] ~~FIX-6 [P2] `examples/ksana_llm_{0.6,base,thinking,thinking_fp8}.yaml` — 去内嵌构建号的本地路径；补 DeepSeek-V2-Lite 样例~~ — 状态: **withdrawn（2026-08-24，用户拍板 SR-1：本地测试配置，不上传）**。4 个 yaml 保持未跟踪，不清理、不提交
- [ ] FIX-7 [P2] FA4 路径非确定性 `too many resources requested for launch` — 记入 §J 并留观 — 状态: **open**
- [ ] FIX-9 [P2，rev3 新增] `csrc/modules/attention/multihead_latent_attention_test.cpp:705-724` — 第四处 FA3 架构判定（`IsHopperSupported()` 的 `>= 90` 无上界）改为复用 `FlashAttentionBackend::IsFa3ArchSupported()`，或按 MLA 的真实能力面改成「FA3 或 FA4」并同步 skip 消息（现消息声称需要 Hopper，却在 SM120 放行）— 状态: **open**（该文件不在 §B 清单内，须先补 §B）
- [ ] FIX-10 [P2，rev8 新增] `csrc/kernels/nvidia/flash_attn_cpp_wrapper.cpp:136-145` — `IsMlaAttentionAvailable()` 收窄兜底为 `if (sm >= 120) return HasFA4(); return false;`，并把注释补上 `sm < 80` / `sm == -1` 这第四个区间 — 状态: **open**（对应 P2-6）
- [ ] FIX-11 [P2，rev8 新增] 同文件 `:108-124` — `HasFA4()` 改用 magic static（与 E-2 对 `cached_sm` 的修法逐字对称），消除 `g_fa4_checked`/`g_fa4_available` 双 bool 竞态 — 状态: **open**（对应 P2-7）
- [ ] FIX-12 [P2，rev8 新增] `3rdparty/LLM_kernels/.../blockwise_gemm/blockwise_gemm.cu:80-84` — 非 90/120 分支由 `std::cerr` + 静默 skip 改为 `throw`，与本 MR 在 `blockwise_gemm_sm120.cuh:188-190` 立的口径一致；顺手修 typo `prefision` → `precision` — 状态: **open**（对应 P2-8，观察项，可与 FIX-4 合并一次提交）
- [x] ~~FIX-8 [P2] `examples/ksana_llm.yaml` 调试残留~~ — **resolved（2026-08-24 17:05，`git checkout --`；diff 存档 `/tmp/ksana_llm.yaml.local-debug.patch`）**

**验证侧待办（不属代码修复，但属验收口径）**

> **rev5 分工拍板（2026-08-25 用户确认）**：VER-2/VER-3/VER-5 由**用户**执行；VER-4 的 Hopper 部分由**用户的回归测试流水线**执行、SM100 部分**永久不做**；VER-0 与 VER-1 由 **AI 侧**执行，其中 VER-1 卡在缺 N 卡基准 csv。

- [x] ~~**VER-0【rev3 新增，最高优先｜AI 侧】重跑 `ai-verify`**~~ —— 状态：**done（2026-08-26 11:48–11:50）**。新报告 `3-verify-report.md`（revision 2）已落盘，旧报告归档 `revisions/3-verify-report-r1-20260824-1748.md`。
  三段结论：**compile=pass**（`cmake` exit 0 + `make -j48` 六目标 exit 0，1482 行日志零 error）／**unit=pass（5/6，唯一 fail 经 triage 判定为预期）**／**integration=partial**；**归因 = 无**。`status: pending_verification → verifying`，`verify_attempts` 未递增。
  版本校验按 `working_tree.note` 的要求做了三重比对（`produced_by_commit` + `diffstat` + **`diff_digest = f63643d237f65e2f`**），未只比 commit。
  关键实证：configure 输出 `-- ENABLE_FLASH_MLA:` **空** → Phase F 的前提在本构建下成立；`objdump` 证明两个护栏函数在 SM120a 上均编译为 `xor %eax,%eax; ret`（= `return false`），**护栏是活代码不是死代码**；`module_mla_test` 2 FAILED 全部来自 `paged_mla_attention_layer.cpp:120` 的 `KLLM_THROW`，数值断言失败 **0** 条，且 FA4 检出日志仍在（E-3 门禁未被破坏）。
  ⚠️ **新观察**：P1-5 的原失败签名（FA4 CuTe 断言 `FP8 is only supported on SM100`）本轮出现 **0 次**——已被更早的 Init 护栏遮蔽。层级顺序是对的，但副作用是 **P1-5 此后无法再经 `module_mla_test` 复现**，日后真修需绕过护栏或换 Hopper 环境。已知，按用户裁定不阻塞
- [x] ~~**VER-1 T02/T03 的 local_diff 输出对比【AI 侧】**~~ — 状态：**done（2026-08-26，rev7）**。基准由用户提供：`build/out_qwen3_0.6B_H20.csv`（N 卡 H20 / Qwen3-0.6B / BF16 / 220 样本）；同批决策「**FP8 的 N 卡暂时先不要了**」。完整判据见 `3-verify-report.md §C.1`。
  **结论**：
  - **T02 → pass（有保留）**。主口径（剥离 `<|im_end|>` 后处理差异）`50.095 / 0.535 / 0.761`。判定不看绝对分，看**与平台内噪声地板的比较**：同卡不同跑法之间本就有 `lev 0.443~0.532`，跨平台 0.535 仅比「同卡换精度」的 0.532 高 **0.003**。最终答案一致率跨平台 **20.9%**，而 SM120 自身 15 组两两对照为 **16.8%~36.8%** → 跨平台值落在平台内区间内，**本测量分辨力下检测不出平台差异**。输出健康度全项正常（**U+FFFD 零出现**、语言 218/220 一致、长度可比）→ 「说人话」成立。
  - **T03 → not_verifiable（本 MR 内）**。用户撤掉 FP8 基准 → §E「FP8 与 N 卡近似」零跨平台证据，**记为缺口不是通过**。间接旁证为正：以 H20-BF16 为共同参照，SM120-FP8 距离 `0.560` vs SM120-BF16 `0.538`，仅差 0.022，远小于同卡 BF16↔FP8 的固有差异 `0.532` → FP8 路径未引入超出精度本身的额外偏差。
  - **顺带收掉 T06 的 local_diff 部分**：单卡 vs TP=2 = `0.443 / 0.834`，是全部对照组中**最接近的一档**。
  ⚠️ **本结论是「未检出差异」，不是「数值等价」**——二者不可互换。限制：① **无同配置重复跑**，8 个 SM120 csv 配置各不相同，运行间方差与平台差异**不可分离**（→ VER-5）；② 约 20% 样本在 `max_new_tokens=1024` 处截断，答案可提取率仅 ~55%；③ 基准与被测的 serving 后处理不同（`<|im_end|>` 保留与否），`0-context-snapshot.md §D` 的「同权重/同 prompt/同 seed」口径**只满足前两项**；④ 解码为贪心（`temperature=0.0/topk=1`），故 0.443 的地板**不能**归因为采样随机性，只能是数值/归约顺序差异——这**加强**了「跨平台属同类噪声」的读法，但也意味着真实同配置地板尚未测得、可能显著低于 0.443。
  ⚠️ **T04 已移出本项**：`out_ds-v2_bf16.csv` 不得跑 local_diff——分数必然极低，但含义是「路径没实现」而非「精度需调优」，见 P1-6 端到端证据
- [x] ~~**VER-2 T06 多卡 TP=2【用户执行】**~~ — 状态：**pass（2026-08-26，用户实测）**。模型 Qwen3-0.6B，TP=2 正常。**rev7 补齐**：与单卡的 local_diff 已由 VER-1 补做 = `0.443 / 0.834`（最接近的一档）→ §E「多卡一致性」不变量的「能跑」与「输出一致」**两部分均已背书**
- [ ] ~~**VER-3 T07 PD 分离【用户执行】**~~ — 状态：**not_run，本 MR 不验证（2026-08-26 用户决策「PD 就先不测了」）**。
  ⚠️ **必须显式记账**：§B 目标的「部署形态覆盖 PD 分离」与 §E 的「PD 分离形态下能启动并完成推理」两处，**本 MR 零证据**。
  与 VER-4 的 SM100 部分性质不同：SM100 是无环境的**客观不可验证**且有「改动方向收紧」的缓释论据；PD 分离是**有环境但主动缓验**，没有等价缓释论据。
  低风险推理（非证据）：本 MR 改动集中在注意力后端分派与 MLA 护栏，PD 分离影响调度/传输层，二者无直接耦合；且 TP=2 已实测正常，说明多卡通信链路未被本 MR 破坏。
  建议：合入前若有窗口补一次 Qwen3-0.6B 的 PD 分离启动 + 推理（只需「能启动 + 说人话」，不需 local_diff）
- [ ] **VER-4 T09 非 SM120 回归【Hopper 部分：用户回归流水线；SM100 部分：n/a】**
  - Hopper/H20（sm90a）：并入用户的回归测试流水线，无需人工手测。**同时覆盖 T11**（判据：日志中不出现 `requires the FlashMLA kernels`）
  - **SM100（B100/B200/GB200）：永久 n/a**（用户 2026-08-25：无此环境）→ **FIX-1（P1-1）的唯一目标架构无法实测**，记为已知无法验证项。缓释论据：改动方向是**收紧而非放宽**，SM100 从「被误分派到不可执行的 FA3」回到「不分派」= 恢复本 MR 之前的原状，即便无实测，失败模式也不劣于改动前
- [x] ~~**VER-6【rev3 新增，性价比最高】开 `WITH_STANDALONE_TEST` 跑 `module_mla_test`**~~ — 状态: **done（2026-08-24 19:55，用户指示「你开开测测」）**。**回报超出预期**：验证了 FIX-2 门禁两个方向 ✅、确认 SM120 上 MLA prefill 经 FA4 数值正确 ✅、更正了 P1-5 的失败模式（响亮而非静默）、**并发现 P1-6**（decode 静默输出垃圾，本 MR 最严重的实测缺陷）。完整记录与复现命令见下方「VER-6 实测记录」。⚠️ 实际需**同开 `WITH_TESTING`**，且运行需补两条 `PYTHONPATH`——两个陷阱都会伪装成别的结论，详见该节
- [ ] **VER-5【rev3 新增｜用户执行】T02/T03 重跑（原含 T04 复测，语义已变）** —— rev3/rev4 改的是运行期 FA 分派、MLA Init 门禁与 Phase F 护栏，此后**只重编未重跑服务级推理**，故 T02/T03 的吞吐与输出 csv 严格说不覆盖当前二进制。
  **T04 部分语义已变**：不再是「复测能否 Init 成功」，而是 **T10 的服务级验证——起服务加载 DS-V2-Lite BF16，应在加载期收到护栏报错**（当前只有单测级证据）
- [ ] **VER-7【rev8 新增｜AI 侧或用户，二选一】多架构构建（`-DSM=90a,120a`）** —— 由 P2-1 的可达性核查连带发现：本 MR 在 `quantization.cuh` 等处新增的 **9 处 `&& (__CUDA_ARCH__ < 1200)` 设备端守卫，在已验证的单架构构建里根本不参与编译**（`others/tensorrt-llm/dev/CMakeLists.txt:9` 要求 `HAS_SM90 OR HAS_SM90A`，本次 `HAS_SM90A=FALSE`）。这些守卫**只在多架构构建**（`HAS_SM90A=TRUE` 把 TU 编进来、nvcc 同时发射 120a 设备端 pass）下才生效 → **T01 从未构建过该组合，这批改动零编译期背书**。二选一，不得沉默：① 给 T01 补一次 `-DSM=90a,120a` 全量编译；② 在 `0-clarification.md §C` 显式声明**多架构构建不在本 MR 范围**，并同步收窄 §D 的相关描述。⚠️ 缺陷（P2-1）与覆盖缺口是同一枚硬币的两面：正因为没建过多架构，这批守卫的正确性与 `return 0` 的静默性都无从暴露 — 状态: **open**
- [ ] **VER-8【rev8 新增｜留观，不阻塞】SM120 MoE 路径零运行期证据** —— Phase A 把 `moe/CMakeLists.txt` 的构建条件扩到 `HAS_SM120 OR HAS_SM120A`（`fused_moe` / `fused_batched_moe` 随之在 SM120 上编出实体），但验收矩阵里**唯一的 MoE 模型 DS-V2-Lite 会被 Phase F 护栏在加载期拦下** → 该构建面改动**在本 MR 内没有任何运行期证据**，只有「编得过」。P2-1 的 FP4 调用链（`moe_kernels.cu:935`）也正落在这条链上。缓释论据（是推理不是证据）：Qwen3-0.6B 非 MoE，不经该路径；SM120 上不跑 MoE 模型即不可达。补齐方式：换一个 **非 MLA 的 MoE 模型**（如 Qwen3-MoE 系）在 SM120 上跑一次，即可同时覆盖 MoE 路径与 FP4 守卫的可达面 — 状态: **open**

## VER-6 实测记录【rev4，2026-08-24 18:22–19:55】

**用户指示**：「你开开测测」。已开启并实跑，**这是本 MR 迄今第一份运行期单测证据**。

### 复现命令（自包含）

```bash
cd /work/KsanaLLM/build
# ① 必须同开两个开关（见下方陷阱）
cmake . -DWITH_STANDALONE_TEST=ON -DWITH_TESTING=ON
make help | grep mla_test          # 必须能看到 module_mla_test，否则 target 没生成
make -j64 module_mla_test          # 实测 18:27:41 → 18:44:11，约 16 分钟

# ② 运行时必须补 PYTHONPATH，否则 FA4 探测不到（见下方陷阱二）
SP=/data/miniconda3/envs/env-3.10/lib/python3.10/site-packages
PYTHONPATH=$SP:$SP/nvidia_cutlass_dsl/dsl_packages \
  ./bin/module_mla_test --gtest_filter='MlaTest.ForwardWithFlashMlaTest'
PYTHONPATH=$SP:$SP/nvidia_cutlass_dsl/dsl_packages \
  ./bin/module_mla_test --gtest_filter='MlaTest.ForwardWithFlashMlaKvFP8Test'
```

### 两个环境陷阱（都会伪装成别的结论，务必记住）

1. **`WITH_STANDALONE_TEST=ON` 单开无效，且失败是静默的**。`cpp_test()` 的整个函数体被 `if(WITH_TESTING)` 包住（`cmake/base.cmake:9`），本构建原 `WITH_TESTING:BOOL=OFF` → target 根本不生成，而 `make -j64 module_mla_test` **瞬间返回 exit 0**。第一次尝试就踩中：`RECONFIGURE 18:22:03 → BUILD_DONE 18:22:18`，15 秒"构建成功"，实际什么都没编。**exit 0 不等于 target 存在**，必须 `make help | grep` 核对。
2. **测试进程的嵌入式解释器不继承 conda 的 `sys.path`**。`tests/test.cpp:16` 用 `py::initialize_interpreter()`，不处理 `.pth`。不补 `PYTHONPATH` 时 `HasFA4()` 报 `No module named 'flash_attn'`；只补 site-packages 时报 `No module named 'cutlass'`（`cutlass` 实际在 `nvidia_cutlass_dsl/dsl_packages` 下，靠 `.pth` 注入）。**两条路径都要给**。⚠️ 这两次失败长得跟「FA4 没装」一模一样，而本机 FA4 装了（`flash_attn 2.5.6` + `nvidia_cutlass_dsl`）——若不查证会误判成环境缺依赖。

### 结果一：`MlaTest.ForwardWithFlashMlaTest`（fp16，无 FP8 KV）→ **FAILED**

**FIX-2 的门禁按设计工作，被验证的部分全部符合预期：**
- 未补 `PYTHONPATH` 时（FA4 不可用）：`IsMlaAttentionAvailable()` 返回 false，Init 期**响亮抛错** `flash_mla_attention_layer.cpp:328` → 与 FIX-2 设计一致，**且证明这道门禁真的在跑**（非死代码）
- 补上后（FA4 可用）：门禁放行，`Using FA4 (flash-attn-4) Python fallback for varlen attention`（`flash_attn_cpp_wrapper.cpp:672`）实际执行两次
- **两个 prefill forward（无 prefix / 带 prefix cache）数值通过** 5% 容差 → **SM120 上 MLA prefill 经 FA4 算得对**，这是本 MR 此前完全没有的证据

**但 decode forward 数值完全错**（`multihead_latent_attention_test.cpp:337`，6 个元素相对误差 `35.1 / 24.8 / 80.0 / 446.5 / 245.7 / 8.3`，阈值 0.05）。

**根因已定位到证据级，且不在 FA3/FA4 分派链上** —— 见下方新增 **P1-6**。

### 结果二：`MlaTest.ForwardWithFlashMlaKvFP8Test`（MLA + FP8 KV cache）→ **FAILED**

**这是 P1-5 的复现路径，但实际失败模式与 P1-5 的预测不同，需更正 P1-5 的描述：**

```
FA4 varlen call failed: AssertionError: FP8 is only supported on SM100
(compute capability 10.x) for FA4 CuTe.
  flash_attn/cute/interface.py(731): _flash_attn_fwd
```

- P1-5 原判「fp8 张量交给不接收 descale 的 FA4 → **静默产出数值错误**」→ **实测不成立**。FA4 CuTe 自己就断言拒绝 SM120 的 FP8，且 `flash_attn_cpp_wrapper.cpp:262-264` 捕获后 `KLLM_LOG_ERROR` + `throw` **原样上抛**，最终成为 C++ 异常终止前向。**是响亮失败，不是静默错误。**
- **这对 P1-5 的定级是好消息**：与 `0-context-snapshot.md §D`「不得静默降级」的红线不冲突，终态已经是响亮报错（与 P0-1 的处理方式同构）。**但报错信息很差**：抛的是 FA4 内部的 Python AssertionError，用户看到「FP8 only supported on SM100」会以为要换卡，而真实结论是「本组合在 SM120 不支持」。护栏仍值得做，但性质从「修正确性 bug」降为「**改善错误信息**」
- P1-5 的 descale 缺口本身（`flash_mla_attention_layer.cpp:211-237` 的 fp8 分支无后端判定）**依然是真的**，只是不可达到「静默算错」——先被 FA4 的断言挡住了

### 结论

| 判定 | 结果 |
|---|---|
| FIX-2 `IsMlaAttentionAvailable()` 在 SM120 放行 MLA | ✅ **实测确认**（门禁两个方向都验到：FA4 缺失→响亮拒绝，FA4 就位→放行） |
| SM120 上 MLA **prefill** 经 FA4 数值正确 | ✅ **实测通过**（两种 prefill 均在 5% 容差内） |
| SM120 上 MLA **decode** 数值正确 | ❌ **实测失败** → 新增 **P1-6**（根因不在本 MR 改的分派链上） |
| P1-5（MLA + FP8 KV cache）终态 | ⚠️ **响亮失败**（非静默算错），P1-5 描述已按实测更正 |
| 本 MR「零运行期单测信号」 | 已失效 —— 现有 2 个可跑用例、1 项设计验证通过、1 项新缺陷 |

> ⚠️ **这两个 FAILED 不是 rev3 修复引入的回归**：`module_mla_test` 在本 MR 之前从未在本环境跑过（`WITH_TESTING` 与 `WITH_STANDALONE_TEST` 均为 OFF），无历史绿色基线可比。P1-6 的根因（`ENABLE_FLASH_MLA` 由 `HAS_SM90A` 门控）**早于本 MR 存在**，是 SM120 上首次跑到才暴露。

---

> 本清单为 **verify_informed 模式内**迭代载体：`ai-go` 修复后就地把条目改 `resolved（by <commit>，<date>）`，不新开报告（F6）。
>
> **rev3 收敛状态**：P0 = 0（1 项 withdrawn）；P1 = 0 open（3 项 resolved）；P2 = 5 open（FIX-4/5/6/7 本轮未动 + 新增 FIX-9）；新增 OPEN-1 待你定级。**代码侧 P1 已清零，但验收侧 7 项（VER-0~VER-6）全部未完成**——本需求距「可合入」的差距现在主要在验证，不在代码。
>
> **rev4 收敛状态（当前）**：P0 = 0；**P1 = 2 open**（P1-5 遗留项 + **P1-6 实测新增**）；**P2 = 4 open**（FIX-4/5/7/9；FIX-6 withdrawn）；SR minor = 4（SR-1 已 resolved）。验收侧 **VER-6 已完成**，VER-0~VER-5 仍未完成。
>
> **rev4 的结论变了，须重新拍板**：rev3 说「代码侧 P1 已清零，差距只在验证」。VER-6 一跑就推翻了这个判断——**SM120 上 MLA decode 数值不可信（P1-6）**，且此前的「T04 能推理」正是被空函数的静默行为掩盖的。这不是 rev3 修复引入的回归（根因早于本 MR），但它落在本 MR 的核心目标「Pro5000 完成普通推理」上。
>
> **建议你就两点拍板**：
> 1. **P1-6 的护栏是否进本 MR**（`#ifndef ENABLE_FLASH_MLA` → 响亮报错，改动极小）。不加则本 MR 合入后 SM120 跑 DeepSeek 系模型会静默输出垃圾；加则需先回 `ai-design` 补 §B。**我的建议：加**——与 P0-1「不支持就响亮报错」的既定处理方式一致
> 2. **验收范围是否再收一次**：把「SM120 上 MLA 模型 decode」明确列为本 MR 不支持（类似 T05 的处理），T04 相应调整口径。**若如此，本 MR 的可合入路径反而清晰了**：Qwen3（非 MLA）BF16/FP8 是主验收面，DeepSeek 系留待后续 MR
>
> ~~**若只做一件事**：VER-1（Qwen3 的 local_diff）——现在它是唯一能给主验收面背书的项，且 P1-6 已经证明「有吞吐 ≠ 算得对」。~~ → **rev7：已做，判断成立**（BF16 判 pass；FP8 因用户撤掉基准而只剩间接旁证）
>
> ~~**若只做一件事**：VER-6（开 `WITH_STANDALONE_TEST` 跑 `module_mla_test`）性价比最高——它同时给出 FIX-2 的运行期背书和 OPEN-1 的复现，且不需要 N 卡、不需要 local_diff、不需要多卡环境。~~ → **rev4：已做，判断成立**（见 VER-6 实测记录：一次执行即产出 1 项设计验证、1 项描述更正、1 项新 P1 缺陷）

---

## rev5 收敛状态【2026-08-25，用户 5 项决策落定后】

**上一节 rev4「建议你就两点拍板」的两点，用户均已拍板：**

| 拍板项 | 用户决策 | 落地情况 |
|---|---|---|
| 1. P1-6 护栏是否进本 MR | **加**（「你加上」） | ✅ 已实现为 Phase F（F-1~F-5，6 文件）。**未用 `#ifndef ENABLE_FLASH_MLA`**——该宏经 `add_definitions()` 定义，是**目录作用域**的，在 `csrc/layers` 里不可见，那样写会让 Hopper 也误抛。改用 `IsFlashMlaSupported()` / `IsFlashSparseMlaSupported()` 跨目录函数，在 `Init()` 期报错 |
| 2. 验收范围是否再收一次 | **是**（复核输出后确认「DS-V2 无法正常推理，因为他不能说人话」） | ✅ T04 语义已改为「加载期收到响亮报错」，与 T05 同构；主验收面收敛为 **Qwen3-0.6B BF16/FP8（非 MLA，不受护栏影响）** |

**当前计数**：P0 = 0；**P1 = 1 open**（P1-5 遗留项，用户已定级为不阻塞）+ **P1-6 resolved**（护栏已落地）；**P2 = 4 open**（FIX-4/5/7/9）；**SR minor = 0 open**（SR-1/2/3/4 全部 closed，`--reconcile` 已执行）。

**代码侧至此收敛**。剩余全部是验收侧，且分工已明确（见「验证侧待办」的 rev5 分工拍板）：

| 项 | 归属 | 阻塞点 |
|---|---|---|
| ~~VER-0 重跑 ai-verify~~ | AI 侧 | ✅ **done（2026-08-26）** —— compile=pass / unit=pass / integration=partial，归因=无 |
| VER-1 local_diff（T02/T03） | AI 侧 | ✅ **done（rev7，2026-08-26）** —— T02 pass（有保留）；T03 因用户撤掉 FP8 基准而 not_verifiable；顺带收掉 T06 的 local_diff。判据见 `3-verify-report.md §C.1` |
| ~~VER-2 TP=2~~ | 用户 | ✅ **pass（2026-08-26，Qwen3-0.6B）** |
| ~~VER-3 PD 分离~~ | 用户 | ⏸️ **本 MR 不验证**（主动缓验，零证据，见上方记账） |
| VER-5 T02/T03 服务级重跑 | 用户 | 需真机起服务；⚠️ 用 Qwen3-0.6B |
| VER-4 Hopper 回归（含 T11） | 用户回归流水线 | 无 |
| VER-4 SM100 部分 | — | **永久 n/a**，FIX-1 记为已知无法实测项 |

**本 MR 的「可合入」判据现在很清晰**：Qwen3-0.6B BF16/FP8 的 local_diff 近似（VER-1）+ Hopper 回归无 `requires the FlashMLA kernels`（VER-4/T11）+ TP=2 能跑（VER-2 ✅ 已达成）。DeepSeek 系在 SM120 属**已知不支持**，由护栏保证响亮失败而非静默输出垃圾，真支持需实现 SM120 版 paged MLA decode 内核，属独立 MR。

> **rev7 对上述判据的结算**：三项里 **VER-2 ✅ 已达成**；**VER-1 的 BF16 半边 ✅ 达成**（pass，有保留）、**FP8 半边 ⛔ 不再可能在本 MR 内达成**（用户撤掉 FP8 N 卡基准，仅剩间接旁证）；**VER-4/T11 仍在用户流水线侧**。
> 因此合入判据的实际状态是：**主验收面（BF16）已背书，FP8 面降级为「有间接旁证、无正式口径证据」**。是否接受这一降级是用户的取舍——但它必须在合入决策时被看见，不能被 VER-1 的「done」掩盖。

### rev6 增量【2026-08-26，VER-0 重跑 + 用户 TP=2/PD 决策落定后】

**验收侧余量已从 7 项（rev3）压到 2 项**：

| 状态 | 项 |
|---|---|
| ✅ 已完成 | VER-0（AI 重跑 ai-verify）、VER-2（TP=2）、VER-6（module_mla_test）、**VER-1（local_diff，rev7 补完）** |
| ⏸️ 主动不做 | VER-3（PD 分离，用户决策）、VER-4 的 SM100 部分（无环境）、**T03 的 FP8 跨平台口径（用户 2026-08-26 撤掉 FP8 N 卡基准）** |
| ⛔ 仍缺 | **VER-4 Hopper 回归 + VER-5 服务级重跑**（均在用户/流水线侧，AI 侧已无待办） |

**VER-0 给出的三项新增背书**（此前均为纸面推理，现有实证）：
1. **`ENABLE_FLASH_MLA` 在本构建下确实为空** —— Phase F 的整个前提不再是推理，configure 输出直接印证
2. **两个护栏函数在 SM120a 上真的返回 false** —— `objdump` 见 `xor %eax,%eax; ret`，排除了「护栏写了但被优化成恒真/死代码」这类隐患
3. **护栏与 E-3 的 FA4 门禁不互相踩** —— 单测日志里 FA4 仍被检出并作为 SM120 兜底，说明 Phase F 只挡 paged decode，没有连带把 MLA prefill 的 FA4 路径一起封掉

**VER-0 暴露的一个新代价（须记账）**：P1-5 的原失败签名被护栏遮蔽，**该缺陷此后不可经 `module_mla_test` 复现**。这是分层正确带来的副作用，不是新缺陷，但会让后续修 P1-5 的人少一个现成的复现入口 —— 已写入 `3-verify-report.md §B.3` 与 handoff manifest 的 `verify_run_20260826.new_observation`。

---

### rev7 增量【2026-08-26，VER-1 完成 —— AI 侧验收待办清零】

用户提供 N 卡 BF16 基准 `build/out_qwen3_0.6B_H20.csv`，同批决策「FP8 的 N 卡暂时先不要了」。VER-1 据此执行完毕，完整判据落在 `3-verify-report.md §C.1`（新增章节），本节只记结论与方法论要点。

**方法论上最值得记的一条：`local_diff` 的分数不能对着 0 读。**
`avg_lev_distances 0.535` 孤立看像「差异很大」，但同一张 SM120 卡上不同跑法之间本来就有 `0.443~0.532`。**先测平台内噪声地板，再看跨平台值是否超出它** —— 这才是这个无内置阈值的工具唯一能支撑的判法。跨平台 0.535 与「同卡把 BF16 换成 FP8」的 0.532 只差 0.003，属同量级。
配套用了第二个更贴近「算得对不对」的指标：**最终答案一致率**。跨平台 20.9%，SM120 自身 15 组两两对照 16.8%~36.8% —— **跨平台值落在平台内区间之内**，即本测量分辨力下**测不出**平台差异。

**三处此前会误导判断、已排除的陷阱**（记下来避免后人重踩）：
1. **`<|im_end|>` 后处理口径不一致** —— H20 侧 0/220 含该 token，SM120 侧 168~176/220。归一化后 rouge 从 `0.655` 跳到 `0.761`，即**原始分里有 0.106 纯属后处理伪影**。同时这暴露了基准与被测**并非同一次受控实验**：`0-context-snapshot.md §D` 的「同权重/同 prompt/同 seed」口径**只满足了前两项**。
2. **最差样本看着像平台缺陷，实为 CoT 语言分叉** —— idx=56 的 `Levenshtein.ratio` 只有 0.056，因为 H20 用中文思考、SM120 用英文思考。但同类的 idx=29 两边都算出 `$28.75`。全量统计后语言分叉只有 **2/220**，不构成主因，但足以说明**低 lev 分 ≠ 算错**。
3. **idx=6 的 554 个连续 `'0'` 退化** —— 交叉扫描 9 个 csv 后确认：H20 0 例、`bf16` 1 例、**其余 7 个 SM120 跑法均 0 例且该样本正常收尾**。一次性，记为观察项，**不记为缺陷**。

**结论与其边界**
- **T02 pass（有保留）**；**T06 的 local_diff 部分顺带收掉**（单卡 vs TP=2 = `0.443 / 0.834`，全部对照组中最接近的一档，与「TP 改变归约顺序」的预期吻合）；**T08 的证据由「间接」强化为「T02 全程走 FA4 且判 pass」**。
- **T03 的 §E 跨平台口径在本 MR 内永久无证据**。这是用户的取舍，但**必须记为缺口而非通过**——§J 把该内核列为本 MR 正确性风险最高点。间接旁证为正（FP8 未引入超出精度本身的偏差），但旁证的参照系是 BF16，替代不了同精度跨平台比对。
- **结论措辞是「未检出差异」，不是「数值等价」**。差别在于本次测量的分辨力有限：**没有任何两个 csv 是同配置跑两次**，故运行间方差与平台差异不可分离；且约 20% 样本在 1024 token 上限处截断、答案可提取率仅 ~55%。
- **贪心解码的推论**：`benchmark_throughput.py` 默认 `temperature=0.0 / topk=1`，故 0.443 的平台内地板**不能**归因为采样随机性，只能来自数值/归约顺序差异。这**加强**了「跨平台 0.535 属同类噪声」的读法，但同时意味着**真实的同配置地板尚未测得，可能显著低于 0.443** —— 若要把结论从「未检出差异」升格为「数值等价」，需要的正是这一次同配置重复跑（VER-5 范畴）。

**AI 侧验收待办至此清零**，剩余 VER-4（Hopper 流水线）/ VER-5（服务级重跑）均在用户侧。

---

### rev8 增量【2026-08-27，首次评审提交侧 Phase A~D】

#### 8.0 为什么本轮才发现这些 —— 评审 scope 此前一直是残缺的

前七轮的 Findings 采集口径都是 `git diff`（工作区 13 文件 / +141 −27 / `diff_digest f63643d237f65e2f`）。但**这个 diff 只含 Phase E-1~E-4 与 Phase F-1~F-5**。本 MR 的 Phase A（CMake）/ B（SM120 内核 + FP4 防护）/ C（FA4 兜底）/ D（层与开关）**早已提交**在 `94ba76e9` + `a0099789` + `515b9180` 三个 commit 内（合计 **16 文件 / +628 −73**），`git diff` 看不见它们。

也就是说：**本 MR 约 80% 的改动量此前从未被逐文件评审过**。本轮补齐了这一面，下面 6 条新发现**全部**来自提交侧。这条本身应进 `ai-reflect`：**MR 评审的 L2 scope 必须是「工作区 diff + 本分支相对 master 的提交」，不能只看 `git diff`**。

#### 8.1 P2-1 证据补强 —— FP4/E2M1 防护的失败策略自相矛盾（**一度准备升 P1，最终维持 P2**）

> **先说结论与它的来历**：rev1 已把这条记为 **P2-1**（当时的证据是「`quantization.cuh:258-279` 一处 `return 0`，姊妹文件用 `trap`」）。本轮在提交侧逐文件核对时把它的证据面扩大了约 6 倍，**一度判为 P1**，最终因可达性双重受限**否决升级、维持 P2**。下面把补强的证据与否决的理由都留下，因为「为什么不升」和「发现了什么」同样重要。

本 MR 为「SM120 无 `cvt.rn.satfinite.e2m1x2.f32` 指令」加了架构防护，改了两个文件。**两个文件对同一件事给出了相反的失败策略**：

| 文件 | 防护写法 | 不支持时的行为 |
|---|---|---|
| `others/humming/include/humming/kernel/hadamard_quant.cuh:53-63` | `#if __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200` … `#else` | **`asm("trap;"); out = 0;`** → 响亮 |
| `others/tensorrt-llm/dev/utils/quantization.cuh`（**6 处**，rev1 只查到 1 处） | 同款 `&& (__CUDA_ARCH__ < 1200)` … `#else` | **`return 0;`**（3 处上方还留着 `// static_assert(false, "not supported.")` 被注释掉）→ **静默** |

`git diff 0117f2ad..515b9180 -- .../quantization.cuh` 实测：本 MR 在该文件加了 **9 处** `&& (__CUDA_ARCH__ < 1200)`，但只加了 **1 处** `__trap()`（`:817`，在一个 kernel 入口处）。逐个 `#else` 分支扫描：`@258 / @287 / @316` → 注释掉的 static_assert + `return 0`；`@402 / @480 / @565` → 裸 `return 0`。

**`:817` 的 `__trap()` 不是总闸门**：`cvt_warp_fp16_to_fp4` 在 `others/tensorrt-llm/dev/cutlass_kernels/moe_gemm/moe_kernels.cu:935-936` 被调用，**位于那个被 trap 的 kernel 之外**。所以「有 trap 兜底」这个读法站不住。

**违反的约束**：`0-clarification.md §E` 不变量 1 与 `0-context-snapshot.md §D` 约束 6——「不具备可用内核的路径必须响亮报错，绝不允许静默降级或产出脏数据」。这与 P1-6 是同一类缺陷，只是换了个内核。

**⚠️ 为什么最终没升 P1 —— 可达性双重受限**：
1. **构建门控**：`others/tensorrt-llm/dev/CMakeLists.txt:9` = `if (HAS_SM90 OR HAS_SM90A)`。在已验证的单架构构建（`HAS_SM90A=FALSE HAS_SM120A=TRUE`）下，**这些 TU 根本不参与编译**，缺陷不存在于 T01 产出的二进制中。它只在**多架构构建**（`-DSM=90a,120a`：TU 因 `HAS_SM90A=TRUE` 被编进来，nvcc 又会为 120a 跑一遍 device pass）时才活。
2. **功能门控**：FP4/NVFP4 量化路径需要 FP4 权重，不在本 MR 任何验收目标内（rev1 判 P2 时用的就是这条理由，本轮复核仍成立）。

两条门控叠加 → 维持 **P2**。升 P1 会高估它，与 P1-6（**实测**产出垃圾、直接命中核心目标）不是一个量级。

**顺带暴露的一个验收缺口**：这批 `< 1200` 守卫**存在的唯一理由**就是多架构构建，而 **T01 从未构建过多架构配置**。守卫为一个从未被验证过的配置而写——缺陷与验收缺口互为镜像。若本 MR 承诺支持 `-DSM=90a,120a`，T01 应补一次多架构构建；若不承诺，应在 §C 非目标里写明。

**建议**（回 `ai-go`，非阻塞）：把 `quantization.cuh` 6 处 `return 0` 统一为 `hadamard_quant.cuh` 的 `asm("trap;")` 口径，或恢复那 3 处被注释掉的 `static_assert`（若该路径在 SM120 上编译期即可判定不可达，编译期失败优于运行期 trap）。代价 6 行。若决定不修，须在 `0-clarification.md §J` 记为「SM120 多架构构建下 FP4 路径会静默产出 0」的已知限制。

#### 8.2 新增 P2-6 [CODE_GAP] — `IsMlaAttentionAvailable()` 的兜底吃掉了 `sm < 80` 与 `sm == -1`

`csrc/kernels/nvidia/flash_attn_cpp_wrapper.cpp:136-145`：
```cpp
//   sm∈[90,100)  → 取决于 FA3 是否真的会被分派（同改动前）
//   sm∈[80,120)  → varlen 会优先落 FA2/vLLM，二者不服务 MLA，故拒绝（同改动前）
//   sm>=120      → FA3/FA2 均不可执行，由 FA4 兜底（本 MR 新增的放行面）
bool IsMlaAttentionAvailable() {
  const int sm = GetCachedSmVersion();
  if (ksana_llm::FlashAttentionBackend::IsFa3ArchSupported(sm)) return IsUsingFA3();
  if (sm >= 80 && sm < 120) return false;
  return HasFA4();
}
```
注释列了三个区间，但 `return HasFA4()` 实际还接住了**第四个未被注释覆盖的区间：`sm < 80`**（sm70/75 等），以及 `GetCudaComputeCapability()` 在非 CUDA 构建下返回的 **`-1`**。

后果：sm70/75 机器上若恰好装了 `flash-attn-4`，MLA 的 `Init()` 门禁会**放行**，而 FA4 在这些架构上不可能可用 → 把改动前的「Init 期明确拒绝」变成了「Init 通过、后续在 FA4 内部失败」。改动方向是**放宽**，与 E-3 自称的「非 SM120 行为不变」及 §E 不变量 5（非 SM120 保持原行为）相抵触。

定 P2 而非 P1 的理由：sm70/75 不在本 MR 任何验收目标内，且需同时满足「装了 flash-attn-4」；本仓其它路径大概率更早就把这些架构拦下了。修法一行：`if (sm >= 120) return HasFA4(); return false;`，同时把注释补上第四个区间。

#### 8.3 新增 P2-7 [CODE_GAP] — `HasFA4()` 的双 bool 竞态：**E-2 明确修掉的同类问题，就留在它正下方那个函数里**

同文件 `:108-124`：
```cpp
static bool g_fa4_checked = false;
static bool g_fa4_available = false;
static bool HasFA4() {
  if (g_fa4_checked) return g_fa4_available;
  g_fa4_checked = true;          // ← 先置位，再去 import
  try { py::gil_scoped_acquire gil; py::module::import("flash_attn.cute"); g_fa4_available = true; }
  catch (py::error_already_set& e) { g_fa4_available = false; }
  return g_fa4_available;
}
```
线程 A 置 `g_fa4_checked = true` 后进入耗时的 Python import（要抢 GIL）；此窗口内线程 B 读到 `checked == true` 便直接返回**尚未写入的** `g_fa4_available == false` → **误报 FA4 不可用**。在 SM120 上，`IsMlaAttentionAvailable()` 随即返回 false，MLA 模型**假性**地在 `Init()` 抛错。两个变量都非 `atomic`、无 memory ordering。

**这条值得单独点名的原因**：E-2 的改动说明白纸黑字写着「用 magic static 一次性初始化，**顺带消除既有的非原子写竞争**」——指的是 `cached_sm`。同一个文件、紧挨着的下一个函数里，**一模一样的模式原封不动地留着**，而本 MR 的 E-3 还给它新增了一个调用方（`IsMlaAttentionAvailable`），等于**扩大了这个竞态的暴露面**。

修法与 E-2 逐字对称，2 行：
```cpp
static bool HasFA4() { static const bool available = []() { ... }(); return available; }
```
定 P2：需要多线程首次调用的窗口才能命中，且失败方向是「误拒」而非「误算」——但对本 MR 而言，误拒的正是 SM120 上唯一可用的注意力后端。

#### 8.4 新增 P2-8 [观察项] — `BlockwiseGemmKernel` 非 90/120 分支静默 skip，与本 MR 自己写的注释互相打脸

`3rdparty/LLM_kernels/csrc/kernels/nvidia/blockwise_gemm/blockwise_gemm.cu:80-84` 的 `#else` 分支只 `std::cerr` 一句就返回，**`out` 保持上一层残留数据**——与 P1-6 完全同构的静默污染模式。（文案还有 typo：`prefision` → `precision`。）

对照本 MR **新写**的 `blockwise_gemm_sm120.cuh:188-190`：
> "skipping the GEMM leaves `out` holding whatever the previous layer left there … Both failures then propagate as plausible-looking numbers instead of an error."

同一个作者在同一个 PR 里把这个道理写得很清楚，并据此实现了 `CheckSm120GemmBlockwiseSupported()` 的响亮抛错（✅ 满足 `0-context-snapshot.md §D` 约束 8），却没回头处理隔壁文件里同样的 `#else`。

**归类为观察项而非缺陷**：该分支早于本 MR（本 MR 只动了消息文本），受影响架构 sm80/86/89 不在验收范围。但既然本 MR 已经确立了「响亮失败」的口径，把它一并改成 `throw` 是 3 行的事，且能消除内部不一致。

#### 8.5 T11 的链接期失败模式 —— 静态排除，不必等 Hopper 流水线

T11 此前完全押在用户的回归流水线上。本轮做了一次结构核对，**把其中一类失败模式提前排除了**：

```
flash_mla.cu        : #ifdef :29 → namespace llm_kernels::nvidia :48/:49 → IsFlashMlaSupported(){return true;} :109
                    → 闭合 :246/:247 → #else :248 → namespace :259/:260 → return false :262 → 闭合 :292/:293 → #endif :294
flash_sparse_mla.cu : #ifdef :33 → namespace :43/:44 → return true :50 → 闭合 :392/:393
                    → #else :394 → namespace :395/:396 → return false :399 → 闭合 :426/:427 → #endif :428
```
两个 guard 函数在 **`#ifdef` 与 `#else` 两个分支里都落在 `llm_kernels::nvidia` 命名空间内**，签名一致 → **Hopper 构建（走 `#ifdef` 分支）下符号必然存在且返回 `true`**，不存在「护栏函数定义在命名空间外 → Hopper 上找不到符号 → 链接失败」这一类问题。

结论：**T11 的判据可收窄为纯运行期语义**（日志不出现 `requires the FlashMLA kernels`）。这不替代流水线跑，但把「Hopper 直接编不过/链不上」这个最坏情形提前排掉了。

#### 8.6 新增 L3 缺口 —— SM120 的 MoE 构建面**零运行期证据**

Phase A 把 `3rdparty/LLM_kernels/csrc/kernels/nvidia/moe/CMakeLists.txt:12` 的构建条件扩到 `HAS_SM120 OR HAS_SM120A`，即 `fused_moe` / `fused_batched_moe` 现在会在 SM120 上编译进产物。

但**验收矩阵里唯一的 MoE 模型是 DeepSeek-V2-Lite**，而它现在已被 Phase F 护栏在**模型加载期**拦下（T04 新语义）。Qwen3-0.6B 是稠密模型，不走 MoE 内核。

→ 这条构建改动**编译通过（T01）是全部证据，运行期一次都没被执行过**。§8.1 的 P2-1 恰好也落在 MoE 调用链上（`moe_kernels.cu:935`），两者叠加意味着：**SM120 的 MoE 路径既没有运行期验证，又有一条已知的静默 `return 0`**。

这不阻塞本 MR（目标是「能编译 + Qwen3 能推理」，MoE 非交付面），但**必须记账**：任何人日后在 Pro5000 上跑 MoE 模型，都不能引用本 MR 的验收结论作为背书。建议在 `0-clarification.md §J` 补一条风险。

#### 8.7 `0-context-snapshot.md §D` 约束清单逐条核对【本轮首次全覆盖】

此前各轮只核对了其中 4 条（见 §E「需求完整度」表）。本轮 8 条全部核对：

| # | 约束 | 结论 | 证据 |
|---|---|---|---|
| 1 | SM120 架构判定须集中，不散落字面量 | ✅ MATCH | 全仓 grep FA3 架构字面量唯一命中 `flash_attention_backend.h:53`；`3-verify-report.md §B.3` 已复核无第四处 |
| 2 | 非 SM120 架构行为不得改变 | 🟡 **一处偏离 → P2-6** | E-1/E-3/E-4 逐档核对通过；但 `IsMlaAttentionAvailable()` 在 `sm<80` 放宽了（§8.2） |
| 3 | FA4 为可选依赖，缺失时告警不崩溃 | ✅ MATCH | `HasFA4()` catch `py::error_already_set` 后仅 `KLLM_LOG_WARNING`；`3-verify-report.md §B.1` 实测日志确认检出路径 |
| 4 | SM120 专属内核须以宏隔离，非 SM120 产物不含新代码 | ✅ MATCH | `ENABLE_BLOCKWISE_GEMM_SM120` 为 `target_compile_definitions PRIVATE`；`blockwise_gemm_sm120.cuh` 仅在该宏下 include |
| 5 | `enable_blocked_multi_token_forwarding_kv` 在 SM120 须 false 且报错清晰 | ✅ MATCH | `flash_attn_cpp_wrapper.cpp:153-158` + kvcache 侧 L728+ 双处守卫，文案含可执行指引 |
| 6 | 不得静默降级或产出脏数据（**核心**） | 🟡 **两处偏离 → P2-1 / P2-8** | Phase F 已堵住 MLA 侧（objdump + 单测双证）；但 `quantization.cuh` 6 处 `return 0`（§8.1）与 `blockwise_gemm.cu` `#else`（§8.4）仍是该模式 |
| 7 | 宏的目录作用域陷阱：跨模块能力查询须用函数不用 `#ifdef` | ✅ MATCH | F-1~F-5 正是按此实现（`IsFlashMlaSupported()` / `IsFlashSparseMlaSupported()`），`flash_mla.h` 注释写明了原因；`1-change-plan.md §G` 已记为待办供后人沿用 |
| 8 | blockwise 内核遇不对齐 shape 须响亮失败，不得静默 skip | ✅ MATCH | `blockwise_gemm_sm120.cuh:188-203` 的 `CheckSm120GemmBlockwiseSupported()` 在 dispatch 首行抛 `std::runtime_error`，文案给出「per-tensor 量化或 pad 到 128 倍数」的可执行出路 |

**核对结果：8 条中 5 条 MATCH、1 条部分偏离（P2-6）、1 条两处偏离（P2-1 / P2-8）、1 条（#6）即前者的归属条目。** 全部偏离都指向同一条约束——**静默降级禁令**，且全部有严格的可达性边界（不在本次验证的二进制内 / 不在验收架构内），故均不阻塞合入。

**但这构成一个应进 `ai-reflect` 的模式判断**：本仓「不支持的架构分支写成空实现或 `return 0`」是**系统性习惯**，不是个别疏漏——P1-6（MLA 空函数体）、P2-1（FP4 `return 0`）、P2-8（blockwise `#else` skip）是同一个模式的三次独立出现，本 MR 只修了第一个。`0-context-snapshot.md:41` 早已把它记为「空函数体 + 无守卫」的仓库级风险类，本轮为该判断补上了第二、第三个实例。
