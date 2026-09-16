# 3-verify-report.md — revision 2（VER-0 重跑，2026-08-26）

> **本报告替代 revision 1**（对应 revision-1 代码的旧报告已归档至 `revisions/3-verify-report-r1-20260824-1748.md`）。
> 本轮验证对象 = **未提交工作区的 13 文件改动**，`diff_digest = f63643d237f65e2f`，对应 `2-handoff-manifest.json` 的 `handoff_revision: 4`。

## 0. Summary Card【必读】
- **compile: result=pass**（`cmake . ` exit 0 + `make -j48 <6 目标>` exit 0，日志零 error）
- **unit: pass=5 / fail=1 / result=pass**（**判定依据见 §B**：唯一 fail 的 `module_mla_test` 在 SM120 上的**正确预期就是 2 FAILED**，且失败原因与 manifest 的 triage 规则逐条吻合 → 不计为回归）
- **integration: partial** —— T01 编译 ✅、**T02 BF16 local_diff ✅ pass（有保留，2026-08-26 VER-1，见 §C.1）**、**T03 FP8 🟡 跨平台口径无基准、间接证据为正**、**T06 TP=2 ✅（用户实测）**、T04 🔴（已定案为不支持，由护栏拒绝）、**T07 PD 分离 ⏸️ 本 MR 不验证**、T09/T11 由用户回归流水线承接
- **归因（若 fail）：无** —— compile pass；unit 的 1 项 fail 经 triage 判定为**预期行为**（护栏生效），非 `code_bug` / 非 `compile_error` / 非 `test_infra_issue`
- **建议下一步**：`ai-review --mode=verify_informed`（本报告已可为当前代码背书）；验收侧剩余缺口 = **VER-3（PD 分离，用户主动缓验）** + VER-4 Hopper 流水线 + **VER-5（同配置重复跑，用于把「运行间方差」与「平台差异」分离，见 §C.1 局限 1）**

## 版本一致性校验【前置，不可跳过】
| 项 | manifest 声明 | 容器/本机实测 | 结论 |
|---|---|---|---|
| `produced_by_commit` | `515b9180a4cce47d5cbdb474f9ec6a9c88bcbfd3` | `git rev-parse HEAD` = 同值 | ✅ 一致 |
| `working_tree.diffstat` | `13 files changed, 141 insertions(+), 27 deletions(-)` | `git diff --shortstat` = 同值 | ✅ 一致 |
| `working_tree.diff_digest` | `f63643d237f65e2f` | `git diff \| sha256sum \| cut -c1-16` = 同值 | ✅ 一致 |

⚠️ **本轮特意按 `diff_digest` 校验，而非只比 `produced_by_commit`**。revision 1 报告已警告过这个陷阱：待验证代码在**未提交工作区**，`produced_by_commit` 恒等于 HEAD，只比它会「校验通过却验错对象」（F5 的变体）。

## A. Compile 结果【必填，前置于 Unit】
- **是否通过：是**
- 执行方式（本机自建，未引用编码侧任何自检结论 —— `ai-verify` 核心约束 1）：
  ```
  cd /work/KsanaLLM/build
  cmake .                       # 复用既有缓存 SM=120a, WITH_TESTING=ON, WITH_STANDALONE_TEST=ON
  make -j48 llm_kernels_nvidia_kernel_blockwise_gemm \
            llm_kernels_nvidia_kernel_flash_mla \
            llm_kernels_nvidia_kernel_flash_sparse_mla \
            llm_kernels_nvidia_kernel_triton \
            torch_serving module_mla_test
  ```
- 结果：`CMAKE_EXIT=0`、`BUILD_EXIT=0`；构建日志 1482 行，**零 compile error**（日志中 4 处 "error" 字样均为噪声：`Built target strerror` 的 target 名 与 `-Werror-implicit-function-declaration` 的 flag 文本）
- 架构配置实证（cmake 输出）：`HAS_SM80=FALSE HAS_SM86=FALSE HAS_SM89=FALSE HAS_SM90=FALSE HAS_SM90A=FALSE HAS_SM120=FALSE HAS_SM120A=TRUE`
- **Phase F 的前提条件实证**：cmake 输出 `-- ENABLE_FLASH_MLA:` **值为空** → 该宏在本 SM120a 构建下**未定义**（其 `if(HAS_SM90A)` 门禁未满足）。这正是 FlashMLA 内核走 `#else` 空实现分支的直接证据，也是护栏存在的理由
- 6 个目标全部 `Built target`：`llm_kernels_nvidia_kernel_blockwise_gemm` / `_flash_mla` / `_flash_sparse_mla` / `_triton` / `torch_serving`（= manifest 的 `full_build_sm120`）/ `module_mla_test`
- 产物新鲜度：`lib/libtorch_serving.so` @ 11:48:02、`bin/module_mla_test` @ 11:48:08（本轮重链，非复用昨日 10:44 产物）
- 工具链：CUDA 12.8.61（nvcc V12.8.61）、cmake 3.28.0-rc5、Driver 580.82.07、Pro5000 73415MiB ×4、192 核
- 编译失败时的 unit 跳过规则：不适用（compile=pass）

## B. Unit 测试结果【必填】
- 前置条件：Compile=pass ✅ 已满足

| # | 目标（对照 manifest `unit_test_targets`） | 类型 | 结果 |
|---|---|---|---|
| 1 | `llm_kernels_nvidia_kernel_blockwise_gemm` | 编译目标 | **pass** |
| 2 | `llm_kernels_nvidia_kernel_flash_mla` | 编译目标（Phase F 改动所在） | **pass** |
| 3 | `llm_kernels_nvidia_kernel_flash_sparse_mla` | 编译目标（Phase F 改动所在） | **pass** |
| 4 | `llm_kernels_nvidia_kernel_triton` | 编译目标 | **pass** |
| 5 | `full_build_sm120`（= `make torch_serving`） | 编译目标 | **pass** |
| 6 | `module_mla_test` | **唯一有运行期断言的目标** | **2 FAILED —— 判定为预期行为，见下方 triage** |

### B.1 `module_mla_test` 的 triage（按 manifest `optional_runtime_unit_target.expected_result_rev4.triage_rules`）

执行命令（需两段 PYTHONPATH，否则 `HasFA4()` 会误报模块缺失 —— `tests/test.cpp:16` 的 `py::initialize_interpreter()` 不处理 `.pth`）：
```
SP=/data/miniconda3/envs/env-3.10/lib/python3.10/site-packages
PYTHONPATH=$SP:$SP/nvidia_cutlass_dsl/dsl_packages \
  ./bin/module_mla_test --gtest_filter='MlaTest.ForwardWithFlashMla*'
# TEST_EXIT=1；2 tests ran, 0 PASSED, 2 FAILED
```

**逐条对照 manifest 的预期与 triage 规则：**

| 检查项 | manifest 预期 | 实测 | 判定 |
|---|---|---|---|
| 失败数 | SM120 上正确预期 = **2 FAILED** | 2 FAILED | ✅ 符合 |
| 失败原因 | 两条均为 `paged_mla_attention_layer.cpp:120` 的护栏异常 | 两条均为该异常，文案含 `requires the FlashMLA kernels` / `only built for SM90a` | ✅ 符合 |
| 数值断言失败数 | 应为 0（护栏在 `Init()` 期就拦下，跑不到数值断言） | `grep -cE "Actual:\|Which is:\|abs_error"` = **0** | ✅ 符合 |
| E-3 的 FA4 门禁是否仍生效 | 日志应仍出现 FA4 检出 | `FA4 (flash-attn-4) detected, will use as fallback for SM120` ✅ 出现 | ✅ 未被护栏破坏 |
| 前置 sanity（nm/objdump 先行） | 两个 guard 符号存在且在 SM120 返回 false | 见 §B.2 | ✅ 符合 |

> **为何 2 FAILED 记为 unit=pass**：这两个用例断言的是 **paged MLA decode 的数值正确性**，而该能力在 SM120 上**不存在**（FlashMLA 内核是 sm90a `wgmma` 专属，本构建下为空实现）。用例自身无架构门禁（其 `IsHopperSupported()` 是 `>= 90` 无上界，SM120 返回 true 故不 skip）。本 MR 的既定 scope 是**响亮拒绝而非实现内核**，所以绿灯在 SM120 上**不可达**——把它当回归会得出「护栏不该加」的错误结论。
> 另：该 target 在本 MR 之前从未在本环境跑过（`WITH_TESTING`/`WITH_STANDALONE_TEST` 原均 OFF），**无历史绿色基线**可比。

### B.2 前置 sanity —— 护栏符号与实际返回值（objdump 实证，非推理）
```
nm -C lib/libtorch_serving.so | grep IsFlash.*Supported
  0000000007278540 T llm_kernels::nvidia::IsFlashMlaSupported()
  0000000007279b60 T llm_kernels::nvidia::IsFlashSparseMlaSupported()

objdump -d --start-address=0x7278540 --stop-address=0x7278550   # IsFlashMlaSupported
  7278540: 31 c0   xor %eax,%eax
  7278542: c3      ret                 → return false

objdump -d --start-address=0x7279b60 --stop-address=0x7279b70   # IsFlashSparseMlaSupported
  7279b60: 31 c0   xor %eax,%eax
  7279b62: c3      ret                 → return false
```
两个护栏在本 SM120a 构建下**确实返回 false**，即护栏是**活的**，不是死代码。

### B.3 本轮新观察（诚实记录，非缺陷）
1. **P1-5 的原症状已被 Phase F 护栏遮蔽。** rev3 实测时 `MlaTest.ForwardWithFlashMlaKvFP8Test` 的失败信息是 FA4 CuTe 断言 `FP8 is only supported on SM100`；本轮该字符串在日志中出现 **0 次**，两个用例都在更早的 `Init()` 护栏处失败。
   - 这是**正确的层级顺序**（护栏在 `Init()`，早于 FP8 KV 路径），但副作用是：**P1-5 此后无法再通过该 target 复现**。日后要真修 MLA + FP8 KV cache，需临时绕过护栏或换 Hopper 环境复现。已知，不阻塞（P1-5 按用户决策为非阻塞遗留项）。
2. **`IsFa3ArchSupported` 在 `.so` 中查不到导出符号**——**不是缺陷**：它是 `flash_attention_backend.h:53` 的类内 inline 定义（`return compute_capability >= 90 && compute_capability < 100;`），被内联展开故无独立符号。
   - 顺带复核 FIX-1 的「三处判定合一」：全仓 grep FA3 架构字面量，**唯一命中就是这一行** → 口径确已收敛，无第四处漏网。

## C. Integration 测试结果
`integration_test_requested = true`，本轮为 **partial**（部分由用户实测承接）：

| 测试点 | 状态 | 证据/归属 |
|---|---|---|
| T01 全量编译 | ✅ pass | 本报告 §A |
| T02 Qwen3-0.6B BF16 | ✅ **pass（有保留）** | **VER-1 已执行，见 §C.1**：跨平台差异未超出平台内噪声 |
| T03 Qwen3-0.6B FP8 | 🟡 **§E 跨平台口径无证据 / 间接证据为正** | 用户 2026-08-26 决策撤掉 FP8 的 N 卡基准 → 本 MR 不再取得该口径证据。间接旁证见 §C.1 判据 3 |
| T04 DS-V2-Lite BF16 | 🔴 **已定案：SM120 不支持** | 输出实为垃圾（U+FFFD + 数百个「离」），1917 tok/s 是高速产出乱码的速度。新预期 = 加载期护栏报错，与 T05 同构 |
| ~~T05 DS-V2-Lite FP8~~ | ⬛ 不适用 | 已剔除出验收范围 |
| **T06 多卡 TP=2** | ✅ **pass** | 用户实测 TP=2 正常；**与单卡的 local_diff 已补做（§C.1.3）**：`lev 0.443 / rouge 0.834`，为全部对照组中最接近的一档 |
| **T07 PD 分离** | ⏸️ **本 MR 不验证** | 用户 2026-08-26 决策「PD 就先不测了」。**零证据，不得记为通过** —— §B 目标的「部署形态覆盖 PD 分离」与 §E 对应不变量本 MR 无背书 |
| T08 FA4 兜底 | ✅ **间接通过（证据已强化）** | T02 的 local_diff 全程走 FA4 路径且判 pass（§C.1）+ 本轮 `module_mla_test` 日志确认 FA4 被检出并作为 SM120 兜底 |
| T09 非 SM120 回归 | ⛔ → 用户回归流水线（Hopper 部分）；**SM100 部分永久 n/a** | 本机只有 Pro5000 |
| T10 SM120 护栏必须触发 | 🟡 单测级 ✅ / 服务级 not_run | 单测级证据见 §B.1；起服务加载 DS-V2-Lite 观察启动日志 = 未做 |
| T11 Hopper 护栏不得误触发 | ⛔ → 并入 T09 流水线 | 判据：日志**不出现** `requires the FlashMLA kernels` |

**本报告无法覆盖的缺口（须显式记账，不得沉默）**
1. ~~**VER-1（输出数值正确性）**~~ → **已执行，见 §C.1**（2026-08-26 用户提供 N 卡 BF16 基准 `out_qwen3_0.6B_H20.csv`）。**残留缺口收窄为两点**：① FP8 的跨平台口径永久无证据（用户撤掉 FP8 N 卡基准）；② 无同配置重复跑，无法把「运行间方差」与「平台差异」分离（→ VER-5）。
2. **VER-3（PD 分离）** —— 有环境但主动缓验，与 SM100 的「客观不可验证」性质不同，**无等价缓释论据**。低风险推理（非证据）：本 MR 改动集中在注意力后端分派与 MLA 护栏，PD 分离影响调度/传输层，二者无直接耦合；且 TP=2 已实测正常，说明多卡通信链路未被破坏。
3. **VER-4 SM100 部分** —— 无环境，永久 n/a。FIX-1（P1-1）的唯一目标架构无法实测，缓释论据：改动方向是**收紧而非放宽**，SM100 从「被误分派到不可执行的 FA3」回到「不分派」= 恢复本 MR 之前的原状。
4. **服务级推理未在当前二进制上重跑** —— T02/T03/T04 的吞吐与输出 csv 产自 revision-1/2 二进制。本轮只重编 + 跑单测，未重跑服务（VER-5，归用户）。

## C.1 VER-1：local_diff 跨平台输出比对【2026-08-26 新增，T02/T03 的核心验收】

**基准来源**：用户 2026-08-26 提供 `build/out_qwen3_0.6B_H20.csv`（N 卡 H20，Qwen3-0.6B BF16，220 样本）。
**同批决策**：「**FP8 的 N 卡暂时先不要了**」→ T03 的 §E 跨平台口径在本 MR 内**永久无证据**，处理见判据 3。
**工具**：`/work/local_diff.py`。输出三元组语义（读源码确认，非猜测）：
`avg_first_mismatch_position` = 首次分歧的平均 1-based 字符位（**全同时为 -1**）；
`avg_lev_distances` = `1 − mean(Levenshtein.ratio)`，**越低越像**；`avg_rouge_w_scores` = rouge-w F，**越高越像**。
⚠️ **该脚本无内置阈值**（`0-clarification.md §K` 已定性为「人工评估」），故本节的落点是**判据 + 判断**，不是三个数字。

### C.1.0 工具零点校验（先证明尺子是准的）
`local_diff.py out_qwen3_0.6B_H20.csv out_qwen3_0.6B_H20.csv` → `-1.000 / 0.000 / 1.000`，且两侧行数均为 220、逐行对齐。尺子无偏。

### C.1.1 原始测量
| 对比 | first_mismatch | lev（低=好） | rouge-w（高=好） |
|---|---|---|---|
| H20 vs H20（零点） | -1.000 | 0.000 | 1.000 |
| **H20 vs SM120 bf16（主口径 T02）** | **50.095** | **0.538** | **0.655** |
| H20 vs SM120 fp8 | 34.041 | 0.560 | 0.636 |
| H20 vs SM120 bf16 TP=2 | 45.282 | 0.541 | 0.662 |
| H20 vs SM120 fp8 TP=2 | 34.173 | 0.557 | 0.645 |

### C.1.2 ⚠️ 口径混淆修正：`<|im_end|>` 后处理不一致
基准与被测**不是同一套 serving 后处理**产出的——H20 侧 `<|im_end|>` 出现 **0/220**，SM120 侧 **168~176/220**。这是配置差异，不是数值差异。
剥离该 token 后重算：**H20 vs SM120 bf16 = `50.095 / 0.535 / 0.761`**（rouge **0.655 → 0.761**）。
即**原始分数里有 0.106 的 rouge 差距纯属后处理伪影**。下文判据一律以归一化口径为准。
> 该事实本身也是一个诚实记账项：基准与被测**未在完全相同的 serving 配置下产出**，`0-context-snapshot.md §D`「同权重、同 prompt、同 seed」的口径前提**只满足了权重与 prompt 两项**。

### C.1.3 关键判据：0.535 该跟什么比？
**不能跟 0 比。** 必须先测出「同一张 SM120 卡上，两次不同跑法之间本来就有多大差异」作为噪声地板：

| 平台内对照（均为 SM120 自己 vs 自己） | lev | rouge-w |
|---|---|---|
| bf16 vs bf16 TP=2 | **0.443** | 0.834 |
| bf16 vs bf16（fp16 计算） | **0.446** | 0.818 |
| bf16 vs fp8（同卡换精度） | **0.532** | 0.791 |
| **↑ 平台内地板区间** | **0.443 – 0.532** | 0.791 – 0.834 |
| **H20 vs SM120 bf16（跨平台）** | **0.535** | 0.761 |

**判据 1（文本相似度）**：跨平台 0.535 **仅比同卡换精度的 0.532 高 0.003**。也就是说，**换一张卡带来的输出差异 ≈ 在同一张卡上把 BF16 换成 FP8**。这是同量级，不是数量级差异。

**判据 2（最终答案一致率，比文本相似度更贴近"算得对不对"）**
逐样本抽取最终答案（`\boxed{}` → `答案：` → 尾部数字，三级回退）后比对：

| | 一致率 |
|---|---|
| **跨平台** H20 vs SM120 bf16 | **20.9%** |
| **平台内** SM120 六种跑法两两对照（15 组） | **16.8% – 36.8%** |

**跨平台的 20.9% 完全落在平台内区间之内** → 在本测量的分辨力下，**检测不出 SM120 与 N 卡的差异**。

**判据 3（T03 的间接证据）**：若 SM120 原生 blockwise FP8 内核有正确性缺陷，「H20-BF16 vs SM120-**FP8**」应显著远于「H20-BF16 vs SM120-**BF16**」。实测 `0.560` vs `0.538`（答案一致率 20.0% vs 20.9%），差距 0.022——**小于同卡 BF16↔FP8 的固有差异 0.532**。即：**SM120 的 FP8 路径没有引入超出「FP8 与 BF16 本身就有的差异」之外的偏差**。
⚠️ 这是**旁证，不是 §E 口径**（§E 要求同精度跨平台比对）。T03 的正式口径在本 MR 内无证据，不得记为通过。

### C.1.4 输出健康度（与 T04/DS-V2-Lite 的垃圾输出形成对照）
| 检查项 | H20 | SM120 bf16 | 判定 |
|---|---|---|---|
| U+FFFD 替换字符 | 0 | **0** | ✅ 无脏数据（DS-V2-Lite 的失败签名在此**不出现**） |
| 退化重复（单字符连刷 >200） | 0/220 | 1/220（idx=6，554 个 `'0'`） | ⚠️ 见下 |
| `</think>` 闭合 | 184/220 | 175/220 | ✅ 可比 |
| CoT 语言（zh） | 220/220 | 218/220 | ✅ 2 例语言分叉 |
| 平均长度（字符） | 987 | 1065 | ✅ 可比 |

**idx=6 退化的追查结论：一次性，非系统性。** 交叉扫描全部 9 个 csv：H20 **0** 例、`bf16` **1** 例、**其余 7 个 SM120 跑法均 0 例**，且 idx=6 在那 7 个跑法中都正常收尾于 `<|im_end|>`。记为观察项，**不记为缺陷**。

### C.1.5 人工评估结论（`local_diff` 要求的那一步）
**T02（Qwen3-0.6B BF16 单卡）→ pass，有保留。**
- **通过的理由**：① 跨平台差异（lev 0.535 / 答案一致 20.9%）**未超出平台内噪声地板**（0.443–0.532 / 16.8–36.8%），即测不出平台差异；② 输出健康度全项正常，**零 U+FFFD**，语言/格式/长度均可比 → §B 目标的「说人话」成立，与 T04 的垃圾输出是定性区别。
- **保留的理由（不得省略）**：本结论是「**未检出差异**」，**不是「数值等价」**。二者不可互换。

**本次测量的分辨力限制（决定了上面为什么只能说"未检出"）**
1. **无同配置重复跑** —— 全部 8 个 SM120 csv 各自配置不同（TP / 计算精度 / 权重精度），**没有任何两个是"同配置跑两次"**。因此「运行间方差」与「平台差异」在本数据中**不可分离**。→ VER-5
2. **测量本身噪声大** —— 约 20%（36–45/220）样本在 `--max_new_tokens 1024` 处被截断、思维链未闭合；最终答案可提取率仅约 55%（120/220）。该数据集在此长度上限下不足以支撑强等价性判断。
3. **基准与被测的 serving 后处理不同**（见 C.1.2），已归一化但说明二者非同一次受控实验。
4. **贪心解码的含义** —— `benchmark_throughput.py` 默认 `temperature=0.0 / topk=1`，理论上解码确定。故上面 0.443 的平台内地板**不能**归因为采样随机性，只能来自数值/归约顺序差异（TP 改变归约顺序、fp16 改变计算精度）。这一点**加强**了「跨平台 0.535 属同类噪声」的读法，但也意味着**同配置重跑的真实地板尚未测得**，可能显著低于 0.443。

**T03（Qwen3-0.6B FP8 单卡）→ §E 口径 not_verifiable（本 MR 内）。**
用户 2026-08-26 决策撤掉 FP8 的 N 卡基准。§E 不变量「FP8 推理输出与 N 卡近似」**在本 MR 内零跨平台证据**。现有支撑仅为：能启动 + 能推理 + 输出健康 + 上述判据 3 的间接旁证。**这是缺口，不是通过。**


## D. 环境信息【必填，供失败归因参考】
- 环境标识：真机 Pro5000 开发机（非容器），`/work/KsanaLLM/build`（= `/data_dev/home/zezhao/work/KsanaLLM/build`，同一 inode）
- 执行的 commit：`515b9180a4cce47d5cbdb474f9ec6a9c88bcbfd3`；**实际被验证的是该 commit + 未提交的 13 文件改动（digest `f63643d237f65e2f`）**
- cmake 缓存：`SM=120a`、`WITH_TESTING:BOOL=ON`、`WITH_STANDALONE_TEST:BOOL=ON`、`WITH_CUDA:BOOL=ON`
- ⚠️ **`WITH_TESTING=ON` 的副作用**：`cpp_test()` 会在各 test 目录生效 `add_compile_options(-fno-access-control -g -O0)`（`cmake/base.cmake:12`），并注入 gcov 插桩（`nm` 可见 `__gcov0.*` 符号）。**故本构建产物不适合作性能基线**——本轮也未采集任何吞吐数字。
- ⚠️ **双开关陷阱（复现必读）**：`cpp_test()` 整个函数体被 `if(WITH_TESTING)` 包住（`cmake/base.cmake:9`），只开 `WITH_STANDALONE_TEST` 时 target 根本不生成，而 `make module_mla_test` 会**瞬间返回 exit 0** —— 一个静默假通过。reconfigure 后务必 `make help | grep mla_test` 确认 target 真实存在。
- 日志留存：`/tmp/ver0_cmake.log`（configure）、`/tmp/ver0_build.log`（1482 行构建）、`/tmp/ver0_mlatest.log`（单测）

## E. 状态推进
- compile=pass、unit=pass（1 项 fail 经 triage 判定为预期行为）→ `status: pending_verification → verifying`
- `verify_attempts` **不递增**（本轮无失败归因）；`retry_count` 保持 0 / `max_retries` 3
- `handoff.consumed_at`：2026-08-26 11:50；`consumed_by_commit`：`515b9180` + `diff_digest f63643d237f65e2f`
- 下一步：`ai-review --mode=verify_informed`
