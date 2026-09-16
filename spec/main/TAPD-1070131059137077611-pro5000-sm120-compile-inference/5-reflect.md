# 收尾记录（ai-reflect）

> 需求：`spec/main/TAPD-1070131059137077611-pro5000-sm120-compile-inference/`
> 阶段：AI 研发工作流第 6 步（终点）
> 执行日期：2026-08-27
> 状态推进：`0-clarification.md` frontmatter `status: reviewing → done`
>
> ⚠️ 本仓无 `meta.yaml`，状态字段落在 `0-clarification.md` frontmatter，与其他仓库的约定不同。

---

## A. 本轮工作流结果概览

| 阶段 | 产出 | 结论 |
| --- | --- | --- |
| ai-clarify | `0-clarification.md` / `0-context-snapshot.md` | §K 12 条全部闭环 |
| ai-design | `1-change-plan.md`（含两次 `--redo`：Phase E / Phase F） | — |
| ai-go | `2-coding-snapshot.md` / `2-handoff-manifest.json` | — |
| ai-verify | `3-verify-report.md`（rev2） | compile **pass**；unit **5 pass / 1 fail**（该 fail 是 SM120 上的正确预期）；integration **partial** |
| ai-review | `4-reviews/20260824-1532-verify_informed.md`（至 rev8 + `--reconcile`） | P0=0 / P1 全部闭环或降级留观；SPEC_DRIFT **minor=0 open / major=0** |
| ai-reflect | 本文件 | ai_docs 更新建议 5 条，**全部写入** |

**遗留在用户 / 流水线侧的验证项**（非本工作流阻塞项，已在 review 报告中逐条记账）：

- **VER-4**：Hopper（H20/H800）回归 + T11 —— 走用户的回归测试流水线
- **VER-5**：T02/T03 的服务级重跑 + **同配置重复跑**（用于分离运行间方差，见下方建议 5 的措辞约束）+ T10 服务级验证
- **VER-7**：多架构构建（`-DSM=90a,120a`）覆盖缺口 —— 二选一：补全量编译，或在 §C 声明多架构不在范围
- **VER-8**：SM120 MoE 路径零运行时证据 —— 需换一个非 MLA 的 MoE 模型（如 Qwen3-MoE 系）
- **T07 / PD 分离**：本 MR 主动缓验，零证据（不是通过、也不是失败）
- **SM100**：无环境，永久 n/a

---

## ai_docs 更新建议清单

> 需求：`spec/main/TAPD-1070131059137077611-pro5000-sm120-compile-inference/`
> 来源：`0-context-snapshot.md §C/§D` + `4-reviews/20260824-1532-verify_informed.md` + `3-verify-report.md §C.1`
> Date: 2026-08-27
> 用户确认：**"go" → 全部写入**（2026-08-27）

### 1. [done] `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` → 新增 `§7.1 架构条件内核会退化成空实现`

- 建议内容：写明「被 CMake 架构条件包住的内核，在不满足条件的架构上不是不编译，而是走 `#else` 分支定义**空函数体**并显式实例化全部模板组合以保证链接通过」这一系统性习惯，及其后果（符号大小 1 字节、输出 buffer 不被写入、调度器认为成功、吞吐统计正常）；给出三条约定：① 内核模块自己导出 `bool IsXxxSupported()`（`#ifdef`/`#else` 两分支都要定义）；② 消费方在 layer 的 `Init()`（不是 `ForwardT` 热路径）`KLLM_THROW`；③ **禁止**在 `csrc/layers/` 侧判宏——`add_definitions()` 是目录作用域，会在**包括 Hopper 在内的所有架构**上误判为未启用。
- 来源证据：`0-context-snapshot.md §D` 2026-08-25 补记（系统性空函数体风险）；`4-reviews/…verify_informed.md` P1-6；`0-clarification.md §G T04`（DS-V2-Lite 实测输出：U+FFFD + 单行数百个重复汉字，同时吞吐 1917 tok/s）
- 备注：文档中同时点名了两处**未整改**的同模式实例（`quantization.cuh` 静默 `return 0` 且 `static_assert` 被注释掉、`blockwise_gemm.cu` 非 90/120 分支只 `std::cerr` 后返回留下脏 `out`）与一处**正确的反例**（`hadamard_quant.cuh` 用 `asm("trap;")`），对应 review 的 FIX-4 / FIX-12。
- 状态：**done**

### 2. [done] `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` → 新增 `§7.2 FlashAttention 代际与分派口径`

- 建议内容：以 4 列表格固化 FA3（`sm ∈ [90, 100)`，Hopper `wgmma` 专属，C++ dlopen，服务 MLA）／FA2·vLLM-FA2（`sm ∈ [80, 120)`，不服务 MLA）／FA4（`sm >= 120`，**进程内 pybind11**，运行时可选依赖，服务 MLA）三代际的可执行架构与形态；并写明：① FA3 上界是 **100 不是 120**，写成 `>= 90` 会把 SM100 误分派到不可执行的 FA3，且数值解析下 `"120a"` 会被当作 120 误判为 Hopper（CMake 侧必须字符串精确匹配）；② 架构判定**单一来源** = `FlashAttentionBackend::IsFa3ArchSupported()`，库枚举与运行时分派共用；③ `IsUsingFA3()` 的语义是「FA3 会被真正分派执行」而非「配置里选了 FA3」，其消费方据此跳过 `InvokeReverseCacheCopy` / 做 FA3 专属 Q 量化，返回值失真会**静默产出错误结果而非报错**；④ MLA 门禁不能写成「必须 FA3」（MLA 走非 paged varlen，`block_table` 恒为 `nullopt`，FA3/FA4 均可服务），应写成 `IsMlaAttentionAvailable()` 这类能力查询。
- 来源证据：`0-context-snapshot.md §C` 第 2 条（「FA4 集成是进程内 pybind 还是子进程」，design 阶段查实为进程内）；`4-reviews/…verify_informed.md` P1-1 / P1-2 / P1-3 / P2-6；`1-change-plan.md §B` Phase E-1~E-4
- 状态：**done**

### 3. [done] `ai_docs/code_wiki/12.1. 配置体系与部署构建.md` → 新增 `§4.5 新增 GPU 架构的适配落点（以 SM120 / Blackwell 为例）`

- 建议内容：写明「在 `--with-sm` 里加一个新架构值**不足以**让它编译通过」，并以表格列出四类落点（两套 cmake 体系各一份 `HAS_SM120/HAS_SM120A`、根 `CMakeLists.txt` 的 FA3 判定、`cmake/external/*` 的子项目编译器透传、`blockwise_gemm`/`moe` 子目录构建条件）；三个具体的坑：① FA3 判定不能用数值解析（`"120a"` → 120 → 误判 Hopper）；② ExternalProject 的 `CMAKE_C_COMPILER` **可能为空**（主工程 `LANGUAGES CXX CUDA` 未启用 C），必须条件透传；③ 新架构**不引入新设备宏**，仍走 `ENABLE_CUDA` + 运行时 `GetCudaComputeCapability()` 分派。另加 ⚠️ 说明**单架构构建会让一批 `__CUDA_ARCH__` 设备端守卫完全不参与编译**，只有多架构构建（`-DSM=90a,120a`）才编译到它们。
- 来源证据：`0-context-snapshot.md §C` 第 1 条（「SM120 是否引入新设备宏」，design 阶段查实为**不引入**）；`1-change-plan.md §B` Phase A/B；`4-reviews/…verify_informed.md` **VER-7**（多架构构建覆盖缺口）
- 状态：**done**

### 4. [done] `ai_docs/code_wiki/12.1. 配置体系与部署构建.md` → `§7.2 常见陷阱与排查` 补入 `cpp_test()` 双开关陷阱

- 建议内容：`cmake/base.cmake` 中 `cpp_test()` 的**整个函数体**被 `if(WITH_TESTING)` 包住，而测试目录常另有开关（如 `WITH_STANDALONE_TEST`）。只开一个时 target 根本不生成，而 `make <target>` **不报 "No rule to make target"，而是瞬间返回 exit 0** —— 脚本化验证会把它当成「编译并测试通过」。正确做法：两开关同开后 reconfigure，用 `make help | grep <target>` 确认 target 存在再执行；CI 脚本应额外校验输出里出现了用例统计行（如 gtest `[  PASSED  ]`），不能只看返回值。
- 来源证据：`3-verify-report.md` 的单测执行记录；本次实际踩坑（已另存为 memory `module-mla-test-double-switch-gotcha`）
- 状态：**done**

### 5. [done] `ai_docs/code_wiki/12.2. 上手使用与服务示例.md` → 新增 `§6.5 输出比对（local_diff）的判读方法`

- 建议内容：`local_diff.py` **无内置阈值**（团队约定人工评估），因此判读方法比分数本身更重要。列出三个指标的方向与含义（含 `avg_first_mismatch_position` 全同时为 **-1** 而不是 0 这个易踩点）；核心结论是「**分数必须对着同一平台内不同跑法的噪声地板读，不能对着 0 读**」——贪心解码也不保证逐 token 可复现（TP 改变归约顺序、精度改变中间值 → argmax 在近平局处翻转 → 自回归放大）。给出实测标定：Qwen3-0.6B / 220 样本，同卡不同跑法 `avg_lev_distances 0.443~0.532`，跨平台 H20 vs SM120 = `0.535`（仅高 0.003，同量级）→ 结论是「在本测量分辨力下检测不出平台差异」。四个误导项：① 基准与被测的 `<|im_end|>` 后处理口径不同（本次纯伪影占 0.106 rouge）；② 低 Levenshtein 可能只是 CoT 语言分叉、最终答案相同；③ 单样本退化重复要交叉扫描其它跑法；④ `--max_new_tokens 1024` 默认值导致约 20% 截断、答案可提取率仅 ~55%。最后强调**措辞要区分「未检出差异」与「数值等价」**，后者需同配置重复跑才能支撑。
- 来源证据：`3-verify-report.md §C.1`（VER-1 完整分析）；`0-clarification.md §G T02/T03` 的 result 块；`4-reviews/…verify_informed.md` **VER-5**
- 状态：**done**

---

## B. 已过滤的候选（记录理由，避免下次重复评估）

| 候选 | 不出建议的理由 |
| --- | --- |
| 「MR review 的 L2 scope 必须是 working-tree diff + 本分支相对 master 的提交」 | 这是**工作流**教训（rev8 靠这一条才发现约 80% 的 MR 从未被逐文件评审过），不是本仓代码知识 → 不进 `ai_docs/`，应作为 `ai-review` skill Phase 1 的措辞改进单独提。**尚未提，需要时另说。** |
| 「SM120 上 MLA 系模型不可用」 | 是**时点状态**不是**模式**，会随 SM120 版 paged MLA decode 内核落地而失效。已改为以「模式」形式收进建议 1（空实现 + 护栏约定），状态本身留在 spec 与 memory 里 |
| §C 缺口「开源原生 FP8 权重 ↔ weight_map 匹配性」 | T03 已确认可直接加载，且是翻一个文件就能重新发现的事实 → 命中「显而易见」过滤规则 |

---

## C. 本次收尾的边界声明

- 上述 5 条**只追加小节、不重写既有内容**，改动 `ai_docs/code_wiki/` 下 3 个文件（`8.2`、`12.1`、`12.2`）。
- 这些改动与本 MR 的代码改动**相互独立**。
- **未提交、未推送、未创建 MR** —— 全部为工作区改动，等待用户显式指示。
- `tapd-description.md` 仍待用户手动粘贴。
