## Summary Card【必读】

- **改动范围（implementation_scope）**：GDN cubin dtype 契约、C++ 几何与 dtype、build-ahead 双槽 meta 与共池、gate buffer 共享、FA 块大小校正与快照寻址。调度器改动已移出。内部结构体字段有删除，仓内调用方已同步。

- **调用链摘要（call_chain_summary）**：
  - dtype 链：`dtype_contract.STATE_DTYPE` → `cubin_gen/*.py` 的 `resolve()` → cubin 名 `_SSM_bf16` → `triton_wrapper.cpp` 的 key 表 `"SSM"` → `gdn_kernel_wrapper.cpp` 的 3 处 map → `GdnBlockLayout::RecSlotBytes()`（`GetTypeSize(TYPE_BF16)`）。
  - 几何链：`GdnBlockLayout`（唯一真源）→ `RecRowStrideElems()` / `ConvSlotStrideElems()` → `gated_deltanet_attention.cpp` 的 layer 参数 → `GatedDeltaNetLayer::ForwardT/ForwardTDecode` 的 kernel 参数。`gated_deltanet_attention.cpp` 的自算段已删除。
  - 双槽链：`Qwen35Model`/`Qwen35MoeModel` 构造函数 → `AttachQwen35SharedMetaToAllSlots()` → `ReplaceAttentionMetaCreator(creator, allocate_state_pool=false)` → `InitGdnStatePool(..., false)`（只绑 `block_layout`）→ `secondary->state_buffer = primary->state_buffer`（Tensor 浅拷贝共享 `reference_`）。
  - 快照链：最终 `attn_backend_config.block_token_num` → flash/paged builder → `FillGdnSnapshotTasks` 的 FA 块末判断与块号换算；GDN kernel 的 chunk 固定为 64。

- **兼容风险（compat_risks）**：cubin 产物名新增 `_SSM_` 段 ⇒ 旧缓存不复用，解析失败即 `KLLM_THROW`（见 `1-change-plan.md §D`）。rec state 池是进程内常驻、不落盘。checkpoint 的 `mamba_ssm_dtype` 被忽略，解析日志显示生效的 bf16。启用 blocked KV 后，prefix cache 的非零 `split_fuse_token_num` 必须按最终 256-token FA 块对齐，启动报错会给出实际块大小与配置提示。

- **测试前置（test_prep）**：GPU 测试需要 CUDA 与已生成的 GDN cubin；8×H20 是历史验证环境，当前本地环境没有 CUDA。构建前置：**不要设 `DISABLE_FORCE_INSTALL_HUMMING=1`**（`nvidia.cmake` 管理 triton 3.7.1 + humming 0.1.13）。

- **需回源（needs_reread）**：无。`1-change-plan.md` 的 §B 代码定位与本次实际改动逐项吻合；§E 测试要点已全部落进 `2-handoff-manifest.json` 的 `unit_test_targets`。

## Verification Handoff【必填，本项目新增】

- **历史编译记录**：旧版 `.so` 在 8×H20 环境重建成功，除 `http_router_client_test`（缺 `curl/curl.h`）外零错误。该结果不代表当前追加修改已完成 CUDA 编译。
  （注：本字段仅供容器侧参考归因，**不能替代**容器侧的权威编译。）

- **增量单测范围（unit_test_targets）**：
  `gdn_block_layout_test`、`gdn_kernel_launch_test`、`gated_deltanet_layer_test`、`gated_deltanet_layers_test`、`qwen3_5_test`、`qwen3_5_config_parser_test`、`schedule_config_parser_test`

- **覆盖缺口对照**（`1-change-plan.md §E` → 是否覆盖）：

  表内 ✅ 记录历史用例通过情况；当前追加修改未重跑 CUDA 单测，不据此声明当前 GPU 验证通过。

  | §E 测试点 | 覆盖情况 |
  |---|---|
  | T01 / T02（layout 手算几何、MTP 几何）| ✅ `gdn_block_layout_test` |
  | T03（三个 kernel 按 `_SSM_bf16` launch）| ✅ `gdn_kernel_launch_test` |
  | T04（`block_token_num` 两态）| ✅ `schedule_config_parser_test` |
  | T05（64/256 快照任务与 MTP 跨块）| `qwen3_5_test` 已补典型用例；当前 CUDA 单测待执行 |
  | T06（220 bench 双模型）| 历史版本已执行；当前版本的双槽验证由用户负责 |
  | T07（layer 初始化路径）| ✅ `gated_deltanet_layers_test` |
  | T08（config parser）| ✅ `qwen3_5_config_parser_test` |

- **是否需要集成测试**：**是**。理由与判据见 `1-change-plan.md §Env`。历史版本已执行 220 bench PC on（双模型）；对应验证报告已从本 MR 移除。精度评估已完成，剔除调度器改动后的双槽验证由用户另行执行。自动化程度：可全自动。

- **已知不确定项（供容器侧失败归因参考）**：
  - *可能导致测试失败*：`gdn_kernel_launch_test` 依赖 `triton_kernel_files/gdn/` 下**新命名**（`_SSM_bf16`）的 cubin。若目标环境的 cubin 是 dtype 变更前的（名字不含 `_SSM_`），三个用例会走到 `triton_wrapper.cpp` 的 `KLLM_THROW`；**注意这不是 SKIP**，`SetUp` 的 canary 扫的是另一个 kernel（`gdn_causal_conv1d_update_kernel_D_5120_`），不能拦住它。
  - *编译*：当前追加修改尚未在 CUDA 环境完成全量编译。
  - *数值*：bf16 化的长上下文（≥32k）精度未单独评估（§G R-1）。

## 修复历史（本次无 `--redo`，仅记录落盘前的两轮收敛）

- **revision 1**（对应 `produced_by_commit`）：落盘前在同一次编码会话内做过两轮收敛，均**不是**来自 verify 失败：
  1. **评审驱动的简化**：对工作区做了一轮 reuse/simplification/efficiency/altitude 四角度审查，据此改了 7 处——修掉 `SSM` token 在本轮工作区里一度写死为 `fp32`（与生成器只产 bf16 不符，会让 3 个 launch 用例解析不到产物）、把两个模型各抄一份的 20 行收成共用函数 `AttachQwen35SharedMetaToAllSlots()`、secondary 槽改为不再空分配整份 state 池、`sizeof(uint16_t)` 改用 `GetTypeSize`、删掉死链 `num_gdn_layers` 等。
     ⚠️ **口径澄清**：`SSM` 键整套机制都是**本 commit 引入**的 —— 父提交（master）的 `gdn_kernel_launch_test.cpp` / `gdn_kernel_wrapper.cpp` / `gen_gdn_cubins.py` / `gdn_block_layout.h` 四个文件里 `SSM` 命中数均为 **0**。所以"测试写 fp32 会挂"描述的是**本轮开发中的中间态**（我自己的两轮收敛之间），**不是 master 的既有缺陷**。
  2. **接口面收敛**：build-ahead 的钩子从"给 `WaitUntilHaveReqs` 加参数"（破坏性签名变更，波及 3 个测试假实现，7 文件）改为"新增带默认实现的 `SetIdleHook` 虚函数"（纯增量，4 文件，测试假实现零改动）。

- **评审回修（`ai-review --mode=go_only` 之后，2 个代码文件）**：本次改动经 opus 独立评审（`4-reviews/20260929-1115-go_only.md`，P0=0/P1=0/P2=2），据其 5 条待修清单回修：
  - **代码侧**：① `gdn_kernel_launch_test.cpp` 的 rec state 池尺寸由 `kFp32Bytes` 改 `kBf16Bytes`（5 处）并清理失效的 fp32 注释 —— 原先池按 fp32 结算、而 kernel 按 bf16 元素步进，行距只有池行距的一半（不会越界也不会变红，但未覆盖 bf16 ABI 寻址）；② `gen_gdn_cubins.py` 删掉本地第二份 `SSM_TOKEN = "bf16"`，改为 `from gdn.dtype_contract import STATE_DTYPE_TOKEN`。
  - **spec 侧**：补 `1-change-plan.md §E` 的 §G T04 映射（消除 R-PLAN-03 error）；收窄 `0-clarification.md §E I-4` 为「**池**几何」；修正 `1-change-plan.md §B` 里 `triton_wrapper.cpp` 的条目计数 2→3。
  - **未做（刻意留作后续）**：`dtype_contract.py` 的 `STATE_DTYPE`/`STATE_DTYPE_TOKEN` 仍是手工配对；C++ 侧 6 处 `{"SSM","bf16"}` 字面量未收敛（会引入新的公共头依赖，超出本次主题）。
  - **口径更正**：评审指出"改动前 3 个 launch 测试是坏的"在 git 侧不可复核 —— **属实**，该描述指本轮工作区的中间态，非 master 既有缺陷，已在本文件更正。
