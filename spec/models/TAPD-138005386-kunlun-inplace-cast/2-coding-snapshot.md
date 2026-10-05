# 2-coding-snapshot.md — TAPD-138005386 kunlun in-place cast

## Summary Card【必读】
- 改动范围（implementation_scope）：change-plan §B 全部改动点 —— Phase A（`common_model_weight_loader.cpp` / `base_model_weight_loader.cpp` 的 KUNLUN 分支 bf16↔fp16 in-place 短路 + `basic_kernel_wrapper.h/.cpp` 注释）；Phase B（`flash_mla_attention_layer.cpp` buffer 排布重构：Step1 k/v 调换、cast chain 3 处 in-place、no-prefix/merge 2 处 in-place、o_new/o_prefix 移入 hb1 前后半、`GetWorkspaceSize` 删 Region B、`ForwardMlaChunk` 签名精简；`flash_mla_attention.cpp` 与 `attention_kernel_wrapper.h` 注释同步）；§E 增量测试 3 个文件。
- 调用链摘要（call_chain_summary）：`CastDeviceTensorType`（2 实现，~15 loader 复用，KUNLUN bf16↔fp16 语义变为指针不变，与 CUDA 一致）→ `XpuCastDeviceTensor`（dispatch，等位宽方向支持 src==dst）→ `XpuCast<TX,TY>`；`FlashMlaAttentionLayer::Forward`（唯一调用点 `flash_mla_attention.cpp`，接口不变）内部：`XpuDpskPrefillRotaryEmbedding`（k→reduce_buffer、v→hb1 前半）→ in-place `XpuBf16ToXbf16` ×3 → self-attn（v@hb1前半 输入 / o_new@hb1后半 输出，同 buffer 不重叠，用户确认安全）→ chunk cross-attn → o_prefix@hb1前半 → 一次 in-place `XpuXbf16ToBf16(hb1,hb1,2*merge_elems)` → `XpuAttentionMergeState`（hb1→hb0，非 in-place）。
- 兼容风险（compat_risks）：无持久化数据/配置变更；回滚 = revert 单批改动。理论风险：KUNLUN bf16↔fp16 指针语义变化（详见 plan §G.2，CUDA 同语义已兼容）；workspace 缩容后布局一致性由既有 golden 测试守护。
- 测试前置（test_prep）：昆仑容器（`-DWITH_KUNLUN=ON -DWITH_TESTING=ON`）；先 compile（本机 macOS 无 SDK 未编译），后跑下方增量单测。
- 需回源（needs_reread）：`1-change-plan.md` §E（测试断言细节）、`0-context-snapshot.md` §B.7-9（容量/约束结论）。

## Verification Handoff【必填，本项目新增】
- 本地自检能力：**无编译条件，未验证**（编码环境 macOS 无昆仑 SDK/XPU 工具链；已做静态自查：旧变量 `o_new_ws/o_prefix_ws/k_workspace/v_workspace` 零残留 grep 确认、`ForwardMlaChunk` 前置声明/定义/两处调用点签名逐字比对一致、`merge_elems` 定义于 ForwardT 函数级作用域且 merge 块内引用正确）。
- 增量单测范围（unit_test_targets）：
  - `KunlunKernelWrapperTest.CastDeviceTensorDispatchInPlaceTest`（新增：dispatch 层 fp16↔bf16 src==dst bit-identical）
  - `KunlunKernelWrapperTest.CastDeviceTensorDispatchTest`（既有回归）
  - `KunlunKernelWrapperTest.CastFp16Bf16InPlaceTest`（既有回归）
  - `CommonModelWeightLoaderTest.CastDeviceTensorTypeKunlunInPlaceTest`（新增：loader in-place 指针断言 + round-trip 数值锚点）
  - `KunlunW4A8LayerTest.FlashMlaAttentionBf16` / `.FlashMlaAttentionFastBf16` / `.FlashMlaAttentionPrefixBf16` / `.FlashMlaAttentionPrefixFastBf16`（既有 golden 回归——fast 路径端到端正确性与新 buffer 排布的核心证据）
- 覆盖缺口对照（change-plan §E → 覆盖情况）：
  - §E.1 dispatch 层 in-place → ✅ 新增 `CastDeviceTensorDispatchInPlaceTest`
  - §E.2 loader KUNLUN in-place 断言 → ✅ 新增 `CastDeviceTensorTypeKunlunInPlaceTest`（fp32 方向指针变化未显式断言，由既有 CUDA 用例结构对应项覆盖度低——保守说明：round-trip 用例隐式验证 fp32 方向 out-of-place 正确性）
  - §E.3 FlashMla fast golden 回归 → ✅ 4 个既有测试全列入增量范围
  - §E.4 GetWorkspaceSize 数量级断言 → ✅ 在 `TestableFlashMlaAttentionLayer::SetupForTest` 内加 `EXPECT_EQ(ws_bytes, region_a 公式×elem_size)`（对全部 FlashMla 测试生效）
- 是否需要集成测试：**是**（fast bf16 端到端数值正确性最终由真实模型 prefill 冒烟确认）→ `pending_integration_decision`（建议容器侧跑既有 MLA 集成冒烟，数值 golden 对比可全自动）。
- 已知不确定项（供容器侧失败归因参考）：
  - `common_model_weight_loader_test.cpp` 新用例在 ENABLE_KUNLUN 下编译：fixture 的 `DeviceContext` 路径此前可能从未在该测试二进制中启用过（`#ifdef ENABLE_KUNLUN` 分支存在但无既有用例）——**可能导致编译失败**（若该测试 target 原本仅编 CUDA；需确认 CMake 对 KUNLUN 测试 target 的编入）。
  - `ForwardMlaChunk` 签名精简后模板隐式实例化路径：调用点参数顺序（`q_ptr, latent_cache_ptr, xctx, kv_cache_layer_ptr, context_, workspace_buffer_, ...`）已逐字比对，但无编译器验证——**可能导致编译失败**。
  - `XpuXbf16ToBf16` in-place 于 hb0/hb1（同指针大长度）：kernel 层 bit-identical 已由单测背书（commit 8bd7c9766），attention 层真实长度下的行为由 4 个 golden 测试验证——**可能导致测试失败**（若 SDK init_te 存在未知的 alias 边界，见 plan §G.3，用户决定暂不处理）。

## 修复历史（仅 --redo 重入时追加，每次完整自包含）
- revision 2（2026-09-23 14:56，by /ai-go 会话内修复）：cfaf928（用户提交）仅调整了 2 个 no-prefix 单测的 buffer 尺寸，prefix 单测遗留同类越界。补全 `kunlun_w4a8_layer_test.cpp` 两个 prefix 测试的 k/v buffer 分配：
  - `FlashMlaAttentionPrefixBf16`（原 :1991-1994）：`v_ws` 由 `La*H*kVHeadDim`(128) → `La*H*kQkHeadDim`(192)——修复**实际越界**（Phase A golden run 的 new_k 写 reduce 需 344064 元素 > 原分配 229376，越界 1.5× 区域）；`k_ws` 由 `La*H*kQkHeadDim`(192) → `La*H*kMlaKvHeadDim`(256)——消除 Phase B「v+o_new = 2*Nb*H*v_head」布局对数值巧合（La*192 ≥ 2*Nb*128）的依赖，对齐生产 hb1 容量公式 H*(qk_nope+v_head)/token @max_step=La。
  - `FlashMlaAttentionPrefixFastBf16`（原 :2335-2338）：统一 `ws` 拆为 `k_ws`(256)/`v_ws`(192) 同上；同时更新过时注释（旧 rotate 链「k_xbf16 rotates through v_buffer」表述 → 新 k/v swap + 半区布局语义）。
  - 两个测试均无 k/v buffer 读回（golden 对比只读 output），无需读回 swap（cfaf928 对 no-prefix 测试的读回 swap 不适用于此）。
  - 覆盖验证：k_buffer=458752 ≥ max(PhaseA new_v=229376, PhaseB v+o_new=294912) ✓；v_buffer=344064 ≥ max(PhaseA new_k=344064, PhaseB new_k=221184) ✓。
- revision 3（2026-09-23 15:45，by /ai-go 会话内修复，用户 review 要求）：`CastDeviceTensorType` KUNLUN 分支对齐 CUDA 语义——非 fp32/fp16/bf16 互转的组合显式 `KLLM_THROW`。旧行为：unsupported pair 走 `XpuCastDeviceTensor` 返回 -1 → `XPU_CHECK` 抛 "XPU error -1"（`xpu_utils.h:23-29`），报错晦涩且先做了 new_tensor 分配。新结构（两处实现同步，`common:439-462` / `base:223-246`）：bf16↔fp16 两对 in-place → fp32↔fp16/bf16 四对 out-of-place → else `KLLM_THROW("Unsupported tensor cast from type {} to {}")`（与 CUDA else 分支同文案）；删除 in-place 分支的早退 return，链式结构与 CUDA 完全同构。单测：`CastDeviceTensorTypeKunlunInPlaceTest` 末尾补 `EXPECT_THROW(TYPE_FP32→TYPE_UINT8)` 用例（对齐 CUDA 测试用例 8）。
