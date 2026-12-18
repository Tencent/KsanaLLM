# Phase B 落地设计文档 — HyperConnection (Gated Residual)

> **归属**：Qwen4-Exp / Qwen3.8-Flash-Next-FP8 适配任务  
> **TAPD**：#1070131059137943216  
> **参考锁定**：sglang PR #36497 分支 `36497_qwen3.8_next_flash` @ `9b2aee2283`  
> **状态**：Phase B 前 3 项已落地，本文档记录**代码级设计决策**与**剩余待办**  
> **修订**：r1 @ 2026-09-08

本文档补充 [`1-change-plan.md`](1-change-plan.md) §B/§E 的实施细节，聚焦 HyperConnection 三个组件（fused hc_mix triton kernel、fused hc_combine CUDA kernel、`HyperConnectionLayer` C++ 封装）的落地方案；澄清 §A/§B/§C（业务目标 / 影响面 / 调用链）不再重复。

---

## 1. 组件总览

sglang `GatedResidual` (`python/sglang/srt/layers/hyperconnection.py`) 的 Mix / Combine 双阶段流水线在 KsanaLLM 侧由三个组件承载：

| sglang 源 | KsanaLLM 落点 | 语言 / 引擎 |
|:---|:---|:---|
| `srt/layers/hc_mix_triton.py::_hc_mix_persistent_kernel` | `3rdparty/LLM_kernels/csrc/kernels/nvidia/moe/qwen4_exp_hc_mix/` | Triton AOT → cubin，通过 `TritonWrapper::InvokeHcMix` 加载 |
| `kernels/jit/csrc/elementwise/hc_combine.cuh::hc_combine_kernel` | `3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/qwen4_exp_hc_combine/hc_combine.cu` | 原生 CUDA（`sgl_kernel::` 工具替换为 `__half2`/`uint4`/`__shfl_xor_sync`/`expf`） |
| `srt/layers/hyperconnection.py::GatedResidual` | `csrc/layers/hyper_connection_layer.h` + `csrc/layers/nvidia/hyper_connection_layer.cpp` | C++ layer，封装 Mix + Combine 双 Forward 接口 |
| `srt/layers/hyperconnection.py::GroupedGemmaRMSNorm` `(1 + w)` 尾乘 | `3rdparty/.../qwen4_exp_hc_combine/mul_by_one_plus_w.{h,cu}` | 原生 CUDA elementwise |

---

## 2. 数学定义与实现契合

### 2.1 Mix 阶段

sglang 源（`GatedResidual.mix` + `_mix_compute` fallback）：

```
normed = hc_norm(hyper_input)                                # 分组 RMSNorm × (1+w)
down   = normed @ W_down.T                                   # [M, hc*hs] × [lowrank, hc*hs]ᵀ → [M, lowrank]
t      = silu(down / hc)                                     # 元素级
up     = t @ W_up.T                                          # [M, lowrank] × [hc*hs, lowrank]ᵀ → [M, hc*hs]
gate   = sigmoid(up).unflatten(-1, (hc, hs))                 # [M, hc, hs]
mixed  = (gate * normed.unflatten(-1, (hc, hs))).mean(dim=-2)   # → [M, hs]
```

**fused persistent kernel**（`_hc_mix_persistent_kernel`）把 down GEMM + silu + up GEMM + sigmoid + elementwise-mul + mean 融合到一个 triton kernel，1 CTA / SM 常驻，用 device-scope atomic + grid barrier 做三阶段同步（zero → down accum → mix apply）。KsanaLLM 侧 `InvokeHcMix<T>` 直接透传参数到该 cubin。

### 2.2 Combine 阶段

sglang 源（`GatedResidual.combine` + `_combine_compute` fallback）：

```
inject_out = normed @ W_inject.T                              # [M, hc*hs] × [hc, hc*hs]ᵀ → [M, hc]
a          = 2 * sigmoid(inject_out / hc)                     # [M, hc]
mixed      = block_output.unsqueeze(-2) * a.unsqueeze(-1)     # [M, hc, hs]
output     = residual.unflatten(-1, (hc, hs)) + mixed          # [M, hc, hs]
output     = output.flatten(-2)                                # [M, hc*hs]
```

**fused CUDA kernel**（`hc_combine_kernel<HC, HS, T>`）单 CTA 处理一 token 行：Phase 1 fp32 warp reduce 计算 `HC` 个 gate 值，Phase 2 vectorized fp32 add 写出 `HC * HS` 输出。移植版数学逻辑逐行对齐 sglang，唯一差异是**工具层**（详见 §3）。

### 2.3 hc_norm 语义补齐

sglang 的 `hc_norm` 用 `GroupedGemmaRMSNorm(group_size=hs, hc_per_branch_norm=False)`：

```
grouped = x.reshape(rows*hc, hs)                              # 分组
mean_sq = grouped.pow(2).mean(dim=-1, keepdim=True)
normed  = grouped * rsqrt(mean_sq + eps) * (1 + w)            # ⚠️ (1 + w) 不是 w
```

KsanaLLM `InvokeRMSNorm` 是 `x * s_variance * w`（**没有 +1**）。因此：

```cpp
// hyper_connection_layer.cpp::ForwardMixT
InvokeRMSNorm<T>(hyper_input, hc_norm_w, eps, rows*hc, hs, normed, stream);
llm_kernels::nvidia::qwen4_exp::mul_by_one_plus_w<T>(
    normed, hc_norm_w, normed, rows*hc, hs, stream);  // in-place补 (1+w)
```

`(rows, hc*hs)` 内存布局与 `(rows*hc, hs)` view 完全兼容（contiguous 无 stride 变换），可直接把 rows 维乘以 hc 传给 `InvokeRMSNorm`，无需 explicit reshape。

---

## 3. 移植选择：为何"只拷 kernel 主体，工具层用原生 CUDA"

**上下文**：sglang `hc_combine.cuh` 依赖 `sgl_kernel` 工具库（`packed_t<T>` / `AlignedVector<...,4>` / `warp::reduce_sum` / `math::exp` / `PDLWaitPrimary` / `LaunchKernel` / `TensorMatcher`）+ `tvm::ffi::TensorView` + `dlpack`。

**评估三条路径**：

| 方案 | 拷入代码量 | 与 KsanaLLM 契合度 | 决定 |
|:---|:---|:---|:---|
| **完整拷 sgl_kernel + tvm::ffi + dlpack** | ~7000 行工具代码 | 低（需把 KsanaLLM `Tensor` 适配到 tvm 接口） | ❌ |
| **拷 kernel 主体 + 手写工具层等价** | ~200 行 kernel + ~50 行 helper | 高（原生 CUDA / 现有 cublas / Ksana `Tensor`） | ✅ |
| **cuBLAS + 手写 finish kernel** | ~120 行 | bs=1 decode latency 大幅退化 | ❌（仅作为 unfused fallback） |

**替换映射表**（sgl_kernel → 原生 CUDA）：

| sgl_kernel | 原生 CUDA 等价 |
|:---|:---|
| `packed_t<__half>` | `__half2` |
| `packed_t<__nv_bfloat16>` | `__nv_bfloat162` |
| `AlignedVector<Pack2, 4>` (16B) | `struct alignas(16) Vec8` + `uint4` load/store |
| `gmem::load(ptr, idx)` | `*reinterpret_cast<const uint4*>(ptr) + idx` |
| `warp::reduce_sum(x)` | `__shfl_xor_sync(0xffffffff, x, mask)` 展开 |
| `math::exp(x)` | `expf(x)`（CUDA math builtin） |
| `cast<fp32x2_t>(pack)` | `__half22float2` / `__bfloat1622float2` |
| `PDLWaitPrimary / TriggerSecondary` | **删除**（KsanaLLM 未启用 PDL；`allow_pdl=false`） |
| `LaunchKernel(...)` + `TensorMatcher` | 直接 `<<<grid, block, 0, stream>>>` + host-side `assert` |
| `HcCombineParams` struct | 展开为 5 个 `T*` 参数（`__grid_constant__` 不再需要） |

kernel 主体（Phase 1/2 数学逻辑、`__syncthreads`、`__shared__` 布局、`#pragma unroll`）**逐行原样保留**，只有工具类的调用点被替换。

---

## 4. Fast path vs Unfused fallback

sglang 侧有两个 predicate 决定是否走 fused：

- `_jit_mix_ok`：`hc_per_branch_norm=False` && `hidden_size % 8 == 0` && `(hc * hs) % 2048 == 0` && `lowrank > 0` && `lowrank % 8 == 0` && `rows <= 16`（decode-only）
- `_jit_combine_ok`：`hidden_size % 8 == 0` && `(hc * hs) % 2048 == 0`

**Qwen3.8-Flash-Next-FP8 参数**：

| 场景 | `hc` | `hs` | `hc * hs` | fused OK? |
|:---|:---:|:---:|:---:|:---:|
| Language layer | 4 | 2560 | 10240 (% 2048 = 0) | ✅ |
| MTP layer (`mtp_hc=True` → hc+1) | 5 | 2560 | 12800 (% 2048 = 512) | ❌ 走 unfused |

`HyperConnectionLayer::Init` 里的 `fused_path_ok_` 字段捕获这个 predicate（同时 `hc>0 && hs>0 && hs%8==0 && lowrank>0 && lowrank%8==0 && (hc*hs)%2048==0`），`ForwardMix` / `ForwardCombine` 内基于它 + `rows<=16` 分派。

**Unfused fallback 尚未实装**（当前 stub `KLLM_THROW`）。方案：

- **Mix fallback**：cuBLAS `InvokeMatMul` × 2（down GEMM + up GEMM）+ 3 个手写 CUDA 小 kernel：
  - `mix_silu_scale(down, hc, out)` — `down / hc → silu`
  - `mix_finish(up, normed, hc, hs, out)` — `sigmoid(up).reshape(hc,hs) * normed.reshape(hc,hs)` mean over hc
- **Combine fallback**：cuBLAS `InvokeMatMul` × 1（inject GEMM）+ 1 个 finish kernel：
  - `combine_finish(inject_out, block_output, residual, hc, hs, out)` — `R + 2*sigmoid(inject_out/hc).unsqueeze(-1) * Y.unsqueeze(-2)` flatten

**触发时机**：Phase C 集成 MTP forward 时补齐。

---

## 5. Workspace 布局

`HyperConnectionLayer::GetWorkspaceSize` 报告的 workspace（每 rank 一份）：

```
workspace_buffer_ layout (contiguous):
  offset 0             : t_raw    [rows_pad=16, lowrank] fp32   (kernel zeroes on entry)
  offset aligned_t_raw : counters [3] int32                     (kernel self-resets on exit)
```

`rows_pad=16` 与 `_FUSED_MIX_MAX_ROWS` 对齐，覆盖 decode-only 场景。**Prefill 与 MTP 走 unfused，不使用 workspace**。

---

## 6. TP 语义

`HyperConnectionConfig` 权重（`hc_norm`、`input_mix_weight_{down,up}`、`block_inject_weight`）在 sglang 侧都是本地 `nn.Linear` / `nn.Parameter`（未标记 `ColumnParallelLinear` / `RowParallelLinear`），且 `hc_lowrank=320` 数值很小 —— 因此这些权重**每卡全量复制加载**，`HyperConnectionLayer::Forward{Mix,Combine}` 内部**无 collective 调用**。跨 TP 的通信发生在其他模块（Attention / MoE），hyper_connection 消费的是 already-reduced hidden。

`Qwen4ExpWeightLoader` 的 `IsHyperConnectionWeight()` 匹配以下前缀，都走 replicated 加载：
- `model.language_model.layers.<n>.attn_hyper_connection.*`
- `model.language_model.layers.<n>.mlp_hyper_connection.*`
- `model.language_model.hyper_connection_mixer.*`
- `mtp.layers.<n>.attn_hyper_connection.*` / `mtp.mlp_hyper_connection.*` / `mtp.hyper_connection_mixer.*`

---

## 7. 编译期特化与运行期分派

`hc_combine_kernel<HC, HS, T>` 是**编译期完全展开**（sglang 原版也是），当前实例化：

```cpp
// hc_combine.cu::try_launch
if (hc == 4 && hs == 2560) → hc_combine_kernel<4, 2560, T>
// (更多 shape 需要在这里添加 case)
```

`InvokeHcMix<T>` 通过 `TritonWrapper::kernel_key_map_["_hc_mix_persistent_kernel"] = {"HC", "HS", "LOWRANK"}` 把 `(hc, hs, lowrank)` 编码到 cubin 文件名。当前变体（`hc_mix_creator.py::VARIANTS`）：

```python
VARIANTS = ((4, 2560, 320),)  # language layer only; MTP unfused
```

---

## 8. 验证矩阵

| 测试点 | 类型 | 状态 | 说明 |
|:---|:---|:---:|:---|
| `Qwen4ExpConfigParserTest.*` (8 用例) | unit | ✅ 8/8 PASSED | Phase A 配置解析全字段覆盖 |
| `HyperConnectionLayerTest.FusedPathEligible` | unit | ✅ 已链入 `bin/moe_layers_test` | 校验 `IsFusedPathEligible()` 对 hc=4/hs=2560/lowrank=320 返回 true |
| `HyperConnectionLayerTest.ForwardMixSmoke` | unit (GPU) | ⏳ 需 cubin | shape/dtype smoke，需 triton cubin 就位 |
| `HyperConnectionLayerTest.ForwardCombineSmoke` | unit (GPU) | ⏳ 需 cubin | 同上 |
| `HyperConnectionLayerMtpPredicate.MtpShapeIsNotFusedEligible` | unit | ✅ 已链入 | 锁定 MTP hc=5 走 unfused 的 predicate 契约 |
| **数值对拍** vs sglang golden | manual | ⏳ Phase C | 需 python golden dump + cubin |
| **Unfused fallback 数值** | unit | ⏳ Phase C | 需先实装 fallback |

**运行时验证前置**：
- 移除 `DISABLE_GENERATE_TRITON_KERNEL` 环境变量，让 CMake 自动跑 `hc_mix_creator.py`，生成 cubin 到 `TRITON_KERNEL_PATH`
- 或手动 `python3 hc_mix_creator.py $TRITON_KERNEL_PATH`

---

## 9. 已知风险与后续 TODO

| ID | 风险 | 触发条件 | 缓解 |
|:---|:---|:---|:---|
| **R-B1** | Unfused Mix/Combine fallback 未实装 | MTP hc=5 forward 或 prefill rows>16 | Phase C 补 cuBLAS + finish kernel |
| **R-B2** | `mul_by_one_plus_w` 未做数值对拍 | 加载真实权重后 hidden divergence | Phase C `qwen4_exp_test` 前 N 层对拍会暴露；如失败改为移植 `grouped_gemma_rmsnorm.py` |
| **R-B3** | Triton cubin 未在开发环境生成 | 首次运行时 `LoadTritonKernelJsonFile` 失败 | 生产环境必须移除 `DISABLE_GENERATE_TRITON_KERNEL` |
| **R-B4** | sgl_kernel 工具替换可能引入精度差异 | fp16/bf16 warp reduce 精度舍入模式 | `HyperConnectionLayerTest.ForwardCombineSmoke` + Phase C 前 N 层对拍会捕获 |
| **R-B5** | PDL wait/trigger 被删（`allow_pdl=false`） | 潜在多流并发场景性能退化 | 当前 KsanaLLM 未启用 PDL，无功能影响 |

---

## 10. 变更清单摘要（本轮 Phase B）

- **新增文件（8）**：`qwen4_exp_hc_mix/{hc_mix_triton.py, generate_hc_mix.py, hc_mix_creator.py, CMakeLists.txt}`、`qwen4_exp_hc_combine/{hc_combine.h, hc_combine.cu, mul_by_one_plus_w.h, mul_by_one_plus_w.cu, CMakeLists.txt}`、`hyper_connection_layer.{h, cpp, _test.cpp}`
- **修改文件（4）**：`triton_wrapper.{h, cpp}`（`InvokeHcMix` + kernel_key_map）、`3rdparty/.../moe/CMakeLists.txt`（`add_subdirectory(qwen4_exp_hc_mix)`）、`3rdparty/.../others/sglang/main/CMakeLists.txt`（`add_subdirectory(qwen4_exp_hc_combine)`）

**编译验证**：
- `libllm_kernels_nvidia_kernel_sglang_qwen4_exp_hc_combine.a` ✅
- `libllm_kernels_nvidia_kernel_triton.a`（含 `InvokeHcMix<half/__nv_bfloat16>`） ✅
- `liblayers.a`（含 `HyperConnectionLayer`） ✅
- `bin/moe_layers_test`（含 4 个 HyperConnection 测试点） ✅
- `bin/qwen4_exp_config_parser_test` 8/8 无回归 ✅

**环境前提**：`DISABLE_FORCE_INSTALL_HUMMING=1` + `git config --global url."/data1/xingjinglu/json/".insteadOf "https://github.com/nlohmann/json.git"`；本地跳过 triton cubin 生成用 `DISABLE_GENERATE_TRITON_KERNEL=1`（生产/数值验证前必须移除）。
