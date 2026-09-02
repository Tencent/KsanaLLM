# xbfloat16 Attention 适配 — 需新引入/新实例化的 Kernel 列表

> 基于 `1-change-plan.md` Phase A-F 整理，供 `ai-go` 施工参考。

---

## 一、需新引入的 Kernel（xsglang → Ksana）

### 1.1 `XpuBf16ToXbf16` — bf16→xbf16 cast helper

| 项 | 内容 |
|---|---|
| **对标 xsglang** | `klx_initte_bf16_to_xbf16` → `xdnn::init_te` |
| **落点文件** | `csrc/kernels/kunlun/attention_kernel_wrapper.h`（声明）+ `.cpp`（实现） |
| **函数签名** | `template <typename T_IN, typename T_OUT> int XpuBf16ToXbf16(xdnn::Context* ctx, const T_IN* in, T_OUT* out, int64_t len);` |
| **底层调用** | `xdnn::init_te(ctx, reinterpret_cast<const bfloat16*>(in), reinterpret_cast<xbfloat16*>(out), len)` |
| **inplace** | **不支持**（out-of-place，需独立 output buffer） |
| **用途** | prefill 路径 attention 入口 cast q/k/v（对标 xsglang `_forward_extend_mla:1054-1056` 的 `q.half()`） |
| **显式实例化** | `<bfloat16, xbfloat16_t>` |

### 1.2 `XpuXbf16ToBf16` — xbf16→bf16 cast helper

| 项 | 内容 |
|---|---|
| **对标 xsglang** | `klx_to_bf16` → `xblas::cus_cast<xbfloat16, bfloat16>` |
| **落点文件** | 同上 |
| **函数签名** | `template <typename T_IN, typename T_OUT> int XpuXbf16ToBf16(xdnn::Context* ctx, const T_IN* in, T_OUT* out, int64_t len);` |
| **底层调用** | `xblas::cus_cast<xbfloat16, bfloat16>(ctx, ...)` 或 `xdnn::init_te_with_block_v2<xbfloat16, bfloat16>` |
| **inplace** | **不支持**（out-of-place） |
| **用途** | prefill merge 前 cast attention 输出 xbf16→bf16（对标 xsglang `o.to(ori_dtype)`） |
| **显式实例化** | `<xbfloat16_t, bfloat16>` |

### 1.3 `XpuDpskDecodeRotaryEmbeddingV2` — decode RoPE v2（混合类型）

| 项 | 内容 |
|---|---|
| **对标 xsglang** | `dpsk_decode_rotary_embedding_v2`（`sgl-kernel/csrc/klx/dpsk_decode_rotary_embedding_v2.cc`） |
| **落点文件** | `csrc/kernels/kunlun/attention_kernel_wrapper.h`（声明）+ `.cpp`（实现） |
| **函数签名** | `template <typename T_IN, typename T_OUT, typename TR, typename TID = int64_t> int XpuDpskDecodeRotaryEmbeddingV2(xdnn::Context* ctx, const T_IN* query_in, T_OUT* query_out, T_IN* key_inplace, const TR* cos_sin_cache, const TID* positions, ...);` |
| **底层调用** | `infer_ops::dpsk_decode_rotary_embedding_v2<T_IN, T_OUT, TR, TID>(ctx, query_in, query_out, key_inplace, cos_sin_cache, positions, ...)` |
| **行为** | query：out-of-place（bf16→xbf16），key：inplace（bf16→bf16） |
| **用途** | decode 路径 RoPE，q bmm 输出 bf16 → RoPE v2 输出 xbf16 |
| **显式实例化** | `<bfloat16, xbfloat16_t, float, int64_t>` |

### 1.4 `XpuBatchedMatMulInt8Mixed` — 混合类型 int8 bmm

| 项 | 内容 |
|---|---|
| **对标 xsglang** | `mla_int8_bmm`（`sgl-kernel/csrc/klx/mla_int8_bmm.cc`） |
| **落点文件** | `csrc/kernels/kunlun/batched_matmul_wrapper.h`（声明）+ `.cpp`（实现） |
| **函数签名** | `template <typename T_IN, typename T_OUT> int XpuBatchedMatMulInt8Mixed(xdnn::Context* ctx, const T_IN* a, const int8_t* b, const float* b_scales, T_OUT* c, int64_t m, int64_t n, int64_t k, int64_t batch);` |
| **底层调用** | 1. `infer_ops::quant2d_with_scale_transpose<xdnn_t<T_IN>>(ctx, xcast(a), a_int8, a_scale, ...)` |
|              | 2. `xblas::fc_batch<..., xdnn_t<T_OUT>, ..., xdnn_t<T_OUT>, ..., int8_t, TGEMMO, TINTER_RES, float>(ctx, A_nd, B_nd, C_nd, D_nd, desc, epilogue)` |
| **D 维预留** | 支持 xsglang 的 D 维预留语义：`a` 可为 `[M, B, K+D]`，输出 `c` 为 `[M, B, N+D]`，D>0 且 `T_IN==T_OUT` 时做 `copy2d` |
| **用途** | absorb bmm：w_uk_t（bf16→xbf16）、w_uv（xbf16→bf16）；decode q bmm（bf16→xbf16） |
| **显式实例化** | `<bfloat16, xbfloat16_t>`（w_uk_t / decode q bmm）、`<xbfloat16_t, bfloat16>`（w_uv） |
| **Trait** | 新增 `BmmInt8MixedTypeTraits<T_OUT>`（参考 xsglang `FC_BATCH_T<TD>`） |

---

## 二、需新实例化的已有 Kernel（`xbfloat16_t` 显式模板实例化）

### 2.1 Attention Kernel（`attention_kernel_wrapper.cpp`）

| Kernel | 现有实例化 | 新增实例化 | Trait 特化 |
|---|---|---|---|
| `XpuDpskPrefillRotaryEmbedding<T, TR, TID>` | `<float16, float, int64_t>` / `<bfloat16, ...>` | **不新增** | — |
| `XpuMlaReshapeCachedKV<T, TCACHE=T>` | `<float16>` / `<bfloat16>` | `<xbfloat16_t>` + `<bfloat16, xbfloat16_t>` | — |
| `XpuFlashMlaAttention<T, TID>` | `<float16>` / `<bfloat16>` | `<xbfloat16_t, int32_t>` | **无需**（主模板即全 xbf16） |
| `XpuFlashMlaAttentionWithLse<T, TID>` | `<float16>` / `<bfloat16>` | `<xbfloat16_t, int32_t>` | **无需**（主模板即全 xbf16） |
| `XpuPagedMlaAttention<T, TID>` | `<float16>` / `<bfloat16>` | `<xbfloat16_t, int32_t>` | **无需**（主模板即全 xbf16） |
| `XpuGatherMlaCache<T, TID>` | `<float16>` / `<bfloat16>` | **不新增** | — |
| `XpuAttentionMergeState<T>` | `<float16>` / `<bfloat16>` | `<xbfloat16_t>` | — |
| `XpuKpeExpand<T>` | `<float16>` / `<bfloat16>` | `<xbfloat16_t>` | — |
| `XpuDpskDecodeRotaryEmbeddingV2<T_IN,T_OUT,TR,TID>`（新引入，见 §1.3） | — | `<bfloat16, xbfloat16_t, float, int64_t>` | — |

> **实现修正（2026-08-24，ai-go 第二步）**：
> - **`XpuDpskPrefillRotaryEmbedding<xbfloat16_t>` 不新增** —— SDK 无 `dpsk_prefill_rotary_embedding<xbfloat16>` 实例化（`nm` 核验 0 命中）。方案 Phase D 本就保持 prefill RoPE 走 `<bfloat16>`（RoPE 后再 cast），因此无需该实例化。
> - **`XpuGatherMlaCache<xbfloat16_t>` 不新增** —— SDK 无 `gather_cache<xbfloat16>` 实例化（0 命中）。gather 只做逐字节搬运、不感知位编码，xbf16 cache 在 layer 层 `reinterpret_cast` 为 `float16*` 后调用**已有的 `<float16>` 实例化**即可。选 `float16`（而非 `bfloat16`）是因为 `::xbfloat16` 的 2 字节 layout 与 `float16` 一致，指针语义上更贴近，无需新增 xbf16 特化。
> - **`XpuMlaReshapeCachedKV` 改为双模板参数** `<typename T, typename TCACHE = T>`（`TCACHE* kv_cache`），内部 `if constexpr (is_same<xdnn_t<T>, xdnn_t<TCACHE>>)` 派发 `reshape_and_cache` / `reshape_and_cache_cast`。单参数旧调用（layer/单测）默认 `TCACHE=T`，签名不变，向后兼容。fp32 stub 写作 `<float, float>`。

### 2.2 Trait 结构体特化（`attention_kernel_wrapper.cpp`）

| Trait | 现有特化 | xbf16 处理 | 字段（xbf16） |
|---|---|---|---|
| `FlashMlaAttnTrait` | `<float16>`（主模板）/ `<bfloat16>`（float 累加器） | **无需特化，走主模板** | TQ/TK/TV/TBIAS/TO/TGEMM0/TGEMM1=`::xbfloat16`, TEW=`float` |
| `MlaPagedAttnTrait` | `<float16>`（主模板）/ `<bfloat16>`（float 累加器） | **无需特化，走主模板** | TQ/TKV/TO/TGEMM0/TGEMM1=`::xbfloat16`, TEW=`float` |

> **实现修正（2026-08-24）**：原方案写 xbf16 用 `float` 累加器（TBIAS/TGEMM0/TGEMM1=float），经二进制核验 **错误** —— 已链接的实例化是 **全 xbf16 累加器 + TEW=float**：
> - `flash_attention_context_vllm<xbf16,xbf16,xbf16,xbf16,xbf16,xbf16,xbf16,float,int,0>`（6 个 xbf16 实例）
> - `speculative_multi_latent_attention<xbf16,xbf16,xbf16,xbf16,xbf16,float,int,0>`（35 个 xbf16 实例）
>
> 而两个 Trait 的**主模板**（`xdnn_t<T>` 全字段 + `TEW=float`）对 `T=xbfloat16_t`（`xdnn_t<xbfloat16_t>==::xbfloat16`）恰好产出该配置。因此 **xbf16 与 fp16 一样走主模板，不新增特化**；`bfloat16` 特化仍保留（它用 float 累加器，与主模板不同）。

### 2.3 类型映射（`basic_kernel_wrapper.h`）

| 项 | 现有 | 新增 |
|---|---|---|
| 存储/选择类型别名 | `bfloat16 = uint16_t`、`float16 = int16_t` | `using xbfloat16_t = ::xbfloat16;`（**SDK struct 本体，非 uint16_t**） |
| `XdnnType` 特化 | `<float16>` → `::float16`、`<bfloat16>` → `::bfloat16` | **无需** —— `xbfloat16_t` 即 `::xbfloat16`，`XdnnType` 主模板 identity 已满足（`xdnn_t<xbfloat16_t>==::xbfloat16`） |
| include | — | `#include <xpu/refactor/util/xtdk_xbf16.h>` |

> **实现修正（2026-08-24）**：原方案 `using xbfloat16_t = uint16_t;` **错误** —— 会与 `bfloat16`（同为 `uint16_t`）撞类型，导致显式模板实例化冲突。改用 SDK struct `::xbfloat16` 本体作模板选择子：它是与 `bfloat16` 不同的 C++ 类型，实例化不冲突；wrapper 只经 `reinterpret_cast` 传指针，struct 的 host `xbfloat16(float)` 构造 / `operator float()` 不会被执行。

---

## 三、`XpuMlaReshapeCachedKV` 内部 dispatch 改造

**不新增接口**，在现有 `XpuMlaReshapeCachedKV<T>` 内部根据 input dtype 和 cache dtype 做 dispatch：

| 输入 dtype | Cache dtype | 底层调用 | 行为 |
|---|---|---|---|
| bf16 | bf16 | `reshape_and_cache<bfloat16, TID>` | 直接拷贝（原路径，不变） |
| bf16 | xbf16 | `reshape_and_cache_cast<bfloat16, xbfloat16, TID>` | fused cast+write |
| xbf16 | xbf16 | `reshape_and_cache<xbfloat16, TID>` | 直接拷贝 |
| fp16 | fp16 | `reshape_and_cache<float16, TID>` | 直接拷贝（原路径，不变） |

**实现方式**：模板参数改为 `<typename T>` 不变，但内部通过 `runtime_config` 或新增参数获取 cache dtype，做 `if` 分支。或改为 `<typename T_IN, typename T_CACHE>` 双模板参数。

---

## 四、依赖的 SDK Kernel（实例化覆盖 — 已对本地 SDK 二进制核验）

> **核验方法**（2026-08-24，ai-go 第一步）：用 `nm -DC` 逐库检查已导出符号（`.so` 均 not-stripped / 有 dynsym）。命名空间实况：SDK 内 `xdnn`/`xblas`/`xfa` 实际为 `baidu::xpu::{api,xblas,xfa}`；`infer_ops::*` 在 `xtorch_ops/libapiinfer.so`。
>
> **核验的库**：
> - `xtorch_ops/libapiinfer.so` — `infer_ops::*`
> - `torch_xmlir/libxpu_blas.so` — `baidu::xpu::xblas::*`（含 `fc_batch`/`findmax`/`init_te`）
> - `torch_xmlir/libxpuapi.so` — `baidu::xpu::api::*`（含 `init_te`/`init_te2d`/`cus_cast`）
> - `torch_xmlir/libxpu_flash_attention.so` — `baidu::xpu::xfa::*`
> - `torch_xmlir/libxpu_dnn.so` — `baidu::xpu::{xpudnn,xblas,api}::*`

| SDK Kernel | 需要的模板参数 | 所在库 | 核验结果 |
|---|---|---|---|
| `api::init_te`（bf16→xbf16 cast，kernel 1.1） | `init_te<bfloat16, xbfloat16>(ctx, const bf16*, xbf16*, len)` | libxpuapi.so / libxpu_blas.so | ✅ 命中（另有非模板 `xblas::init_te(ctx, bf16*, float*, xbf16*, float*, len)`） |
| **xbf16→bf16 cast（kernel 1.2）** | 计划的 `xblas::cus_cast<xbfloat16, bfloat16>` | — | ❌ **不存在**。`baidu::xpu::api::cus_cast<TX,TY>` 是**声明-only 模板**（`customized_api.h:20`，头文件无实现体），只有预编译实例化能链接；libxpuapi.so 仅导出 `<float,xbfloat16>` 与 `<xbfloat16,float>`，无 `<xbfloat16,bfloat16>`。单测 `kunlun_attention_kernel_test.cpp:2181/2196/2275` 走的正是这两个已导出实例（xbf16↔float），并未证明 `<xbfloat16,bfloat16>` 存在 |
| ↳ **可用替代 A（推荐）** | `api::init_te<xbfloat16, bfloat16>(ctx, const xbf16*, bf16*, len)` | libxpuapi.so | ✅ 命中 — 干净 out-of-place cast，与 kernel 1.1 对称 |
| ↳ 可用替代 B | `infer_ops::init_te_with_block_v2<xbfloat16, bfloat16>` | libapiinfer.so | ✅ 命中，但签名带 block/stride 参数（非简单 cast），优先用替代 A |
| `infer_ops::reshape_and_cache` | `<xbfloat16, int>` / `<xbfloat16, long>` | libapiinfer.so | ✅ 命中（int + long 两种 TID） |
| `infer_ops::reshape_and_cache_cast` | `<bfloat16, xbfloat16, int>` / `<..., long>` | libapiinfer.so | ✅ 命中（int + long） |
| `infer_ops::quant2d_with_scale_transpose` | `<xbfloat16>` | libapiinfer.so | ✅ 命中 |
| `xblas::fc_batch` | `<..., xbfloat16, ..., xbfloat16, ..., int8_t, xbfloat16, xbfloat16, float>` | libxpu_blas.so / libxpu_dnn.so | ✅ 命中（transpose=0 / transpose=1 两种，输出 xbf16、int8 权重） |
| `infer_ops::dpsk_decode_rotary_embedding_v2` | `<bfloat16, xbfloat16, float, int64_t>` | libapiinfer.so | ✅ 命中（`<bfloat16,xbfloat16,float,long>` 及 `<...,int>`；另有 `TR=bfloat16` 变体） |
| `xfa::flash_attention_context_vllm` | `<xbfloat16, ...>` | libxpu_flash_attention.so | ✅ **命中（6 个 xbf16 实例化，Risk3 解除）** |
| `xfa::speculative_multi_latent_attention` | `<xbfloat16, ...>` | libxpu_flash_attention.so | ✅ **命中（35 个 xbf16 实例化，PagedMlaAttention 底层，Risk3 解除）** |
| `xdnn::findmax` | `<xbfloat16>` | libxpu_blas.so / libxpu_dnn.so | ✅ 命中 |

**结论**：SDK 侧所有依赖实例化均可用，**唯一需调整**：kernel 1.2 `XpuXbf16ToBf16` 的底层调用从计划中的 `xblas::cus_cast<xbfloat16, bfloat16>`（不存在）改为 **`baidu::xpu::api::init_te<xbfloat16, bfloat16>`**（out-of-place，签名 `(ctx, const xbfloat16*, bfloat16*, len)`）。计划风险 Risk3（xfa flash_attention / speculative_mla 需编译期确认）已通过符号核验**提前解除**。

---

## 五、汇总：新增/修改文件清单

| 文件 | 改动类型 | 内容 |
|---|---|---|
| `csrc/kernels/kunlun/basic_kernel_wrapper.h` | 修改 | `xbfloat16_t = ::xbfloat16` 别名 + include（**无 XdnnType 特化**，主模板 identity 已满足） |
| `csrc/kernels/kunlun/attention_kernel_wrapper.h` | 修改 | 新增 `XpuBf16ToXbf16` / `XpuXbf16ToBf16` / `XpuDpskDecodeRotaryEmbeddingV2` 声明 |
| `csrc/kernels/kunlun/attention_kernel_wrapper.cpp` | 修改 | xbf16 显式实例化（**无 trait 特化**，走主模板）+ cast helper 实现 + RoPE v2 实现 + `XpuMlaReshapeCachedKV` `if constexpr` dispatch |
| `csrc/kernels/kunlun/batched_matmul_wrapper.h` | 修改 | 新增 `XpuBatchedMatMulInt8Mixed` 声明 |
| `csrc/kernels/kunlun/batched_matmul_wrapper.cpp` | 修改 | 新增 `XpuBatchedMatMulInt8Mixed` 实现 + `BmmInt8MixedTypeTraits` + 显式实例化 |
| `csrc/configure/schedule_config_parser.h` | 修改 | `RuntimeConfig` 新增 `enable_fast_bfp16_attn` |
| `csrc/configure/schedule_config_parser.cpp` | 修改 | 环境变量读取 |
| `examples/ksana_llm_kimi_k26_kunlun.yaml` | 修改 | 配置说明 |
| `examples/ksana_llm_kimi_k26_kunlun_light.yaml` | 修改 | 配置说明 |
| `csrc/layers/attention_layer.h` | 修改 | 新增 `enable_fast_bfp16_attn_` 成员 |
| `csrc/layers/kunlun/attention_layer.cpp` | 修改 | Init 读取开关 |
| `csrc/layers/kunlun/flash_mla_attention_layer.cpp` | 修改 | `ForwardT` + `ForwardMlaChunk` xbf16 分支 |
| `csrc/layers/kunlun/paged_mla_attention_layer.cpp` | 修改 | `ForwardT` xbf16 分支（含 RoPE v2 + q bmm） |
| `csrc/layers/kunlun/batched_matmul_layer.cpp` | 修改 | `Forward` 新增 dtype 组合判断 + `ForwardMixed<T_IN, T_OUT>` |
| `csrc/modules/basic/bmm.h` | **不改** | `Bmm` 类保持原样 |
| `csrc/modules/basic/bmm.cpp` | **不改** | `Bmm::Forward` 保持单参数接口 |
| `csrc/modules/attention/multihead_latent_attention.cpp` | 修改 | bmm 调用时设置 input/output tensor 的 dtype（xbf16 路径标记为 `TYPE_FP16`）；构造函数传开关 |
