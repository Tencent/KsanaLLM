# Kunlun XPU：Memset 的 CUDA 12.6 compat 适配（CUDART_DUMMY_REGISTER）

## 结论先行

基础镜像从 CUDA 11.8 升级到 12.6（对应 `0.1.6_ksana.dockerfile` → `0.1.7_ksana.dockerfile`，
xpytorch 由 torch2.5.1/cu118 线换到 torch2.9/cu126 线）后，compat `libcudart.so.12` 的 **Runtime-API
内存类操作**（memset 等）在 KsanaLLM 进程里会直接返回 `cudaErrorNotSupported`(801)，典型报错：

```
terminate called after throwing an instance of 'std::runtime_error'
  what():  cudaMemsetAsync failed: operation not supported
```

修复：在 Kunlun 平台 env_setup 中**无条件注入环境变量 `CUDART_DUMMY_REGISTER=1`**，让 compat
`libcudart` 容忍该 801；memset 仍走 CUDA Runtime API（`cudaMemsetAsync` / `cudaMemset`）。详见下方
「根因分析」与「修复」。

## 复现

任意用到 KV block 池预分配的昆仑单测/服务都会触发，最小复现：

```bash
./build_kunlun/bin/module_mla_test
```

调用栈（gdb）：

```
#0 cudaMemsetAsync                 libcudart.so.12 (torch_xmlir/xre/so)
#1 ksana_llm::MemsetAsyncT<3>      csrc/device/kunlun/kunlun_device.cpp:277
#2 ksana_llm::ExecutorBlockAllocator::PreAllocateBlocks
                                   csrc/cache_manager/block_allocator/executor_block_allocator.cpp:145
```

失败发生在启动阶段对整块连续 KV 显存清零时。

## 根因分析

Kunlun 的 CUDA 兼容运行时是 `torch_xmlir/xre/so/libcudart.so.12`（`ldd` 可确认 KsanaLLM 进程
实际加载的就是它，而非 NVIDIA 原生 libcudart）。整个 KsanaLLM 进程经 `torch_xmlir` / XMLIR
初始化，运行在 XMLIR 用 **Driver API 建立的 device context** 之上。

关键证据（在真实失败的进程状态里，用 `LD_PRELOAD` 对同一指针、同一 stream 分别调用各 API）：

| API | 类别 | 返回值 |
|-----|------|--------|
| `cudaMemsetAsync` | Runtime | **801 (cudaErrorNotSupported)** |
| `cudaMemset`（同步） | Runtime | **801** |
| `cuMemsetD8Async` | **Driver** | **0（成功）** |
| `cuMemsetD8_v2`（同步） | **Driver** | **0（成功）** |

即：**整个 Runtime API 的 memset 全部失败，而 Driver API 的 memset 完全正常**。

进一步排查：

- 失败时当前确实存在 driver context（`cuCtxGetCurrent` 非空、device=0），`cudaGetDevice` 也返回 0；
  调用 `cudaSetDevice(0)` 成功后重试 Runtime memset **仍然 801**。说明不是“没有当前 context”。
- 单独写的最小用例（`xpu_set_device` → `xpu_malloc` → `xpu_stream_create` → `cudaMemsetAsync`，
  不加载 torch）无论大小、同步/异步、原生 stream 还是 `cudaStreamCreate` 的 stream，**全部正常**。
- **并非所有 Runtime API 都失败**：同一失败进程里 `cudaSetDevice` / `cudaGetDevice` /
  `cudaEventCreateWithFlags` / `cudaEventRecord` 等**控制类 API 全部正常**，只有**内存类**操作
  （memset）报 801。下文反汇编给出原因。

### 指令级证据（反汇编 `libcudart.so.12`）

每个 Runtime API 的结构是统一的三段：`call 0x10390`（取 handle）→ `call 0x10ba0`（惰性 init 门禁）
→ `jmp <该 API 专属 worker>`。据此逐条坐实：

1. **compat `libcudart` 不链接 driver，而是 `dlopen` 它。** `nm -D -u` 的 181 个未定义符号全是
   glibc/libdl/pthread，无任何 `cu*`/`xpu*`；但导入了 `dlopen/dlsym/dlvsym`，`.rodata` 硬编码了
   `"libxpucuda.so.1"` / `"libxpurt.so.2"`。即 Runtime 与 Driver 底层是**同一个 driver**，
   Runtime 这条路额外包了一层“运行时自管理的 context / 指针簿记”。

2. **共享的惰性 init 门禁（`0x10ba0`）在本进程里是成功的，不是 801 的来源。** 该门禁挂在**每一个**
   Runtime API 上（含 `cudaSetDevice` 等），而这些控制类 API 在失败进程里全部正常，说明 init 返回 0。
   因此 801 必然来自 memset **专属 worker**，而非这段共享 init。

3. **801 来自内存类 worker 的“指针 → runtime context”前置解析。** memset worker（`0x16930`）在真正
   清零（`0x112c0`）之前，先调用前置检查 `bba0 → bb80 → cbb0`：

   ```
   bb80: call 0x10390          ; 取 handle
         mov 0x48(%rax),%rdi   ; rdi = handle->0x48 = runtime 自管理的 context 对象
         mov $1,%edx
         jmp  cbb0             ; cbb0(runtime_ctx, dst_ptr, 1)：把 dst 指针拿到 runtime context 里解析
   ```

   即 worker 会**把目标指针在 runtime 自己的 context 里解析/校验**。KsanaLLM 的 dst 指针由原生
   `xpu_malloc` 分配、归属 XMLIR 建立的 context，对 runtime 的 context 而言是“外来指针”，解析失败，
   返回上下文错误并翻译成 `cudaErrorNotSupported(801)`——**在 memset 执行前就返回**。这也对上了
   `.rodata` 里紧邻 `cudaErrorNotSupported` / `"operation not supported"` 的字符串
   **`"incompatible driver context"`**（libcudart 对错误码 801 另有显式特判，佐证其语义即“上下文不兼容”）。
   这同时解释了“`cudaSetDevice(0)` 成功、memset 仍 801”（两者 worker 不同，setdevice 不做指针解析），
   以及“不加载 torch 的最小用例正常”（无 XMLIR 时 runtime 自己即唯一 context，`xpu_malloc` 指针对它不外来）。

4. **影响面：只有“吃 device 指针”的内存类 Runtime API 受影响。** 前置检查 `bba0` 在库内有 **257 处**
   调用，`cudaMemcpy` / `cudaMemcpyAsync` / `cudaMemset2D` / `cudaFree` 等内存类 worker 同样走它——
   也就是说**只要用 compat Runtime API 操作 `xpu_malloc` 的指针，它们一样会 801**。控制类 API
   （set/get device、stream/event 的 create/record 等）不吃指针、走别的 worker，不受影响。

结论：**compat Runtime API 的内存类操作，会把目标指针在 runtime 自管理的 context 里做解析；KsanaLLM 的
显存由原生 `xpu_malloc` 分配、归属 XMLIR 的 context，对 runtime 是外来指针，解析被判 “incompatible
driver context” 并返回 801——失败在 memset 执行之前，并非 memset 原语不支持。** Driver-API 的
`cuMemsetD8*` 接收裸 `CUdeviceptr`、直接在当前 context 上执行，不做 runtime 侧指针簿记，故可用。
CUDA 11.8 旧 compat 未做此解析/收紧，所以升级前同样的代码能跑。

> 为何升级前后唯一出问题的只有 memset：Kunlun 运行时**没有**原生 `xpu_memset`（`libxpurt` 及所有
> `torch_xmlir` .so 均无此符号），memset 才借道 Runtime API；而 malloc/free/memcpy 本就走原生
> `xpu_malloc` / `xpu_free` / `xpu_memcpy_async`，绕开了 compat 的指针-context 解析，因此不受影响。

> 关于 `CUDART_DUMMY_REGISTER`：静态反汇编里它的 `getenv` 读点只出现一处（模块登记路径
> `0x10cd0→0xe020` 的 801 分支）。**但经实测，设置该变量后 memset 的 801 被消除、`module_mla_test`
> 通过**——无论是进程级预设，还是在 `MemsetAsyncT` 内临设后再 memset 都有效。说明该变量对 801 的
> 容忍范围比“单一静态读点”更广（其 `getenv` 结果的缓存/传播路径未完全追到指令级，但效果经实验确证）。
> 它是本问题采用的修复开关，详见下方「修复」。

## 修复

采用**环境变量 `CUDART_DUMMY_REGISTER`** 让 compat `libcudart` 容忍该 801，memset 仍走原生缺失后
借用的 CUDA Runtime API（`cudaMemsetAsync` / `cudaMemset`），无需改动内存原语本身。

### 为什么不用 CUDA Driver API

曾评估过改用 Driver API（`cuMemsetD8*`，来自 `libxpucuda.so.1`）绕开该校验，实测也可行。但最终**不采用**，
原因：Driver API 只修了 memset 这一处，而根因是「compat Runtime-API 的内存类操作对外来指针的 context
解析」——`cudaMemcpy*` / `cudaMemset2D` / `cudaFree` 等**同类 API 一旦被用到 `xpu_malloc` 指针都会复发**
（见上文「影响面」）。用环境变量从 compat 层整体放开，则新增任何内存类 Runtime API 都不必再逐一绕过。

### 改动点

**环境变量注入 `csrc/configure/kunlun/env_setup.cpp`**：在 `kPlatformGenericEnvs` 增加一条
**无条件**默认项 `{"CUDART_DUMMY_REGISTER", "1", "", ...}`。选择 C++ 侧而非 Python 侧
（`python/utilize/env_setup/kunlun.py`）的理由：

- **语义归属**：该变量由 compat `libcudart` 在**运行期**读取，属 C++ 侧 env_setup 管辖的「底层 runtime
  变量」；Python 侧只管 `import torch` 之前的 PyTorch 级变量（`CUDA_DEVICE_ORDER` 等）。
- **覆盖单测**：`module_mla_test` 等走 C++ `ParseConfig` → `SetupRuntimeEnv`，**不经** Python
  `setup_platform_env`；只有放 C++ 侧才能同时覆盖「服务 + 单测」。
- **时序满足**：`SetupRuntimeEnv` 在 `ScheduleConfigParser::ParseConfig` 内调用，早于 block 池预分配
  （首次触发 801 的内存操作），赶得上。

两个必须知道的点（已在代码注释中写明）：

1. **值无关，只认是否设置**：`libcudart` 仅判 `getenv` 返回非空（反汇编 `0xe08e: test rax,rax`），
   不看内容。故 `CUDART_DUMMY_REGISTER=0` **同样开启**容忍，只有 `unset` 才关闭——不要用 0 去关。
2. **进程级作用域**：一经注入对全进程（含 XMLIR / torch）生效。但因它只在「driver 返回 801」分支被读，
   对今天不失败的调用是 no-op，故副作用面可控。

**`csrc/device/kunlun/kunlun_device.cpp`**：memset 维持 Runtime API，不引入 Driver API——
`#include <cuda_runtime.h>`、`CheckCudaCompatError(cudaError_t, ...)`、`cudaMemsetAsync` / `cudaMemset`
保持不变（此前短暂改为 Driver API 的版本已回退）。

**测试 harness 注入**：部分单测**不经** `Environment::ParseConfig`（即不触发 `SetupRuntimeEnv`），
却仍直接 `Malloc` / `Memset` 设备内存（如 `module_add_norm_test` / `eagle3_draft_runtime_test` /
`global_cache_connector_test`），这些进程同样会撞上 801。为此在**测试进程启动时**统一补注入：

- `tests/test.cpp`（被绝大多数 `cpp_test` 单测共享的 main）在 `RUN_ALL_TESTS()` 前调用
  `SetupDefaultRuntimeEnv()`——用默认 config 只注入**无条件**平台默认项（即 `CUDART_DUMMY_REGISTER`），
  覆盖所有走该 main 的单测（含未来新增的），非昆仑平台为 no-op。
- `global_cache_connector_test` 用 `gtest_main`（无自定义 main，且不链 `torch_serving`），改为注册一个
  全局 `::testing::Environment`，其 `SetUp()` 调 `SetupDefaultRuntimeEnv()`；并在其 CMake 的昆仑分支补链
  `configure` 以解析该符号。

`SetupDefaultRuntimeEnv()`（见 `csrc/configure/env_setup.h`）是 `SetupRuntimeEnv` 的无 config 便捷封装，
幂等：若随后真正 `ParseConfig` 再次注入，`overwrite=0` 保留已设置的值。

**`cmake/kunlun.cmake`**：无需为此问题增删链接库（Driver 符号 `libxpucuda.so.1` 不再被引用，不加入
`XPU_SHARED_LIBS`）。

## 验证

```bash
cd build_kunlun && cmake . && gmake module_mla_test -j"$(nproc)"
./bin/module_mla_test
# [  PASSED  ] MlaTest.ForwardWithKunlunMlaTest
# （其余 4 个 Flash MLA / DSA 变体为 GTEST_SKIP 的非昆仑用例，与本问题无关）
```

对照实验（均在真实失败进程上）：

| 条件 | 结果 |
|------|------|
| Runtime API，未设 `CUDART_DUMMY_REGISTER` | `cudaMemsetAsync failed: operation not supported`(801) |
| Runtime API + `CUDART_DUMMY_REGISTER=1`（外部预设） | **通过** |
| Runtime API + 在 `MemsetAsyncT` 内临时 `setenv` 后 memset | **通过**（证实运行期设置即生效） |

## 注意事项

- 本问题是 **compat 运行时库行为变化**导致，根子在基础镜像 CUDA 11.8→12.6 升级随之更换的
  `libcudart.so.12`，而非 KsanaLLM 业务逻辑。
- `CUDART_DUMMY_REGISTER` 是**未公开的 compat 内部变量**，语义可能随库版本变化。若后续升级后它失效，
  退路是改用 CUDA Driver API（`cuMemsetD8*`，需在 `XPU_SHARED_LIBS` 加回 `xpucuda`），或等昆仑芯提供
  原生 `xpu_memset`。
- 以后在 Kunlun 后端新增显存操作时，**优先使用原生 `xpu_*` API**；原生缺失才借 CUDA Runtime API，
  并确保本变量已注入。
- 若后续 compat 库再次调整语义，排查方法同上：用 `LD_PRELOAD` 在真实进程状态里对比 Runtime vs
  Driver vs 原生 API 的返回值，并辅以对 `libcudart.so.12` 的反汇编，即可快速定位。
