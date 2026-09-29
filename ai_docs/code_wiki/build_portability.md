# 构建可移植性陷阱

## csrc/models/CMakeLists.txt 对所有后端 GLOB deepseek_v4/*.cpp

> 证据等级：medium（header-scope 探针通过；该 GLOB 下其它 .cpp 未经完整非 CUDA 构建验证）
> 来源：pd-v2-pp 需求 2026-09-09 §B-A8 FIX-1（rev5 fix + rev6 verify §B 披露覆盖面限制）

`csrc/models/CMakeLists.txt:26,33` 对 Kunlun/Ascend 等**全部后端** GLOB `deepseek_v4/*.cpp`。因此该目录任何文件若直接 `#include <cuda_runtime.h>` 都会打断非 CUDA 后端构建。

**正确做法**：把 CUDA 代码收进 `#ifdef ENABLE_CUDA`，并给非 CUDA 路径提供 stub 返回值。参考模式：`csrc/pd_v2/public/pd_v2_device_checksum.h`：

```cpp
#ifdef ENABLE_CUDA
#include <cuda_runtime.h>
// ... CUDA 实现 ...
#else
inline uint32_t ComputeChecksum(...) { return 0; }
#endif
```

**检查方法**：在不带 `-DENABLE_CUDA` 的情况下单独编译该目录下的 `.h`：
```bash
g++ -std=c++17 -Icsrc -c csrc/pd_v2/public/pd_v2_device_checksum.h -o /dev/null
# 应无 cuda_runtime.h not found
```

⚠️ 覆盖面限制：完整非 CUDA 后端构建（Kunlun/Ascend CMake configure）需额外环境，上述 header-scope 探针是最小验证，不等价于完整后端编译。
