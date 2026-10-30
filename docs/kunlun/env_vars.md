# Kunlun XPU 平台环境变量

本文档列出 Kunlun XPU 平台所有由 KsanaLLM 代码注入的环境变量及其默认值。

## 注入机制

Kunlun 平台环境变量分两层注入：

1. **Python 侧**（`python/utilize/env_setup/kunlun.py`）：在 `import torch` 之前注入 PyTorch 读取的变量。
2. **C++ 侧**（`csrc/configure/kunlun/env_setup.cpp`）：在 `ScheduleConfigParser::ParseScheduleConfig` 结尾注入 Kunlun 底层算子库读取的变量。

所有注入使用 `setenv(..., overwrite=0)`（C++）和 `os.environ.setdefault()`（Python）——用户在 shell 中手动 `export` 的值优先，代码只提供默认值。

## 环境变量清单

### Python 侧（`import torch` 前）

| 环境变量 | 默认值 | 读取方 | 说明 |
|----------|--------|--------|------|
| `CUDA_DEVICE_ORDER` | `OAM_ID` | PyTorch | 设备排序方式，按 OAM 物理槽位排序 |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | PyTorch | CUDA 内存分配器配置，减少碎片化 |

### C++ 侧（XPU runtime 初始化前）

#### 无条件注入（Kunlun 平台通用）

| 环境变量 | 默认值 | 读取方 | 说明 |
|----------|--------|--------|------|
| `XMLIR_ENABLE_FAST_FC` | `true` | XMLIR 编译器 | 启用 FC（全连接）融合优化 |
| `XPUAPI_SDNN_BF16_ROUND_MODE` | `3` | XPUAPI 库 | BF16 舍入模式（0=ROUND_NEAREST_CARRY, 3=ROUND_TOWARD_ZERO） |
| `BKCL_INFERENCE` | `1` | BKCL 通信库 | 所有 Kunlun 模型默认启用推理通信模式 |
| `BKCL_TREE_THRESHOLD` | `1048576`（仅 V3/Kimi） | BKCL 通信库 | 树形算法阈值（字节）；满足拓扑条件且消息大小不超过阈值时使用 TREE |
| `XINFER_QUANT_SDNN` | `1` | XInfer 量化算子库 | 使用 sdnn 为硬件单元，代替 cluster |
| `XINFER_SIGMOID_GROUP_TOPK_UNSTABLE` | `1` | XInfer sigmoid 算子 | MoE topk 分数相同时选取顺序无需保证顺序不变 |
| `XPU_FLASH_ATTENTION_DECODER_USE_BALANCE` | `1` | xflash-attention 库 | decode 使用负载均衡分区，按照分区大小切分kv序列 |
| `XPU_FLASH_ATTENTION_DECODER_DYNAMIC_PARTITION` | `1` | xflash-attention 库 | decode 动态分区模式，面向小batch动态调整分区大小 |
| `CUDART_DUMMY_REGISTER` | `1` | compat libcudart | CUDA 12.6 compat 适配：让 Runtime-API 内存操作容忍外部 context 下的 `cudaErrorNotSupported`(801)。详见 [cuda_compat_memset.md](cuda_compat_memset.md)[^1] |

[^1]: `CUDART_DUMMY_REGISTER` 只看是否设置、不看值（设 `0` 同样生效，仅 `unset` 关闭），故不能用 `=0` 关闭。

#### 条件注入（`enable_cuda_graph=true` 时）

| 环境变量 | 默认值 | 读取方 | 说明 |
|----------|--------|--------|------|
| `XMLIR_FORCE_USE_XPU_GRAPH` | `1` | XMLIR runtime | 启用 XPU Graph 捕获/重放后端 |
| `XMLIR_DIST_SINGLETON_STREAM` | `true` | XMLIR 分布式 | 集合通信固定单流，保证 graph 捕获时流拓扑稳定 |
| `DIST_MULTI_STREAM` | `true` | XMLIR 分布式 | 允许计算/通信重叠 |
| `XPU_USE_DEFAULT_CTX` | `1` | XPU runtime | 保持单一 XPU context，使不同层捕获的 graph 可互相重放 |

## 用户覆盖

如需覆盖默认值，在启动 `serving_server.py` 前 `export` 对应变量即可：

```bash
# 例如：关闭 XMLIR_ENABLE_FAST_FC
export XMLIR_ENABLE_FAST_FC=false

# 然后正常启动
python serving_server.py --config_file ...
```

代码使用 `overwrite=0` / `setdefault()`，不会覆盖用户设置的值。

## 历史来源

这些环境变量最初记录在 `一念适配方案/环境变量/kimi.sh`（Kimi K26 模型部署脚本），现统一由代码管理，不再依赖 shell 脚本手动 export。

## 相关代码

- `csrc/configure/env_setup.h` — 平台无关接口声明
- `csrc/configure/kunlun/env_setup.cpp` — Kunlun 平台实现
- `csrc/configure/nvidia/env_setup.cpp` — NVIDIA 平台实现（空）
- `csrc/configure/ascend/env_setup.cpp` — Ascend 平台实现（空）
- `python/utilize/env_setup/__init__.py` — Python 侧平台检测与分发
- `python/utilize/env_setup/kunlun.py` — Kunlun Python 侧实现
- `python/utilize/env_setup/nvidia.py` — NVIDIA Python 侧实现
