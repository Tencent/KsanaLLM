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
| `XPU_DUAL_LAUNCH_RESERVE_HWQ` | `1`（dual 默认开启） | XRE | 在 context 创建前预留 cluster/SDNN 队列；关闭 dual 时不自动预留，保留显式设置 |
| `CUDA_DEVICE_MAX_CONNECTIONS` | `8`（dual 默认开启） | XRE | dual launch 必须为 `8`；在 `import torch` 前注入，支持 common/kunlun YAML 覆盖；关闭 dual 时保留现有队列配置 |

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

### 算子路径开关与运行期设置

下面几个变量在具体调用点设置或读取，只影响对应算子路径。dual 的关闭开关需在启动前
设置；若写在 YAML common/kunlun 中，Python 会在 `import torch` 前处理它及对应队列配置。

| 环境变量 | 默认值 | 读取方 | 说明 |
|----------|--------|--------|------|
| `XPU_DSA_USE_GATHER_MULTISTREAM` | 每次 launch 前按调用设置 | xflash-attention DSA 算子 | `1`=启用 L3 作中间 buf 的多流 gather（需调用方 install 90MB L3 arena），`0`=单流。由 `XpuDsaPrefill` 在 launch 前 `setenv`，vendor 每次 launch 都用 `getenv` 读取（无缓存）。该变量是**进程级**的，因此要求同一进程内只有一个线程发起 DSA prefill —— 当前每 rank 只有单个 executor 线程，满足该前提。 |
| `KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH` | 未设置（dual 默认开启） | KsanaLLM | 仅用于关闭：启动前设为 `1` 回退单流（也接受 true/yes），未设置或为 `0` 时默认使用 vendored dual launch。带 compressed KV 的 XB attention 且 batch 行数不超过 4096 时生效，普通路径和 PCP 共用。成对下发后汇回 primary stream；使用每 cluster 3.75 MiB 的持久 L3 ring，L3 分配失败时记录 warning 并回退 GM。signals 保留在 GM；均匀 host-only query offsets 由内核推导，变长 host-only offsets 回退 SDK 单流；关闭 dual 时使用原单流 90 MiB L3 arena，避免同时占用两份 L3。H2D 限流/同步仍需保留；首次读取并缓存。原 `KSANA_HYBRID_ATTN_MULTISTREAM` 不再控制该路径。 |
| `XPU_HYBRID_ATTN_USE_GATHER_MULTISTREAM` | `0`（SDK 默认） | xflash-attention hybrid attention 算子 | Ksana 不再设置该变量；回退调用沿用 SDK 默认单流路径，dual launch 直接调用源码移植的算子。 |
| `KSANA_DSA_PREFILL_SIDE` | 未设置即启用（`0` 关闭） | KsanaLLM | 长 query 的 prefill 是否用独立 side stream 做 KV gather，仅对 `max_query_len >= 2048` 生效。关闭后回退串行 gather，用于回归/诊断。 |
| `KSANA_DSA_PREFILL_SIDE_MIN_ROWS` | `0`（不启用行数门槛） | KsanaLLM | `>0` 时除长度门槛外还要求单步 query 行数达到该值才启用 side stream，用于 A/B。 |
| `KSANA_PREFILL_KVSTORE_DMA` | `0` | KsanaLLM | 仅用于与旧的逐页 DMA 实现做 A/B 对照，不改变数值路径。 |

## 用户覆盖

如需覆盖默认值，在启动 `serving_server.py` 前 `export` 对应变量即可：

```bash
# 关闭默认开启的 hybrid attention dual launch，回退单流
export KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH=1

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
