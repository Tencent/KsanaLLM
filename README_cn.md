# 一念LLM (KsanaLLM)

[English](README.md) [中文](README_cn.md)

## 介绍

**一念LLM** 是面向LLM推理和服务的高性能和高易用的推理引擎。

**高性能和高吞吐:**

- 使用极致优化的 CUDA kernels, 包括来自 [vLLM](https://github.com/vllm-project/vllm), [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM), [FastTransformer](https://github.com/NVIDIA/FasterTransformer), [SGLang](https://github.com/sgl-project/sglang), [LightLLM](https://github.com/ModelTC/lightllm) 等工作的高性能算子
- 基于 [PagedAttention](https://arxiv.org/abs/2309.06180) 实现地对注意力机制中key和value的高效显存管理
- 对任务调度和显存占用精细调优的动态batching
- 支持前缀缓存(Prefix caching)
- 支持DeepSeek-MTP
- 在A10, A100, L20, L40, H20, 910B2C等卡上做了较充分的验证测试

**灵活易用:**

- 能够无缝集成流行的 Hugging Face 格式模型，支持 PyTorch 和 SafeTensor 两种权重格式

- 能够实现高吞吐服务，支持多种解码算法，包括并行采样、beam search 等

- 支持多卡间的 tensor 并行 

- 支持流式输出

- 支持 OpenAI-compatible API server

- 支持英伟达 GPU 和华为昇腾 NPU


**一念LLM 支持 Hugging Face 的很多流行模型，下面是经过验证测试的模型:**

- LLaMA 7B/13B & LLaMA-2 7B/13B & LLaMA3 8B/70B
- Baichuan1 7B/13B & Baichuan2 7B/13B
- Qwen 7B/14B & Qwen1.5 7B/14B/72B/110B & Qwen-VL & Qwen2 / Qwen2-VL / Qwen2-MoE & Qwen3 / Qwen3-MoE & Qwen3.5 / Qwen3.5-MoE
- Yi1.5-34B
- DeepSeek V2 / V3 / R1 / V3.2 / V4 / V4.1
- Kimi K2 / K2.5 / Kimi-Linear
- GLM-4-MoE / GLM5 / GLM5.3 / GLM5.3-Flash
- Hunyuan-Turbo / Hunyuan V3 / ARC-Hunyuan-Video
- ChatGLM、InternLM2、InternLM-XComposer2、Mixtral、GPT-MoE、MiniCPM / BGE-Reranker

可接受的 `model_type` 取值由 `csrc/models/base/model_arch.cpp` 中的内置表定义，不在表中的模型类型会在加载模型时以 `Not supported model type` 报错退出。如果新模型与已支持模型结构相同、只是权重名字不同，通常只需要提供一份 JSON 权重映射，详见 [Optional Weigth Map Guide](python/weight_map/README.md)。

**支持的硬件**

 - Nvidia GPUs: A100 (SM80)、A10 (SM86)、L20 / L40 (SM89)、H20 (SM90a)、RTX Pro 5000 (SM120 / SM120a)
 - Huawei Ascend NPUs: 910B2C
 - Kunlunxin XPU: P800

`-DSM=` 可取 `80`、`86`、`89`、`90`、`90a`、`120`、`120a`，也支持用逗号分隔的多架构编译，例如 `-DSM=80,89,90a`。可取值定义在 `cmake/nvidia.cmake`。

CUDA 11.8 及以上会打开 FP8 算子(`-DENABLE_FP8`)。DeepGEMM 与 multicast 算子仅在架构列表包含 SM90 或 SM90a 时编译。CUDA 13.0 同样支持：该版本把 CCCL 头文件(`thrust`、`cub`、`nv`)移到了 `${CUDA_PATH}/include/cccl`，`cmake/nvidia.cmake` 会自动识别这一布局。

**SM120 使用限制（消费级 Blackwell，例如 RTX Pro 5000）：**

 - `fa4`(`flash_attn.cute`) 是 SM120 上唯一可用的 attention 实现。`fa3` 依赖 `wgmma` 指令，在 SM120 上无法执行。
 - SM120 上的 `fa4` 不支持 paged KV cache，需要设置 `enable_blocked_multi_token_forwarding_kv: false`，因此 SM120 目前不支持 MTP。
 - `fa4` 是 JIT 实现，首次推理存在编译延迟，压测性能前请先做预热。

## 使用

### 1. 创建 Docker 容器和运行时环境

#### 1.1 英伟达 GPU

```bash
# 请先根据https://github.com/NVIDIA/nvidia-container-toolkit安装nvidia-docker
cd docker
nvidia-docker build -f Dockerfile.gpu -t ksanallm-gpu .
nvidia-docker run \
    -u root \
    -itd --privileged \
    --shm-size=50g \
    --network host \
    --cap-add=SYS_ADMIN \
    --cap-add=SYS_PTRACE \
    ksanallm-gpu bash

# 进入KsanaLLM根目录 
pip install -r requirements.txt
```

`docker/Dockerfile.gpu` 基于 `nvcr.io/nvidia/pytorch:25.01-py3`(Ubuntu 24.04、CUDA 12.8、Python 3.12)，并从源码编译 `vllm_flash_attn-2.6.2+cu128`。

#### 1.2 直接使用内部英伟达GPU镜像

1. 内部镜像名称（A10/H20 / cuda-128）：

```bash
mirrors.tencent.com/todacc/venus-std-base-tlinux4-ksana-hopper-gpu-rdma:0.1.17 
```

2. 内部镜像名称（cuda-130，Python 3.12 / torch 2.12.1 / triton 3.7.1）：

```bash
mirrors.tencent.com/todacc/venus-trpc-python-cu13.0-base:0.1.1
```

3. 容器创建：
```bash
 # A10/L20/L40/H20 / cuda-124
 sudo docker run -itd --name xxx -v /data1/:/data1 --network host  --shm-size=10g --privileged --gpus all -v /usr/local/nvidia:/usr/local/nvidia  mirrors.tencent.com/todacc/venus-std-base-tlinux4-ksana-hopper-gpu-rdma:0.1.17 /bin/bash

 # cuda-130
 sudo docker run -itd --name xxx -v /data1/:/data1 --network host  --shm-size=10g --privileged --gpus all -v /usr/local/nvidia:/usr/local/nvidia  mirrors.tencent.com/todacc/venus-trpc-python-cu13.0-base:0.1.1 /bin/bash
 ```

#### 1.3 直接使用腾讯云GPU镜像

```bash
# need install nvidia-docker from https://github.com/NVIDIA/nvidia-container-toolkit
cd docker
nvidia-docker build -f Dockerfile.tencentos4.gpu -t ksanallm-gpu .
nvidia-docker run \
    -u root \
    -itd --privileged \
    --shm-size=50g \
    --network host \
    --cap-add=SYS_ADMIN \
    --cap-add=SYS_PTRACE \
    ksanallm-gpu bash

# goto KsanaLLM root directory 
pip install -r requirements.txt
```

`docker/Dockerfile.tencentos4.gpu` 基于 `tencentos/tencentos4-minimal`，固定使用 `cuda-toolkit-12-4`、`cudnn9-cuda-12-4` 与 `torch==2.6.0+cu124`。服务层依赖的 Python 包版本固定在 `requirements.txt`（当前为 `transformers==5.2.0`、`openai==1.93.3`、`fastapi==0.110.0`、`tritonclient[grpc]==2.41.0`）。

#### 1.4 华为昇腾 NPU

**请先安装Huawei Ascend NPU驱动和CANN：[驱动下载链接](https://www.hiascend.com/document/detail/zh/canncommercial/80RC2/softwareinst/instg/instg_0000.html?Mode=PmIns&OS=Ubuntu&Software=cannToolKit)**

**推荐版本：CANN 8.0RC2**

**目前只支持华为昇腾NPU + X86 CPU**

```bash
cd docker
docker build -f Dockerfile.npu -t ksanallm-npu .
docker run \
    -u root \
    -itd --privileged \
    --shm-size=50g \
    --network host \
    --cap-add=SYS_ADMIN \
    --cap-add=SYS_PTRACE \
    --security-opt seccomp:unconfined $(find /dev/ -regex ".*/davinci$" | awk '{print " --device "$0}') \
    --device=/dev/devmm_svm \
    --device=/dev/hisi_hdc \
    -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
    -v /usr/local/sbin/:/usr/local/sbin/ \
    -v /var/log/npu/conf/slog/slog.conf:/var/log/npu/conf/slog/slog.conf \
    -v /var/log/npu/slog/:/var/log/npu/slog \
    -v /var/log/npu/profiling/:/var/log/npu/profiling \
    -v /var/log/npu/dump/:/var/log/npu/dump \
    -v /var/log/npu/:/usr/slog \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    ksanallm-npu bash

# 从下面链接安装Ascend-cann-toolkit, Ascend-cann-nnal：https://www.hiascend.com/document/detail/zh/canncommercial/80RC2/softwareinst/instg/instg_0000.html?Mode=PmIns&OS=Ubuntu&Software=cannToolKit
# 从下面链接下载torch_npu-2.1.0.post6-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl：https://www.hiascend.com/document/detail/zh/canncommercial/80RC2/softwareinst/instg/instg_0000.html?Mode=PmIns&OS=Ubuntu&Software=cannToolKit
pip3 install torch==2.1.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install torch_npu-2.1.0.post6-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
pip install -r requirements.txt
```

#### 1.5 昆仑芯 XPU

**镜像地址：**

| 镜像地址 | 版本 |
| - | - |
| [http://mirrors.tencent.com/todacc/venus-ksanallm-dev-tlinux4_kunlun:0.1.1](http://mirrors.tencent.com/todacc/venus-ksanallm-dev-tlinux4_kunlun:0.1.1) | 0.1.1 |

容器创建示例：
```bash
CONT_NAME="cont_name"
CONT_IMAGE="mirrors.tencent.com/todacc/venus-ksanallm-dev-tlinux4_kunlun:0.1.1"
PATH_MAPPING="-v /data1:/data1"
sudo docker run -d -it \
       --net="host" \
       --user="root" \
       --name="$CONT_NAME" \
       --shm-size=10g \
       --ulimit memlock=-1 \
       --ulimit stack=67108864 \
       --privileged=true \
       --cap-add=ALL \
       $(for i in $(seq 0 7); do echo -n "--device=/dev/xpu${i}:/dev/xpu${i} "; done) \
       --device=/dev/xpuctrl:/dev/xpuctrl \
       --security-opt seccomp:unconfined \
       --security-opt label=disable \
       $PATH_MAPPING \
       $CONT_IMAGE \
       /bin/bash
```

### 2. 下载源码

```bash
git clone --recurse-submodules https://github.com/pcg-mlp/KsanaLLM
export GIT_PROJECT_REPO_ROOT=`pwd`/KsanaLLM
```

### 3. 编译

```bash
cd ${GIT_PROJECT_REPO_ROOT}
pip install -r requirements.txt
mkdir build && cd build
```

#### 3.1 英伟达 GPU

```bash
# SM for A10 is 86， change it when using other gpus.
# refer to: https://developer.nvidia.cn/cuda-gpus
cmake -DSM=86 -DWITH_TESTING=ON .. && make -j32
```

#### 3.2 华为昇腾 NPU

```bash
cmake -DWITH_TESTING=ON -DWITH_CUDA=OFF -DWITH_ACL=ON .. && make -j32
```

#### 3.3 昆仑芯 XPU

```bash
cmake -DWITH_KUNLUN=ON -DWITH_TESTING=OFF -DWITH_STANDALONE_TEST=OFF -DCMAKE_BUILD_TYPE=Release .. && make -j
```

#### 3.4 如果需要使用腾讯内部的依赖库，例如北极星名字服务，需要开启以下选项:

```bash
cmake -DSM=86 -DWITH_TESTING=ON -DWITH_INTERNAL_LIBRARIES=ON .. && make -j32
```

#### 3.5 启用 Global Cache Connector（Mooncake Store 后端）

Global Cache Connector 使用 [Mooncake Store](https://github.com/kvcache-ai/Mooncake) 作为存储后端，基于 RDMA 实现 KV cache 全局存取。

**Mooncake 由 CMake 自动拉取并编译。** 配置阶段会把 Mooncake 按固定 ref
`v0.3.14-rc1` clone 到 `build/third_party/install/mooncake_pd_v2`，并编译到
`build/third_party/build/mooncake_store`。这份源码树和 ref 与 pd_v2 传输后端
共用（见 `cmake/external/mooncake.cmake`），全仓只有一份 Mooncake
checkout，也只有一次 Mooncake 子构建：`USE_MOONCAKE_REAL_STORE=ON` 时子构建是
整个 monorepo（`build/third_party/build/mooncake_store`），其产物已覆盖 pd_v2
所需；关闭该选项、只启用 pd_v2 时，子构建只编译成本低得多的
`mooncake-transfer-engine` 子树（`build/third_party/build/mooncake_pd_v2`）。
可用 `-DPD_V2_MOONCAKE_REF=<tag 或 sha>` 覆盖 ref（会同时影响
**两个**使用方）。

**启用 Mooncake 真实后端编译 KsanaLLM**

```bash
cd ${GIT_PROJECT_REPO_ROOT}/build

cmake -DSM=90a -DCMAKE_BUILD_TYPE=Release \
    -DUSE_MOONCAKE_REAL_STORE=ON \
    .. && make -j$(nproc)
```

| CMake 变量 | 是否必须 | 说明 |
|---|---|---|
| `USE_MOONCAKE_REAL_STORE` | 是 | 设为 `ON` 启用真实 Mooncake Store 后端（默认 `OFF`，使用 mock 后端） |
| `PD_V2_MOONCAKE_REF` | 否 | 要拉取的 Mooncake git ref，默认 `v0.3.14-rc1-ksana.1`，与 pd_v2 后端共用 |
| `MOONCAKE_SOURCE_ROOT` | 否 | 复用已有的 Mooncake checkout，跳过拉取。必须处于上述 ref；不匹配时 CMake 只告警并回退到自动拉取的版本 |
| `MOONCAKE_BUILD_ROOT` | 否 | 该 checkout 的编译产物目录，默认为 `${MOONCAKE_SOURCE_ROOT}/build` |

**独立编译（不依赖 KsanaLLM 整体构建）**

`csrc/global_cache_connector/CMakeLists.standalone.txt` 可以单独编译
`libglobal_cache_connector.so`。使用前需要把它覆盖成该目录下的
`CMakeLists.txt`——`cmake <目录>` 只会读 `CMakeLists.txt`，也就是整体构建用的
那一份。

> 注意：除 Mooncake 接线外，这份独立配置目前已经落后：
> `mooncake_mock_connector.cpp` / `mooncake_connector.cpp` 会包含
> `csrc/device/*`，需要 `ENABLE_CUDA`/`ENABLE_ACL`/… 开关和只有整体构建才提供的
> `device` 库。除非你愿意自己补齐，否则请用整体构建。

```bash
mkdir build && cd build

# 仅 mock 后端
cmake ../csrc/global_cache_connector/ \
    -DCMAKE_TOOLCHAIN_FILE= \
    -DSTANDALONE_BUILD=ON
make -j$(nproc)

# 启用真实 Mooncake Store 后端。独立编译不会自动拉取/编译 Mooncake，
# 需要显式指向一份 v0.3.14-rc1 的已编译产物（例如整体构建生成的那份）。
cmake ../csrc/global_cache_connector/ \
    -DUSE_MOONCAKE_REAL_STORE=ON \
    -DMOONCAKE_SOURCE_ROOT=<ksana build>/third_party/install/mooncake_pd_v2 \
    -DMOONCAKE_BUILD_ROOT=<ksana build>/third_party/build/mooncake_store \
    -DMOONCAKE_DEPS_PREFIX=<ksana build>/third_party/install/mooncake_pd_v2_deps \
    -DMSGPACK_INCLUDE_DIR=<ksana build>/third_party/install/msgpack/include
make -j$(nproc)
```

`MOONCAKE_DEPS_PREFIX` 可选：给了就从该前缀取
glog/gflags/jsoncpp/yaml-cpp/hiredis/zstd/xxhash/liburing 的私有静态库（与整体
构建同样的隔离方式），不给则用宿主机的共享库。`MSGPACK_INCLUDE_DIR` 仅在宿主机
include 路径上没有 `msgpack.hpp` 时才需要。

**运行时启用 Global Cache**

仅编译不够，启动 serving 时还需打开 hook、配置 yaml，并保证 Mooncake 端口一致。

1. **环境变量**

```bash
export ENABLE_GLOBAL_CACHE_HOOK=1
# 可选：mooncake_master 不在 PATH 时指定绝对路径
# export MOONCAKE_MASTER_BIN=/path/to/Mooncake/build/mooncake-store/src/mooncake_master
```

`ENABLE_GLOBAL_CACHE_HOOK=1` 时，若本机 RPC 端口空闲，serving 会自动拉起本地 `mooncake_master`（已监听则跳过）。

2. **Yaml**（`setting.global_cache_connector`）

- 配置非空 `service_endpoint`（为空则不启用 connector）。
- 使用事件驱动调度：`setting.batch_scheduler.scheduler_type: 1`。
- `service_endpoint` / `master_server_addr` 端口须与 serving CLI 对齐（默认 `8080` / `50051`）。

最小示例（完整注释块见 `examples/ksana_llm.yaml`）：

```yaml
setting:
  batch_scheduler:
    scheduler_type: 1
  global_cache_connector:
    service_endpoint: "http://127.0.0.1:8080/metadata"
    master_server_addr: "127.0.0.1:50051"
    backend_type: "mooncake"   # 或 mooncake-mock
    protocol: "tcp"            # tcp | rdma
    # rdma_devices: ""         # 默认空=自动探测；RDMA 时写如 mlx5_0
```

3. **启动 serving**

```bash
export ENABLE_GLOBAL_CACHE_HOOK=1
python serving_server.py \
    --config_file /path/to/your_config.yaml \
    --port 8080 \
    --mooncake-http-port 8080 \
    --mooncake-rpc-port 50051
```

| 项 | 作用 |
|---|---|
| `ENABLE_GLOBAL_CACHE_HOOK=1` | 打开 query/put hook；可自动拉起本地 master |
| `service_endpoint` 非空 | 构造 / 启用 Global Cache Connector |
| `scheduler_type: 1` | 全局 cache hook 路径所要求 |
| `--mooncake-http-port` / `--mooncake-rpc-port` | 须与 yaml 中 `service_endpoint` / `master_server_addr` 一致 |

更多环境变量与字段说明见 [`docs/ksana_env_guide.md`](docs/ksana_env_guide.md)。

### 4. 执行

#### 4.1 单机执行

```bash
cd ${GIT_PROJECT_REPO_ROOT}/python
ln -s ${GIT_PROJECT_REPO_ROOT}/build/lib .

# download huggingface model for example:
git clone https://huggingface.co/NousResearch/Llama-2-7b-hf

# change the model_dir in ${GIT_PROJECT_REPO_ROOT}/examples/ksana_llm2-7b.yaml if needed

# set environment variable `KLLM_LOG_LEVEL=DEBUG` before run to get more log info
# the serving log locate in log/ksana_llm.log

# ${GIT_PROJECT_REPO_ROOT}/examples/ksana_llm2-7b.yaml's tensor_para_size equal the GPUs/NPUs number
export CUDA_VISIBLE_DEVICES=xx

# 昆仑芯 XPU 可使用 CUDA_VISIBLE_DEVICES 或 XPU_VISIBLE_DEVICES 控制卡数，两者任选其一设置
# export XPU_VISIBLE_DEVICES=0

# launch server
python serving_server.py \
    --config_file ${GIT_PROJECT_REPO_ROOT}/examples/ksana_llm2-7b.yaml \
    --port 8080

#KsanaLLM 正在支持 OpenAI API 协议，目前已经支持了主要的/v1/chat/completions API
# 在启动服务时可以添加对应的参数以支持工具调用解析和推理内容解析能力
# 工具解析：
--enable-auto-tool-choice     --tool-call-parser deepseek_v3  \
# 推理内容解析:
--reasoning-parser  deepseek_r1 \
#应用特定的 chat-template
--chat-template openaiapi/chat_templates/tool_chat_template_deepseekr1.jinja
```

基于one shot对话的推理测试 

```bash
# open another session
cd ${GIT_PROJECT_REPO_ROOT}/python
python serving_generate_client.py --port 8080
```

forward推理测试（单轮推理，无采样）

```bash
python serving_forward_client.py --port 8080
```

##### 同时启动 HTTP 和 gRPC

编译时启用 `-DWITH_GRPC_ENDPOINT=ON`。HTTP 使用 `--port`，原生 `ksana.engine.KsanaEngine` gRPC 服务使用 `--grpc-port`（也可写作 `--grpc_port`）。

构建包含 gRPC 的 wheel 时，在 `CMAKE_ARGS` 中设置 `-DWITH_GRPC_ENDPOINT=ON`。离线构建还需用
`-DKSANA_GRPC_SOURCE_DIR=/path/to/grpc` 指向包含子模块的 gRPC 源码。使用 `-DWITH_GRPC_ENDPOINT=ON -DWITH_TESTING=ON`
配置 CMake 后，可通过 `cmake --build <build> --target grpc_server_test` 和
`ctest --test-dir <build> -R '^grpc_server_test$' --output-on-failure` 运行 gRPC 服务测试。

```bash
python python/serving_server.py --config_file /path/to/ksana_llm.yaml --port 8080 --grpc-port 21064
```

gRPC 默认监听 `127.0.0.1`，使用明文且没有客户端认证。远程 Router 需要通过 `--grpc-host` 或
`setting.grpc_endpoint.host` 显式指定监听地址，并通过网络策略只允许受信任的 Router 或 sidecar 访问。

##### 上报 KV 缓存事件与负载

使用 `--cache-event-dir /dev/shm/ksana-events/<worker>` 开启本机 ZeroMQ IPC 上报，每个 Worker 使用独立目录，Agent 的 `--state-dir` 与其一致。需要启用事件驱动调度以及固定的 gRPC 端口。gRPC 监听通配地址时，通过 `--cache-event-request-host` 指定路由可访问的地址。这些选项也可在 YAML 的 `setting.cache_events` 中配置，字段为 `directory`、`request_host` 和 `ready_timeout_ms`（默认 30000）。

Worker 绑定 IPC 后继续 Warmup 和启动服务。Agent 可以稍后接入，从每个 Attention DP rank 的 PUB 收到探测后通过控制通道确认。`ready_timeout_ms` 内握手未完成时，Worker 记录告警并继续服务。有界队列保留握手前的增量，发生溢出时进入缓存恢复流程。Warmup 和请求期使用同一条增量链路。Engine 上报全注意力前缀的块关系与 token ID，并上报每个 rank 的请求数和缓存用量。包含 SWA 或线性注意力的混合布局只上报负载，启动日志会提示该模式。

消费端需支持 `clear_recovery`。发现序号缺口、队列溢出或 Agent 重连时，先向 Router 确认已屏蔽此 Worker，再请求 Worker 排空并清理前缀缓存。收到每个 rank 的 `AllBlocksCleared` 后，Agent 才能接续增量并重新注册。失败后 Worker 以非零状态退出，由进程管理器拉起。

#### 4.2 分布式执行

分布式执行依赖以下环境变量：
WORLD_SIZE:  结点个数，即推理进程个数，可以同机，也可以跨机。如果未定义或者值为1，则不是分布式模式
NODE_RANK:   当前结点的rank，从0开始，0为master结点
MASTER_HOST: 推理集群master结点的IP地址
MASTER_PORT: 推理集群master管理端口


下面以IP1和IP2，master节点部署在IP1，监听端口为port_1，演示双机执行的命令
```bash
# 在IP1上执行
export WORLD_SIZE=2
export NODE_RANK=0
export MASTER_HOST=IP1
export MASTER_PORT=port_1

python serving_server.py \
    --config_file ${GIT_PROJECT_REPO_ROOT}/examples/ksana_llm2-7b.yaml \
    --port 8080


# 在IP2上执行
export WORLD_SIZE=2
export NODE_RANK=1
export MASTER_HOST=IP1
export MASTER_PORT=port_1

python serving_server.py \
    --config_file ${GIT_PROJECT_REPO_ROOT}/examples/ksana_llm2-7b.yaml \
    --port 8080
```

备注：默认走NCCL通信，如果要强制走TCP通信，可以增加下面环境变量：
export USE_TCP_DATA_CHANNEL=1

#### 4.3 H20执行DeepSeek模型示例

**建议**：使用1.2中的内部英伟达镜像

##### 4.3.1 NVIDIA H20 编译

```bash
cmake -DSM=90a -DCMAKE_BUILD_TYPE=Release ..  && make -j

cd ${GIT_PROJECT_REPO_ROOT}/python
ln -s ${GIT_PROJECT_REPO_ROOT}/build/lib .
```

##### 4.3.2 双机16卡H20执行（以[DeepSeek-R1-0528模型](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528)为例）
并行策略：节点间使用流水线并行，节点内使用张量并行，以下为性能最优配置

1. IP1节点（master节点）执行：
```bash
# 将IP1节点设置为master节点
export WORLD_SIZE=2
export NODE_RANK=0
export MASTER_HOST=master_node_ip
export MASTER_PORT=master_node_port
# 最优环境变量配置
export ENABLE_COMPRESSED_KV=2
export SELECT_ALL_REDUCE_BY_SIZE=1
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
export USE_TCP_DATA_CHANNEL=1
export MASTER_OFFLOAD_LAYER_NUM=0
# 服务启动
python serving_server.py \
--config_file ${GIT_PROJECT_REPO_ROOT}/examples/deepseek_fp8_perf.yaml \
--port service_port
```

2. IP2节点（work节点）执行：
```bash
# 将IP2节点设置为work节点
export WORLD_SIZE=2
export NODE_RANK=1
export MASTER_HOST=master_node_ip
export MASTER_PORT=master_node_port
# 最优环境变量配置
export ENABLE_COMPRESSED_KV=2
export SELECT_ALL_REDUCE_BY_SIZE=1
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
export USE_TCP_DATA_CHANNEL=1
# 服务启动
python serving_server.py \
--config_file ${GIT_PROJECT_REPO_ROOT}/examples/deepseek_fp8_perf.yaml \
--port service_port
```
`max_pp_batch_num` 表示流水线内的 schedule plan 数量，不是 GPU `ModelInput` 数量。EDS 未填写时由实际 PP stage 数自动推导：默认是 `P`，启用 Executor build-ahead 后是 `P+1`；非 EDS 保持原有默认值 `1`。显式填写会覆盖对应的默认值。
旧的固定请求分桶通过 `pp_multibatch_wb_strategy.enable` 显式开启，不能与 Executor build-ahead 同时使用。
备注：当前版本的 multi-batch 节点间通信必须使用 TCP（`export USE_TCP_DATA_CHANNEL=1`），NCCL 支持将在后续版本提供。

3. 提升服务启动速度（可选）:

如果你觉得服务启动过慢，可以通过配置以下环境变量生成cache模型，这样在下一次服务启动的时候会加载cache模型，加快服务启动。
```bash
export ENABLE_MODEL_CACHE=1
export MODEL_CACHE_PATH=/xxx_cache_model_dir/
```
备注：生成cache模型和使用cache模型都需配置以上环境变量，且每个节点都需要配置。

##### 4.3.3 单机8卡H20执行DeepSeek-R1-0528-GPTQ-int4模型

```bash
# 最优环境变量配置
export ENABLE_COMPRESSED_KV=2
export SELECT_ALL_REDUCE_BY_SIZE=1
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
#（可选）进一步提升性能，略有精度损失
export W4AFP8_MOE_BACKEND=1
# 服务启动
python serving_server.py \
--config_file ${GIT_PROJECT_REPO_ROOT}/examples/deepseek_int4_perf.yaml \
--port service_port
```
备注：int4模型的服务启动也可以通过配置4.3.2中的生成cache模型的环境变量来加速

##### 4.3.4 性能压测（通用）
```bash
python ${GIT_PROJECT_REPO_ROOT}/benchmarks/benchmark_throughput.py \
--host master_node_ip \
--port service_port \
--prompt_num 512 \
--input_csv xxx_dataset.csv \
--stream \
--backend ksana \
--model_type deepseek_r1/deepseek_v3 \
--mode async \
--request_rate xx_qps \
--output_csv output_res.csv \
--perf_csv perf_res.csv
# request_rate可以控制请求发送的速率，默认为"inf"(同时发送所有请求)
```

#### 4.4  PD 分离模式启动方式

###### PD节点配置
在 examples/ksana_llm.yaml 的配置文件中 ```endpoint_type: python``` 之后加入下面内容：
- 注意```connector``` 和 ```endpoint_type``` 对齐
- 注意按照服务角色修改 ```group_role``` 为 ```decode``` 或 ```prefill```
- 注意，需要关闭 ```chunk prefill``` 也就是设置 (split_fuse_token_num: 0)


**decode配置参考**
```
# 关闭 chunk prefill 
split_fuse_token_num: 0
```

```
connector:
    backend: "v2"      # 标明是v2版本的pd分离
    group_role: decode # 角色为 decode 或 prefill
    cluster_name: dev_cluster # N个prefill 和 M个decode节点组成的cluster中 cluster_name要相同
    inference_addr: 127.0.0.1:8089  # 当前节点的inference地址
    redis_password: "XXXXXXX"       # Redis密码
    metadata_addr: "redis://127.0.0.1:6379" # Redis 地址
```

**Prefill配置参考**
```
# 关闭 chunk prefill 
split_fuse_token_num: 0
```

```
connector:
    backend: "v2"      # 标明是v2版本的pd分离
    group_role: prefill # 角色为 decode 或 prefill
    cluster_name: dev_cluster # N个prefill 和 M个decode节点组成的cluster中 cluster_name要相同
    inference_addr: 127.0.0.1:8090  # 当前节点的inference地址
    redis_password: "XXXXXXX"       # Redis密码
    metadata_addr: "redis://127.0.0.1:6379" # Redis 地址
```

###### 节点启动命令
- 注意: 不同的节点角色指向上面配置好的配置文件
- 注意: 单节点启动多个角色时需要配置不同的 Mooncake rpc 地址

** Decode 节点启动命令参考**
``` 
# 使用Mooncake Transfer Engine Next 版本
export MC_USE_TENT=1
# 同机器启动双角色节点需要为每个节点的Mooncake设置不同的 rpc 地址
export MC_TENT_CONF='{"rpc_server_hostname": "127.0.0.1", "rpc_server_port":17071}'
# 服务启动命令，注意指向不同角色的配置文件
python ../python/serving_server.py \
  --config_file ksana_llm_decode.yaml \
  --host 0.0.0.0 \
  --port 8089
```

** Prefill 节点启动命令参考**
``` 
# 使用Mooncake Transfer Engine Next 版本
export MC_USE_TENT=1
# 同机器启动双角色节点需要为每个节点的Mooncake设置不同的 rpc 地址
export MC_TENT_CONF='{"rpc_server_hostname": "127.0.0.1", "rpc_server_port":17072}'
# 服务启动命令，注意指向不同角色的配置文件
python ../python/serving_server.py \
  --config_file ksana_llm_prefill.yaml \
  --host 0.0.0.0 \
  --port 8090
```

### 5. 分发

```bash
cd ${GIT_PROJECT_REPO_ROOT}

# 打包 wheel
# 默认使用固定基版本 "0.0.0" 加上最新的短 git commit id 作为 PEP 440 local version
# （例如 0.0.0+g26efdb17），不依赖 git tag，因此打包机上过时的 tag 不会导致版本号错误。
# local version 不影响安装和依赖解析，但可以通过 `pip show ksana_llm` 看到具体 commit 号。
python setup.py bdist_wheel

# 与默认行为等价：固定基版本 + commit id（不使用 git tag）
python setup.py bdist_wheel --with-commit-id

# 只使用 git tag 版本号，不带 commit id（例如 v0.8.1.post3）
python setup.py bdist_wheel --with-tag

# 指定 CUDA 目标架构（默认为 80,86,89,90a）
python setup.py bdist_wheel --with-sm 90a,89

# 也可以带上其他 cmake 参数进行编译
export CMAKE_ARGS="
  -DWITH_CUDA=ON
  -DWITH_ACL=OFF
" && python setup.py bdist_wheel

# 安装 wheel
pip install dist/ksana_llm-0.1-*-linux_x86_64.whl

# check install success
pip show -f ksana_llm
python -c "import ksana_llm"
```

### 6. 可选

#### 6.1 模型权重映射

在支持新模型时，如果模型结构与已知模型（例如Llama）相同，只是权重名字不同，可以通过JSON文件来对权重做一个映射，从而能够较简单的支持新模型。想要获取更详细的信息，请参考: [Optional Weigth Map Guide](python/weight_map/README.md)。

#### 6.2 自定义插件

自定义插件可以做特殊预处理和后处理。使用时，你需要把`ksana_plugin.py`放在模型目录下。

你需要实现类`KsanaPlugin`，包含3个可选的方法：
`init_plugin(self, **kwargs)`, `preprocess(self, **kwargs)` and `postprocess(self, **kwargs)`。

- `init_plugin`会在插件初始化时被调用一次
- `preprocess`会在每条请求开始时被调用一次（如推理ViT）
- `postprocess`会在每条请求结束前被调用一次（如计算困惑度PPL）

更多细节见[示例](python/ksana_plugin/qwen_vl/ksana_plugin.py)。

#### 6.3 KV Cache缩放因子

打开FP8 E4M3 KV Cache量化时，为保证推理精度需要提供缩放因子。想要获取更详细的信息，请参考: [Optional KV Scale Guide](python/kv_scale_files/README.md)。

#### 7. 联系我们
##### 微信群
<img src=docs/img/webchat-github.jpg width="200px">
