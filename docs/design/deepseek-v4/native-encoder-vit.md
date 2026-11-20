# DeepSeek-V4.1 Native Encoder 架构与 ViT 优化设计方案

> 多模态输出、缓存和所有权统一由纯 C++ EmbeddingStore 管理。

## 1. 背景与适用范围

图像解码、网格规划与视觉编码需要不同的计算资源。本实现把 CPU 图像准备和 GPU 视觉模型分到独立进程，由 C++ 客户端负责协议通信，由 EmbeddingStore 统一拥有输出内存和视觉结果缓存。LLM 调用端保留读取图片、规划占位 Token 和提交请求；异步路径将准备与结果等待放到工作线程，编码成功后才提交 LLM 推理。

### 1.1 职责边界与兼容策略

- **C++ 与 Python 职责解耦**：
  - C++ 核心层位于 [`csrc/multimodal/`](../../../csrc/multimodal/)。`embedding_store.h/.cpp` 管理共享内存、空闲区间、缓存和所有权；编码客户端处理持久连接与协议；TENT 适配条件编译。
  - [`InferenceService`](../../../csrc/service/inference_service.h) 持有 EmbeddingStore；同机 Executor 仅持有映射缓存，不单独分配 embedding 池。Python 通过同目录的绑定调用 C++ 实现。
  - Python 层（[`python/ksana_encoder/`](../../../python/ksana_encoder/)、[`python/ksana_plugin/deepseek_v41/`](../../../python/ksana_plugin/deepseek_v41/)）保留模型权重加载、并行编排与图像几何切分规则。
- **旧版插件服务兼容**：
  - 原 `EncoderServer` 实现完整迁移至 [`python/ksana_encoder/plugin_server.py`](../../../python/ksana_encoder/plugin_server.py)，保留旧通信协议与业务逻辑不变。
  - 当 YAML 未选择 `encoder_client: native`，且没有传入 `--config-json` 时，入口启动旧插件服务。
- **模型专用性约束**：
  - 当前 C++ ViT 算子固定适配 DeepSeek-V4.1 视觉编码结构（`vision_dim=1024`、`mlp_dim=2816`、`16 heads × 64`、`patch_size=14`、`downsample=3`、`text_hidden=5120`），并非通用全模型 ViT 后端。

---

## 2. 架构与职责划分

`ksana_llm.ksana_plugin` 在选中 native 时创建 `EncoderRuntime`，将预处理委派给调用端；纯文本请求沿用原输入。视觉编码失败会终止当前推理请求，只有成功结果才进入 LLM 引擎。

```mermaid
flowchart TB
  EncoderServer["EncoderServer：图像准备与 GPU 编码"]
  Client["C++ EncoderClient：持久连接与完成事件"]
  EmbeddingStore["C++ EmbeddingStore：共享内存、缓存、数据所有权"]
  InferenceService["C++ InferenceService"]
  Plugin["Python 插件：模型处理与 C++ 绑定调用"]
  Executor["Executor：本进程映射、CUDA 注册、直接 H2D"]
  InferenceService -->|"持有"| EmbeddingStore
  EncoderServer -->|"共享内存直接写入"| EmbeddingStore
  EncoderServer -->|"ZeroMQ TCP 数据帧 / 可选 TENT"| Client
  Client -->|"写入完成后发布引用"| EmbeddingStore
  Plugin -->|"put / get"| EmbeddingStore
  EmbeddingStore -->|"调度只传描述"| Executor
```

### 2.1 请求处理与线程模型

1. **LLM 调用端（[`python/ksana_encoder/caller.py`](../../../python/ksana_encoder/caller.py)）**：
   - 使用有界 CPU 线程池读取原图字节、计算 SHA256、解析图像头以规划网格与占位 Token（含内容相关的多模态 Prefix Cache 占位符）。
   - 正在准备的请求数与准备阶段图像字节总量均受配置上限保护，限制调用端并发准备的内存需求；这些上限不代表整个服务的总内存预算。
2. **C++ 客户端与 PyBind 层（[`csrc/multimodal/native_encoder_binding.cpp`](../../../csrc/multimodal/native_encoder_binding.cpp)、[`csrc/multimodal/encoder_client.cpp`](../../../csrc/multimodal/encoder_client.cpp)）**：
   - `libtorch_serving.NativeEncoderClient` 承接 Python 请求，`EncoderClient` 独立 I/O 线程通过 MessagePack/ZeroMQ 与协调进程通信。
   - Python 的 `NativeEncoderRequest.wait()` 释放 GIL 等待结果；提交时已创建新的 `KsanaPythonInput`，等待成功后只向这个输入应用一次结果。原输入的 embedding 不被复制或修改。
3. **CPU 协调进程（[`python/ksana_encoder/service.py`](../../../python/ksana_encoder/service.py)）**：
   - 仅由单个 I/O 线程修改会话与调度状态；有界 CPU 图像预处理完成后通过 `queue + pipe` 事件通知唤醒 I/O 线程。
   - 协议先在 `service.py` 入口解析和校验：无效消息直接拒绝该条请求，不中断全局服务；执行期内部异常走原有故障处理。
4. **负载感知调度（[`python/ksana_encoder/scheduler.py`](../../../python/ksana_encoder/scheduler.py)）**：
   - 从已就绪（ready）图像的有限 FIFO 窗口中按序分批，保证最老图像优先调度。
   - 按单图 Patch 数 $N$ 的代价 $N \times (N+1)$ 估算注意力计算负载，在空闲 DP 副本之间分配图像。这是相对工作量估计，不是测量出的毫秒耗时。
   - `max_batch_patches` 作为批处理调优软阈值：超长单图仍允许单独成批发送，不作为准入拒绝条件。
5. **GPU Worker 与算子四层下沉（[`python/ksana_encoder/worker.py`](../../../python/ksana_encoder/worker.py)）**：
   - 模型图片处理规则位于 [`encoder_adapter.py`](../../../python/ksana_plugin/deepseek_v41/encoder_adapter.py)，native 路径的 GPU 视觉模型权重由 Worker 进程持有；CPU 协调服务只加载模型配置和图片处理规则。
   - 算子调用路径：[`vision_backend.py`](../../../python/ksana_plugin/deepseek_v41/vision_backend.py) $\rightarrow$ [`csrc/multimodal/vision_op.cpp`](../../../csrc/multimodal/vision_op.cpp)（校验 CUDA、对象类型、dtype、shape、contiguous、同设备、内存重叠与索引范围，借用 PyTorch 当前 CUDA stream 与 cuBLAS handle）$\rightarrow$ [`csrc/multimodal/vision_kernel_wrapper.cpp`](../../../csrc/multimodal/vision_kernel_wrapper.cpp)（纯裸指针算子封装，不负责 Python/Torch 对象）$\rightarrow$ [`3rdparty/LLM_kernels/csrc/kernels/nvidia/vision/`](../../../3rdparty/LLM_kernels/csrc/kernels/nvidia/vision/)。

---

## 3. 请求流转与 EmbeddingStore

### 3.1 一份数据与使用权

EmbeddingStore 用一份共享内存池管理逐媒体输出。编码前预留空间，实际写入完成后发布结果；缓存索引和请求持有同一 allocation，不再复制缓存数据。容量通过 `setting.multimodal.cache_size_gb` 配置，默认 1.0，单位 GB（1024³ 字节），支持小数。空间不足先淘汰无使用者的缓存对象，再等待请求释放；批量编码一次预留整批逐媒体区域，不因保留一张图片占用整批数据。

`setting.multimodal.enable_cache` 默认开启；关闭缓存仍保留共享传输和在途请求所有权。DeepSeek、Kimi 插件通过 `acquire(keys, shapes)` 一次取得缓存命中及未命中输出的预留区域，完成写入后再 `put` 发布缓存。

旧 `model_spec.plugin_model` / `multimodal_embedding_cache` 下的独立缓存容量与开关配置已统一迁移至 `setting.multimodal.{cache_size_gb, enable_cache}`。当在途请求锁定的内存暂满时，`acquire` / `WaitAllocate` 会阻塞等待前序请求释放背压；单请求字节数超过池总容量则立即失败返回，不会无限挂起。

插件的 `put/get` 结果为平铺字典，字段支持 Tensor、Tensor 列表和标量元数据；Tensor 列表用于 Qwen3 的 `deepstack_features`。缓存保存 C++ Tensor 所有者，`__zmq_frames__` 仅由输入字典持有，不进入缓存。

启用 native Encoder 或成功加载多模态插件时，服务初始化通过现有 `LoadModelRequest` 向本机 Executor 下发区域描述。各 Executor 在自己的模型加载完成后映射并注册整个 EmbeddingStore，由已有 `MappingCache` 保留到退出；所有 Executor 完成后服务才继续启动。注册失败沿用模型加载错误响应中止启动。未启用多模态时不提前建立或注册共享段。非 `tent` 路径在全部本机消费者完成映射后立即摘除 `/dev/shm` 目录项，运行期遭遇 `SIGKILL` 时由内核随最后一个映射退出自动释放 tmpfs 页；创建期持有独立 `flock` 句柄并在每次创建前扫描回收无主遗留段，兜底启动窗口强杀与 `tent` 保留场景。

调度描述反序列化时建立 Tensor 映射，新请求进入 Executor 队列前确认 CUDA 注册，覆盖未在启动时登记的输入。后续调度增量沿用已有 Tensor，每步 forward 不再查找或注册 EmbeddingStore。

Tensor 复制与视图传播外部所有者。Python 获得的 Torch Tensor 也保留 C++ 所有者，缓存返回值按只读约定使用。请求结束和执行完成机制负责保持异步复制期间的引用，第一版保守保留到请求结束，覆盖分段 prefill、重算和取消。取消和远端写入完成行为沿用已有机制。

native 正常同机路径保留编码输出 D2H 和模型输入 H2D，缓存和调度均传引用。旧插件的 CPU 结果可复制一次到 EmbeddingStore；已经属于 EmbeddingStore 的 Torch 视图进入 Engine 时直接包装，不再次复制。辅助多模态 Tensor 保留各自类型和形状，元数据与 Tensor 数据分开表示。

DeepSeek 插件在缓存前组装最终 embedding，与 native 的输出阶段一致。Kimi 以逐媒体视图交付，避免为了交付结果先拼接再切分。请求的 token 位置属于请求绑定，不保存在缓存对象中。

旧 `HostMemoryPool` 和两套独立 embedding 缓存已经移除，普通主机 Tensor 使用已有 `HostAlloc/HostFree`，保持原有复用周期。EmbeddingStore 与 Mooncake Store 完全独立。

### 3.2 输出传输

| 传输 | 写入方式 | 后续读取 |
| :--- | :--- | :--- |
| 共享内存 | 同机默认 `shmem`；EncoderServer 映射 EmbeddingStore 的区域，NVIDIA 异步 D2H 写入，昆仑通过 Torch 同步复制写入 | 各 Executor 在本进程映射（NVIDIA 同时执行 CUDA 注册），直接 H2D |
| ZeroMQ TCP | 外部服务默认 `zmq`；复用持久连接，发送元数据与原始 Tensor 帧，接收端落入 EmbeddingStore | 与共享内存路径相同 |
| TENT | 显式配置 `tent` 并启用编译开关，写入目标主机的 EmbeddingStore（昆仑当前仅支持同机 `shmem`） | 与共享内存路径相同 |

常规 ZeroMQ 接收接口内部有从消息缓冲到目标区域的一次复制，不将该路径标为接收零拷贝。跨机数据落在目标 InferenceService 的本地 EmbeddingStore，不额外启动接收服务。多模态前缀缓存的 token 身份与 embedding 数据缓存是不同用途，保留现有 token 身份机制。

图像网格决定最终 token 数。DeepSeek 下采样后网格为高 H、宽 W 时，最终输出行数为 `H * (W + 1) + 2`，包含首尾和逐行换行向量。输入长度沿用 OpenAI 接口的上下文预校验与 C++ LLM admission 的最终校验；Native Encoder 负责图片规划与特征编码，不读取引擎输入上限配置。

---

## 4. DeepSeek-V4.1 ViT 算子优化与并行策略

### 4.1 D/T/C 三维并行策略
NVIDIA 编码器支持数据并行（DP，$D$）、张量并行（TP，$T$）与序列/上下文并行（CP，$C$）。昆仑当前支持 DP，要求 $T=C=1$；这仅约束视觉 Encoder，LLM 使用独立的 TP/EP 配置。

- **拓扑与形状约束**：
  - 总 GPU 数必须满足 $\text{GPUs} = D \times T \times C$ 且设备不重复；若显式指定 $D$，必须与总卡数计算结果吻合。
  - 当前版本限制 **$T$ 与 $C$ 不能同时大于 1**。
  - 并行组大小必须能整除注意力头数（16），TP 切分后的局部 MLP 维度（$2816 / T$）必须满足 8 对齐。
- **并行执行细节**：
  - **DP**：副本之间独立消费图像批次；`T=C=1` 时每个副本在单卡上持有完整视觉模型，启用 TP 或 CP 时由副本内的进程组协作。
  - **TP**：对 `wqkv`、`w1` 按列切分，对 `wo`、`w2` 按行切分；行切分层的局部结果以 FP32 执行 GEMM 与 `all_reduce` 后转回 BF16。
  - **CP（Ulysses）**：沿序列维分片，通过 QKV `all_to_all` 转为头并行后执行 FlashAttention-3，再经反向交换与最终 `all_gather` 还原；为对齐分片而补齐的尾行（Padding Rows）不进入 Attention。
  - **最终输出**：组内 `rank 0` 负责执行末尾 Aligner 与最终视觉 Span 组装回写。[`vision_parallel.py`](../../../python/ksana_plugin/deepseek_v41/vision_parallel.py) 与 [`vision_context.py`](../../../python/ksana_plugin/deepseek_v41/vision_context.py) 仅为兼容旧导入路径的重导出模块，真实实现均位于 [`vision_backend.py`](../../../python/ksana_plugin/deepseek_v41/vision_backend.py)。

### 4.2 ViT 算子优化与数值精度约束

| 阶段 / 算子模块 | 实现位置 | 优化设计与工程原因 | 数值一致性与边界约束 |
| :--- | :--- | :--- | :--- |
| **图像解码（RGBDecoder）** | [`model.py`](../../../python/ksana_encoder/model.py) | 可选 OpenCV 快速解码，强制设置库线程数为 1 以防与 CPU 线程池叠加导致过度并发；先用 Pillow 解析图像头检查格式与模式 | 默认关闭，示例配置开启（`enable_fast_image_decode: true`）；常见 JPEG/PNG 解码失败自动回退 Pillow，保留模型原 Pillow Resize 规则 |
| **像素打包与归一化（Pixels）** | [`pixels.cu`](../../../3rdparty/LLM_kernels/csrc/kernels/nvidia/vision/pixels.cu) | 输入 `uint8` RGB 在锁页 Host 内存紧凑打包并执行非阻塞 H2D；GPU 算子单次完成归一化与 $14 \times 14$ Patch 转换，减少 CPU FP32 张量构造与上传体积 | 对全部 256 种（$0 \sim 255$）像素值严格保持原路径 BF16 最终舍入结果 |
| **多图变长打包（Varlen FA3）** | [`vision_backend.py`](../../../python/ksana_plugin/deepseek_v41/vision_backend.py) | 多图 Packed Patch 紧凑拼接，由 FlashAttention-3 `cu_seqlens` 隔离每张图序列边界，避免按最大长度做统一 Padding | 每张图的 `patch_embed` GEMM 仍保持单图原始形状执行，以维持 BF16 矩阵乘累加舍入一致 |
| **融合 RMSNorm** | [`pointwise.cu`](../../../3rdparty/LLM_kernels/csrc/kernels/nvidia/vision/pointwise.cu) | 融合归一化算子，减少显存读写带宽开销 | BF16 输入，FP32 权重与中间运算，$\epsilon = 10^{-6}$ |
| **QKV 拆分 + 2D RoPE 融合** | [`pointwise.cu`](../../../3rdparty/LLM_kernels/csrc/kernels/nvidia/vision/pointwise.cu) | 融合 QKV 拆分与二维旋转位置编码；由 `vision_backend.py` 按网格尺寸缓存最近 16 份 RoPE 表 | 仅旋转 Q 与 K，V 不旋转 |
| **SwiGLU 激活融合** | [`pointwise.cu`](../../../3rdparty/LLM_kernels/csrc/kernels/nvidia/vision/pointwise.cu) | 融合门控激活函数，避免单独分配和写出中间激活张量 | `SiLU` 激活结果与逐元素乘法结果**分别保留一次 BF16 舍入**，严格对齐参考实现 |
| **下采样与 Span 组装** | [`vision_backend.py`](../../../python/ksana_plugin/deepseek_v41/vision_backend.py) | 先将网格补齐到 3 的倍数，再做 $3 \times 3$ Unfold 与 Aligner 投影，拼接 `image_start`、`image_newline`、`image_end` 生成最终视觉 Span | 保持原 Token 顺序与 BF16 精度 |

---

### 4.3 昆仑视觉后端与共卡执行

`encoder_adapter.py` 使用公共平台检测选择 `vision_backend_kunlun.py`。两种后端共享图片规划、checkpoint 加载、ViT/Aligner 模型、输出 Span 组装和服务调度；设备执行入口分别适配。原 NVIDIA 后端依赖仅在 `ENABLE_CUDA` 下导出的 `vision_kernels` 和 `flash_attn_3._C`，昆仑构建不能直接使用这些绑定。

| 阶段 | 昆仑实现 | 约束与设计理由 |
|---|---|---|
| 像素准备 | uint8 RGB 紧凑上传，int32 索引查询 256 项 BF16 归一化表，再 reshape/permute 成 patch | 查表保持参考实现逐步 FP32 运算后的 BF16 像素舍入；不改变图片规划、分辨率或 token 数 |
| 注意力 | 单图使用昆仑 `flash_attn_func`，多图使用 `flash_attn_varlen_func` 与独立序列边界 | 现有 SDPA 在昆仑走展开完整矩阵的 math 路径，长图临时显存开销高；多图保留逐图 patch embedding GEMM，后续线性层合批 |
| 二维 RoPE | SDK `rotary_embedding` 成对旋转 Q/K；最多缓存 16 组单图或多图网格表 | FP32 h/w cos/sin 按 patch 顺序拼表，NeoX 半维旋转；SDK 原地写入前将 Q/K 转为连续布局，V 保持原值 |
| RMSNorm/SwiGLU | SDK 融合算子；native 模型的 norm 权重转 BF16；SwiGLU 设置 `turn=True` | 与激活使用相同 dtype，门控来自输入前半段；CPU/NVIDIA 保留原计算。融合归约和中间舍入会产生数值变化，按任务答案验收 |
| 下采样 | 公共 Aligner 的 reshape/permute 路径 | 昆仑未实现 `F.unfold`，等价表达保持 `(channel, kh, kw)` 排列 |
| 输出 | Torch 同步 D2H 写入同机 SHM | 复制成功后才能发送完成消息和归还输出区间；避免通过 ctypes 调用系统 NVIDIA libcudart |

每张卡持有完整 BF16 ViT，由 DP 副本分别处理图片。当前昆仑计算循环尚未接入权重切分、行投影归约或 Ulysses 序列交换，启动校验明确拒绝 T/C>1。未来接入时可复用 `shard_vision` 与 `UlyssesSequence`，并验证局部 head 数、Python 通信和流顺序；当前限制来自实现范围，不能据此判断硬件能力。

视觉调度复用现有 FIFO 窗口、图片负载估算和空闲副本选择。昆仑示例采用 DP8 与单图批次；副本在物理计算及输出写入完成后恢复空闲，请求取消沿用原处理方式。

Worker 在模型加载前导入 `ksana_llm`，复用服务的昆仑运行库初始化顺序。协调进程在导入 Torch 前清空 CUDA/XPU 可见设备，Worker 同时设置两种设备环境变量。自有协调进程通过独立 session 启动，关闭时先完成客户端协议和物理写入，再停止子进程；父进程退出监督仍保留。

### 4.4 多模态生成停顿与 LLM SWA replay

ViT Encoder 与 LLM 的 SWA encoder replay 是不同组件。后者用于 prefill 缓存维护：`enable_swa_encoder_replay` 与 `enable_decoder_swa_bounded_replay` 配套启用，在 KV 源层之后减少后半段层的全量 prefill 计算，并重建请求私有 SWA 缓存。该路径涉及近似计算，应同时检查 OCR、表格、长图及多图答案。

长 prefill 与 decode 混批会让多个生成请求共同等待；短答案只有几十个 token，几次长停顿即可抬高按请求求均值的 TPOT。昆仑示例开启已有 replay，并将 `max_batch_size` 从128改为16；保留单请求分块8192和整步预算12288。单独降低并发会增加 TTFT，单独缩小分块未改善完整服务表现，因此这两个参数不作为独立的通用加速结论。DeepSeek-V4.1 自动启用 blocked KV，该模型实际解析后保留整步12288预算。

## 5. 配置、进程隔离与启动

### 5.1 进程隔离与冷启动保护
由于 Wheel 包仍将 `ksana_encoder` 置于 `ksana_llm` 父包内，以 `python -m` 启动会先执行父包初始化并加载 PyTorch/CUDA。入口与进程启动按以下方式处理：

1. **标准库轻量入口**：[`python/ksana_encoder/encoder_server.py`](../../../python/ksana_encoder/encoder_server.py) 模块顶层仅依赖标准库；仅当匹配 `encoder_client: native` 或 `--config-json` 时才导入 `service.py`，其余路径导入 `plugin_server.py`。
2. **独立脚本 + 快照下发**：[`config.py`](../../../python/ksana_encoder/config.py) 的 `EncoderConfig.command()` 使用独立 `encoder_server.py` 脚本路径加 `--config-json` 快照，由调用端 `subprocess.Popen` 创建干净的协调子进程。
3. **Execve 自我重执行**：仅当以 `__main__` 运行 Native CLI 且检测到 `torch` 已加载时，通过 `os.execve` 以独立脚本重新执行，保留 PID 和父进程监督；作为库函数调用时不替换宿主进程，也不靠在 `run()` 中清空设备环境变量来修复已初始化的 CUDA。`service.run(config)` 作为 CPU 子进程入口，会清空可见 GPU 设备环境变量并注册信号处理。

### 5.2 配置规则与构建开关

| 配置项 / 构建宏 | 规则说明与唯一示例值（[`examples/ksana_llm_deepseek_v41_native.yaml`](../../../examples/ksana_llm_deepseek_v41_native.yaml)） | 校验与互斥约束 |
| :--- | :--- | :--- |
| **配置固定与覆盖** | `EncoderConfig` 固定有效配置，Native CLI 调用 `parse_service_config`；普通 CLI 显式传参覆盖 YAML；示例使用唯一 Native 配置 | `--config-json` 快照不能与其他 CLI 配置混用；未知 YAML 字段忽略，非法并行度在启动前报错 |
| **GPU 设备解析序** | 依次读取：`--gpus` $\rightarrow$ `encoder_gpu` $\rightarrow$ `ENCODER_GPU` $\rightarrow$ `KSANA_ENCODER_VISIBLE_DEVICES` $\rightarrow$ `CUDA_VISIBLE_DEVICES` | 示例选用 8 卡并与 LLM 共享（`encoder_gpu: 0,1,2,3,4,5,6,7`、同样的 `llm_gpu` 列表），并行度 `D8/T1/C1` |
| **服务与批处理参数** | 示例配置 `output_transport: shmem`、`cpu_workers: 8`、`max_batch_images: 8`、`max_batch_patches: 32768`、`enable_fast_image_decode: true` | `endpoint` 与 `host`/`port` 互斥；示例中 `model_dir` 为待替换路径，`log_dir` 为 `./logs/cxxlog` |
| **`WITH_ENCODER_TENT`** | 默认 `OFF`；显式 `ON` 才编译 [`encoder_tent_wrapper.cpp`](../../../csrc/multimodal/encoder_tent_wrapper.cpp) 的 TENT 实现 | 关闭后仍支持共享内存及 ZeroMQ TCP 多机输出；Mooncake Store 的编译配置独立 |

### 5.3 最小使用命令

昆仑使用 `examples/ksana_llm_deepseek_v41_kunlun_native.yaml`，填写 `model_dir` 后按同一服务入口启动。示例默认 LLM TP8/EP8、ViT DP8/T1/C1、`shmem`，真实使用四卡时同时调整两套并行度和设备列表。构建使用 `WITH_KUNLUN=ON`、`WITH_CUDA=OFF`；确认环境提供 `torch_xmlir`、昆仑 FlashAttention 与所用 SDK 融合算子。昆仑 Worker 通过 CUDA 兼容 Torch 接口访问设备，但仍需同步设置 `XPU_VISIBLE_DEVICES` 与 `CUDA_VISIBLE_DEVICES`。
从仓库根目录启动（源码开发需设置 `PYTHONPATH` 包含 `python` 与 `build/lib`，Wheel 部署无需同布局路径；启动前先按实际设备与模型路径调整 YAML）：

```bash
export PYTHONPATH=$PWD/python:$PWD/build/lib:$PYTHONPATH

# 1. 启动 LLM 服务并自动拉起自有 Native Encoder 子进程
python python/serving_server.py \
  --config_file examples/ksana_llm_deepseek_v41_native.yaml \
  --host 0.0.0.0 --port 12233

# 2. 同机独立启动 Native Encoder 服务，与上面的自有服务方式二选一。
# LLM 的 encoder 配置需增加 encoder_url: ["tcp://127.0.0.1:24680"]；保留 output_transport: shmem。
python python/ksana_encoder/encoder_server.py \
  --config_file examples/ksana_llm_deepseek_v41_native.yaml \
  --host 127.0.0.1 --port 24680
```

---

## 6. 验证结论与已知限制

此前包含 HOST 免复制实现的昆仑同权重对照：P800 96 GiB，物理4–7卡，LLM TP4/EP4、ViT DP4/T1/C1；同一31025权重、图片字节和500条输入，2.35QPS、thinking关闭、max_new_tokens4096、top_k1、context131072。每轮新服务冷启动，轮内自然缓存复用保留；双方均499成功，row197因共同上下文上限被拒绝。下面的 Ksana 原配置也包含 HOST 免复制实现，因此这组结果反映 replay、视觉融合与并发配置的组合效果。

| 配置 | Avg TPOT ms | Avg TTFT s | 输出 token/s |
|---|---:|---:|---:|
| Ksana 原配置 | 173.96 | 2.390 | 361.42 |
| replay、视觉融合、并发128 | 33.26 | 0.598 | 378.57 |
| replay、视觉融合、并发16，冷启动1 | 31.60 | 0.664 | 381.90 |
| replay、视觉融合、并发16，冷启动2 | 31.06 | 0.645 | 378.44 |
| XSGLang 同权重四卡 | 37.69 | 2.381 | 367.27 |

TPOT 按每请求 `(最后有效输出时间−首个有效输出时间)/(completion_tokens−1)` 求均值。优化输出 token 总数增加约6%，Avg TPOT下降约82%；P95为110.88/98.57ms，仍高于 XSGLang 的89.26ms。八卡优化效果未复测，原始数据、逐请求输出、配置和复算脚本保存在 KSAN-600 附件，实验过程不进入服务代码。

在 KSAN-600 阶段性验收中，曾保留公共 Tensor 和 EncoderClient 的旧复制基线（缓存保存独立副本、PyBind 将视觉特征复制到新建 HOST Tensor）做对照；现已随 EmbeddingStore 重构统一收敛至共享内存免复制路径，NVIDIA 与昆仑均在 Engine 与同机 Executor 间传递 `EmbeddingReference` 共享视图（其余未验证共享 `mmap` 异步 H2D 的后端在 `SerializeTensor` 自动回退为 `HostAlloc` 字节流传输）。当时恢复复制后的相同四卡、权重和配置完整冷启动复测记录如下，500 条请求的 payload SHA256 与整理提交后的测试全部一致：

| 实现 | Avg TPOT ms | P95 TPOT ms | Avg TTFT s | 输出 token/s | 输出 token 总数 |
|---|---:|---:|---:|---:|---:|
| 整理提交后，包含 HOST 免复制 | 31.38 | 105.89 | 0.655 | 376.93 | 85720 |
| 恢复 HOST 复制，仍包含辅助接口与调度改动 | 33.12 | 116.17 | 0.680 | 372.28 | 81385 |
| 当前实现，恢复原输入检查与视觉调度 | 32.91 | 110.81 | 0.758 | 374.59 | 86251 |

恢复复制后的 Avg TPOT 比此前单轮增加5.5%，仍比原配置低81%、比 XSGLang 同权重四卡低12%。两轮生成长度不同，这次单轮差值不足以确定 HOST 免复制的独立收益。该轮499/500成功，唯一失败仍是 row197 的预期 HTTP400；OCR、表格、长图、多图固定答案8/8正确，另保留8条真实图片输出。取消后继续生成、坏图错误返回、Worker 退出识别及输出拒绝均通过。完整构建、Python CPU 516项、C++客户端20项、绑定5项、HOST Tensor13项及真实设备视觉5项测试通过；Pylint无告警，测试服务退出后自有端口关闭、后四卡显存归零。

当前实现同时恢复原视觉调度，移除额外输入长度检查及两个墙钟耗时字段。此前四卡测试的视觉并发上限为4，与 DP4 副本数相同，未实际减少并发；副本轮转没有独立性能结论。八卡限制视觉并发4的效果未复测。LLM 的 `max_batch_size=16` 与上述视觉调度独立，继续保留已验证的 replay 与批次配置。

删除辅助改动后，使用相同四卡、权重和配置完整冷启动复测：500 条请求的 payload SHA256 与恢复复制轮次全部一致，499/500成功，唯一失败仍为 row197 的预期 HTTP400。Avg TPOT 为32.91ms，固定图片答案8/8正确，取消、坏图、Worker 退出检查通过。重编后 Python CPU 501项、C++38项、真卡视觉5项测试通过；删除的15项 CPU 测试只覆盖已撤出的功能。Pylint无告警，自有服务端口关闭、后四卡显存归零。

三张同图片/同checkpoint的独立 ViT 对照显示编码耗时下降8%–17%，最终特征相对L2差异2.3%–3.4%。两轮固定OCR/表格/长图/多图答案16/16正确；原生CPU接口、真实设备像素与RoPE、多图边界、SHM回写与复制结果生命周期测试覆盖相关改动。正式测试不增加逐请求设备同步或过程日志；逐批耗时保留在已有 DEBUG 日志和协议指标中。昆仑 CUDA Event 可能返回0，已有事件指标无法反映该平台的真实设备耗时；实验使用的墙钟打点仅保留在结果附件。

### 6.1 单元与算子测试覆盖

- **Python 定向测试**：在 `7956bb1f` 提交上，入口拆分相关的 4 个测试文件（[`test_encoder_architecture.py`](../../../python/tests/test_encoder_architecture.py)、[`test_encoder_startup_compat.py`](../../../python/tests/test_encoder_startup_compat.py)、[`test_encoder_utils.py`](../../../python/tests/test_encoder_utils.py)、[`test_regressions.py`](../../../python/ksana_plugin/arc_hunyuan_video/tests/test_regressions.py)）共 159 项用例全部通过，且 Pylint / Flake8 检查通过。
- **C++ 测试套件用途**：[`encoder_client_test.cpp`](../../../csrc/multimodal/encoder_client_test.cpp) 覆盖客户端通信、缓存与输出池；[`native_encoder_binding_test.cpp`](../../../csrc/multimodal/native_encoder_binding_test.cpp) 覆盖 PyBind 绑定与生命周期；[`vision_op_test.cpp`](../../../csrc/multimodal/vision_op_test.cpp) 与 [`vision_test.cu`](../../../3rdparty/LLM_kernels/csrc/kernels/nvidia/vision/vision_test.cu) 覆盖 TorchOp 参数校验与 CUDA 算子数值一致性（这里记录测试用途，未在 `7956bb1f` 重复执行 C++ 测试）。
- **阶段耗时观测**：CPU 阶段使用单调时钟，GPU 阶段使用 CUDA Events，并用 NVTX 标记 `CPU prep`、`queue`、`pack`、`h2d`、`pixels`、`vit`、`assemble`、`output` 各阶段耗时。

定向测试可在源码环境复现：

```bash
python -m pytest --noconftest -q \
  python/tests/test_encoder_startup_compat.py \
  python/tests/test_encoder_architecture.py \
  python/tests/test_encoder_utils.py \
  python/ksana_plugin/arc_hunyuan_video/tests/test_regressions.py
```

### 6.2 已验证历史性能基线
在提交 `eae2a8a6a`、8 × H20 环境、模型 `DeepSeek-V4.1-Flash-1017`（`D8/T1/C1`、`enable_fast_image_decode=true`、`csv-default-off`）下，以 `2.35 req/s`、`seed=0` 每轮压测 `ksana_multimodal_avg6.6k_num500.csv` 中的 500 条请求（平均输入长度 `6787.552` tokens）：

- **成功率与延迟**：三轮压测共 `1500/1500` 请求全部成功；TTFT 分别为 `382.73 ms`、`378.50 ms`、`380.85 ms`；TPOT 分别为 `20.58 ms`、`19.65 ms`、`19.99 ms`（均值 `20.07 ms`），相对此前稳定基线 `20.53 ms` 无持续回退。
- **统计方式**：TPOT 按每请求 $(\text{latency} - \text{TTFT}) / (\text{completion\_tokens} - 1)$ 平均计算，反映完整服务表现而非纯 ViT 算子耗时；该基线非最新 `7956bb1f` 重跑结果，未做旧架构同机 A/B 对比，也不单独归因于特定 Kernel。

### 6.3 已知限制

1. **并发与传输开销**：`submit` 当前仍持有锁与 GIL；TENT 发送方等待 WRITE 完成时使用 `sleep(0)` 轮询；多模态启动时对整个 EmbeddingStore 映射进行 CUDA 注册，开销随容量变化。
2. **待补齐验证**：真实 Wheel 包端到端联调、昆仑 ViT TP/CP 与 TENT 传输。源码方式的昆仑 native 服务与 LLM TP4/TP8 共卡已验证。
