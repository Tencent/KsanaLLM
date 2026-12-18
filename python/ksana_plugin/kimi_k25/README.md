# Kimi K2.5 多模态插件验证

插件使用独立 MoonViT3d 视觉塔与 projector，保留 checkpoint 的权重名称并严格加载。
视觉加载器通过 safetensors 的 header 筛选 tensor，只读取 vision_tower 和 mm_projector，
同一个分片只打开一次。纯文本 checkpoint 缺视觉权重时，在导入插件和创建 CUDA 资源前退出；
损坏的权重索引会明确报错。

CPU 预处理允许请求并行；GPU worker 使用自己的独立 CUDA stream 串行执行、合批编码，
并通过每个请求自己的 future 和输出缓冲区返回结果。缓存计数由短锁保护，缓存仍使用主线的
LRU 和 clone 隔离。插件保留初始化后的 free_cache，不冻结进程对象或修改 GC 阈值。

## 不依赖 checkpoint 的回归

在仓库根目录执行，使用环境中匹配的 PyTorch、transformers 和 safetensors：

```bash
PYTHONPATH="$PWD/python" python3 -m pytest -q -rs python/tests/multimodal -m 'not kimi_checkpoint'
```

这组测试覆盖小型混合权重分片加载、严格参数检查、eager 序列隔离、完整小尺寸 tower 合批与
逐媒体计算一致、真实插件预处理的并发请求和计数、缓存数据隔离与淘汰、GC 和纯文本初始化。
GPU worker 测试在无设备时显示跳过原因。图片只支持 max_pixels，视频采样沿用 checkpoint 默认值；
不支持的 resize/fps/nframes 等控制会在媒体读取前被拒绝。

## 真实 checkpoint 对拍

下面命令用于 148 的 ethan_klx 容器、P800（PyTorch cuda 接口）和 Kimi-K2.6-w4a8 checkpoint。
使用空闲设备，避免占用已有服务的设备。专用参数要求 checkpoint 的配置、参考 Python 和
safetensors 存在，缺失时测试直接失败，避免全部跳过后被误认为通过。

```bash
export KSANA_KIMI_K25_CHECKPOINT=/data1/models/Kimi-K2.6-w4a8
export XPU_VISIBLE_DEVICES=4
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PYTHONPATH="$PWD/python" python3 -m pytest -q -rs \
  python/tests/multimodal/test_kimi_k25_moonvit_parity.py --require-kimi-checkpoint
```

CPU 单媒体（含两帧视频）对拍使用 atol=rtol=1e-4；生产 bf16 FA2 单图、多图和视频对拍使用
atol=rtol=1e-2。参考 checkpoint 的 eager 将布尔 mask 加到分数上，导致跨图混合；这里修正为
负无穷屏蔽跨图位置，因此 CPU 多媒体以合批等于逐媒体计算为验收依据。
权重名和形状对照、真实 checkpoint 严格加载也必须通过。

这些测试覆盖 Python 多模态实现与请求写回边界，完整语言模型服务的图文生成质量及端到端
延迟还需要使用服务验证。本 MR 不启动或重启已有模型服务。
