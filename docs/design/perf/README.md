# 性能优化设计文档

本目录存放 KsanaLLM 性能采集、剖析与自动化优化相关的设计文档。

| 文档 | 说明 |
| --- | --- |
| [model-perf-spec.md](./model-perf-spec.md) | **ModelPerf 功能契约**（框架无关）：输入 JSON、调度器必须完成的操作、结果 JSON；供 vLLM / SGLang 等对照实现 |

相关使用说明（非设计稿）：

- [`tools/model_perf/README.md`](../../../tools/model_perf/README.md) — ModelPerf 启动、demo 配置与 JSON 指标
- [`tools/nvtx_analyzer_readme.md`](../../../tools/nvtx_analyzer_readme.md) — nsys + NVTX 离线分析
- [`docs/ksana_env_guide.md`](../../ksana_env_guide.md) — `ENABLE_PROFILE_EVENT` / `ENABLE_MODEL_PERF` 等环境变量
