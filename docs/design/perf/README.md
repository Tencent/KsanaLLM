# 性能优化设计文档

本目录存放 KsanaLLM 性能采集、剖析与自动化优化相关的设计文档。

| 文档 | 说明 |
| --- | --- |
| [perf-opt-agent.md](./perf-opt-agent.md) | **唯一设计方案**：ModelPerf 宏观 × nsys 根因关联、KDA 证据/知识 skill、engine / 多 executor 采集、六层 Agent 能力与落地阶段 |

相关使用说明（非设计稿）：

- [`examples/model_perf/README.md`](../../../examples/model_perf/README.md) — ModelPerfBackend 配置与 JSON 指标
- [`tools/nvtx_analyzer_readme.md`](../../../tools/nvtx_analyzer_readme.md) — nsys + NVTX 离线分析
- [`docs/ksana_env_guide.md`](../../ksana_env_guide.md) — `ENABLE_PROFILE_EVENT` / `ENABLE_MODEL_PERF` 等环境变量
