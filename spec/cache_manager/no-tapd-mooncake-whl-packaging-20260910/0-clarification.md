---
spec_version: "1"
spec_type: change
status: draft
subdomain: cache_manager
work_type: feature
---

# 全局 cache Mooncake 二进制随 whl 打包

### A. 工作类型（work_type）

`feature`

### B. 目标（goal）

本目录为相对目标分支新增的需求目录，用于满足 MR spec 检查（新增 `0-clarification.md` + `4-reviews/` 至少一个已跟踪文件）。不保证完整澄清质量。

cmake/make 默认 mock Store；`setup.py bdist_wheel` 打开 `USE_MOONCAKE_REAL_STORE`。`ENABLE_PD_V2_MOONCAKE` 仅 CUDA。whl 把 master/client 打进 `ksana_llm/bin`，serving 优先用包内路径。
