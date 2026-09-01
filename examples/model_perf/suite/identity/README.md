# suite/identity

每 batch 的 `WorkloadIdentity`（git_commit、runtime yaml、batch_id、token_seed、请求形状、`timing_mode`）由 `tools/perf_agent/orchestrate.py` / `emit_nsys_job.py` 写到 run 目录的 `identity.yaml`。

本目录不提交实测 identity（会随 git/模型路径变化）。默认 `token_seed` 仍为 42，与 `model_perf_config.json` 一致。

Join ModelPerf JSON 与 nsys 时复制同一张卡；禁止把默认同步 ModelPerf 与 nsys overlap 混在同一趟。
