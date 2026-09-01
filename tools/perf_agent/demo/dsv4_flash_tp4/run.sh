#!/usr/bin/env bash
# T08 DeepSeek V4 Flash TP4 PP1：Run M（ModelPerf sync）/ Run N（nsys + unsync）。
# 必须在仓库 build/ 下执行（python/ksana_llm 从 ./lib 加载 libtorch_serving）。
set -euo pipefail

DEMO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$DEMO/../../../.." && pwd)"
BUILD="${KSANA_BUILD_DIR:-$REPO/build}"
RUNS="${KSANA_PERF_RUNS:-$REPO/runs/t08_dsv4_flash_tp4}"
CFG="$DEMO/runtime.yaml"
BATCH="$DEMO/batch_config.json"
SERVING="$REPO/python/serving_server.py"
MAX_STEP=98304
TP=4
BATCH_ID=prefill_2req_dp0

cmd="${1:-}"
if [[ "$cmd" != "run-m" && "$cmd" != "run-n" && "$cmd" != "dry-run" ]]; then
  echo "usage: $0 {run-m|run-n|dry-run}" >&2
  exit 2
fi

if [[ ! -d "$BUILD/lib" ]]; then
  echo "error: $BUILD/lib not found; set KSANA_BUILD_DIR or compile first" >&2
  exit 1
fi

mkdir -p "$RUNS/run-m" "$RUNS/run-n"

write_mp_cfg() {
  local dest="$1" sync_ops="$2" out_json="$3"
  python3 - "$dest" "$sync_ops" "$out_json" "$BATCH" <<'PY'
import json, sys
dest, sync_ops, out_json, batch = sys.argv[1:]
payload = {
    "output_file": out_json,
    "output_level": "detail",
    "metrics_granularity": "batch",
    "token_seed": 42,
    "sync_ops": sync_ops == "true",
    "capture_stat_range": sync_ops != "true",
    "batch_config": batch,
}
with open(dest, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
PY
}

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$BUILD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$BUILD"

GIT="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || true)"
ORCH=(python3 "$REPO/tools/perf_agent/orchestrate.py")

if [[ "$cmd" == "dry-run" ]]; then
  write_mp_cfg "$RUNS/run-m/model_perf_config.json" true "$RUNS/run-m/model_perf_result.json"
  "${ORCH[@]}" run-m --dry-run --run-dir "$RUNS/run-m" --config-file "$CFG" \
    --batch-config "$BATCH" --model-perf-config "$RUNS/run-m/model_perf_config.json" \
    --max-step-tokens "$MAX_STEP" --serving-server "$SERVING" --git-commit "$GIT"
  write_mp_cfg "$RUNS/run-n/model_perf_config.json" false "$RUNS/run-n/model_perf_result.json"
  "${ORCH[@]}" run-n --dry-run --run-dir "$RUNS/run-n" --config-file "$CFG" \
    --batch-config "$BATCH" --model-perf-config "$RUNS/run-n/model_perf_config.json" \
    --max-step-tokens "$MAX_STEP" --serving-server "$SERVING" --git-commit "$GIT" \
    --batch-id "$BATCH_ID" --enable-model-perf --executor-count "$TP"
  echo "dry-run ok CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  exit 0
fi

if [[ "$cmd" == "run-m" ]]; then
  unset ENABLE_PROFILE_EVENT || true
  write_mp_cfg "$RUNS/run-m/model_perf_config.json" true "$RUNS/run-m/model_perf_result.json"
  exec "${ORCH[@]}" run-m --run-dir "$RUNS/run-m" --config-file "$CFG" \
    --batch-config "$BATCH" --model-perf-config "$RUNS/run-m/model_perf_config.json" \
    --max-step-tokens "$MAX_STEP" --serving-server "$SERVING" --git-commit "$GIT"
fi

write_mp_cfg "$RUNS/run-n/model_perf_config.json" false "$RUNS/run-n/model_perf_result.json"
exec "${ORCH[@]}" run-n --run-dir "$RUNS/run-n" --config-file "$CFG" \
  --batch-config "$BATCH" --model-perf-config "$RUNS/run-n/model_perf_config.json" \
  --max-step-tokens "$MAX_STEP" --serving-server "$SERVING" --git-commit "$GIT" \
  --batch-id "$BATCH_ID" --enable-model-perf --executor-count "$TP" --require-sqlite
