#!/usr/bin/env python3
"""Unit tests for tools/perf_agent (T05–T07). Run: python3 -m unittest test_perf_agent.py"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from correlate_nvtx_cuda import check_alignment  # noqa: E402
from lib import (  # noqa: E402
    collect_rank_sqlites,
    validate_batches_max_step_tokens,
    validate_executor_nsys_dir,
    validate_kernel_pid_count,
)


def _sample_model_perf(attn=800.0, ffn=200.0, batch_id="prefill_2req_dp0"):
    return {
        "timing_mode": "sync",
        "batches": [
            {
                "batch_id": batch_id,
                "stat_summary": {
                    "round_count": 1,
                    "schedule_forward_interval_ns": {"mean": 10, "stddev": 0},
                    "forward_metrics": {
                        "main": {
                            "forward_time_ns": {"mean": 1000, "stddev": 0},
                            "ops": {
                                "attn": {"cumulative_time_ns": {"mean": attn, "stddev": 0}, "count": {"mean": 1}},
                                "ffn": {"cumulative_time_ns": {"mean": ffn, "stddev": 0}, "count": {"mean": 1}},
                            },
                        }
                    },
                }
            }
        ],
    }


class TestOrchestrateChecks(unittest.TestCase):
    def test_oversize_batch_fails(self):
        cfg = {
            "batches": [
                {
                    "batch_id": "too_big",
                    "dp_batches": [
                        {"dp_id": 0, "requests": [{"query_token_num": 100, "req_num": 2, "input_token_len": 1}]}
                    ],
                }
            ]
        }
        with self.assertRaises(ValueError):
            validate_batches_max_step_tokens(cfg, max_step_tokens=100)

    def test_kernel_pid_shortfall_fails(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "trace.sqlite")
            conn = sqlite3.connect(path)
            conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (globalPid INTEGER)")
            conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1)")
            conn.commit()
            conn.close()
            with self.assertRaises(ValueError):
                validate_kernel_pid_count(path, executor_count=2)

    def test_orchestrate_validate_batch_cli(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "batch_config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "batches": [
                            {
                                "batch_id": "too_big",
                                "dp_batches": [
                                    {
                                        "dp_id": 0,
                                        "requests": [
                                            {"query_token_num": 64, "req_num": 2, "input_token_len": 1}
                                        ],
                                    }
                                ],
                            }
                        ]
                    },
                    f,
                )
            rc = subprocess.call(
                [
                    sys.executable,
                    os.path.join(HERE, "orchestrate.py"),
                    "validate-batch",
                    "--batch-config",
                    cfg_path,
                    "--max-step-tokens",
                    "100",
                ]
            )
            self.assertNotEqual(rc, 0)


class TestExecutorNsys(unittest.TestCase):
    def test_nsys_argv_has_fork_export_and_rank_output(self):
        wrap_path = os.path.join(
            os.path.dirname(TOOLS), "python", "ksana_llm", "nsys_executor_wrap.py"
        )
        import importlib.util

        spec = importlib.util.spec_from_file_location("nsys_executor_wrap", wrap_path)
        wrap = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wrap)
        cmd = wrap.build_executor_nsys_argv(
            "/tmp/nsys", 3, "/usr/bin/python3", "/repo/python/serving_server.py", "/tmp/rank3.pkl"
        )
        self.assertIn("--trace-fork-before-exec=true", cmd)
        self.assertNotIn("--capture-range=cudaProfilerApi", cmd)
        self.assertNotIn("--capture-range-end=stop", cmd)
        self.assertFalse(wrap.capture_stat_range_enabled({}))
        self.assertTrue(wrap.capture_stat_range_enabled({"KSANA_MODEL_PERF_CAPTURE_STAT": "1"}))
        capture_cmd = wrap.build_executor_nsys_argv(
            "/tmp/nsys",
            3,
            "/usr/bin/python3",
            "/repo/python/serving_server.py",
            "/tmp/rank3.pkl",
            capture_stat_range=True,
        )
        self.assertIn("--capture-range=cudaProfilerApi", capture_cmd)
        self.assertIn("--capture-range-end=repeat", capture_cmd)
        self.assertNotIn("--capture-range-end=stop", capture_cmd)
        self.assertIn("--export=sqlite", cmd)
        self.assertIn("--wait=all", cmd)
        self.assertEqual(cmd[cmd.index("-o") + 1], "/tmp/nsys/rank3")
        self.assertIn(wrap.KSANA_EXECUTOR_ENTRY_FLAG, cmd)
        self.assertIsNone(wrap.consume_executor_entry_argv(["serving_server.py"]))
        self.assertEqual(
            wrap.consume_executor_entry_argv(
                ["serving_server.py", wrap.KSANA_EXECUTOR_ENTRY_FLAG, "/tmp/p.pkl"]
            ),
            "/tmp/p.pkl",
        )
        self.assertEqual(wrap.resolve_ipc_name({}, 4242), "ksana_llm_shm_4242")
        self.assertEqual(
            wrap.resolve_ipc_name({"KSANA_IPC_NAME": "custom_shm"}, 1), "custom_shm"
        )

    def test_missing_rank_sqlite_fails(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "rank0.sqlite")
            conn = sqlite3.connect(path)
            conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (globalPid INTEGER)")
            conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1)")
            conn.commit()
            conn.close()
            with self.assertRaises(FileNotFoundError):
                collect_rank_sqlites(td, executor_count=2, export_missing=False)

    def test_per_rank_kernel_pid_ok(self):
        with tempfile.TemporaryDirectory() as td:
            for i in range(2):
                path = os.path.join(td, "rank%d.sqlite" % i)
                conn = sqlite3.connect(path)
                conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (globalPid INTEGER)")
                conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?)", (i + 1,))
                conn.commit()
                conn.close()
            paths = validate_executor_nsys_dir(td, executor_count=2)
            self.assertEqual(len(paths), 2)

    def test_repeat_range_sqlite_names(self):
        with tempfile.TemporaryDirectory() as td:
            for rank in range(2):
                for rng in (1, 2):
                    path = os.path.join(td, "rank%d.%d.sqlite" % (rank, rng))
                    conn = sqlite3.connect(path)
                    conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (globalPid INTEGER)")
                    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1)")
                    conn.commit()
                    conn.close()
            paths = validate_executor_nsys_dir(td, executor_count=2, expected_ranges=2)
            self.assertEqual(len(paths), 4)

    def test_orchestrate_run_n_dry_run_sets_executor_nsys_dir(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "batch_config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "batches": [
                            {
                                "batch_id": "prefill_2req_dp0",
                                "dp_batches": [
                                    {
                                        "dp_id": 0,
                                        "requests": [
                                            {
                                                "query_token_num": 8,
                                                "req_num": 1,
                                                "input_token_len": 1,
                                            }
                                        ],
                                    }
                                ],
                            }
                        ]
                    },
                    f,
                )
            run_dir = os.path.join(td, "run-n")
            rc = subprocess.call(
                [
                    sys.executable,
                    os.path.join(HERE, "orchestrate.py"),
                    "run-n",
                    "--dry-run",
                    "--run-dir",
                    run_dir,
                    "--batch-config",
                    cfg_path,
                    "--max-step-tokens",
                    "100",
                    "--batch-id",
                    "prefill_2req_dp0",
                    "--executor-count",
                    "4",
                    "--serving-server",
                    "python/serving_server.py",
                ]
            )
            self.assertEqual(rc, 0)
            with open(os.path.join(run_dir, "env.json"), encoding="utf-8") as f:
                env = json.load(f)
            self.assertEqual(env["nsys_mode"], "per-executor")
            self.assertEqual(env["KSANA_NSYS_EXECUTOR_DIR"], os.path.join(run_dir, "nsys"))
            self.assertIsNone(env["KSANA_MODEL_PERF_CAPTURE_STAT"])
            self.assertEqual(env["ENABLE_PROFILE_EVENT"], "1")
            self.assertFalse(env["ENABLE_MODEL_PERF"])

            run_dir_mp = os.path.join(td, "run-n-mp")
            rc = subprocess.call(
                [
                    sys.executable,
                    os.path.join(HERE, "orchestrate.py"),
                    "run-n",
                    "--dry-run",
                    "--run-dir",
                    run_dir_mp,
                    "--batch-config",
                    cfg_path,
                    "--max-step-tokens",
                    "100",
                    "--batch-id",
                    "prefill_2req_dp0",
                    "--executor-count",
                    "4",
                    "--enable-model-perf",
                    "--serving-server",
                    "python/serving_server.py",
                ]
            )
            self.assertEqual(rc, 0)
            with open(os.path.join(run_dir_mp, "env.json"), encoding="utf-8") as f:
                env_mp = json.load(f)
            self.assertEqual(env_mp["KSANA_MODEL_PERF_CAPTURE_STAT"], "1")
            self.assertTrue(env_mp["ENABLE_MODEL_PERF"])


class TestAttribute(unittest.TestCase):
    def test_ranking_mismatch_fails(self):
        model_perf = _sample_model_perf(attn=800, ffn=200)
        nvtx = {
            "by_rank": {
                "1": {
                    "parent": "attn",
                    "children": {
                        "attn": {"count": 1, "total_us": 100.0},
                        "ffn": {"count": 1, "total_us": 900.0},
                    },
                    "kernels": {},
                }
            }
        }
        result = check_alignment(model_perf, "prefill_2req_dp0", nvtx)
        self.assertTrue(result["misaligned"])
        self.assertNotEqual(result["model_perf_ranking"], result["nvtx_ranking"])

    def test_ranking_match_ok(self):
        model_perf = _sample_model_perf(attn=800, ffn=200)
        nvtx = {
            "by_rank": {
                "1": {
                    "parent": "attn",
                    "children": {
                        "attn": {"count": 1, "total_us": 900.0},
                        "ffn": {"count": 1, "total_us": 100.0},
                    },
                    "kernels": {},
                }
            }
        }
        result = check_alignment(model_perf, "prefill_2req_dp0", nvtx)
        self.assertFalse(result["misaligned"])


class TestNvtxAnalyzerJson(unittest.TestCase):
    def test_json_out_exists(self):
        analyzer = os.path.join(TOOLS, "nvtx_analyzer.py")
        with tempfile.TemporaryDirectory() as td:
            sqlite_path = os.path.join(td, "mini.sqlite")
            conn = sqlite3.connect(sqlite_path)
            conn.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
            conn.execute("INSERT INTO StringIds VALUES (1, 'attn')")
            conn.execute("INSERT INTO StringIds VALUES (2, 'ffn')")
            conn.execute(
                "CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, globalTid INTEGER, textId INTEGER)"
            )
            # pid 1 packed in high bits: 1 << 24
            gtid = (1 << 24) | 7
            conn.execute(
                "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?)",
                (0, 2_000_000, gtid, 1),
            )
            conn.commit()
            conn.close()
            json_out = os.path.join(td, "out.json")
            rc = subprocess.call(
                [
                    sys.executable,
                    analyzer,
                    sqlite_path,
                    "--parent",
                    "attn",
                    "--cpu-time",
                    "--json-out",
                    json_out,
                    "--limit",
                    "10",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(json_out))
            with open(json_out, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.assertIn("by_rank", payload)
            self.assertTrue(payload["by_rank"])


if __name__ == "__main__":
    unittest.main()
