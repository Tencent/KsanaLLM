#!/usr/bin/env python3
"""Unit tests for tools/model_perf. Run: python3 -m unittest test_model_perf.py"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from lib import (  # noqa: E402
    build_serving_cmd,
    capture_stat_range_effective,
    collect_rank_sqlites,
    count_executed_stat_ranges,
    expected_nsys_ranges,
    first_yaml_value,
    input_tokens_path,
    load_model_perf_config,
    profile_tool_of,
    require_nsys_output_dir,
    result_json_path,
    serving_env,
    snapshot_path,
    validate_executor_nsys_dir,
    validate_kernel_pid_count,
    validate_model_perf_artifacts,
)
from tokens import generate_tokens, request_seed  # noqa: E402


class TestTokens(unittest.TestCase):
    def test_gold_vectors(self):
        self.assertEqual(
            generate_tokens(8, 42, 32000),
            [27432, 18348, 13059, 14016, 15556, 30134, 26840, 28334],
        )
        self.assertEqual(generate_tokens(8, 0, 8), [7, 1, 0, 5, 4, 7, 4, 7])
        self.assertEqual(generate_tokens(4, 42 ^ 10000, 1000), [57, 242, 646, 236])

    def test_request_seed_formula(self):
        self.assertEqual(request_seed(42, 0, 1, 0), 42 ^ 10000)


class TestConfig(unittest.TestCase):
    def test_missing_batch_config_fails(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "mp.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"profile_tool": "none"}, f)
            with self.assertRaises(ValueError):
                load_model_perf_config(path)

    def test_illegal_profile_tool_fails(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "mp.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"batch_config": "b.json", "profile_tool": "perfetto"}, f)
            with self.assertRaises(ValueError):
                load_model_perf_config(path)

    def test_none_ignores_capture_stat_range(self):
        cfg = {
            "batch_config": "b.json",
            "profile_tool": "none",
            "capture_stat_range": True,
        }
        self.assertEqual(profile_tool_of(cfg), "none")
        self.assertFalse(capture_stat_range_effective(cfg))

    def test_nsys_requires_output_dir(self):
        with self.assertRaises(ValueError):
            require_nsys_output_dir({"profile_tool": "nsys"}, "")

    def test_relative_output_file_joins_output_dir(self):
        cfg = {"output_file": "model_perf_result.json"}
        self.assertEqual(
            result_json_path(cfg, "/tmp/mp_out"),
            "/tmp/mp_out/model_perf_result.json",
        )
        self.assertEqual(
            result_json_path({"output_file": "/abs/out.json"}, "/tmp/mp_out"),
            "/abs/out.json",
        )
        self.assertEqual(
            snapshot_path(cfg, "/tmp/mp_out"),
            "/tmp/mp_out/model_perf_config.json",
        )
        self.assertEqual(
            input_tokens_path(cfg, "/tmp/mp_out"),
            "/tmp/mp_out/input_tokens.json",
        )


class TestSkipRanges(unittest.TestCase):
    def test_count_executed_stat_ranges_skips_oversize_and_zero_stat(self):
        cfg = {
            "batches": [
                {
                    "batch_id": "too_big",
                    "stat_rounds": 3,
                    "dp_batches": [
                        {
                            "dp_id": 0,
                            "requests": [
                                {"query_token_num": 100, "req_num": 2, "input_token_len": 1}
                            ],
                        }
                    ],
                },
                {
                    "batch_id": "warmup_only",
                    "warmup_rounds": 2,
                    "stat_rounds": 0,
                    "dp_batches": [
                        {
                            "dp_id": 0,
                            "requests": [
                                {"query_token_num": 8, "req_num": 1, "input_token_len": 1}
                            ],
                        }
                    ],
                },
                {
                    "batch_id": "ok",
                    "stat_rounds": 2,
                    "dp_batches": [
                        {
                            "dp_id": 0,
                            "requests": [
                                {"query_token_num": 8, "req_num": 1, "input_token_len": 1}
                            ],
                        }
                    ],
                },
            ]
        }
        self.assertEqual(count_executed_stat_ranges(cfg, max_step_tokens=100), 1)
        two = {"batches": cfg["batches"][:2]}
        self.assertEqual(count_executed_stat_ranges(two, max_step_tokens=100), 0)
        mp = {"profile_tool": "nsys", "capture_stat_range": True}
        self.assertEqual(expected_nsys_ranges(mp, cfg, 100), 1)
        mp_single = {"profile_tool": "nsys", "capture_stat_range": False}
        self.assertEqual(expected_nsys_ranges(mp_single, cfg, 100), 1)
        self.assertIsNone(expected_nsys_ranges({"profile_tool": "none"}, cfg, 100))


class TestServingCmd(unittest.TestCase):
    def test_standard_cli_flags(self):
        cmd = build_serving_cmd(
            "/repo/python/serving_server.py",
            "/repo/runtime.yaml",
            "/repo/model_perf_config.json",
            "/tmp/mp_out",
        )
        self.assertEqual(cmd[1], "/repo/python/serving_server.py")
        self.assertIn("--config_file", cmd)
        self.assertIn("--model-perf-config", cmd)
        self.assertIn("--model-perf-output-dir", cmd)
        self.assertNotIn("--enable-model-perf", cmd)

    def test_json_only_omits_output_dir_flag(self):
        cmd = build_serving_cmd(
            "/repo/python/serving_server.py",
            "/repo/runtime.yaml",
            "/repo/model_perf_config.json",
            "",
        )
        self.assertNotIn("--model-perf-output-dir", cmd)

    def test_serving_env_sets_dual_gate(self):
        with mock.patch.dict(
            os.environ,
            {
                "MODEL_PERF_CONFIG": "/legacy.json",
                "KSANA_NSYS_EXECUTOR_DIR": "/stale",
                "KSANA_MODEL_PERF_CAPTURE_STAT": "1",
            },
            clear=False,
        ):
            env_none = serving_env("none", "/tmp/out")
            self.assertEqual(env_none["ENABLE_MODEL_PERF"], "1")
            self.assertNotIn("MODEL_PERF_CONFIG", env_none)
            self.assertNotIn("KSANA_NSYS_EXECUTOR_DIR", env_none)
            self.assertNotIn("ENABLE_PROFILE_EVENT", env_none)
            env_nsys = serving_env("nsys", "/tmp/out")
            self.assertEqual(env_nsys["ENABLE_PROFILE_EVENT"], "1")
            self.assertEqual(env_nsys["ENABLE_MODEL_PERF"], "1")
            self.assertNotIn("KSANA_NSYS_EXECUTOR_DIR", env_nsys)


class TestNsysArtifacts(unittest.TestCase):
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

    def test_repeat_range_sqlite_names(self):
        with tempfile.TemporaryDirectory() as td:
            for rank in range(2):
                for rng in (1, 2):
                    path = os.path.join(td, "rank%d.%d.sqlite" % (rank, rng))
                    conn = sqlite3.connect(path)
                    conn.execute(
                        "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (globalPid INTEGER)"
                    )
                    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1)")
                    conn.commit()
                    conn.close()
            paths = validate_executor_nsys_dir(td, executor_count=2, expected_ranges=2)
            self.assertEqual(len(paths), 4)

    def test_snapshot_and_result_required(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "batch_config": "b.json",
                "profile_tool": "none",
                "output_file": "model_perf_result.json",
            }
            with self.assertRaises(FileNotFoundError):
                validate_model_perf_artifacts(cfg, td)
            with open(os.path.join(td, "model_perf_config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            with open(os.path.join(td, "model_perf_result.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model_perf_config_path": os.path.join(td, "model_perf_config.json"),
                        "timing_mode": "sync",
                        "skipped_batches": [],
                        "batches": [],
                    },
                    f,
                )
            with open(os.path.join(td, "input_tokens.json"), "w", encoding="utf-8") as f:
                json.dump({"batches": []}, f)
            validate_model_perf_artifacts(cfg, td, require_nsys=False)


class TestDemo(unittest.TestCase):
    def test_demo_configs_match_spec(self):
        cases = (
            ("dsv2_lite_tp2", 4096, 2, 2),
            ("dsv4_flash_tp4", 98304, 4, 1),
        )
        for name, max_step, tp, ranges in cases:
            demo = os.path.join(HERE, "demo", name)
            with open(os.path.join(demo, "model_perf_config.json"), encoding="utf-8") as f:
                none = json.load(f)
            with open(os.path.join(demo, "model_perf_config_nsys.json"), encoding="utf-8") as f:
                nsys = json.load(f)
            with open(os.path.join(demo, "batch_config.json"), encoding="utf-8") as f:
                batch = json.load(f)
            self.assertEqual(none["profile_tool"], "none")
            self.assertTrue(none["sync_ops"])
            self.assertFalse(capture_stat_range_effective(none))
            self.assertEqual(nsys["profile_tool"], "nsys")
            self.assertFalse(nsys["sync_ops"])
            self.assertTrue(capture_stat_range_effective(nsys))
            self.assertEqual(expected_nsys_ranges(nsys, batch, max_step), ranges)
            yaml_path = os.path.join(demo, "runtime.yaml")
            with open(yaml_path, encoding="utf-8") as f:
                self.assertIn("scheduler_type: 1", f.read())
            self.assertEqual(int(first_yaml_value(yaml_path, "tensor_para_size")), tp)


class TestExecutorNsysWrap(unittest.TestCase):
    def test_nsys_argv_repeat_and_stop(self):
        wrap_path = os.path.join(
            os.path.dirname(os.path.dirname(HERE)),
            "python",
            "ksana_llm",
            "nsys_executor_wrap.py",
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
        stop_cmd = wrap.build_executor_nsys_argv(
            "/tmp/nsys",
            3,
            "/usr/bin/python3",
            "/repo/python/serving_server.py",
            "/tmp/rank3.pkl",
            capture_range_end="stop",
        )
        self.assertIn("--capture-range-end=stop", stop_cmd)
        engine_args = type(
            "Args",
            (),
            {
                "model_perf_config": "/tmp/model_perf.json",
                "model_perf_output_dir": "/tmp/nsys-parent",
                "model_perf_profile_tool": "nsys",
                "model_perf_capture_stat_range": False,
            },
        )()
        self.assertEqual(wrap.model_perf_capture_end(engine_args), "stop")
        none_args = type(
            "Args",
            (),
            {
                "model_perf_config": "/tmp/model_perf.json",
                "model_perf_output_dir": "/tmp/nsys-parent",
                "model_perf_profile_tool": "none",
                "model_perf_capture_stat_range": True,
            },
        )()
        with mock.patch.dict(
            os.environ, {"KSANA_NSYS_EXECUTOR_DIR": "/tmp/stale-nsys"}, clear=False
        ), mock.patch.object(wrap.os, "execvpe") as execvpe:
            wrap.maybe_reexec_executor_under_nsys(
                0, none_args, 0, "/repo/python/serving_server.py"
            )
            execvpe.assert_not_called()
        nsys_args = type(
            "Args",
            (),
            {
                "model_perf_config": "/tmp/model_perf.json",
                "model_perf_output_dir": "/tmp/nsys-parent",
                "model_perf_profile_tool": "nsys",
                "model_perf_capture_stat_range": True,
            },
        )()
        with tempfile.TemporaryDirectory() as td:
            nsys_args.model_perf_output_dir = td
            with mock.patch.dict(
                os.environ, {"ENABLE_MODEL_PERF": "1"}, clear=False
            ), mock.patch.object(wrap.shutil, "which", return_value="/usr/bin/nsys"), mock.patch.object(
                wrap.pickle, "dump"
            ), mock.patch.object(wrap.os, "execvpe") as execvpe:
                wrap.maybe_reexec_executor_under_nsys(
                    0, nsys_args, 0, "/repo/python/serving_server.py", python_exe="/usr/bin/python3"
                )
                execvpe.assert_called_once()
                child_env = execvpe.call_args[0][2]
                self.assertEqual(child_env["ENABLE_MODEL_PERF"], "1")
                self.assertEqual(child_env["KSANA_NSYS_WRAPPED"], "1")

    def test_finalize_nsys_targets_and_reports(self):
        wrap_path = os.path.join(
            os.path.dirname(os.path.dirname(HERE)),
            "python",
            "ksana_llm",
            "nsys_executor_wrap.py",
        )
        import importlib.util

        spec = importlib.util.spec_from_file_location("nsys_executor_wrap_finalize", wrap_path)
        wrap = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wrap)

        proc = mock.Mock(pid=123, exitcode=143)
        proc.is_alive.return_value = False
        ctx = mock.Mock(processes=[proc])
        with tempfile.TemporaryDirectory() as td:
            report = os.path.join(td, "rank0.sqlite")
            with open(report, "wb"):
                pass
            with mock.patch.object(
                wrap, "iter_nsys_entry_pids", return_value=[456]
            ), mock.patch.object(wrap.os, "kill") as kill:
                self.assertEqual(
                    wrap.finalize_nsys_executors(td, [ctx], 1),
                    [report],
                )
                kill.assert_called_once_with(456, wrap.signal.SIGTERM)
                proc.join.assert_called_once()
            bad = mock.Mock(pid=124, exitcode=1)
            bad.is_alive.return_value = False
            with mock.patch.object(
                wrap, "iter_nsys_entry_pids", return_value=[]
            ), self.assertRaises(RuntimeError):
                wrap.finalize_nsys_executors(td, [mock.Mock(processes=[bad])], 1)


class TestEngineCliHelper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util

        module_path = os.path.join(
            os.path.dirname(os.path.dirname(HERE)),
            "python",
            "ksana_llm",
            "model_perf_args.py",
        )
        spec = importlib.util.spec_from_file_location("model_perf_args", module_path)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_dual_gate_requires_env_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            config_path = os.path.join(td, "model_perf.json")
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "batch_config": "batch.json",
                        "profile_tool": "none",
                        "capture_stat_range": True,
                    },
                    f,
                )
            with open(os.path.join(td, "batch.json"), "w", encoding="utf-8") as f:
                json.dump({"batches": [{"batch_id": "b0"}]}, f)
            inactive = (None, None, "none", False)
            with mock.patch("sys.stderr"):
                self.assertEqual(
                    self.module.resolve_model_perf_args(config_path, td, {}),
                    inactive,
                )
            self.assertEqual(
                self.module.resolve_model_perf_args(
                    None,
                    td,
                    {
                        "ENABLE_MODEL_PERF": "1",
                        "MODEL_PERF_CONFIG": config_path,
                    },
                ),
                inactive,
            )
            output_dir = os.path.join(td, "output")
            resolved = self.module.resolve_model_perf_args(
                config_path,
                output_dir,
                {
                    "ENABLE_MODEL_PERF": "1",
                    "MODEL_PERF_CONFIG": "/legacy/ignored.json",
                },
            )
            self.assertEqual(resolved[0], os.path.abspath(config_path))
            self.assertEqual(resolved[1], os.path.realpath(output_dir))
            self.assertEqual(resolved[2:], ("none", False))

            with self.assertRaisesRegex(ValueError, "config_dir must not"):
                self.module.resolve_model_perf_args(config_path, td, {"ENABLE_MODEL_PERF": "1"})

            nested_config_dir = os.path.join(td, "nested_config")
            os.makedirs(nested_config_dir)
            nested_config = os.path.join(nested_config_dir, "model_perf.json")
            with open(nested_config, "w", encoding="utf-8") as f:
                json.dump({"batch_config": "batch.json"}, f)
            with open(os.path.join(nested_config_dir, "batch.json"), "w", encoding="utf-8") as f:
                json.dump({"batches": [{"batch_id": "b0"}]}, f)
            with self.assertRaisesRegex(ValueError, "config_dir must not"):
                self.module.resolve_model_perf_args(nested_config, td, {"ENABLE_MODEL_PERF": "1"})

            allowed_output = os.path.join(td, "allowed_output")
            resolved_nested = self.module.resolve_model_perf_args(
                config_path, allowed_output, {"ENABLE_MODEL_PERF": "1"}
            )
            self.assertEqual(resolved_nested[1], os.path.realpath(allowed_output))

            import io
            from contextlib import redirect_stderr

            buf = io.StringIO()
            with redirect_stderr(buf):
                ignored = self.module.resolve_model_perf_args(config_path, td, {})
            self.assertEqual(ignored, inactive)
            self.assertIn("ENABLE_MODEL_PERF is not 1", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
