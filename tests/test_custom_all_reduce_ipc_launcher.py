#!/usr/bin/env python3
# Copyright 2026 Tencent Inc. All rights reserved.
"""Exercise coordinator success, skip and cancellation without CUDA."""

import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

HERE = Path(__file__).absolute().parent
SPEC = importlib.util.spec_from_file_location("ipc_launcher", HERE / "custom_all_reduce_ipc_launcher.py")
LAUNCHER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAUNCHER)
GTEST_SKIPPED_OUTPUT = ("[  PASSED  ] 0 tests.\n"
                        "[  SKIPPED ] 1 test, listed below:\n"
                        "[  SKIPPED ] CustomAllReduceIpcTest.RankWorker\n")


class IpcLauncherTest(unittest.TestCase):
    def run_case(self, body, timeout=3):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "fake_worker.py"
            binary.write_text(f"#!{sys.executable}\n# Copyright 2026 Tencent Inc. All rights reserved.\n" +
                              "import json, os, pathlib, time\n" +
                              "rank = int(os.environ['KSANA_CUSTOM_ALL_REDUCE_TEST_RANK'])\n" +
                              "folder = pathlib.Path(os.environ['KSANA_CUSTOM_ALL_REDUCE_TEST_DIR'])\n" +
                              f"skipped_output = {GTEST_SKIPPED_OUTPUT!r}\n" +
                              textwrap.dedent(body))
            binary.chmod(0o755)
            env = dict(os.environ, GTEST_TOTAL_SHARDS="4", GTEST_SHARD_INDEX="3")
            code, result = LAUNCHER.run_workers(binary, root / "outputs", timeout, env)
            self.assertTrue((Path(result["run_dir"]) / "result.json").is_file())
            return code, result

    def test_success_requires_all_four_workers(self):
        code, result = self.run_case("""
            assert 'GTEST_TOTAL_SHARDS' not in os.environ
            assert 'GTEST_SHARD_INDEX' not in os.environ
            assert os.environ['GCOV_PREFIX'].endswith('rank' + str(rank))
            assert os.environ['KLLM_LOG_FILE'] == 'application_rank' + str(rank) + '.log'
            assert pathlib.Path.cwd() == folder
            print('[  PASSED  ] 1 test.', flush=True)
        """)
        self.assertEqual(code, 0)
        self.assertEqual(result["exit_codes"], [0, 0, 0, 0])

    def test_peer_exit_cancels_sleeping_workers(self):
        code, result = self.run_case("""
            if rank == 0:
                raise SystemExit(9)
            time.sleep(30)
        """)
        self.assertEqual(code, 1)
        self.assertLess(result["elapsed_seconds"], 5)
        self.assertNotIn(None, result["exit_codes"])

    def test_abort_file_cancels_before_failed_worker_can_exit(self):
        code, result = self.run_case("""
            if rank == 1:
                (folder / 'abort.1').write_text('assertion before CUDA cleanup')
            time.sleep(30)
        """)
        self.assertEqual(code, 1)
        self.assertIn("before exiting", result["error"])
        self.assertLess(result["elapsed_seconds"], 5)

    def test_timeout_terminates_all_workers(self):
        code, result = self.run_case("time.sleep(30)\n", timeout=0.2)
        self.assertEqual(code, 1)
        self.assertIn("timed out", result["error"])
        self.assertLess(result["elapsed_seconds"], 5)

    def test_skips_are_not_reported_as_passed(self):
        code, result = self.run_case("print(skipped_output)\n")
        self.assertEqual(code, LAUNCHER.SKIP_RETURN_CODE)
        self.assertTrue(result["skipped"])
        self.assertFalse(result["passed"])

    def test_missing_case_is_a_failure_even_with_zero_exit(self):
        code, result = self.run_case("print('[  PASSED  ] 0 tests.')\n")
        self.assertEqual(code, 1)
        self.assertFalse(result["passed"])

    def test_zero_tests_cancels_waiting_peers(self):
        code, result = self.run_case("""
            if rank == 0:
                print('[  PASSED  ] 0 tests.', flush=True)
            else:
                time.sleep(30)
        """)
        self.assertEqual(code, 1)
        self.assertIn("without running", result["error"])
        self.assertLess(result["elapsed_seconds"], 5)

    def test_partial_skip_is_visible_and_not_success(self):
        code, result = self.run_case("""
            print(skipped_output if rank == 2 else '[  PASSED  ] 1 test.')
        """)
        self.assertEqual(code, LAUNCHER.SKIP_RETURN_CODE)
        self.assertFalse(result["passed"])

    def test_hardware_skip_cancels_waiting_peers(self):
        code, result = self.run_case("""
            if rank == 0:
                print(skipped_output, flush=True)
            else:
                time.sleep(30)
        """)
        self.assertEqual(code, LAUNCHER.SKIP_RETURN_CODE)
        self.assertTrue(result["skipped"])
        self.assertIsNone(result["error"])
        self.assertEqual(result["exit_codes"][0], 0)
        self.assertTrue(all(code in (-signal.SIGTERM, -signal.SIGKILL) for code in result["exit_codes"][1:]))
        self.assertLess(result["elapsed_seconds"], 5)

    def test_visible_mask_is_respected(self):
        self.assertEqual(LAUNCHER.visible_devices({"CUDA_VISIBLE_DEVICES": "0,1"}), 2)
        self.assertEqual(LAUNCHER.visible_devices({"CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b,GPU-c,GPU-d"}), 4)
        self.assertEqual(LAUNCHER.visible_devices({"CUDA_VISIBLE_DEVICES": "-1"}), 0)
        self.assertEqual(LAUNCHER.visible_devices({"CUDA_VISIBLE_DEVICES": ""}), 0)

    def test_sigterm_reaps_owned_worker_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "sleeping_worker.py"
            binary.write_text(f"#!{sys.executable}\n# Copyright 2026 Tencent Inc. All rights reserved.\n" +
                              "import os, pathlib, time\n" +
                              "folder = pathlib.Path(os.environ['KSANA_CUSTOM_ALL_REDUCE_TEST_DIR'])\n" +
                              "rank = os.environ['KSANA_CUSTOM_ALL_REDUCE_TEST_RANK']\n" +
                              "(folder / ('pid.' + rank)).write_text(str(os.getpid()))\n" +
                              "time.sleep(30)\n")
            binary.chmod(0o755)
            output = root / "output"
            parent = subprocess.Popen([sys.executable, str(HERE / "custom_all_reduce_ipc_launcher.py"),
                                       "--binary", str(binary), "--output-dir", str(output)],
                                      env=dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3"),
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            worker_ids = []
            try:
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    files = list(output.glob("run_*/pid.*"))
                    if len(files) == 4 and all(p.read_text().isdigit() for p in files):
                        worker_ids = [int(p.read_text()) for p in files]
                        break
                    time.sleep(0.02)
                self.assertEqual(len(worker_ids), 4)
                parent.terminate()
                parent.communicate(timeout=5)
                self.assertEqual(parent.returncode, 130)
                for pid in worker_ids:
                    with self.assertRaises(ProcessLookupError):
                        os.kill(pid, 0)
            finally:
                if parent.poll() is None:
                    parent.kill()
                    parent.communicate()
                for pid in worker_ids:
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


if __name__ == "__main__":
    unittest.main()
