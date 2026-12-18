#!/usr/bin/env python3
# Copyright 2026 Tencent Inc.  All rights reserved.
"""Exercise tools/mock_router_agent.py Register, Report, Multimodal & Large-Input pool checks."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Dict, List, Optional

import msgpack
import zmq

ROOT = Path(__file__).resolve().parents[1]
MOCK_AGENT = ROOT / "tools" / "mock_router_agent.py"
MAGIC = b"KSA1"


class FakePublisher:
    def __init__(
        self,
        cache_dir: str,
        *,
        bad_load: bool = False,
        seq_gap: bool = False,
        emit_blocks: bool = True,
        bad_register: bool = False,
        missing_http_port: bool = False,
    ):
        self.cache_dir = cache_dir
        self.bad_load = bad_load
        self.seq_gap = seq_gap
        self.emit_blocks = emit_blocks
        self.bad_register = bad_register
        self.missing_http_port = missing_http_port
        self.ctx = zmq.Context()
        self.ctl = self.ctx.socket(zmq.ROUTER)
        self.ctl.setsockopt(zmq.LINGER, 0)
        self.ctl.bind(f"ipc://{cache_dir}/kv-0.ctl")
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.setsockopt(zmq.LINGER, 0)
        self.pub.bind(f"ipc://{cache_dir}/kv-0.pub")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self.epoch = 12345

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self.ctl.close(0)
        self.pub.close(0)
        self.ctx.term()

    def _send_pub(self, seq: int, events: list) -> None:
        batch = msgpack.packb([time.time(), events, 0, self.epoch], use_bin_type=True)
        self.pub.send_multipart([b"", seq.to_bytes(8, "big"), batch])

    def _serve(self) -> None:
        poller = zmq.Poller()
        poller.register(self.ctl, zmq.POLLIN)
        hello_sent = False
        while not self._stop.is_set():
            socks = dict(poller.poll(50))
            if self.ctl not in socks:
                continue
            frames = self.ctl.recv_multipart()
            ident, empty, magic, cmd_b, payload = frames
            assert empty == b"" and magic == MAGIC
            cmd = cmd_b.decode("utf-8")
            _body = msgpack.unpackb(payload, raw=False)
            if cmd == "attach":
                reply = msgpack.packb({"epoch": self.epoch}, use_bin_type=True)
                self.ctl.send_multipart([ident, b"", MAGIC, b"cache_attached", reply])
                if not hello_sent:
                    hello_sent = True
                    hello = {
                        "type": "PublisherHello",
                        "probe": 987654321,
                        "epoch": self.epoch,
                        "engine": "ksanallm",
                        "dp_size": 1,
                        "groups": [{"group_idx": 0, "kind": "full_attention", "block_size": 16}],
                        "capabilities": ["clear_recovery", "load"],
                        "serving_state": "ready",
                        "request_endpoint": "0.0.0.0:28080" if self.bad_register else "127.0.0.1:28080",
                        "http_port": 0 if (self.bad_register or self.missing_http_port) else 18080,
                        "model_id": "" if self.bad_register else "test-model",
                        "tokenizer_dir": "/tmp/tok",
                        "max_token_len": 2048,
                    }
                    time.sleep(0.05)
                    self._send_pub(0, [hello])
            elif cmd == "ready":
                reply = msgpack.packb({"ok": True}, use_bin_type=True)
                self.ctl.send_multipart([ident, b"", MAGIC, b"ready_ack", reply])
                time.sleep(0.05)
                load_ev = {
                    "type": "LoadRecord",
                    "total_blocks": 100,
                    "used_blocks": 10,
                    "free_blocks": 999 if self.bad_load else 90,
                    "running": 1,
                    "waiting": 0,
                    "block_tokens": 16,
                }
                events = [load_ev]
                if self.emit_blocks:
                    events.append(
                        {
                            "type": "BlockStored",
                            "block_hashes": [101, 102],
                            "parent_block_hash": None,
                            "token_ids": list(range(32)),
                            "block_size": 16,
                            "event_seq": 1,
                        }
                    )
                self._send_pub(1, events)
                if self.emit_blocks:
                    seq2 = 3 if self.seq_gap else 2
                    self._send_pub(
                        seq2,
                        [
                            {
                                "type": "BlockRemoved",
                                "block_hashes": [102],
                                "event_seq": 2,
                            },
                            {"type": "AllBlocksCleared"},
                        ],
                    )
            elif cmd == "ping":
                pong = {
                    "epoch": self.epoch,
                    "load": {
                        "total_blocks": 100,
                        "used_blocks": 0,
                        "free_blocks": 999 if self.bad_load else 100,
                        "running": 0,
                        "waiting": 0,
                        "block_tokens": 16,
                    },
                }
                self.ctl.send_multipart([ident, b"", MAGIC, b"cache_pong", msgpack.packb(pong, use_bin_type=True)])


class MockRouterAgentContractTest(unittest.TestCase):
    def _run_agent(
        self, cache_dir: str, out_json: Path, extra_args: List[str], extra_env: Optional[Dict[str, str]] = None
    ) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env.pop("KSANA_AGENT_ENABLE_MULTIMODAL", None)
        env.pop("KSANA_AGENT_ENABLE_LARGE_INPUT", None)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [
                sys.executable,
                str(MOCK_AGENT),
                "--cache-event-dir",
                cache_dir,
                "--ranks",
                "1",
                "--duration",
                "0.8",
                "--ping-interval",
                "0.2",
                "--output-json",
                str(out_json),
                *extra_args,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )

    def test_1_valid_register_and_report_pass_assertions(self):
        with tempfile.TemporaryDirectory() as tmp:
            pub = FakePublisher(tmp)
            pub.start()
            try:
                out = Path(tmp) / "summary.json"
                proc = self._run_agent(
                    tmp,
                    out,
                    [
                        "--assert-valid",
                        "--min-block-stored",
                        "1",
                        "--min-block-removed",
                        "1",
                        "--min-all-blocks-cleared",
                        "1",
                        "--min-load-records",
                        "1",
                        "--min-ping-pongs",
                        "1",
                        "--expect-engine",
                        "ksanallm",
                        "--expect-http-port",
                        "18080",
                        "--expect-request-endpoint",
                        "127.0.0.1:28080",
                        "--expect-model-id",
                        "test-model",
                    ],
                )
                self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
                summary = json.loads(out.read_text())
                self.assertTrue(summary["register"]["valid"])
                self.assertEqual(summary["register"]["resource_pools"], ["ordinary"])
                self.assertEqual(summary["report"]["seq_gaps"], 0)
                self.assertTrue(summary["report"]["all_load_invariants_valid"])
                self.assertGreaterEqual(summary["report"]["counts"]["block_stored"], 1)
                self.assertGreaterEqual(summary["report"]["counts"]["block_removed"], 1)
                self.assertGreaterEqual(summary["report"]["counts"]["all_blocks_cleared"], 1)
                self.assertGreaterEqual(summary["report"]["counts"]["load_records"], 1)
            finally:
                pub.stop()

    def test_2_invalid_register_descriptor_fails_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            pub = FakePublisher(tmp, bad_register=True)
            pub.start()
            try:
                out = Path(tmp) / "summary.json"
                proc = self._run_agent(tmp, out, ["--assert-register"])
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("non-routable request_endpoint", proc.stderr)
                self.assertIn("invalid http_port", proc.stderr)
                self.assertIn("missing non-empty model_id", proc.stderr)
            finally:
                pub.stop()

    def test_3_multimodal_pool_register_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            pub = FakePublisher(tmp)
            pub.start()
            try:
                out = Path(tmp) / "summary.json"
                proc = self._run_agent(
                    tmp,
                    out,
                    [
                        "--assert-register",
                        "--expect-http-port",
                        "18080",
                        "--expect-request-endpoint",
                        "127.0.0.1:28080",
                    ],
                    extra_env={"KSANA_AGENT_ENABLE_MULTIMODAL": "true"},
                )
                self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
                summary = json.loads(out.read_text())
                self.assertTrue(summary["register"]["enable_multimodal"])
                self.assertEqual(summary["register"]["resource_pools"], ["multimodal_http"])
            finally:
                pub.stop()

    def test_4_multimodal_pool_rejects_missing_http_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            pub = FakePublisher(tmp, missing_http_port=True)
            pub.start()
            try:
                out = Path(tmp) / "summary.json"
                proc = self._run_agent(
                    tmp,
                    out,
                    ["--assert-register"],
                    extra_env={"KSANA_AGENT_ENABLE_MULTIMODAL": "true"},
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("KSANA_AGENT_ENABLE_MULTIMODAL=true requires a valid http_port", proc.stderr)
            finally:
                pub.stop()

    def test_5_large_input_pool_register_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            pub = FakePublisher(tmp)
            pub.start()
            try:
                out = Path(tmp) / "summary.json"
                proc = self._run_agent(
                    tmp,
                    out,
                    [
                        "--assert-register",
                        "--expect-http-port",
                        "18080",
                        "--expect-request-endpoint",
                        "127.0.0.1:28080",
                    ],
                    extra_env={"KSANA_AGENT_ENABLE_LARGE_INPUT": "true"},
                )
                self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
                summary = json.loads(out.read_text())
                self.assertTrue(summary["register"]["enable_large_input"])
                self.assertEqual(summary["register"]["resource_pools"], ["ordinary", "large_input"])
            finally:
                pub.stop()

    def test_6_broken_load_invariant_fails_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            pub = FakePublisher(tmp, bad_load=True)
            pub.start()
            try:
                out = Path(tmp) / "summary.json"
                proc = self._run_agent(tmp, out, ["--assert-valid"])
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("load invariants failed", proc.stderr)
            finally:
                pub.stop()

    def test_7_seq_gap_fails_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            pub = FakePublisher(tmp, seq_gap=True)
            pub.start()
            try:
                out = Path(tmp) / "summary.json"
                proc = self._run_agent(tmp, out, ["--assert-valid"])
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("sequence gaps", proc.stderr)
            finally:
                pub.stop()

    def test_8_missing_block_stored_fails_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            pub = FakePublisher(tmp, emit_blocks=False)
            pub.start()
            try:
                out = Path(tmp) / "summary.json"
                proc = self._run_agent(tmp, out, ["--assert-valid", "--min-block-stored", "1"])
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("block_stored", proc.stderr)
            finally:
                pub.stop()


if __name__ == "__main__":
    unittest.main()
