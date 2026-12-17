#!/usr/bin/env python3
"""Mock Router Agent for verifying KsanaLLM Worker Register, Report, and Resource Pool registration."""

import argparse
import http.client
import json
import os
import signal
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

import msgpack
import zmq

CONTROL_MAGIC = b"KSA1"


def _env_bool(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _split_host_port(endpoint: str) -> Tuple[str, int]:
    endpoint = endpoint.strip()
    if endpoint.startswith("["):
        end = endpoint.find("]")
        if end == -1 or len(endpoint) <= end + 2 or endpoint[end + 1] != ":":
            raise ValueError(f"invalid IPv6 endpoint: {endpoint!r}")
        host = endpoint[1:end]
        offset = end + 2
        port = int(endpoint[offset:])
        return host, port
    if ":" not in endpoint:
        raise ValueError(f"missing port in endpoint: {endpoint!r}")
    host, port_s = endpoint.rsplit(":", 1)
    return host, int(port_s)


def derive_resource_pools(enable_multimodal: bool, enable_large_input: bool) -> List[str]:
    if enable_multimodal:
        return ["multimodal_http"]
    pools = ["ordinary"]
    if enable_large_input:
        pools.append("large_input")
    return pools


def validate_register(
    hello: Dict[str, Any],
    *,
    expect_engine: str = "",
    expect_http_port: Optional[int] = None,
    expect_request_endpoint: str = "",
    expect_model_id: str = "",
    enable_multimodal: bool = False,
    enable_large_input: bool = False,
) -> List[str]:
    errors: List[str] = []
    if not isinstance(hello, dict) or hello.get("type") != "PublisherHello":
        return ["missing or invalid PublisherHello payload"]

    epoch = hello.get("epoch")
    if not isinstance(epoch, int) or epoch <= 0:
        errors.append(f"invalid epoch={epoch!r}")

    probe = hello.get("probe")
    valid_probe = (
        (isinstance(probe, int) and not isinstance(probe, bool) and probe > 0)
        or (isinstance(probe, (str, bytes)) and len(probe) > 0)
    )
    if not valid_probe:
        errors.append(f"missing or invalid probe={probe!r}")

    engine = hello.get("engine")
    if not isinstance(engine, str) or not engine:
        errors.append("missing non-empty engine")
    elif expect_engine and engine != expect_engine:
        errors.append(f"expected engine={expect_engine!r}, got {engine!r}")

    dp_size = hello.get("dp_size")
    if not isinstance(dp_size, int) or dp_size < 1:
        errors.append(f"invalid dp_size={dp_size!r}")

    groups = hello.get("groups")
    if not isinstance(groups, list) or not groups:
        errors.append(f"invalid groups={groups!r}")
    else:
        for idx, grp in enumerate(groups):
            if not isinstance(grp, dict) or not isinstance(grp.get("block_size"), int) or grp["block_size"] <= 0:
                errors.append(f"invalid group[{idx}]={grp!r}")

    caps = hello.get("capabilities")
    if not isinstance(caps, list) or "load" not in caps or "clear_recovery" not in caps:
        errors.append(f"expected capabilities to include 'load' and 'clear_recovery', got {caps!r}")

    serving_state = hello.get("serving_state")
    if serving_state != "ready":
        errors.append(f"expected serving_state='ready', got {serving_state!r}")

    req_ep = hello.get("request_endpoint")
    if not isinstance(req_ep, str) or not req_ep:
        errors.append("missing non-empty request_endpoint")
    else:
        try:
            host, port = _split_host_port(req_ep)
            if host in ("", "0.0.0.0", "::") or not (1 <= port <= 65535):
                errors.append(f"non-routable request_endpoint={req_ep!r}")
        except ValueError as exc:
            errors.append(f"malformed request_endpoint={req_ep!r}: {exc}")
        if expect_request_endpoint and req_ep != expect_request_endpoint:
            errors.append(f"expected request_endpoint={expect_request_endpoint!r}, got {req_ep!r}")

    http_port = hello.get("http_port")
    if not isinstance(http_port, int) or not (1 <= http_port <= 65535):
        errors.append(f"invalid http_port={http_port!r}")
    elif expect_http_port is not None and http_port != expect_http_port:
        errors.append(f"expected http_port={expect_http_port}, got {http_port!r}")

    model_id = hello.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        errors.append("missing non-empty model_id")
    elif expect_model_id and model_id != expect_model_id:
        errors.append(f"expected model_id={expect_model_id!r}, got {model_id!r}")

    tok_dir = hello.get("tokenizer_dir")
    if not isinstance(tok_dir, str) or not tok_dir:
        errors.append("missing non-empty tokenizer_dir")

    max_len = hello.get("max_token_len")
    if not isinstance(max_len, int) or max_len <= 0:
        errors.append(f"invalid max_token_len={max_len!r}")

    if enable_multimodal and (not isinstance(http_port, int) or http_port <= 0):
        errors.append("KSANA_AGENT_ENABLE_MULTIMODAL=true requires a valid http_port")
    if enable_large_input and (
        not isinstance(req_ep, str) or not req_ep or not isinstance(max_len, int) or max_len <= 0
    ):
        errors.append("KSANA_AGENT_ENABLE_LARGE_INPUT=true requires valid request_endpoint and max_token_len > 0")

    return errors


def verify_registered_endpoints(hello: Dict[str, Any], timeout_s: float = 45.0) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "grpc_reachable": False,
        "http_health_ok": False,
        "http_models_ok": False,
        "errors": [],
    }
    req_ep = str(hello.get("request_endpoint", ""))
    http_port = hello.get("http_port")
    model_id = str(hello.get("model_id", ""))

    try:
        import grpc
    except ImportError as exc:
        result["errors"].append(f"gRPC endpoint {req_ep!r} unreachable: {exc}")
    else:
        channel = None
        try:
            channel = grpc.insecure_channel(req_ep)
            grpc.channel_ready_future(channel).result(timeout=timeout_s)
            result["grpc_reachable"] = True
        except (grpc.FutureTimeoutError, grpc.RpcError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
            result["errors"].append(f"gRPC endpoint {req_ep!r} unreachable: {exc}")
        finally:
            if channel is not None:
                channel.close()

    try:
        host, _ = _split_host_port(req_ep)
        url_host = f"[{host}]" if ":" in host else host
    except ValueError as exc:
        result["errors"].append(f"cannot derive HTTP host from {req_ep!r}: {exc}")
        return result

    deadline = time.monotonic() + timeout_s
    health_err = None
    models_err = None
    while time.monotonic() < deadline:
        if not result["http_health_ok"]:
            try:
                with urllib.request.urlopen(f"http://{url_host}:{http_port}/health", timeout=2) as resp:
                    if resp.status == 200:
                        result["http_health_ok"] = True
            except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
                health_err = exc
        if not result["http_models_ok"]:
            try:
                with urllib.request.urlopen(f"http://{url_host}:{http_port}/v1/models", timeout=2) as resp:
                    if resp.status == 200:
                        payload = json.load(resp)
                        ids = [item.get("id") for item in payload.get("data", []) if isinstance(item, dict)]
                        if model_id in ids:
                            result["http_models_ok"] = True
                        else:
                            models_err = f"model_id {model_id!r} not in /v1/models: {ids}"
            except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
                models_err = exc
        if result["http_health_ok"] and result["http_models_ok"]:
            break
        time.sleep(0.2)

    if not result["http_health_ok"]:
        result["errors"].append(f"HTTP /health on {url_host}:{http_port} failed: {health_err}")
    if not result["http_models_ok"]:
        result["errors"].append(f"HTTP /v1/models on {url_host}:{http_port} failed: {models_err}")
    return result


class RankClient:
    def __init__(self, ctx: zmq.Context, cache_dir: str, rank: int, boot_id: str) -> None:
        self.rank = rank
        self.boot_id = boot_id
        prefix = f"ipc://{os.path.abspath(cache_dir)}/kv-{rank}"

        self.ctl = ctx.socket(zmq.DEALER)
        self.ctl.setsockopt(zmq.LINGER, 0)
        self.ctl.setsockopt(zmq.RCVTIMEO, 5000)
        self.ctl.setsockopt(zmq.SNDTIMEO, 5000)
        self.ctl.connect(prefix + ".ctl")

        self.pub = ctx.socket(zmq.SUB)
        self.pub.setsockopt(zmq.LINGER, 0)
        self.pub.setsockopt(zmq.SUBSCRIBE, b"")
        self.pub.setsockopt(zmq.RCVHWM, 8192)
        self.pub.connect(prefix + ".pub")

        self.epoch: Optional[int] = None
        self.hello: Optional[Dict[str, Any]] = None
        self.last_seq: int = 0
        self.seq_gaps: int = 0

    def ctl_call(self, command: str, body: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        payload = msgpack.packb(body, use_bin_type=True)
        self.ctl.send_multipart([b"", CONTROL_MAGIC, command.encode("utf-8"), payload])
        frames = self.ctl.recv_multipart()
        if len(frames) != 4 or frames[0] != b"" or frames[1] != CONTROL_MAGIC:
            raise RuntimeError(f"unexpected ctl reply frames on rank {self.rank}: {len(frames)}")
        resp = frames[2].decode("utf-8")
        data = msgpack.unpackb(frames[3], raw=False)
        return resp, data

    def recv_pub(self, timeout_ms: int = 100) -> Optional[Dict[str, Any]]:
        if not self.pub.poll(timeout_ms):
            return None
        frames = self.pub.recv_multipart()
        if len(frames) != 3 or len(frames[1]) != 8:
            raise RuntimeError(f"unexpected pub frames on rank {self.rank}: {[len(f) for f in frames]}")
        seq = int.from_bytes(frames[1], "big")
        batch = msgpack.unpackb(frames[2], raw=False)
        if not isinstance(batch, list) or len(batch) < 4:
            raise RuntimeError(f"invalid EventBatch payload: {batch!r}")
        return {
            "seq": seq,
            "ts": batch[0],
            "events": batch[1],
            "dp_rank": batch[2],
            "epoch": batch[3],
        }

    def handshake(self, timeout_s: float = 30.0) -> Dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        resp, data = self.ctl_call("attach", {"boot_id": self.boot_id})
        if resp != "cache_attached":
            raise RuntimeError(f"attach failed on rank {self.rank}: {resp} {data}")
        self.epoch = int(data["epoch"])

        hello_ev = None
        while time.monotonic() < deadline:
            msg = self.recv_pub(timeout_ms=200)
            if msg is None:
                continue
            if msg["seq"] == 0:
                for ev in msg["events"]:
                    if isinstance(ev, dict) and ev.get("type") == "PublisherHello":
                        hello_ev = ev
                        break
                if hello_ev is not None:
                    break
        if hello_ev is None:
            raise TimeoutError(f"timed out waiting for PublisherHello on rank {self.rank}")

        self.hello = hello_ev
        resp, ack = self.ctl_call(
            "ready",
            {"boot_id": self.boot_id, "epoch": self.epoch, "probe": hello_ev["probe"]},
        )
        if resp != "ready_ack":
            raise RuntimeError(f"ready failed on rank {self.rank}: {resp} {ack}")
        return {"hello": hello_ev, "ready_ack": ack}

    def ping(self) -> Dict[str, Any]:
        resp, data = self.ctl_call("ping", {"boot_id": self.boot_id})
        if resp != "cache_pong":
            raise RuntimeError(f"ping failed on rank {self.rank}: {resp} {data}")
        return data

    def close(self) -> None:
        self.ctl.close(0)
        self.pub.close(0)


def validate_load(load: Dict[str, Any]) -> bool:
    total = load.get("total_blocks", -1)
    used = load.get("used_blocks", -1)
    free = load.get("free_blocks", -1)
    running = load.get("running", -1)
    waiting = load.get("waiting", -1)
    block_tokens = load.get("block_tokens", 0)
    return (
        isinstance(total, int)
        and isinstance(used, int)
        and isinstance(free, int)
        and isinstance(running, int)
        and isinstance(waiting, int)
        and block_tokens > 0
        and total >= 0
        and used >= 0
        and free >= 0
        and used + free == total
        and running >= 0
        and waiting >= 0
    )


def assert_summary(
    summary: Dict[str, Any],
    *,
    ranks: int = 1,
    check_register: bool = True,
    check_report: bool = True,
    min_block_stored: int = 0,
    min_block_removed: int = 0,
    min_all_blocks_cleared: int = 0,
    min_load_records: int = 0,
    min_ping_pongs: int = 0,
    expect_engine: str = "",
    expect_http_port: Optional[int] = None,
    expect_request_endpoint: str = "",
    expect_model_id: str = "",
    verify_endpoints: bool = False,
    enable_multimodal: bool = False,
    enable_large_input: bool = False,
) -> List[str]:
    errors: List[str] = []
    if len(summary.get("ranks", {})) != ranks:
        errors.append(f"expected {ranks} handshaked ranks, got {len(summary.get('ranks', {}))}")

    if check_register:
        reg = summary.get("register", {})
        if not reg.get("valid", False):
            errors.extend(reg.get("errors") or ["register descriptor validation failed"])
        if reg.get("enable_multimodal") != enable_multimodal:
            errors.append(
                f"register: expected enable_multimodal={enable_multimodal}, got {reg.get('enable_multimodal')!r}"
            )
        if reg.get("enable_large_input") != enable_large_input:
            errors.append(
                f"register: expected enable_large_input={enable_large_input}, got {reg.get('enable_large_input')!r}"
            )
        expected_pools = derive_resource_pools(enable_multimodal, enable_large_input)
        if reg.get("resource_pools") != expected_pools:
            errors.append(
                f"register: expected resource_pools={expected_pools!r}, got {reg.get('resource_pools')!r}"
            )
        for rank_id, rank_info in summary.get("ranks", {}).items():
            hello = rank_info.get("hello", {})
            for err in validate_register(
                hello,
                expect_engine=expect_engine,
                expect_http_port=expect_http_port,
                expect_request_endpoint=expect_request_endpoint,
                expect_model_id=expect_model_id,
                enable_multimodal=enable_multimodal,
                enable_large_input=enable_large_input,
            ):
                errors.append(f"rank {rank_id} register: {err}")
        if verify_endpoints:
            ep = reg.get("endpoints") or {}
            if ep.get("errors"):
                errors.extend(ep["errors"])
            if not ep.get("grpc_reachable", False):
                errors.append("register: gRPC request_endpoint not verified reachable")
            if not ep.get("http_health_ok", False):
                errors.append("register: HTTP /health not verified 200 OK")
            if not ep.get("http_models_ok", False):
                errors.append("register: HTTP /v1/models did not expose registered model_id")

    if check_report:
        if summary.get("seq_gaps", 0) != 0:
            errors.append(f"detected {summary.get('seq_gaps')} sequence gaps")
        if not summary.get("all_load_invariants_valid", False):
            errors.append("one or more load invariants failed (used + free == total, non-negative counts)")

        counts = summary.get("counts", {})
        checks = [
            ("block_stored", min_block_stored),
            ("block_removed", min_block_removed),
            ("all_blocks_cleared", min_all_blocks_cleared),
            ("load_records", min_load_records),
            ("ping_pongs", min_ping_pongs),
        ]
        for key, minimum in checks:
            if minimum > 0 and counts.get(key, 0) < minimum:
                errors.append(f"expected {key} >= {minimum}, got {counts.get(key, 0)}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-event-dir", required=True, help="Worker KLLM_CACHE_EVENT_DIR")
    parser.add_argument("--ranks", type=int, default=1, help="Number of DP ranks")
    parser.add_argument("--duration", type=float, default=15.0, help="Listen duration in seconds (0 = until SIGTERM)")
    parser.add_argument("--ping-interval", type=float, default=0.5, help="Ping interval in seconds")
    parser.add_argument("--output-json", default="", help="Optional path to write summary JSON")
    parser.add_argument("--ready-file", default="", help="Optional path to touch after handshake")
    parser.add_argument("--assert-register", action="store_true", help="Exit non-zero if Register validation fails")
    parser.add_argument(
        "--assert-valid",
        action="store_true",
        help="Exit non-zero on Register or Report check failures",
    )
    parser.add_argument("--verify-endpoints", action="store_true", help="Probe gRPC request_endpoint & HTTP http_port")
    parser.add_argument(
        "--enable-multimodal",
        action="store_true",
        default=_env_bool("KSANA_AGENT_ENABLE_MULTIMODAL"),
        help="Register into multimodal pool (env: KSANA_AGENT_ENABLE_MULTIMODAL)",
    )
    parser.add_argument(
        "--enable-large-input",
        action="store_true",
        default=_env_bool("KSANA_AGENT_ENABLE_LARGE_INPUT"),
        help="Register into large-input pool (env: KSANA_AGENT_ENABLE_LARGE_INPUT)",
    )
    parser.add_argument("--min-block-stored", type=int, default=0, help="Minimum BlockStored events required")
    parser.add_argument("--min-block-removed", type=int, default=0, help="Minimum BlockRemoved events required")
    parser.add_argument(
        "--min-all-blocks-cleared",
        type=int,
        default=0,
        help="Minimum AllBlocksCleared events required",
    )
    parser.add_argument("--min-load-records", type=int, default=0, help="Minimum LoadRecord events required")
    parser.add_argument("--min-ping-pongs", type=int, default=0, help="Minimum ping/cache_pong roundtrips required")
    parser.add_argument("--expect-engine", default="", help="Expected PublisherHello engine name")
    parser.add_argument("--expect-http-port", type=int, default=None, help="Expected PublisherHello http_port")
    parser.add_argument("--expect-request-endpoint", default="", help="Expected PublisherHello request_endpoint")
    parser.add_argument("--expect-model-id", default="", help="Expected PublisherHello model_id")
    args = parser.parse_args()

    boot_id = f"mock-agent-{uuid.uuid4().hex[:12]}"
    ctx = zmq.Context()

    ctl0 = os.path.join(args.cache_event_dir, "kv-0.ctl")
    wait_deadline = time.monotonic() + 60.0
    while not os.path.exists(ctl0):
        if time.monotonic() > wait_deadline:
            print(f"ERROR: {ctl0} did not appear within 60s", file=sys.stderr)
            return 2
        time.sleep(0.1)

    clients = [RankClient(ctx, args.cache_event_dir, r, boot_id) for r in range(args.ranks)]
    stop = False

    def handle_sig(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    summary: Dict[str, Any] = {
        "boot_id": boot_id,
        "ranks": {},
        "register": {
            "valid": False,
            "errors": [],
            "endpoints": None,
            "enable_multimodal": args.enable_multimodal,
            "enable_large_input": args.enable_large_input,
            "resource_pools": derive_resource_pools(args.enable_multimodal, args.enable_large_input),
        },
        "block_stored_events": [],
        "block_removed_events": [],
        "all_blocks_cleared_events": [],
        "load_records": [],
        "ping_pongs": [],
        "all_load_invariants_valid": True,
        "seq_gaps": 0,
    }

    try:
        reg_errors: List[str] = []
        for c in clients:
            hs = c.handshake(timeout_s=30.0)
            summary["ranks"][str(c.rank)] = hs
            for err in validate_register(
                hs["hello"],
                expect_engine=args.expect_engine,
                expect_http_port=args.expect_http_port,
                expect_request_endpoint=args.expect_request_endpoint,
                expect_model_id=args.expect_model_id,
                enable_multimodal=args.enable_multimodal,
                enable_large_input=args.enable_large_input,
            ):
                reg_errors.append(f"rank {c.rank}: {err}")

        if args.verify_endpoints and "0" in summary["ranks"]:
            ep_status = verify_registered_endpoints(summary["ranks"]["0"]["hello"])
            summary["register"]["endpoints"] = ep_status
            reg_errors.extend(ep_status.get("errors", []))

        summary["register"]["errors"] = reg_errors
        summary["register"]["valid"] = len(reg_errors) == 0

        if args.ready_file:
            with open(args.ready_file, "w") as f:
                json.dump({"ranks": summary["ranks"], "register": summary["register"]}, f)

        start = time.monotonic()
        next_ping = start
        while not stop:
            now = time.monotonic()
            if args.duration > 0 and (now - start) >= args.duration:
                break

            if now >= next_ping:
                for c in clients:
                    pong = c.ping()
                    pong_rec = {"rank": c.rank, "ts": time.time(), "pong": pong}
                    summary["ping_pongs"].append(pong_rec)
                    if "load" in pong and not validate_load(pong["load"]):
                        summary["all_load_invariants_valid"] = False
                next_ping = now + args.ping_interval

            for c in clients:
                while True:
                    msg = c.recv_pub(timeout_ms=50)
                    if msg is None:
                        break
                    seq = msg["seq"]
                    if seq == 0:
                        continue
                    if seq != c.last_seq + 1:
                        c.seq_gaps += 1
                        summary["seq_gaps"] += 1
                    c.last_seq = seq
                    for ev in msg["events"]:
                        if not isinstance(ev, dict):
                            continue
                        etype = ev.get("type")
                        if etype == "BlockStored":
                            summary["block_stored_events"].append(
                                {
                                    "rank": c.rank,
                                    "seq": seq,
                                    "block_hashes": ev.get("block_hashes"),
                                    "parent_block_hash": ev.get("parent_block_hash"),
                                    "token_ids_len": len(ev.get("token_ids") or []),
                                    "block_size": ev.get("block_size"),
                                    "event_seq": ev.get("event_seq"),
                                }
                            )
                        elif etype == "BlockRemoved":
                            summary["block_removed_events"].append(
                                {
                                    "rank": c.rank,
                                    "seq": seq,
                                    "block_hashes": ev.get("block_hashes"),
                                    "event_seq": ev.get("event_seq"),
                                }
                            )
                        elif etype == "AllBlocksCleared":
                            summary["all_blocks_cleared_events"].append(ev)
                        elif etype == "LoadRecord":
                            if not validate_load(ev):
                                summary["all_load_invariants_valid"] = False
                            summary["load_records"].append({"rank": c.rank, "seq": seq, **ev})
    finally:
        for c in clients:
            c.close()
        ctx.term()

    counts = {
        "block_stored": len(summary["block_stored_events"]),
        "block_removed": len(summary["block_removed_events"]),
        "all_blocks_cleared": len(summary["all_blocks_cleared_events"]),
        "load_records": len(summary["load_records"]),
        "ping_pongs": len(summary["ping_pongs"]),
    }
    summary["counts"] = counts
    summary["report"] = {
        "counts": counts,
        "seq_gaps": summary["seq_gaps"],
        "all_load_invariants_valid": summary["all_load_invariants_valid"],
    }

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(summary, f, indent=2)
    else:
        print(json.dumps(summary, indent=2))

    if args.assert_register or args.assert_valid:
        errors = assert_summary(
            summary,
            ranks=args.ranks,
            check_register=True,
            check_report=args.assert_valid,
            min_block_stored=args.min_block_stored,
            min_block_removed=args.min_block_removed,
            min_all_blocks_cleared=args.min_all_blocks_cleared,
            min_load_records=args.min_load_records,
            min_ping_pongs=args.min_ping_pongs,
            expect_engine=args.expect_engine,
            expect_http_port=args.expect_http_port,
            expect_request_endpoint=args.expect_request_endpoint,
            expect_model_id=args.expect_model_id,
            verify_endpoints=args.verify_endpoints,
            enable_multimodal=args.enable_multimodal,
            enable_large_input=args.enable_large_input,
        )
        if errors:
            for err in errors:
                print(f"ASSERTION FAILED: {err}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
