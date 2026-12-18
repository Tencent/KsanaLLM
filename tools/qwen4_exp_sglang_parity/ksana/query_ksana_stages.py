#!/usr/bin/env python3
"""Query the KsanaLLM forward API on the 8-layer truncated checkpoint and save
the returned stage tensors as .npy, for comparison against the sglang dump.

The prompt is pinned as explicit token ids rather than text so that both engines
see byte-identical input regardless of add_special_tokens settings. The ids are
the HF tokenization of "The capital of France is".

Stages requested (CommonModel::UpdateResponse):
  transformer - hidden states after the decoder layers, before the final norm
  layernorm   - hidden states after the final norm
  logits      - vocabulary logits

Run with the repo's own python (msgpack/orjson/requests must be importable):
  python query_ksana_stages.py --port 7796 --out <dir>
"""

import argparse
import base64
import json
import os

import numpy as np
import orjson
import requests

PROMPT_TEXT = "The capital of France is"
PROMPT_IDS = [760, 6511, 314, 9338, 369]
STAGES = ["transformer", "layernorm", "logits"]


def python_tensor_to_numpy(python_tensor):
    data, shape, dtype = python_tensor["data"], python_tensor["shape"], python_tensor["dtype"]
    np_dtype = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.uint16,
        "int32": np.int32,
    }.get(dtype)
    if np_dtype is None:
        raise ValueError(f"Unsupported dtype: {dtype}")
    raw = data if isinstance(data, (bytes, bytearray)) else base64.b64decode(data)
    arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
    if dtype == "bfloat16":
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    return arr


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--host", default="127.0.0.1")
    arg_parser.add_argument("--port", type=int, default=7796)
    arg_parser.add_argument("--out", default="/data1/xingjinglu/compare_sglang_ksana/ksana_out")
    args = arg_parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    url = f"http://{args.host}:{args.port}/forward"

    # UpdateResponse (common_model.cpp:405-417) derives the number of returned
    # rows from slice_pos / token_id; with neither set the response is empty.
    # With GATHER_ALL the logits are produced for every prompt position too, so
    # all three stages ask for the full prompt range and the caller takes the
    # last row when it wants the next-token distribution.
    targets = [
        {
            "target_name": name,
            "slice_pos": [[0, len(PROMPT_IDS) - 1]],
            "token_reduce_mode": "GATHER_ALL",
            # input_top_logprobs_num > 0 is rejected together with GATHER_ALL
            # (request.cpp:378); the top-k is derived from the logits instead.
            "input_top_logprobs_num": 0,
        }
        for name in STAGES
    ]
    payload = {"requests": [{"input_tokens": PROMPT_IDS, "request_target": targets}]}

    resp = requests.post(
        url,
        data=orjson.dumps(payload),
        headers={"Content-Type": "application/json"},
        timeout=600,
    )
    if resp.status_code != 200:
        raise SystemExit(f"HTTP {resp.status_code}: {resp.content[:2000]!r}")
    result = orjson.loads(resp.content)

    if "responses" not in result:
        raise SystemExit(f"unexpected response: {json.dumps(result)[:2000]}")

    meta = {"prompt": PROMPT_TEXT, "input_tokens": PROMPT_IDS, "stages": {}}
    for batch in result["responses"]:
        meta["input_token_ids"] = batch.get("input_token_ids")
        top = batch.get("input_top_logprobs")
        if top:
            meta["input_top_logprobs"] = top
        for item in batch["response"]:
            name = item["target_name"]
            arr = python_tensor_to_numpy(item["tensor"])
            path = os.path.join(args.out, f"ksana_{name}.npy")
            np.save(path, arr)
            meta["stages"][name] = {
                "shape": list(arr.shape),
                "dtype": item["tensor"]["dtype"],
                "path": path,
            }
            print(f"{name}: shape={arr.shape} dtype={item['tensor']['dtype']} -> {path}")

    with open(os.path.join(args.out, "ksana_meta.json"), "w", encoding="utf-8") as meta_handle:
        json.dump(meta, meta_handle, indent=2)
    print(f"message: {result.get('message')!r} code: {result.get('code')}")


if __name__ == "__main__":
    main()
