#!/usr/bin/env python3
"""Compare greedy generation between KsanaLLM and sglang on the truncated
checkpoint.

The per-layer comparison (`compare_layers.py`) checks the forward pass; this
script checks the whole pipeline that produces tokens, including the LM head
and the sampler: the same fixed prompt goes to both engines, both generate
greedily, and the token id sequences are compared position by position.

Both servers must be running (see README.md). Requires `requests` and `orjson`
for the KsanaLLM side.

Divergence handling: greedy decoding over 8 layers of FP8 weights is not
bit-reproducible between two engines, so the first differing position is
expected rather than exceptional. What matters is *why* it differs. At that
position both engines see byte-identical context (the shared prefix), so any
difference is purely numerical. The script therefore fetches the top-k
candidates from both engines at that position and reports the logprob gap
between the two engines' choices: a gap of a few ulps means the argmax sat on
a boundary and either answer is correct, whereas a large gap means a real
disagreement.
"""

import argparse
import base64
import sys

import numpy as np
import orjson
import requests

PROMPT_TEXT = "The capital of France is"
PROMPT_IDS = [760, 6511, 314, 9338, 369]


def ksana_generate(host, port, input_ids, max_new_tokens):
    payload = {
        "prompt": PROMPT_TEXT,
        "n": 1,
        "stream": False,
        # topk=1 with temperature 0 is greedy.
        "sampling_config": {
            "temperature": 0.0,
            "topk": 1,
            "topp": 0.0,
            "max_new_tokens": max_new_tokens,
        },
    }
    # The native /generate endpoint takes text, so verify afterwards that the
    # server tokenized it to the pinned ids; a mismatch invalidates the run.
    resp = requests.post(f"http://{host}:{port}/generate", json=payload, timeout=1200)
    resp.raise_for_status()
    body = resp.json()
    return {
        "input_ids": body.get("input_token_ids"),
        "ids": body["output_token_ids"][0],
        "text": body["texts"][0],
    }


def sglang_generate(host, port, input_ids, max_new_tokens, top_logprobs_num=0):
    payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_new_tokens": max_new_tokens,
        },
        "return_logprob": True,
    }
    if top_logprobs_num:
        payload["top_logprobs_num"] = top_logprobs_num
    resp = requests.post(f"http://{host}:{port}/generate", json=payload, timeout=1200)
    resp.raise_for_status()
    body = resp.json()
    out = {
        "text": body["text"],
        "ids": [e[1] for e in body["meta_info"]["output_token_logprobs"]],
        "logprobs": [e[0] for e in body["meta_info"]["output_token_logprobs"]],
    }
    top = body["meta_info"].get("output_top_logprobs")
    out["top_logprobs"] = top[0] if top else None
    return out


def ksana_logits(host, port, input_ids):
    """Vocabulary logits for the last position of `input_ids`."""
    last = len(input_ids) - 1
    payload = {
        "requests": [
            {
                "input_tokens": list(input_ids),
                "request_target": [
                    {
                        "target_name": "logits",
                        # Asking for every position at once exceeds the response
                        # size limit once the context grows past the prompt, so
                        # only the last position is requested.
                        "slice_pos": [[last, last]],
                        "token_reduce_mode": "GATHER_ALL",
                        "input_top_logprobs_num": 0,
                    }
                ],
            }
        ]
    }
    resp = requests.post(
        f"http://{host}:{port}/forward",
        data=orjson.dumps(payload),
        headers={"Content-Type": "application/json"},
        timeout=1200,
    )
    resp.raise_for_status()
    tensor = orjson.loads(resp.content)["responses"][0]["response"][0]["tensor"]
    raw = tensor["data"]
    if not isinstance(raw, (bytes, bytearray)):
        raw = base64.b64decode(raw)
    # bf16 arrives as raw uint16 bit patterns.
    arr = np.frombuffer(raw, dtype=np.uint16).reshape(tensor["shape"]).astype(np.uint32) << 16
    return arr.view(np.float32)[-1]


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--host", default="127.0.0.1")
    arg_parser.add_argument("--ksana-port", type=int, default=7796)
    arg_parser.add_argument("--sglang-port", type=int, default=7797)
    arg_parser.add_argument("--max-new-tokens", type=int, default=16)
    arg_parser.add_argument("--top-k", type=int, default=10, help="candidates examined at the divergence step")
    args = arg_parser.parse_args()

    print(f"prompt: {PROMPT_TEXT!r} -> {PROMPT_IDS}\n")

    ksana_result = ksana_generate(args.host, args.ksana_port, PROMPT_IDS, args.max_new_tokens)
    sglang_result = sglang_generate(args.host, args.sglang_port, PROMPT_IDS, args.max_new_tokens)

    if ksana_result["input_ids"] is not None and list(ksana_result["input_ids"]) != PROMPT_IDS:
        sys.exit(f"KsanaLLM tokenized the prompt to {ksana_result['input_ids']}, expected {PROMPT_IDS}")

    print(f"ksana  : {ksana_result['ids']}")
    print(f"         {ksana_result['text']!r}")
    print(f"sglang : {sglang_result['ids']}")
    print(f"         {sglang_result['text']!r}")

    common = 0
    for ksana_id, sglang_id in zip(ksana_result["ids"], sglang_result["ids"]):
        if ksana_id != sglang_id:
            break
        common += 1
    total = min(len(ksana_result["ids"]), len(sglang_result["ids"]))
    print(f"\ncommon greedy prefix: {common}/{total} tokens")

    if common == total:
        print("no divergence within the generated length")
        return

    # The first differing position is predicted from identical context, so the
    # gap between the two engines' candidates is a pure numerical question.
    ks_id, sg_id = (ksana_result["ids"][common], sglang_result["ids"][common])
    context = list(PROMPT_IDS) + list(ksana_result["ids"][:common])
    print(f"\nfirst divergence at generated position {common}: ksana={ks_id} sglang={sg_id}")
    print(f"context is identical on both sides ({len(context)} tokens)")

    sg_step = sglang_generate(args.host, args.sglang_port, context, 1, args.top_k)
    top = sg_step["top_logprobs"]
    print("\nsglang top candidates at that position (logprob, token id):")
    if top:
        for i, entry in enumerate(top[: args.top_k]):
            mark = "  <- ksana's choice" if entry[1] == ks_id else ""
            print(f"    {entry[0]:+.6f}  {entry[1]:>7}{mark}")
        ids = [e[1] for e in top]
        if ks_id in ids and sg_id in ids:
            gap = abs(top[ids.index(ks_id)][0] - top[ids.index(sg_id)][0])
            print(f"\ngap between the two engines' choices: {gap:.6f} logprob")
    else:
        print("    (sglang returned no top logprobs)")

    logits = ksana_logits(args.host, args.ksana_port, context)
    order = np.argsort(logits)[::-1][: args.top_k]
    print("\nksana top candidates at that position (bf16 logit, token id):")
    for i in order:
        mark = "  <- ksana's choice" if int(i) == ks_id else ""
        print(f"    {float(logits[i]):+.6f}  {int(i):>7}{mark}")
    if ks_id != sg_id:
        print(f"\nksana logit gap {sg_id} - {ks_id}: {float(logits[sg_id] - logits[ks_id]):+.6f}")


if __name__ == "__main__":
    main()
