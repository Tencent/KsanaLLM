# Copyright 2026 Tencent Inc.  All rights reserved.
"""CPU benchmark: v1 vs v2 Chat Completions decode + parse for one streamed choice.

Not collected by pytest. Usage (from the repository root):

    PYTHONPATH=python:python/tests python python/tests/openaiapi_v2/bench_decode_parse.py \
        --tokenizer /path/to/DeepSeek-V4.1 --tokens 4096 32768 131072 --chunks 1 8 64

Each engine snapshot is timed from the moment it is handed to the serving generator until
the generator asks for the next one: decode + parse + chunk formatting of one step.
"""

import argparse
import asyncio
import json
import logging
import statistics
import time
from types import SimpleNamespace

from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.serving_chat import KsanaOpenAIServingChat

from openaiapi_v2.utils import WEATHER_TOOL, FakeModel, fake_render, make_request, make_serving, snapshot

PARSERS = dict(reasoning_parser="deepseek_v41", tool_call_parser="deepseek_v41")


def workload(tokenizer, tokens):
    """Reasoning, then a DSML call whose string argument fills the remaining budget."""
    reasoning = "Let me think about the shell command step by step. " * (tokens // 24)
    code = "for f in $(ls /var/log/*.log); do grep -c ERROR \"$f\" >> /tmp/count.txt; done\n" * (tokens // 40)
    text = (reasoning + "</think>Running it.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n"
            "<｜DSML｜ parameter name=\"command\" string=\"true\">" + code +
            "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>")
    return tokenizer.encode(text, add_special_tokens=False)


class TimedSnapshots:
    def __init__(self, ids, chunk):
        self.ends = list(range(chunk, len(ids), chunk)) + [len(ids)]
        self.ids, self.durations, self.aborted = ids, [], False

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for end in self.ends:
            item = snapshot([self.ids[:end]], ["stop" if end == len(self.ids) else ""])
            start = time.perf_counter()
            yield item                      # the consumer decodes, parses and formats this step
            self.durations.append(time.perf_counter() - start)

    def abort(self):
        self.aborted = True


async def run_v1(tokenizer, ids, chunk):
    serving = KsanaOpenAIServingChat(SimpleNamespace(tokenizer=tokenizer, engine_args=SimpleNamespace()),
                                     OpenAIConfig(enable_auto_tool_choice=True, **PARSERS))
    request = make_request(stream=True, tools=[WEATHER_TOOL], chat_template_kwargs={"thinking": True})
    request = serving.tool_parser().adjust_request(request)
    snaps = TimedSnapshots(ids, chunk)

    async def outputs():
        async for item in snaps:
            yield 0, item
        yield None
    async for _ in serving._chat_completion_stream_generator(  # pylint: disable=protected-access
            outputs(), "id", "m", tokenizer, False, request, request.messages, [3]):
        pass
    return snaps.durations


async def run_v2(tokenizer, ids, chunk):
    model = FakeModel([ids])
    serving = make_serving(tokenizer, model, **PARSERS)
    serving.render = fake_render
    snaps = TimedSnapshots(ids, chunk)

    async def generate(request_dict, req_ctx=None, streamer=False):
        return model.status, snaps, None
    model.generate = generate
    request = make_request(stream=True, tools=[WEATHER_TOOL], chat_template_kwargs={"thinking": True})
    async for _ in await serving.create_chat_completion(request):
        pass
    return snaps.durations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 32768, 131072])
    parser.add_argument("--chunks", type=int, nargs="+", default=[1, 8, 64])
    parser.add_argument("--v1-budget-s", type=float, default=900, help="skip v1 runs estimated above this")
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    rows = []
    for tokens in args.tokens:
        ids = workload(tokenizer, tokens)[:tokens]
        for chunk in args.chunks:
            row = {"tokens": len(ids), "chunk": chunk}
            for name, runner in (("v2", run_v2), ("v1", run_v1)):
                steps = len(ids) // chunk
                # v1 decodes the whole output each step: estimate from a 1/16 prefix run.
                if name == "v1" and steps > 4096:
                    sample = asyncio.run(runner(tokenizer, ids[:len(ids) // 16], chunk))
                    estimate = sum(sample) * 16 * 16
                    if estimate > args.v1_budget_s:
                        row["v1_total_s"] = f"~{estimate:.0f} (estimated, not run)"
                        continue
                start = time.perf_counter()
                durations = asyncio.run(runner(tokenizer, ids, chunk))
                row[f"{name}_total_s"] = round(time.perf_counter() - start, 3)
                row[f"{name}_p99_ms"] = round(statistics.quantiles(durations, n=100)[98] * 1e3, 3) \
                    if len(durations) > 1 else round(durations[0] * 1e3, 3)
            rows.append(row)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
