# Copyright 2026 Tencent Inc.  All rights reserved.
"""Capture real Qwen3 tokenizer inputs through KsanaLLM's chat preprocessing.

Run against each checkout with its python directory in PYTHONPATH. This does
not load an inference engine. --url additionally sends the exact request to a
running Chat Completions service, where debug_mode enables prompt logging.
"""

import argparse
import asyncio
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen

import transformers
from transformers import AutoTokenizer

from openaiapi.openai_adapter import KsanaOpenAIServing, make_async
from openaiapi.openai_protocol import ChatCompletionRequest
from utilize.logger import update_log_config


async def capture(args):
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    update_log_config(log_dir=str(output_dir / "debug_logs"))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    serving = KsanaOpenAIServing.__new__(KsanaOpenAIServing)
    serving.tokenizer = tokenizer
    serving.llm_server = SimpleNamespace(
        engine_args=SimpleNamespace(trust_remote_code=False, max_token_len=32768))
    serving.use_deepseek_v32_encoding = False
    serving.use_deepseek_v4_encoding = False
    serving.use_deepseek_v41_encoding = False
    serving.use_kimi_k3_encoding = False
    serving._tokenize_prompt_input_async = make_async(serving._tokenize_prompt_input)

    reasoning = "REASONING_BEGIN\n" + "Check each step carefully before producing the answer.\n" * 512 + "REASONING_END"
    content = "CONTENT_BEGIN\n" + "The final answer follows from the verified steps.\n" * 512 + "CONTENT_END"
    messages = [{"role": "user", "content": "Continue the assistant response."},
                {"role": "assistant", "reasoning_content": reasoning, "content": content}]
    request_body = {
        "model": args.served_model, "messages": messages, "debug_mode": True,
        "max_tokens": 1, "temperature": 0, "stream": False,
        "add_generation_prompt": True, "add_special_tokens": False,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    (output_dir / "request.json").write_text(json.dumps(request_body, ensure_ascii=False, indent=2) + "\n")
    request = ChatCompletionRequest(**request_body)
    conversation, prompts, engine_prompts = await serving._preprocess_chat(
        request, tokenizer, request.messages, chat_template=None,
        chat_template_content_format="auto", add_generation_prompt=True,
        add_special_tokens=False, chat_template_kwargs=request.chat_template_kwargs)
    prompt = prompts[0]
    input_ids = engine_prompts[0]["prompt_token_ids"]
    expected_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    expected_ids = tokenizer.encode(expected_prompt, add_special_tokens=False)
    (output_dir / "prompt.txt").write_text(prompt)
    (output_dir / "expected_prompt.txt").write_text(expected_prompt)
    for name, value in [("conversation.json", conversation), ("input_ids.json", input_ids),
                        ("expected_input_ids.json", expected_ids)]:
        (output_dir / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    import openaiapi.openai_adapter as adapter
    checkout = Path(adapter.__file__).resolve().parents[2]
    metadata = {
        "checkout_sha": subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip(),
        "source_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "-C", str(checkout), "diff"])).hexdigest(),
        "model_path": str(Path(args.model).resolve()), "transformers_version": transformers.__version__,
        "tokenizer_config_sha256": hashlib.sha256(
            (Path(args.model) / "tokenizer_config.json").read_bytes()).hexdigest(),
        "mode": "real tokenizer and KsanaLLM preprocessing; no inference engine",
        "reasoning_chars": len(reasoning), "content_chars": len(content),
        "prompt_chars": len(prompt), "input_id_count": len(input_ids), "expected_input_id_count": len(expected_ids),
        "reasoning_present": reasoning in prompt, "content_present": content in prompt,
        "equals_direct_hf_template": input_ids == expected_ids,
        "decoded_input_equals_prompt": tokenizer.decode(input_ids, skip_special_tokens=False) == prompt,
        "input_ids_sha256": hashlib.sha256(json.dumps(input_ids).encode()).hexdigest(),
    }
    if args.url:
        http_request = Request(args.url.rstrip("/") + "/v1/chat/completions",
                               data=json.dumps(request_body).encode(), headers={"Content-Type": "application/json"})
        with urlopen(http_request, timeout=180) as response:
            (output_dir / "http_response.json").write_bytes(response.read())
        metadata["http_request_sent"] = True
    (output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    assert metadata["content_present"] and metadata["decoded_input_equals_prompt"]
    assert metadata["reasoning_present"] == (args.expect == "retained")
    assert metadata["equals_direct_hf_template"] == (args.expect == "retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Qwen3 model/tokenizer directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--expect", choices=["retained", "dropped"], required=True)
    parser.add_argument("--served-model", default="ksana-llm")
    parser.add_argument("--url", help="Optional running OpenAI API service base URL")
    asyncio.run(capture(parser.parse_args()))
