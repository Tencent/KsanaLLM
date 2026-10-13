# Qwen3 reasoning content regression

The generic OpenAI chat message parser rebuilt assistant messages without
copying `reasoning_content`. The original Qwen3 template accepts that separate
field, so the parser must preserve it. Qwen3 intentionally omits reasoning from
turns before the last user query; this change keeps that model policy intact.

Run from the fixed checkout, replacing the paths with your own checkouts and
local Qwen3 model. Both captures use the same request and tokenizer configuration.
The script saves the complete request, parsed conversation, prompt text,
token IDs, direct Hugging Face reference output, and metadata. It also enables
the existing `debug_mode` prompt logging.

```bash
PYTHONPATH=/path/to/baseline/python python3 \
  python/tests/entrypoints/openai/chat_completion/reproduce_reasoning_content.py \
  --model /path/to/Qwen3-0.6B --output /path/to/evidence/before --expect dropped
PYTHONPATH=python python3 \
  python/tests/entrypoints/openai/chat_completion/reproduce_reasoning_content.py \
  --model /path/to/Qwen3-0.6B --output /path/to/evidence/after --expect retained
PYTHONPATH=python:python/tests python3 -m pytest --noconftest -q \
  python/tests/entrypoints/openai/chat_completion/test_chat_template_reasoning_content.py
```

For a live service, add `--url http://localhost:8080 --served-model MODEL_NAME`
to send the same request to `/v1/chat/completions` and save its response. Keep
the service model, tokenizer, template options and context length identical
between runs. Collect its server logs separately: the local capture records
preprocessing tokens, not tokens reported by a native inference engine.

Development result on baseline `928170c8346d0133458f1ab910680081f8efd06e`,
Qwen3-0.6B and Transformers 5.2.0, with no truncation, context limit 32768,
`enable_thinking=true`, `add_generation_prompt=true`, `add_special_tokens=false`:

| Evidence | Before | After |
| --- | ---: | ---: |
| Request reasoning characters | 28189 | 28189 |
| Request content characters | 25625 | 25625 |
| Prompt characters | 25759 | 53948 |
| Input ID count | 4635 | 9253 |
| Complete reasoning retained | no | yes |
| Complete content retained | yes | yes |
| Equal to direct HF template tokens | no | yes |

Tokenizer config SHA256:
`d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101`.
The focused regression suite has 20 passing cases after the fix; it fails
13 cases on the original baseline. These runs use the real model tokenizer
and KsanaLLM preprocessing without loading an inference engine.

The existing `test_serving_chat.py` suite has 9 passing and 4 failing cases on
both revisions in this environment: one plain tool-parser fallback expectation
and three custom-encoding fixtures lacking `use_deepseek_v41_encoding`. Those
baseline failures are outside this fix.
