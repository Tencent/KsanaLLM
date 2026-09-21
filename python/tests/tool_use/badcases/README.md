# OpenAI Bad Case unit projections

This package contains privacy-safe, deterministic request projections derived
from `ksanallm-openai-badcase` commit
`dd248409b619863abe2b7606235fa49f1faeb8af`.

The files are split by responsibility:

- `cases.py`: source metadata and the 53-case structural snapshot;
- `builders.py`: sanitized request construction only;
- `test_catalog_contract.py`: snapshot completeness and online-check ownership;
- `test_request_compatibility.py` / `test_stream_modes.py`: protocol and
  `RequestConverter` compatibility;
- `test_tool_choice_cases.py`, `test_response_format_cases.py`,
  `test_thinking_cases.py`, `test_multiround_history.py`: focused contracts.

Selected response-side contracts are tested outside this request-projection
package, at the layer that owns the behavior:

- `python/tests/entrypoints/openai/chat_completion/test_tool_choice.py`:
  named/required/none response projection with deterministic fake engine
  output;
- `python/tests/entrypoints/openai/chat_completion/test_logprobs.py`:
  engine logprobs to OpenAI response conversion;
- `python/tests/tool_parsers/test_kimi_k2_tool_parser.py`: Kimi-K2 tool marker
  filtering for full and streaming extraction.

When adding a corpus case, add one sanitized `BadCaseSpec` and place assertions
in the focused file that owns the behavior. Never copy raw prompts, URLs,
identifiers, tool results, credentials, or files from `archive/` into this
package. Checks that require a live HTTP/model response remain in the corpus
runner; a request-only projection is not an oracle for output quality.

Audit the structural snapshot against a local corpus checkout without printing
request content:

```bash
PYTHONPATH=python:python/tests python3 -m tool_use.badcases.audit_snapshot \
  ksanallm-openai-badcase
```

These semantic tests intentionally inject valid, deterministic model output.
They prove that KsanaLLM maps such output to the expected OpenAI response; they
do not prove that a real model will generate it, terminate, or avoid repetition
and gibberish.

Run with:

```bash
PYTHONPATH=python python3 -m pytest -q -r a --tb=short \
  python/tests/tool_use/badcases
```
