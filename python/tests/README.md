# Python Tests

Tests are grouped by the component that owns the behavior, not by the change
or review that introduced a regression.

| Directory | Scope |
| --- | --- |
| `reasoning/` | Reasoning parsers, streaming boundaries, and thinking-mode selection. |
| `tool_parsers/` | Tool parsers and model-specific structural-tag builders. |
| `entrypoints/openai/` | Message encoding, request conversion, and error responses. |
| `entrypoints/openai/chat_completion/` | Serving, preprocessing, streaming, and parser handoff. |
| `tool_use/` | Tool request validation and sanitized multi-turn regression cases. |
| Root-level `test_*.py` | Existing engine, model, processor, and live-service integration tests. |

## Adding Tests

- Keep a parser's shared-contract subclass and model-specific cases in the same
  `test_<model>_*_parser.py` module. Reuse the directory's `common_tests.py` and
  `utils.py`.
- Add regressions beside the behavior they exercise; do not create a root-level
  review-specific collection such as `test_<model>_regressions.py`.
- Put reusable fixtures and helpers in `utils.py` or a model-specific
  `<model>_utils.py`. Do not import a `test_*.py` module as a helper library.
- Keep serving fixtures out of parser-only tests. Use package-relative imports
  for helpers in the same test package.

Kimi K3 follows these rules: parser cases live in `reasoning/` and
`tool_parsers/`, structural-tag cases live in `tool_parsers/`, and encoding and
serving cases live under `entrypoints/openai/`. Its serving helpers are in
`entrypoints/openai/chat_completion/kimi_k3_utils.py`.

## Running Tests

From the repository root, with the OpenAI API test dependencies installed:

```bash
PYTHONPATH=python:python/tests python -m pytest --noconftest -q \
  python/tests/reasoning python/tests/tool_parsers \
  python/tests/tool_use python/tests/entrypoints/openai
```

Run a focused suite by selecting its file or adding `-k kimi_k3` to the command.
Both pytest's default import mode and `--import-mode=importlib` are supported.
XGrammar tests require the corresponding Python dependency; an existing source
checkout can be selected with `KSANA_XGRAMMAR_PYTHON_PATH`.

These suites use synthetic outputs and test tokenizers; they do not run a model
or require a live inference service. Root-level integration tests have their own
model, engine, or service prerequisites and are intentionally outside this command.

`--noconftest` avoids the existing root `conftest.py` exit handler, which calls
`os._exit(0)` and can hide test failures. The suites above do not use its fixtures.
Do not apply this option to integration tests that depend on those fixtures.
