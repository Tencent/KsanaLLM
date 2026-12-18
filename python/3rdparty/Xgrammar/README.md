# Vendored XGrammar structural-tag builders

Adapted from https://github.com/mlc-ai/xgrammar at tag `v0.2.8`
(commit `97787376faee5ed8466cfad57c99855e4ce2f6aa`), Apache-2.0 (see `LICENSE`).

| File | Upstream path |
| --- | --- |
| `structural_tag.py` | `python/xgrammar/structural_tag.py` |
| `openai_tool_call_schema.py` | `python/xgrammar/openai_tool_call_schema.py` |
| `builtin_structural_tag.py` | `python/xgrammar/builtin_structural_tag.py` |

These are the pure-Python builders that turn an OpenAI-style `tools` /
`tool_choice` request into an XGrammar structural tag
(`get_model_structural_tag`). They depend only on `pydantic`. The XGrammar
native binding is **not** used: KsanaLLM links the XGrammar C++ runtime into
`libtorch_serving.so`, and importing the upstream `xgrammar` wheel into the
serving process would load a second copy of that runtime next to the one
exported with `RTLD_GLOBAL` and corrupt the heap. Do not add `xgrammar` as a
Python dependency.

The only consumer is `python/openaiapi/_xgrammar/__init__.py`, which loads
these files as `openaiapi._xgrammar.*`.

## Rules

- Each file is the upstream file with a comment header in front (the
  `Adapted from` header used across `csrc/` and `3rdparty/`); below the header
  it stays byte-for-byte identical to upstream. Do not add model templates or
  fixes here; upstream them instead.
- The version must match `GIT_TAG` in `cmake/external/xgrammar.cmake`: the
  JSON these builders emit is compiled by the C++ runtime of that same tag.

## Upgrading

1. Bump `GIT_TAG` in `cmake/external/xgrammar.cmake` and rebuild.
2. Copy the three files from `build/third_party/xgrammar/python/xgrammar/`
   over the ones here, keeping the header, and update the tag and commit in
   the headers and in this README.
3. 从仓库根目录验证请求转换、本地 Kimi-K3 builder 和打包布局：

   ```bash
   PYTHONPATH=python:python/tests python -m pytest --noconftest -q \
     python/tests/entrypoints/openai/test_xgrammar_request_converter.py \
     python/tests/tool_parsers/test_kimi_k3_structural_tag.py
   PYTHONPATH=python:python/tests python -m pytest --noconftest -q \
     python/tests/test_encoder_tent_package.py -k python_copier
   ```

4. 在独立测试进程中，用同步升级的固定版本 Python `xgrammar` 包运行
   `python/tests/tool_parsers/test_parallel_tool_structural_tag.py`。
   真实 matcher 的测试依赖及模型集成测试的前置条件见
   `python/tests/README.md`；不要在 serving 进程中加载上游 native 包。
