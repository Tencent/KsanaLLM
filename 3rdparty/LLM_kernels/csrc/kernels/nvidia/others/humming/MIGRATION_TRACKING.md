# Humming vendor source and local integration

Upstream: [inclusionAI/humming](https://github.com/inclusionAI/humming),
`humming-kernels` 0.1.13 (`v0.1.13`). Retain the upstream license and copyright
notices in vendored headers. This directory integrates that snapshot with the
KsanaLLM launcher, weight preprocessing and JIT source/cache identity.

Local changes include INDEXED MXFP4 scale gather in `loader_as.cuh`, scheduler
and launcher integration, and SM120 full-K candidate constraints. The vendored
headers are therefore not all verbatim upstream copies. JIT identity includes
the installed package version and SHA-256 of the actual local headers and
`humming_tool.py`. Python generation and C++ fallback use that same identity;
an unknown package version or missing header tree fails instead of reusing a cache.

SM90 keeps its existing W4A8/W4A16 paths. SM120 additionally supports grouped
and fused INDEXED W4A4; only SM120 defaults to fused W4A4. The grouped layer
also supplies shared initialization/workspace/routing logic for the fused layer.
Normal synthetic bucket search and its memory/file caches remain in the existing
search schedule implementation. There is no real-input online tuner.

SM120 configure checks the current Humming 0.1.13 / Triton 3.7.1 environment
and ABI; it does not reinstall that environment. Kernel generation and cached
artifacts are validated by the existing source signatures and file manifests.
For supported environment variables see the repository's existing env guide.
