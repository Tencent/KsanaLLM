# Humming `.cuh` Headers (Local Copy)

These headers are a copy of the `include/humming/` directory from the
`humming-kernels` pip package (56 of 57 byte-identical), used for secondary
development of the humming MoE operator within KsanaLLM. The one local diff:
`kernel/hadamard_quant.cuh` carries an SM120 guard (`__CUDA_ARCH__ < 1200` —
SM120 lacks `cvt.e2m1x2`) that must be re-applied after every upgrade sync.

## Source

| Field | Value |
|-------|-------|
| Package | `humming-kernels` |
| Version | `0.1.13` |
| Commit | wheel `g8611853cb` (PyPI) |
| Source repo | https://github.com/inclusionAI/humming |
| Install | `pip install --no-deps humming-kernels==0.1.13` (CMake configure-time, via `preprocess/CMakeLists.txt`) |
| Copied | 2026-09-01 |

## Why local?

To enable in-tree modification of the kernel implementations (memory pipeline,
WGMMA, stream-K scheduler, epilogue, etc.) for performance optimization. The
JIT compiler (`../jit/humming_jit_compiler.cpp`) and `../preprocess/CMakeLists.txt`
resolve includes from this directory.

## How to modify

1. Edit any `.cuh` file below.
2. Clear the JIT cache: `rm -rf ~/.cache/KsanaLLM/humming_kernel_files/`
3. Re-run the service / test. The next JIT compilation picks up your changes.

## How to upgrade

When upgrading `humming-kernels`, re-sync this directory from the new pip package:

```bash
HUMMING_PIP_INCLUDE=$(python3 -c "import humming; import os; print(os.path.join(os.path.dirname(humming.__file__), 'include'))")
rsync -a --delete "$HUMMING_PIP_INCLUDE/humming/" \
  3rdparty/LLM_kernels/csrc/kernels/nvidia/others/humming/include/humming/
```

Then review the diff and re-apply any local modifications. See
`../MIGRATION_TRACKING.md` for the full upgrade procedure.
