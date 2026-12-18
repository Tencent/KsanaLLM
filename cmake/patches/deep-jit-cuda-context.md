DeepGEMM SM120 CUDA context fix
================================

Applies to vLLM DeepGEMM `e1f418c2a4f20818221f6b0e578b4c2f634d4c3f`,
DeepJIT submodule `e5bdee2bc4ca519eba00cfc5f0c6e950e6a96a16`.
The upstream files retain their original license.

The process-wide JIT memory cache reuses a `CUfunction` obtained on the first
CUDA context. Switching devices then fails with CUDA_ERROR_INVALID_HANDLE,
including in the scale-layout conversion kernels. Retain the context-independent
`CUkernel` and resolve its context-specific function at launch, before setting
attributes. CMake applies this idempotently to the headers compiled into the
Ksana SM120 bridge; it does not require replacing the installed Python package.

Regression: DeepSeekDeepGEMMWrapperTest.Fp8Block32V41Shapes executes real V4.1
projection sizes on two CUDA devices using non-default streams.
