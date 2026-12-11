# xsglang hybrid attention

Selected files from `xsglang`, branch `klx_0517_gitee`, commit
`30f17e5c80b9dd81ec53f6d5beb25e164466ab38`.

All source and header files retain their upstream code, names, and paths
under `sgl-kernel/`, with the XFA copyright notice added at the top of each file.
The notice is also provided separately in [NOTICE](NOTICE).
The upstream package [LICENSE](LICENSE) is retained.
This snapshot includes the cluster gather kernel, SDNN attention kernel,
dual-launch host wrapper, and their transitive KLX headers.

Ksana integration stays in `csrc/kernels/kunlun` and `csrc/device/kunlun`.
Installed XTDK compatibility is isolated in
[xsglang_compat](../../csrc/kernels/kunlun/xsglang_compat/README.md);
it is applied to a generated build copy, leaving this snapshot unchanged.

[The kernel build](../../csrc/kernels/CMakeLists.txt) supplies the source/include
paths, SDNN build-copy patch step, and compiler compatibility include when
`WITH_KUNLUN` is enabled.

The default dual-launch behavior, disable switch, runtime requirements, and
L3-to-GM workspace fallback are described in
[Kunlun environment variables](../../docs/kunlun/env_vars.md).
Numerical regression tests are in
[attention_kernel_wrapper_test.cpp](../../csrc/kernels/kunlun/attention_kernel_wrapper_test.cpp).
